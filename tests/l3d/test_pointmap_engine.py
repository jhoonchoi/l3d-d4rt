"""CPU tests for l3d.pointmap_engine and design 6: query answers on an analytic scene, unanswerable rows,
chunked passes, the MoGe-2 adapter with a stand-in model, and random-weight runs of the real Pi3 and VGGT
architectures (skipped without the clones; run scripts/l3d/setup_pointmap_models.sh with SKIP_CKPT=1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from l3d import table as l3d_table
from l3d.pointmap_engine import Moge2Engine, Pi3Engine, PointmapEngine, VggtEngine, import_from, vggt_size

REPO = Path(__file__).resolve().parents[2]
PI3_ROOT = REPO / "third_party" / "pi3"
VGGT_ROOT = REPO / "third_party" / "vggt"

T, H, W = 6, 29, 43
FX = FY = 30.0
CX, CY = (W - 1) / 2, (H - 1) / 2


def _rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _pose(t: int) -> np.ndarray:
    P = np.eye(4)
    P[:3, :3] = _rot_y(4.0 * t)
    P[:3, 3] = [0.1 * t, -0.05 * t, 0.02 * t]
    return P


def _local(t: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = np.full_like(x, 5.0 + t, dtype=np.float64)
    return np.stack([(x - CX) / FX * z, (y - CY) / FY * z, z], -1)


class FakePointmap(PointmapEngine):
    """Analytic scene: planar local maps with known poses; each pass sees only its own frames (by frame index)."""

    def __init__(self, with_poses: bool = True, frames_per_pass: int = 0) -> None:
        super().__init__(model=None, device="cpu", frames_per_pass=frames_per_pass)
        self.with_poses = with_poses
        self.calls: list[int] = []

    def _input_hw(self, height: int, width: int) -> tuple[int, int]:
        return H, W

    def _predict(self, imgs: torch.Tensor) -> dict[str, torch.Tensor | None]:
        ts = [int(round(float(f[0, 0, 0]) * 255)) for f in imgs]  # frame index is painted into pixel (0, 0)
        self.calls.append(len(ts))
        ys, xs = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
        local = torch.tensor(np.stack([_local(t, xs, ys) for t in ts]), dtype=torch.float32)
        conf = torch.tensor(np.stack([xs / (W - 1) + t for t in ts]), dtype=torch.float32)
        poses = torch.tensor(np.stack([_pose(t) for t in ts])) if self.with_poses else None
        return {"local": local, "conf": conf, "poses": poses}


def _video() -> np.ndarray:
    v = np.zeros((T, H, W, 3), dtype=np.uint8)
    v[:, 0, 0, 0] = np.arange(T)
    return v


def _expected(u: float, v: float, tt: int, tc: int) -> np.ndarray:
    X = _local(tt, np.array([u * (W - 1)]), np.array([v * (H - 1)]))[0]
    rel = np.linalg.inv(_pose(tc)) @ _pose(tt)
    return rel[:3, :3] @ X + rel[:3, 3]


def test_vggt_size_rule():
    assert vggt_size(480, 640) == (392, 518)
    assert vggt_size(640, 480) == (518, 392)
    h, w = vggt_size(512, 512)
    assert h == w == 518 and h % 14 == 0


def test_decode_matches_analytic_scene_and_refuses_cross_time():
    eng = FakePointmap()
    eng.encode(_video())
    assert eng.calls == [T]
    rng = np.random.default_rng(0)
    M = 300
    tt, tc = rng.integers(0, T, M), rng.integers(0, T, M)
    ts = np.where(rng.random(M) < 0.2, (tt + 1) % T, tt)
    u, v = rng.uniform(0.1, 0.9, M), rng.uniform(0.1, 0.9, M)
    out = eng.decode(u, v, ts, tt, tc)
    for m in range(M):
        if ts[m] != tt[m]:
            assert np.isnan(out["xyz_3d"][m]).all() and np.isnan(out["uv_2d"][m]).all() and np.isnan(out["visibility"][m])
            continue
        np.testing.assert_allclose(out["xyz_3d"][m], _expected(u[m], v[m], int(tt[m]), int(tc[m])), atol=1e-4)
        np.testing.assert_allclose(out["uv_2d"][m], [u[m], v[m]], atol=1e-6)
        np.testing.assert_allclose(out["confidence"][m], u[m] + tt[m], atol=1e-4)
        assert out["visibility"][m] > 0
    assert eng.last_decode_info["unanswered_no_corr"] == int((ts != tt).sum())


def test_no_poses_answers_only_own_camera():
    eng = FakePointmap(with_poses=False)
    eng.encode(_video())
    out = eng.decode(np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([2, 2]), np.array([2, 2]), np.array([2, 0]))
    np.testing.assert_allclose(out["xyz_3d"][0], _expected(0.5, 0.5, 2, 2), atol=1e-5)
    assert np.isnan(out["xyz_3d"][1]).all()
    assert eng.last_decode_info["unanswered_no_pose"] == 1


def test_frames_per_pass_answers_cross_camera_only_inside_a_pass():
    eng = FakePointmap(frames_per_pass=4)
    eng.encode(_video())
    assert eng.calls == [4, 2]
    out = eng.decode(np.full(3, 0.4), np.full(3, 0.6), np.array([1, 5, 5]), np.array([1, 5, 5]), np.array([3, 3, 4]))
    np.testing.assert_allclose(out["xyz_3d"][0], _expected(0.4, 0.6, 1, 3), atol=1e-4)  # same pass (0-3)
    assert np.isnan(out["xyz_3d"][1]).all()  # frame 5 (pass 4-5) and frame 3 (pass 0-3)
    np.testing.assert_allclose(out["xyz_3d"][2], _expected(0.4, 0.6, 5, 4), atol=1e-4)
    assert eng.last_decode_info["unanswered_other_pass"] == 1


class _FakeMoge:
    """Stand-in for MoGeModel.infer: points = analytic local map of the painted frame index, mask = left half."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def infer(self, imgs: torch.Tensor, apply_mask: bool = True, use_fp16: bool = True) -> dict[str, torch.Tensor]:
        assert not apply_mask
        self.batches.append(int(imgs.shape[0]))
        hh, ww = imgs.shape[-2:]
        ys, xs = np.meshgrid(np.arange(hh, dtype=np.float64), np.arange(ww, dtype=np.float64), indexing="ij")
        ts = [int(round(float(f[0, 0, 0]) * 255)) for f in imgs]
        pts = torch.tensor(np.stack([_local(t, xs, ys) for t in ts]), dtype=torch.float32)
        mask = torch.tensor(np.broadcast_to(xs < ww / 2, (len(ts), hh, ww)).copy())
        return {"points": pts, "mask": mask}


def test_moge2_adapter_batches_frames_without_poses():
    model = _FakeMoge()
    eng = Moge2Engine(model, batch=4, device="cpu")
    eng.encode(_video())
    assert model.batches == [4, 2] and eng.image_hw == (H, W)
    out = eng.decode(np.array([0.2, 0.8, 0.5]), np.array([0.5, 0.5, 0.5]), np.array([3, 3, 3]), np.array([3, 3, 3]),
                     np.array([3, 3, 0]))
    np.testing.assert_allclose(out["xyz_3d"][0], _expected(0.2, 0.5, 3, 3), atol=1e-4)
    assert out["confidence"][0] > 0 > out["confidence"][1]  # mask: left half valid
    assert np.isnan(out["xyz_3d"][2]).all()  # no poses


@pytest.mark.skipif(not (PI3_ROOT / "pi3").exists(), reason="no third_party/pi3 clone")
def test_pi3_real_architecture_random_weights():
    torch.manual_seed(0)
    Pi3 = import_from(PI3_ROOT, "pi3.models.pi3", "Pi3", "pi3/models/pi3.py")
    eng = Pi3Engine(Pi3(), device="cpu", pixel_limit=28 * 42)
    video = np.random.default_rng(0).integers(0, 255, (3, 60, 90, 3), dtype=np.uint8)
    cache = eng.encode(video)
    assert eng.image_hw == (28, 42)
    assert cache["local"].shape == (3, 28, 42, 3) and cache["poses"].shape == (3, 4, 4)
    out = eng.decode(np.array([0.5, 0.3]), np.array([0.5, 0.2]), np.array([1, 2]), np.array([1, 2]), np.array([0, 2]))
    assert np.isfinite(out["xyz_3d"]).all() and np.isfinite(out["confidence"]).all()


@pytest.mark.skipif(not (VGGT_ROOT / "vggt").exists(), reason="no third_party/vggt clone")
def test_vggt_real_architecture_random_weights():
    torch.manual_seed(0)
    VGGT = import_from(VGGT_ROOT, "vggt.models.vggt", "VGGT", "vggt/models/vggt.py")
    eng = VggtEngine(VGGT(enable_track=False, enable_point=False), device="cpu")
    eng.max_side = 56
    video = np.random.default_rng(0).integers(0, 255, (2, 60, 90, 3), dtype=np.uint8)
    cache = eng.encode(video)
    assert eng.image_hw == (42, 56)
    assert cache["local"].shape == (2, 42, 56, 3) and cache["poses"].shape == (2, 4, 4)
    # local points come from depth along the predicted rays, so z is the depth map (positive with exp activation)
    assert (cache["local"][..., 2] > 0).all()
    out = eng.decode(np.array([0.5, 0.1]), np.array([0.5, 0.9]), np.array([0, 1]), np.array([0, 1]), np.array([1, 1]))
    assert np.isfinite(out["xyz_3d"]).all()


def test_design6_rows(tmp_path):
    from tests.l3d.test_engine import _load_dump_module, make_synthetic_worldtrack_npz

    from l3d.worldtrack_clip import load_clip

    path = make_synthetic_worldtrack_npz(tmp_path / "po_mini" / "s.npz", num_frames=8, num_tracks=40, seed=3)
    clip = load_clip(path, clip_start=0, clip_len=8, subset="po_mini")
    dump = _load_dump_module()
    dump.FRAME_MAX_TRACKS = 10
    try:
        q = dump.build_queries(clip, [6], seed=0)
        q2 = dump.build_queries(clip, [6], seed=0)
    finally:
        dump.FRAME_MAX_TRACKS = 512
    assert all(np.array_equal(q[k], q2[k]) for k in q)  # seeded
    assert (q["design"] == 6).all() and (q["q_ts"] == q["q_tt"]).all()
    valid = dump.valid_source_mask(clip)
    for t in range(clip.T):
        own = (q["q_tt"] == t) & (q["q_tc"] == t)
        assert own.sum() == min(10, int(valid[t].sum()))
        assert valid[t, q["q_track"][own]].all()
        if t:
            world = (q["q_tt"] == t) & (q["q_tc"] == 0)
            assert np.array_equal(q["q_track"][world], q["q_track"][own])
    np.testing.assert_allclose(np.stack([q["q_u"], q["q_v"]], -1), clip.gt_uv[q["q_tt"], q["q_track"]], atol=1e-6)


def test_dump_queries_pointmap_end_to_end(tmp_path, monkeypatch):
    """`dump_queries.py --model pi3 --designs 2,6` writes valid tables; other designs are refused."""
    from tests.l3d.test_engine import _load_dump_module, make_synthetic_worldtrack_npz

    data_root = tmp_path / "worldtrack_release"
    make_synthetic_worldtrack_npz(data_root / "po_mini" / "synth_pose.npz", with_extrinsics=True, seed=1)
    dump = _load_dump_module()

    class Ident(PointmapEngine):
        def _input_hw(self, height, width):
            return 16, 24

        def _predict(self, imgs):
            k = imgs.shape[0]
            ys, xs = torch.meshgrid(torch.arange(16.0), torch.arange(24.0), indexing="ij")
            local = torch.stack([(xs - 11.5) / 20, (ys - 7.5) / 20, torch.ones_like(xs)], -1).expand(k, -1, -1, -1)
            return {"local": local.clone(), "conf": None, "poses": torch.eye(4, dtype=torch.float64).repeat(k, 1, 1)}

    monkeypatch.setattr(dump, "make_engine", lambda *a, **kw: Ident(None, model_config="ident", load_info={"hf_id": "x"}))
    out_root = tmp_path / "dumps"
    base = ["--model", "pi3", "--data-root", str(data_root), "--subsets", "po_mini", "--clip-len", "8",
            "--out-root", str(out_root), "--device", "cpu"]
    assert dump.main(base + ["--designs", "2,6"]) == 0
    run_dir = out_root / "pi3_T8"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [c["status"] for c in manifest["clips"]] == ["ok"]
    assert manifest["clips"][0]["unanswered_no_corr"] == 0
    t = l3d_table.load_table(run_dir / "po_mini" / "synth_pose__c0.npz")
    assert l3d_table.validate_table(t) == []
    assert np.isfinite(t["p_xyz"]).all() and set(np.unique(t["design"]).tolist()) == {2, 6}
    with pytest.raises(ValueError, match="answers only designs"):
        dump.main(base + ["--designs", "0,6", "--run-name", "bad"])
