"""CPU tests for l3d.ttt and the TTT path of scripts/l3d/dump_queries.py (tiny random model)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from l3d import geometry as geo
from l3d import ttt
from l3d.engine import QueryEngine
from l3d.worldtrack_clip import load_clip
from tests.l3d.test_engine import MODEL_YAML, T_CLIP, _load_dump_module, make_synthetic_worldtrack_npz


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("worldtrack_ttt")
    for i in range(3):
        make_synthetic_worldtrack_npz(root / "po_mini" / f"synth_{i}.npz", with_extrinsics=True, seed=10 + i)
    return root


@pytest.fixture()
def engine(data_root: Path) -> QueryEngine:
    eng = QueryEngine.tiny_random(MODEL_YAML, clip_frames=T_CLIP, device="cpu", chunk_size=512, seed=0)
    clip = load_clip(data_root / "po_mini" / "synth_0.npz", clip_start=0, clip_len=T_CLIP, subset="po_mini")
    eng.encode(clip.video, aspect_wh=clip.aspect_wh)
    return eng


def _small_cfg(**kw) -> ttt.TTTConfig:
    base = dict(steps=8, lr=1e-3, pairs=3, pixels=16, distill_queries=32, amp=None, lam_distill=0.1)
    base.update(kw)
    return ttt.TTTConfig(**base)


def _probe_outputs(eng: QueryEngine) -> np.ndarray:
    rng = np.random.default_rng(5)
    n = 64
    out = eng.decode(rng.random(n), rng.random(n), rng.integers(0, T_CLIP, n), rng.integers(0, T_CLIP, n), rng.integers(0, T_CLIP, n))
    return np.concatenate([out["xyz_3d"], out["uv_2d"]], axis=1)


def test_umeyama_se3_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(4, 50, 3)) + np.array([0.0, 0.0, 4.0])
    rot = geo.rotvec_to_matrix(rng.normal(scale=0.3, size=(4, 3)))
    trans = rng.normal(size=(4, 3))
    dst = np.einsum("pij,pnj->pni", rot, src) + trans[:, None] + rng.normal(scale=1e-3, size=src.shape)
    dst[1, 7] = np.nan  # ignored row
    R, t = ttt.umeyama_se3(torch.from_numpy(src), torch.from_numpy(dst))
    for p in range(4):
        _, R_np, t_np = geo.umeyama(src[p], dst[p], with_scale=False)
        np.testing.assert_allclose(R[p].numpy(), R_np, atol=1e-9)
        np.testing.assert_allclose(t[p].numpy(), t_np, atol=1e-9)


def test_camera_swap_residual_matches_checks() -> None:
    from l3d import checks

    rng = np.random.default_rng(1)
    a = rng.normal(size=(1, 40, 3)) + np.array([0.0, 0.0, 5.0])
    b = a + rng.normal(scale=0.05, size=a.shape)
    R, t = ttt.umeyama_se3(torch.from_numpy(a), torch.from_numpy(b))
    r = ttt.camera_swap_residual(torch.from_numpy(a), torch.from_numpy(b), R, t)
    ref = checks.camera_swap(a[0], b[0])["residual"]
    np.testing.assert_allclose(r[0].numpy(), ref, atol=1e-9)


def test_schedule_layout() -> None:
    cfg = _small_cfg(steps=5)
    s = ttt.build_schedule(T_CLIP, cfg, key=3)
    npq = cfg.pairs * cfg.pixels
    assert s.num_batches == cfg.steps + 1
    assert s.queries_per_batch == 2 * npq + cfg.distill_queries
    assert np.all(s.pair_t != s.pair_c)
    np.testing.assert_array_equal(s.u[:, :npq], s.u[:, npq : 2 * npq])
    np.testing.assert_array_equal(s.tc[:, :npq], s.tt[:, :npq])  # self-frame half
    assert np.all(s.tc[:, npq : 2 * npq] != s.tt[:, npq : 2 * npq])  # cross-frame half
    for arr in (s.ts, s.tt, s.tc):
        assert arr.min() >= 0 and arr.max() < T_CLIP
    s2 = ttt.build_schedule(T_CLIP, cfg, key=3)
    np.testing.assert_array_equal(s.u, s2.u)  # deterministic per key


def test_steps_zero_leaves_weights(engine: QueryEngine) -> None:
    params = ttt.select_parameters(engine.model, "decoder")
    before = _probe_outputs(engine)
    info = ttt.adapt(engine, _small_cfg(steps=0), params)
    assert info["steps"] == 0
    np.testing.assert_array_equal(_probe_outputs(engine), before)


def test_adapt_lowers_residual_and_restore_is_exact(engine: QueryEngine) -> None:
    params = ttt.select_parameters(engine.model, "decoder")
    saved = ttt.snapshot(params)
    before = _probe_outputs(engine)
    info = ttt.adapt(engine, _small_cfg(steps=25, lam_distill=0.0), params)
    assert info["loss_cs_last10"] < info["loss_cs_first"]
    assert info["probe_res_mean_after"] < info["probe_res_mean_before"]
    assert not np.array_equal(_probe_outputs(engine), before)
    assert all(p.requires_grad for p in engine.model.parameters())  # flags put back as they were
    ttt.restore(params, saved)
    np.testing.assert_array_equal(_probe_outputs(engine), before)


def test_distillation_limits_drift(engine: QueryEngine) -> None:
    params = ttt.select_parameters(engine.model, "decoder")
    saved = ttt.snapshot(params)
    free = ttt.adapt(engine, _small_cfg(steps=15, lam_distill=0.0), params)
    ttt.restore(params, saved)
    held = ttt.adapt(engine, _small_cfg(steps=15, lam_distill=100.0), params)
    ttt.restore(params, saved)
    assert held["probe_drift_rel_median"] < free["probe_drift_rel_median"]


def test_norm_params_only(engine: QueryEngine) -> None:
    params = ttt.select_parameters(engine.model, "norm")
    assert params and all(".norm" in name or "out_norm" in name for name in params)
    others = {n: p.detach().clone() for n, p in engine.model.named_parameters() if not any(p is q for q in params.values())}
    saved = ttt.snapshot(params)
    ttt.adapt(engine, _small_cfg(params="norm", steps=5), params)
    changed = [n for n, p in engine.model.named_parameters() if n in others and not torch.equal(p, others[n])]
    assert changed == []
    assert any(not torch.equal(p, saved[n]) for n, p in params.items())
    ttt.restore(params, saved)


def test_gt_pose_needs_pose_and_runs(engine: QueryEngine, data_root: Path) -> None:
    params = ttt.select_parameters(engine.model, "decoder")
    saved = ttt.snapshot(params)
    with pytest.raises(ValueError):
        ttt.adapt(engine, _small_cfg(loss="gt_pose", steps=2), params)
    clip = load_clip(data_root / "po_mini" / "synth_0.npz", clip_start=0, clip_len=T_CLIP, subset="po_mini")
    info = ttt.adapt(engine, _small_cfg(loss="gt_pose", steps=3), params, T_w2c=clip.T_w2c_gt, scale=2.0)
    assert np.isfinite(info["delta"]) and info["steps"] == 3
    ttt.restore(params, saved)


def test_split_paths() -> None:
    dump = _load_dump_module()
    paths = [Path(f"s{i}.npz") for i in range(11)]
    dev = dump.split_paths(paths, "dev", 5)
    test = dump.split_paths(paths, "test", 5)
    assert dev == [sorted(paths)[i] for i in (0, 5, 10)]
    assert set(dev).isdisjoint(test) and len(dev) + len(test) == len(paths)
    assert dump.split_paths(paths, "all", 5) == sorted(paths)


def _run_dump(data_root: Path, out_root: Path, name: str, extra: list[str], designs: str = "0,1,2") -> Path:
    dump = _load_dump_module()
    rc = dump.main(
        [
            "--fake-model-tiny",
            "--model-config", str(MODEL_YAML),
            "--data-root", str(data_root),
            "--subsets", "po_mini",
            "--clip-len", str(T_CLIP),
            "--designs", designs,
            "--out-root", str(out_root),
            "--run-name", name,
            "--device", "cpu",
            "--chunk-size", "1024",
            *extra,
        ]
    )
    assert rc == 0
    return out_root / name


def test_dump_with_ttt_end_to_end(data_root: Path, tmp_path: Path) -> None:
    ttt_args = ["--ttt-pairs", "3", "--ttt-pixels", "16", "--ttt-distill-queries", "32", "--ttt-amp", "none", "--ttt-lr", "1e-3"]
    base = _run_dump(data_root, tmp_path, "base", [])
    zero = _run_dump(data_root, tmp_path, "zero", ["--ttt-loss", "camera_swap", "--ttt-steps", "0", *ttt_args])
    run = _run_dump(data_root, tmp_path, "cs", ["--ttt-loss", "camera_swap", "--ttt-steps", "4", *ttt_args])
    oracle = _run_dump(data_root, tmp_path, "gt", ["--ttt-loss", "gt_pose", "--ttt-steps", "2", *ttt_args])

    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["ttt"]["loss"] == "camera_swap" and manifest["ttt"]["steps"] == 4
    assert [c["status"] for c in manifest["clips"]] == ["ok"] * 3
    assert all(c["ttt_steps"] == 4 and "ttt_probe_res_median_after" in c for c in manifest["clips"])
    gt_manifest = json.loads((oracle / "manifest.json").read_text())
    assert all(np.isfinite(c["ttt_gt_scale"]) for c in gt_manifest["clips"])

    for i in range(3):
        name = f"po_mini/synth_{i}__c0.npz"
        with np.load(base / name) as a, np.load(zero / name) as b, np.load(run / name) as c:
            np.testing.assert_array_equal(a["q_u"], c["q_u"])  # same queries
            np.testing.assert_array_equal(a["p_xyz"], b["p_xyz"])  # zero steps = baseline
            assert not np.array_equal(a["p_xyz"], c["p_xyz"])  # adapted
    # Weights are restored between clips: adapting synth_0 does not leak into synth_1, which
    # gives the same outputs as a run that adapts synth_1 alone.
    alone = _run_dump(
        data_root, tmp_path, "cs_alone", ["--ttt-loss", "camera_swap", "--ttt-steps", "4", "--split", "test", "--split-mod", "2", *ttt_args]
    )
    with np.load(alone / "po_mini/synth_1__c0.npz") as a, np.load(run / "po_mini/synth_1__c0.npz") as b:
        np.testing.assert_allclose(a["p_xyz"], b["p_xyz"], atol=1e-6)


def test_compare_script(data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    ttt_args = ["--ttt-pairs", "3", "--ttt-pixels", "16", "--ttt-distill-queries", "32", "--ttt-amp", "none", "--ttt-lr", "1e-3"]
    # The baseline has every design (like the real baseline dump); TTT dumps have 0-2 only.
    base = _run_dump(data_root, tmp_path, "base", [], designs="0,1,2,3,4,5")
    zero = _run_dump(data_root, tmp_path, "zero", ["--ttt-loss", "camera_swap", "--ttt-steps", "0", *ttt_args])
    run = _run_dump(data_root, tmp_path, "cs", ["--ttt-loss", "camera_swap", "--ttt-steps", "3", *ttt_args])
    spec = importlib.util.spec_from_file_location("run_ttt_compare", Path(__file__).resolve().parents[2] / "scripts/l3d/run_ttt_compare.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    out = tmp_path / "cmp"
    monkeypatch.setattr(
        "sys.argv",
        ["run_ttt_compare.py", "--base", str(base), "--run", f"zero={zero}", "--run", f"cs={run}", "--subsets", "po_mini",
         "--out", str(out), "--boot", "20", "--cache", str(tmp_path / "cache.pkl")],
    )
    mod.main()
    res = json.loads((out / "ttt.json").read_text())
    zero_po = res["runs"]["zero"]["per_subset"]["po_mini"]
    assert zero_po["n_clips"] == 3
    for name in ("apd_cam0", "epe_cam0", "self_sq", "self_ed_rms", "cam_total", "cam_gauge", "tsc_T", "pose_trans"):
        assert zero_po[name]["change"] == pytest.approx(0.0, abs=1e-12), name  # zero steps: no change
    cs_po = res["runs"]["cs"]["per_subset"]["po_mini"]
    assert any(abs(cs_po[name]["change"] or 0.0) > 0 for name in ("epe_cam0", "cam_total", "tsc_total"))
    assert (out / "ttt.md").read_text().startswith("# Test-time fine-tuning")

    # Per-clip view from the same json + cache: zero steps gives a 0 median change everywhere.
    spec2 = importlib.util.spec_from_file_location("ttt_per_clip", Path(__file__).resolve().parents[2] / "scripts/l3d/ttt_per_clip.py")
    per_clip = importlib.util.module_from_spec(spec2)
    assert spec2.loader is not None
    spec2.loader.exec_module(per_clip)
    monkeypatch.setattr("sys.argv", ["ttt_per_clip.py", str(out / "ttt.json"), str(tmp_path / "cache.pkl"), "--out", str(out / "per_clip.md")])
    per_clip.main()
    text = (out / "per_clip.md").read_text()
    zero_rows = text.split("## zero")[1].split("## cs")[0]
    assert "| camera-swap residual | +0.0% / 0% /" in zero_rows and "## cs" in text

    # --from-json re-renders the same result from the cache alone, with the dumps gone.
    for d in (base, zero, run):
        shutil.rmtree(d)
    again = tmp_path / "again"
    monkeypatch.setattr("sys.argv", ["run_ttt_compare.py", "--from-json", str(out / "ttt.json"), "--subsets", "po_mini",
                                     "--out", str(again), "--boot", "20", "--cache", str(tmp_path / "cache.pkl")])
    mod.main()
    assert (again / "ttt.json").read_text() == (out / "ttt.json").read_text()
    monkeypatch.setattr("sys.argv", ["run_ttt_compare.py", "--from-json", str(out / "ttt.json"), "--subsets", "po_mini",
                                     "--out", str(again), "--cache", str(tmp_path / "missing.pkl")])
    with pytest.raises(SystemExit, match="not in"):
        mod.main()


def test_dump_split(data_root: Path, tmp_path: Path) -> None:
    dev = _run_dump(data_root, tmp_path, "dev", ["--split", "dev", "--split-mod", "2"])
    test = _run_dump(data_root, tmp_path, "test", ["--split", "test", "--split-mod", "2"])
    dev_seqs = {c["sequence"] for c in json.loads((dev / "manifest.json").read_text())["clips"]}
    test_seqs = {c["sequence"] for c in json.loads((test / "manifest.json").read_text())["clips"]}
    assert dev_seqs == {"synth_0", "synth_2"} and test_seqs == {"synth_1"}
