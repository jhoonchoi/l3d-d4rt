"""Tests for l3d.frame_eval and scripts/l3d/run_frame_eval.py: alignment rules on known predictions, the paired
verdict, and an end-to-end run on two synthetic dumps."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from l3d import frame_eval as fe

REPO = Path(__file__).resolve().parents[2]
THR = {1: 0.1, 2: 0.3}


def _rows(T: int = 6, N: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tt = np.repeat(np.arange(T), N)
    g = np.stack([rng.uniform(-1, 1, T * N), rng.uniform(-1, 1, T * N), rng.uniform(2, 6, T * N)], -1)
    static = np.tile(np.arange(N) < N // 2, T)
    return {"track": np.tile(np.arange(N), T), "tt": tt, "tc": tt.copy(), "g": g, "own": np.ones(T * N, bool),
            "world": np.zeros(T * N, bool), "static": static, "speed_bin": np.where(static, 0, 3),
            "depth_bin": np.ones(T * N, int), "med_depth": np.float64(np.median(g[:, 2]))}


K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])


def test_scaled_prediction_is_perfect_after_alignment():
    r = _rows()
    m = fe.clip_metrics(r, 0.5 * r["g"], np.ones(r["g"].shape[0], bool), K, (81, 101), THR)
    s = m["splits"]["all"]
    assert abs(m["scale_clip"] - 2.0) < 1e-9 and m["scale_drift"] < 1e-9
    assert s["epe_clip"] < 1e-9 and s["epe_frame"] < 1e-9 and s["apd_clip"] == 1.0 and s["delta125_clip"] == 1.0
    assert s["px256_median"] < 1e-6
    assert set(m["splits"]) >= {"all", "static", "moving", "speed:still", "speed:fast", "depth:mid"}


def test_per_frame_scale_hides_drift_that_per_clip_scale_shows():
    r = _rows()
    drift = np.exp(0.1 * (r["tt"] - 2.5))
    m = fe.clip_metrics(r, r["g"] * drift[:, None], np.ones(r["g"].shape[0], bool), K, (81, 101), THR)
    s = m["splits"]["all"]
    assert s["epe_frame"] < 1e-9 < s["epe_clip"]
    assert abs(m["scale_drift"] - np.std(0.1 * (np.arange(6) - 2.5))) < 1e-9
    assert m["jitter_static"] > 0.05
    assert s["px256_median"] < 1e-6  # a pure scale change keeps every projection


def test_keep_mask_and_world_rows():
    r = _rows()
    keep = np.ones(r["g"].shape[0], bool)
    keep[: r["g"].shape[0] // 2] = False
    m = fe.clip_metrics(r, r["g"], keep, K, (81, 101), THR)
    assert m["n_own"] == keep.sum()
    # world rows: prediction = GT under a similarity transform -> zero error after Sim(3)
    r["world"] = r["tt"] > 0
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    p = 3.0 * r["g"] @ R.T + np.array([1.0, 2, 3])
    m = fe.clip_metrics(r, p, np.ones(r["g"].shape[0], bool), K, (81, 101), THR, world_keep=np.ones(r["g"].shape[0], bool))
    assert m["world"]["all"] < 1e-9


def test_paired_verdict():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.9, 1.1, 50)
    assert fe.paired_verdict(a, a * 0.7)["verdict"] == "better"
    assert fe.paired_verdict(a, a * 1.3)["verdict"] == "worse"
    assert fe.paired_verdict(a, a * 1.3, lower_is_better=False)["verdict"] == "better"
    assert fe.paired_verdict(a, a + rng.normal(0, 0.001, 50))["verdict"] == "equal"
    assert fe.paired_verdict(a, a + rng.normal(0, 0.5, 50))["verdict"] == "uncertain"
    assert fe.paired_verdict(a[:2], a[:2])["verdict"] == "too few clips"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_frame_eval_end_to_end(tmp_path):
    """Dump design 6 once (tiny random model), copy it as a second model with noisier points, and evaluate."""
    from l3d.table import load_table
    from tests.l3d.test_engine import make_synthetic_worldtrack_npz

    data_root = tmp_path / "wt"
    for s in range(4):
        make_synthetic_worldtrack_npz(data_root / "po_mini" / f"s{s}.npz", with_extrinsics=True, seed=s)
    dump = _load("l3d_dump_queries_fe", "scripts/l3d/dump_queries.py")
    out_root = tmp_path / "dumps"
    assert dump.main(["--fake-model-tiny", "--data-root", str(data_root), "--subsets", "po_mini", "--clip-len", "8",
                      "--designs", "6", "--out-root", str(out_root), "--run-name", "a", "--device", "cpu"]) == 0
    a, b = out_root / "a", out_root / "b"
    b.mkdir()
    manifest = json.loads((a / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    for c in manifest["clips"]:
        t = load_table(a / c["file"])
        t["p_xyz"] = (t["p_xyz"] * (1 + rng.normal(0, 0.5, t["p_xyz"].shape))).astype(np.float32)
        (b / c["file"]).parent.mkdir(parents=True, exist_ok=True)
        np.savez(b / c["file"], **t)
    (b / "manifest.json").write_text(json.dumps(manifest))

    run = _load("l3d_run_frame_eval", "scripts/l3d/run_frame_eval.py")
    out = tmp_path / "res"
    assert run.main(["--dump", f"A={a}", "--dump", f"B={b}", "--out", str(out)]) == 0
    res = json.loads((out / "frame_eval.json").read_text())
    assert len(res["clips"]) == 4
    means = res["summary"]["means"]["po_mini"]
    assert means["B"]["epe_clip|all"] > means["A"]["epe_clip|all"]
    assert "B vs A|epe_clip|all" in res["summary"]["pairs"]["po_mini"]
    assert (out / "frame_eval.md").read_text().startswith("# One-frame geometry")
