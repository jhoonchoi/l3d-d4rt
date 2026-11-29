#!/usr/bin/env python
"""Paired per-clip comparison of TTT dumps with the unadapted baseline dump; writes ttt.{json,md}.

Each run is a dump of the same clips and queries (same `--seed`, designs 0-2) decoded
after per-clip test-time fine-tuning (`l3d.ttt`, EXPERIMENTS.md section 6). For every clip
present in the baseline and the run, the same Part A measures are computed on both tables:

- tracking: upstream APD / EPE of design 0 in camera 0 (Gate 0 protocol inside the clip),
  and in each frame's own camera;
- A1: self-frame squared error and depth RMS; camera-frame error split into the rigid
  gauge (best Sim(3)) and the non-rigid rest, pooled over pairs;
- A4: Umeyama pose error and the label-free camera-swap residual on the design-2 grid;
- A3: T / S / C / SC parts of the 3D error of design 1, pooled over cells.

Both tables are first cut to designs 0-2 (what `run_ttt.sh` dumps): the baseline dump also
has designs 3-5, and leaving them in shifts the clip scale and the self-frame pool.

Per subset: changes vs the baseline with 95% CIs from resampling clips (paired). Error
measures are reported as relative change (negative = lower error); APD as a difference.

Example:
    python scripts/l3d/run_ttt_compare.py --base output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48 \
        --run cs=output/l3d/dumps/ttt_cs --run gt=output/l3d/dumps/ttt_gt --out results/l3d/ttt

`--from-json results/l3d/ttt/ttt.json --cache CACHE` re-renders an earlier result from the per-clip
cache alone (no dumps or manifests), e.g. after a change to how the tables are summarised.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval_track3d_in_worldtrack import _compute_average_pts_within_thresh  # noqa: E402
from l3d import check_rows as cr  # noqa: E402
from l3d import decompose, tsc  # noqa: E402
from l3d.decompose import table_scale  # noqa: E402
from l3d.report import fmt, jsonable  # noqa: E402
from l3d.table import load_table, select  # noqa: E402

DEFAULT_SUBSETS = ("adt_mini", "po_mini", "ds_mini")
COMPARE_DESIGNS = (0, 1, 2)  # designs in every TTT dump; baseline rows of other designs are dropped
TSC_PARTS = ("T", "S", "C", "SC", "total")
MANIFEST_DIAG = ("probe_res_median_before", "probe_res_median_after", "probe_depth_ratio_median",
                 "probe_drift_rel_median", "probe_drift_px_median", "seconds")

# name -> (kind, label). kind: "diff" = mean(run - base); "rel_mean" = mean(run) / mean(base) - 1;
# "rel_pool" = pooled ratio of sums (numerator key, count key) - 1.
METRICS: dict[str, tuple[str, str]] = {
    "apd_cam0": ("diff", "APD, camera 0 (upstream)"),
    "epe_cam0": ("rel_mean", "EPE, camera 0 (upstream)"),
    "apd_self": ("diff", "APD, own camera"),
    "epe_self": ("rel_mean", "EPE, own camera"),
    "self_sq": ("rel_mean", "self-frame squared error"),
    "self_ed_rms": ("rel_mean", "self-frame depth error (RMS log ratio)"),
    "cam_total": ("rel_pool", "camera-frame error, total"),
    "cam_gauge": ("rel_pool", "camera-frame error, rigid gauge part"),
    "cam_nonrigid": ("rel_pool", "camera-frame error, non-rigid part (camera swap's target)"),
    "cs_residual": ("rel_mean", "camera-swap residual (label-free, grid)"),
    "pose_rot": ("rel_mean", "pose error, rotation (Umeyama, grid)"),
    "pose_trans": ("rel_mean", "pose error, translation (Umeyama, grid)"),
    "tsc_T": ("rel_pool", "3D error, shared part T (design 1)"),
    "tsc_S": ("rel_pool", "3D error, source part S"),
    "tsc_C": ("rel_pool", "3D error, camera part C"),
    "tsc_total": ("rel_pool", "3D error, total (design 1)"),
}


def _apd_epe(d: dict[str, Any], rows: np.ndarray) -> tuple[float, float]:
    g = d["g_xyz"][rows].astype(np.float64)
    p = d["p_xyz"][rows].astype(np.float64)
    ok = np.isfinite(g).all(-1) & np.isfinite(p).all(-1)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    apd, _, _, _, epe = _compute_average_pts_within_thresh(g[ok], p[ok], scaling="global", compute_epe=True)
    return float(apd), float(epe)


def clip_metrics(path: str) -> dict[str, Any]:
    """Every measure of one table file, cut to :data:`COMPARE_DESIGNS` (raw values; sums for pooled measures)."""
    return table_metrics(load_table(path))


def table_metrics(d: dict[str, Any]) -> dict[str, Any]:
    """:func:`clip_metrics` of a loaded table (e.g. one whose outputs were edited in memory)."""
    d = select(d, mask=np.isin(d["design"], COMPARE_DESIGNS))
    out: dict[str, Any] = {}
    d0 = d["design"] == 0
    out["apd_cam0"], out["epe_cam0"] = _apd_epe(d, d0 & (d["q_tc"] == 0))
    out["apd_self"], out["epe_self"] = _apd_epe(d, d0 & (d["q_tc"] == d["q_tt"]))
    scale = table_scale(d)
    out["scale"] = scale

    a1 = decompose.from_table(d)
    out["self_sq"] = a1["self"]["sq_mean"]
    out["self_ed_rms"] = a1["self"]["e_d_rms"]
    cam = a1["camera_frame"]
    nan = float("nan")
    if "n_points" in cam and len(cam["n_points"]):
        n = cam["n_points"].astype(np.float64)
        tot2 = float((n * cam["total_rms_rel"] ** 2).sum())
        nr2 = float((n * cam["nonrigid_rms_rel"] ** 2).sum())
        out.update(cam_total=tot2, cam_nonrigid=nr2, cam_gauge=max(tot2 - nr2, 0.0), cam_n=float(n.sum()))
    else:
        out.update(cam_total=nan, cam_nonrigid=nan, cam_gauge=nan, cam_n=0.0)

    if bool(d["has_pose_gt"]) and np.any(d["design"] == 2):
        pb = cr.pose_baselines(d, cr.row_errors(d, scale))
        out["cs_residual"] = float(np.median(pb["pairs"]["cs_residual"])) if len(pb["pairs"]["cs_residual"]) else nan
        um = pb["methods"]["umeyama"]
        out["pose_rot"] = float(np.median(um["rot_deg"])) if len(um["rot_deg"]) else nan
        out["pose_trans"] = float(np.median(um["trans_rel"])) if len(um["trans_rel"]) else nan
    else:
        out.update(cs_residual=nan, pose_rot=nan, pose_trans=nan)

    if np.any(d["design"] == 1):
        tf = tsc.tensor_from_table(d, component="xyz", scale=scale)
        sp = tsc.two_way_split(tf["E"], tf["mask"])
        for k in TSC_PARTS:
            out[f"tsc_{k}"] = float(np.nansum(sp[k]))
        out["tsc_n"] = float(sp["n_cells"])
    else:
        out.update({f"tsc_{k}": nan for k in TSC_PARTS}, tsc_n=0.0)
    return out


def _count_key(name: str) -> str:
    return "cam_n" if name.startswith("cam_") else "tsc_n"


def _stat(kind: str, name: str, base: list[dict[str, Any]], run: list[dict[str, Any]], idx: np.ndarray) -> float:
    b = np.array([base[i][name] for i in idx], dtype=np.float64)
    r = np.array([run[i][name] for i in idx], dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(r)
    if not ok.any():
        return float("nan")
    if kind == "diff":
        return float(np.mean(r[ok] - b[ok]))
    if kind == "rel_mean":
        return float(np.mean(r[ok]) / np.mean(b[ok]) - 1.0)
    cnt_b = np.array([base[i][_count_key(name)] for i in idx], dtype=np.float64)[ok]
    cnt_r = np.array([run[i][_count_key(name)] for i in idx], dtype=np.float64)[ok]
    if cnt_b.sum() <= 0 or cnt_r.sum() <= 0 or b[ok].sum() <= 0:
        return float("nan")
    # Pooled mean squared error per point / cell, as RMS ratio for camera-frame error.
    ratio = (r[ok].sum() / cnt_r.sum()) / (b[ok].sum() / cnt_b.sum())
    return float(np.sqrt(ratio) - 1.0) if name.startswith("cam_") else float(ratio - 1.0)


def compare(base: list[dict[str, Any]], run: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    n = len(base)
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, n, n) for _ in range(n_boot)]
    all_idx = np.arange(n)
    out: dict[str, Any] = {"n_clips": n}
    for name, (kind, _) in METRICS.items():
        point = _stat(kind, name, base, run, all_idx)
        samples = np.array([_stat(kind, name, base, run, b) for b in boots])
        samples = samples[np.isfinite(samples)]
        lo, hi = (np.percentile(samples, [2.5, 97.5]) if samples.size else (np.nan, np.nan))
        b_vals = np.array([c[name] for c in base], dtype=np.float64)
        out[name] = {"kind": kind, "change": point, "ci": [float(lo), float(hi)],
                     "base_mean": float(np.nanmean(b_vals)) if np.isfinite(b_vals).any() else float("nan")}
    for k in ("T", "S", "C", "SC"):
        tot_b = sum(c["tsc_total"] for c in base if np.isfinite(c["tsc_total"]))
        tot_r = sum(c["tsc_total"] for c in run if np.isfinite(c["tsc_total"]))
        out[f"share_{k}"] = {
            "base": sum(c[f"tsc_{k}"] for c in base if np.isfinite(c[f"tsc_{k}"])) / tot_b if tot_b > 0 else float("nan"),
            "run": sum(c[f"tsc_{k}"] for c in run if np.isfinite(c[f"tsc_{k}"])) / tot_r if tot_r > 0 else float("nan"),
        }
    return out


def _manifest_entries(dump: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads((dump / "manifest.json").read_text())
    return {e["file"]: e for e in manifest["clips"] if e.get("status") == "ok"}


def _metrics_cached(paths: list[str], cache_path: Path | None, workers: int,
                    cached_only: bool = False) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        cache = pickle.loads(cache_path.read_bytes())
    tag = "|designs=" + ",".join(map(str, COMPARE_DESIGNS))  # entries made with other designs are not reused
    todo = [p for p in paths if p + tag not in cache]
    if todo and cached_only:
        raise SystemExit(f"[ttt-compare] {len(todo)} clips are not in {cache_path}, e.g. {todo[0]}")
    if todo:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for p, m in zip(todo, pool.map(clip_metrics, todo, chunksize=1)):
                    cache[p + tag] = m
                    print(f"[ttt-compare] {p}", flush=True)
        else:
            for p in todo:
                cache[p + tag] = clip_metrics(p)
                print(f"[ttt-compare] {p}", flush=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(pickle.dumps(cache))
    return {p: cache[p + tag] for p in paths}


def _fmt_change(v: dict[str, Any]) -> str:
    if v["kind"] == "diff":
        return f"{v['change']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" if np.isfinite(v["change"]) else "n/a"
    if not np.isfinite(v["change"]):
        return "n/a"
    return f"{100 * v['change']:+.1f}% [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]"


def write_md(results: dict[str, Any], path: Path, argv: list[str], runtime: float) -> None:
    lines = [
        "# Test-time fine-tuning (TTT) vs the unadapted model (OpenD4RT 48CLIP, clip [0, 48))",
        "",
        f"`{' '.join(argv)}` ({runtime:.0f} s; code `l3d/ttt.py`, `scripts/l3d/run_ttt_compare.py`). Paired over the",
        "clips in both dumps, with 95% CIs from 1000 resamples of the clips. Error measures: relative change (negative = lower",
        "error); APD: difference (positive = better). Camera-frame parts are RMS over points; T/S/C parts are mean squared",
        "3D error per cell (design 1, / depth).",
        "",
    ]
    for run_name, r in results["runs"].items():
        cfg = r.get("ttt") or {}
        lines += [f"## {run_name}", "", f"Settings: `{json.dumps(cfg)}`", ""]
        subsets = [s for s in r["per_subset"] if r["per_subset"][s]["n_clips"]]
        lines.append("| Measure | " + " | ".join(f"`{s}`" for s in subsets) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in subsets) + " |")
        lines.append("| clips | " + " | ".join(str(r["per_subset"][s]["n_clips"]) for s in subsets) + " |")
        for name, (_, label) in METRICS.items():
            lines.append(f"| {label} | " + " | ".join(_fmt_change(r["per_subset"][s][name]) for s in subsets) + " |")
        for k in ("T", "S", "C"):
            lines.append(
                f"| share of 3D error, {k} (base -> run) | "
                + " | ".join(f"{fmt(r['per_subset'][s][f'share_{k}']['base'])} -> {fmt(r['per_subset'][s][f'share_{k}']['run'])}"
                             for s in subsets) + " |"
            )
        lines += ["", "TTT diagnostics (mean over clips; label-free except under gt_pose):", ""]
        lines.append("| Diagnostic | " + " | ".join(f"`{s}`" for s in subsets) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in subsets) + " |")
        for k in MANIFEST_DIAG:
            lines.append(f"| {k} | " + " | ".join(fmt(r["per_subset"][s]["diag"].get(k), 4) for s in subsets) + " |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def _diag(entries: dict[str, dict[str, Any]], fs: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in MANIFEST_DIAG:
        vals = np.array([entries[f].get(f"ttt_{k}", np.nan) for f in fs], dtype=np.float64)
        out[k] = float(np.mean(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, help="unadapted dump run directory (required unless --from-json)")
    ap.add_argument("--run", action="append", help="name=path of a TTT dump run directory (required unless --from-json)")
    ap.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache", type=Path, default=None, help="pickle of per-clip measures (reused across calls)")
    ap.add_argument("--from-json", type=Path, default=None,
                    help="re-render an earlier ttt.json (same base, runs, clips and manifest diagnostics) from the "
                         "per-clip measures in --cache; no dumps or manifests are read")
    args = ap.parse_args()
    if args.from_json is None and (args.base is None or not args.run):
        ap.error("--base and --run are required unless --from-json is given")
    if args.from_json is not None and args.cache is None:
        ap.error("--from-json needs --cache")

    start = time.time()
    subsets = args.subsets.split(",")
    # Each run: (name, dir, TTT settings, clips per subset, manifest diagnostics per subset).
    plans: list[tuple[str, Path, Any, dict[str, list[str]], dict[str, dict[str, float]]]] = []
    if args.from_json is not None:
        prev = json.loads(args.from_json.read_text())
        base_dir = Path(prev["base"])
        for name, r in prev["runs"].items():
            ps = {s: r["per_subset"][s] for s in subsets if r["per_subset"].get(s, {}).get("files")}
            plans.append((name, Path(r["dir"]), r.get("ttt"), {s: v["files"] for s, v in ps.items()},
                          {s: v["diag"] for s, v in ps.items()}))
    else:
        base_dir = args.base
        base_entries = _manifest_entries(base_dir)
        for spec in args.run:
            name, _, raw = spec.partition("=")
            run_dir = Path(raw)
            run_manifest = json.loads((run_dir / "manifest.json").read_text())
            run_entries = _manifest_entries(run_dir)
            files = sorted(f for f in run_entries if f in base_entries and run_entries[f]["subset"] in subsets)
            by_subset = {s: [f for f in files if run_entries[f]["subset"] == s] for s in subsets}
            by_subset = {s: fs for s, fs in by_subset.items() if fs}
            plans.append((name, run_dir, run_manifest.get("ttt"), by_subset,
                          {s: _diag(run_entries, fs) for s, fs in by_subset.items()}))

    results: dict[str, Any] = {"base": str(base_dir), "runs": {}}
    cached_only = args.from_json is not None
    for name, run_dir, cfg, by_subset, diag in plans:
        files = [f for s in subsets for f in by_subset.get(s, [])]
        metrics_base = _metrics_cached([str(base_dir / f) for f in files], args.cache, args.workers, cached_only)
        metrics_run = _metrics_cached([str(run_dir / f) for f in files], args.cache, args.workers, cached_only)
        per_subset: dict[str, Any] = {}
        for s in subsets:
            fs = by_subset.get(s, [])
            if not fs:
                per_subset[s] = {"n_clips": 0}
                continue
            b = [metrics_base[str(base_dir / f)] for f in fs]
            r = [metrics_run[str(run_dir / f)] for f in fs]
            per_subset[s] = compare(b, r, args.boot, args.seed)
            per_subset[s]["diag"] = diag[s]
            per_subset[s]["files"] = fs
        results["runs"][name] = {"dir": str(run_dir), "ttt": cfg, "per_subset": per_subset}
    runtime = time.time() - start
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ttt.json").write_text(json.dumps(jsonable(results), indent=1))
    write_md(results, args.out / "ttt.md", sys.argv, runtime)
    print((args.out / "ttt.md").read_text())


if __name__ == "__main__":
    main()
