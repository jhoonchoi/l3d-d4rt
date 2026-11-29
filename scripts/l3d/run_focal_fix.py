#!/usr/bin/env python
"""Field of view: does a wrong focal length explain part of the error, and can it be undone?

Per clip, the intrinsics implied by the model's own outputs are fitted label-free from the
design-2 self-frame grid (``l3d.check_rows.fit_K``: median ``fx = z |u - cx| / |x|``, likewise
``fy``, principal point at the image center). Every WorldTrack subset has square pixels
(``fx_gt = fy_gt`` within 0.3%), so ``fy / fx`` far from 1 is a label-free sign of a wrong
field of view along one axis. Two corrections edit every output ``P`` of the clip in its own
camera ``q_tc``, before any scale is fitted:

- ``square`` (label-free, uses only "pixels are square"): ``y *= fy_fit / fx_fit``, so the
  outputs imply ``fy = fx``;
- ``oracle_k`` (NOT label-free, uses ``K_gt``): ``x *= fx_fit / fx_gt``, ``y *= fy_fit / fy_gt``,
  so the outputs imply the GT focal lengths.

Both corrected tables and the unedited one are then scored with exactly the measures of the
TTT comparison (``run_ttt_compare.table_metrics``: upstream APD / EPE, A1 self-frame and
camera-frame split, A4 pose, A3 T/S/C on design 1; designs 0-2), paired per clip, with 95%
CIs from resampling clips. Writes focal_fix.{json,md}.

Example:
    .venv/bin/python scripts/l3d/run_focal_fix.py --workers 6
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from l3d import check_rows as cr  # noqa: E402
from l3d.report import SUBSETS, fmt, jsonable  # noqa: E402
from l3d.table import load_table  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_ttt_compare", Path(__file__).resolve().parent / "run_ttt_compare.py")
rtc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rtc)

DEFAULT_DUMP = REPO / "output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48"


def _arg(v):
    """An argument as recorded in the result JSON: paths inside the repo are made repo-relative."""
    if isinstance(v, Path):
        try:
            return str(v.resolve().relative_to(REPO))
        except ValueError:
            return str(v)
    return str(v)
VARIANTS = {
    "square": "square pixels (label-free): y *= fy_fit / fx_fit",
    "oracle_k": "GT focal lengths (oracle, not label-free): x *= fx_fit / fx_gt, y *= fy_fit / fy_gt",
}
ANISO = 0.05  # |fy/fx - 1| above this flags a clip


def fitted_K(d: dict[str, Any]) -> np.ndarray:
    """Label-free ``K`` from the design-2 self-frame outputs (scale-free, so no clip scale is needed)."""
    return cr.fit_K(d, cr.row_errors(d, 1.0), design="grid")


def corrected(d: dict[str, Any], K_fit: np.ndarray, mode: str) -> dict[str, Any]:
    """A shallow copy of table ``d`` with every output's x / y rescaled (see the module docstring)."""
    P = d["p_xyz"].astype(np.float64).copy()
    if mode == "square":
        P[:, 1] *= K_fit[1, 1] / K_fit[0, 0]
    elif mode == "oracle_k":
        K_gt = np.asarray(d["K_gt"], dtype=np.float64)
        P[:, 0] *= K_fit[0, 0] / K_gt[0, 0]
        P[:, 1] *= K_fit[1, 1] / K_gt[1, 1]
    else:
        raise ValueError(f"unknown correction {mode!r}")
    out = dict(d)
    out["p_xyz"] = P.astype(d["p_xyz"].dtype)
    return out


def axis_ratio(d: dict[str, Any], rows: np.ndarray, min_angle: float = 0.15) -> float:
    """Diagnostic (uses GT): median ``(y/z)_model / (y/z)_gt`` over its median for ``x``, on ``rows``.

    Below 1: the outputs are squashed vertically relative to horizontally. Only points at least
    ``min_angle`` (tangent) off the optical axis along that axis count.
    """
    p, g = d["p_xyz"][rows].astype(np.float64), d["g_xyz"][rows].astype(np.float64)
    med = []
    for ax in (0, 1):
        with np.errstate(invalid="ignore", divide="ignore"):
            a, b = p[:, ax] / p[:, 2], g[:, ax] / g[:, 2]
        m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > min_angle) & (p[:, 2] > 0) & (g[:, 2] > 0)
        med.append(float(np.median(a[m] / b[m])) if m.sum() > 20 else float("nan"))
    return med[1] / med[0]


def clip_job(path: str) -> dict[str, Any]:
    d = load_table(path)
    K = fitted_K(d)
    K_gt = np.asarray(d["K_gt"], dtype=np.float64)
    d0 = d["design"] == 0
    out: dict[str, Any] = {
        "subset": d["subset"], "sequence": d["sequence"],
        "fx_ratio": float(K[0, 0] / K_gt[0, 0]), "fy_ratio": float(K[1, 1] / K_gt[1, 1]),
        "fy_fx": float(K[1, 1] / K[0, 0]),
        "squash_self": axis_ratio(d, np.flatnonzero(d0 & (d["q_tc"] == d["q_tt"]))),
        "squash_cam0": axis_ratio(d, np.flatnonzero(d0 & (d["q_tc"] == 0) & (d["q_tt"] >= 8))),
        "base": rtc.table_metrics(d),
    }
    for mode in VARIANTS:
        out[mode] = rtc.table_metrics(corrected(d, K, mode))
    return out


def _q(v: np.ndarray) -> str:
    v = v[np.isfinite(v)]
    if not v.size:
        return "n/a"
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return f"{p50:.3f} [{p10:.3f}, {p90:.3f}]"


def summarize(clips: list[dict[str, Any]], subsets: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    per_subset: dict[str, Any] = {}
    for s in subsets:
        cs = [c for c in clips if c["subset"] == s]
        if not cs:
            continue
        fy_fx = np.array([c["fy_fx"] for c in cs])
        r: dict[str, Any] = {
            "n_clips": len(cs),
            "fx_ratio": [c["fx_ratio"] for c in cs], "fy_ratio": [c["fy_ratio"] for c in cs],
            "fy_fx": fy_fx.tolist(), "share_aniso": float(np.mean(np.abs(fy_fx - 1.0) > ANISO)),
            "squash_self": [c["squash_self"] for c in cs], "squash_cam0": [c["squash_cam0"] for c in cs],
        }
        base = [c["base"] for c in cs]
        for mode in VARIANTS:
            run = [c[mode] for c in cs]
            r[mode] = rtc.compare(base, run, n_boot, seed)
            # Per-clip view: the pooled / mean changes above can be carried by a few heavy-tailed clips.
            med: dict[str, Any] = {}
            for name, (kind, _) in rtc.METRICS.items():
                b = np.array([m[name] for m in base], dtype=np.float64)
                v = np.array([m[name] for m in run], dtype=np.float64)
                ok = np.isfinite(b) & np.isfinite(v) & ((b != 0) | (kind == "diff"))
                if not ok.any():
                    med[name] = {"median": float("nan"), "better": float("nan")}
                    continue
                ch = v[ok] - b[ok] if kind == "diff" else v[ok] / b[ok] - 1.0
                better = ch > 0 if name.startswith("apd") else ch < 0
                med[name] = {"median": float(np.median(ch)), "better": float(np.mean(better))}
            r[mode]["per_clip"] = med
            # Does the per-clip gain follow the fitted anisotropy? (label-free predictor of the gain)
            b = np.array([m["self_sq"] for m in base])
            v = np.array([m["self_sq"] for m in run])
            ok = np.isfinite(b) & np.isfinite(v) & (b > 0)
            rho = spearmanr(np.abs(np.log(fy_fx[ok])), (v[ok] / b[ok]) - 1.0).statistic if ok.sum() > 3 else np.nan
            r[mode]["spearman_aniso_vs_self_sq_change"] = float(rho)
            r[mode]["share_clips_self_sq_lower"] = float(np.mean(v[ok] < b[ok])) if ok.any() else float("nan")
        per_subset[s] = r
    return per_subset


def write_md(per_subset: dict[str, Any], path: Path, argv: list[str], runtime: float) -> None:
    subsets = list(per_subset)
    head = "| Measure | " + " | ".join(f"`{s}`" for s in subsets) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in subsets) + " |"
    lines = [
        "# Field of view: fitted focal lengths and a focal correction (OpenD4RT 48CLIP, clip [0, 48))",
        "",
        f"`{' '.join(argv)}` ({runtime:.0f} s; code `scripts/l3d/run_focal_fix.py`). Focal lengths are fitted per clip",
        "from the model's own design-2 self-frame outputs (label-free, `l3d.check_rows.fit_K`). Every subset has square",
        "pixels, so `fy / fx` far from 1 is a label-free sign of a wrong field of view along one axis.",
        "",
        "## Fitted focal lengths (median over clips [p10, p90])",
        "",
        head, rule,
        "| clips | " + " | ".join(str(per_subset[s]["n_clips"]) for s in subsets) + " |",
        "| fx fit / fx GT | " + " | ".join(_q(np.array(per_subset[s]["fx_ratio"])) for s in subsets) + " |",
        "| fy fit / fy GT | " + " | ".join(_q(np.array(per_subset[s]["fy_ratio"])) for s in subsets) + " |",
        "| fy fit / fx fit (label-free) | " + " | ".join(_q(np.array(per_subset[s]["fy_fx"])) for s in subsets) + " |",
        f"| clips with abs(fy/fx - 1) > {ANISO:.2f} | "
        + " | ".join(f"{100 * per_subset[s]['share_aniso']:.0f}%" for s in subsets) + " |",
        "| vertical / horizontal squash vs GT, self-frame outputs (uses GT) | "
        + " | ".join(_q(np.array(per_subset[s]["squash_self"])) for s in subsets) + " |",
        "| same, camera-0 outputs of frames t >= 8 (uses GT) | "
        + " | ".join(_q(np.array(per_subset[s]["squash_cam0"])) for s in subsets) + " |",
        "",
        "`fy fit / fy GT` above 1 means the model's vertical focal length is too long: its points sit too close to the",
        "optical axis vertically (field of view too narrow). The squash rows check this against GT on design 0: the",
        "median ratio of the model's to the GT's `y / z`, over the same for `x` (below 1: squashed vertically). Similar",
        "values in the two rows mean outputs decoded in another frame's camera carry the same squash, so one",
        "correction per clip applies to every output.",
        "",
    ]
    for mode, desc in VARIANTS.items():
        lines += [
            f"## Correction `{mode}`: {desc}",
            "",
            "Paired per clip against the unedited table (same measures and conventions as `results/l3d/ttt/ttt.md`).",
            "Error measures: relative change (negative = lower error); APD: difference (positive = better).",
            "",
            head, rule,
        ]
        for name, (_, label) in rtc.METRICS.items():
            lines.append(f"| {label} | " + " | ".join(rtc._fmt_change(per_subset[s][mode][name]) for s in subsets) + " |")
        for k in ("T", "S", "C"):
            lines.append(
                f"| share of 3D error, {k} (base -> corrected) | "
                + " | ".join(f"{fmt(per_subset[s][mode][f'share_{k}']['base'])} -> "
                             f"{fmt(per_subset[s][mode][f'share_{k}']['run'])}" for s in subsets) + " |"
            )
        lines.append("| clips whose self-frame error drops | "
                     + " | ".join(f"{100 * per_subset[s][mode]['share_clips_self_sq_lower']:.0f}%" for s in subsets) + " |")
        lines.append("| Spearman: abs(log fy/fx) vs self-frame error change | "
                     + " | ".join(fmt(per_subset[s][mode]["spearman_aniso_vs_self_sq_change"]) for s in subsets) + " |")
        lines += ["", f"Per clip, `{mode}`: median change over clips (share of clips that get better). Pooled and mean",
                  "changes above can be carried by one or two heavy-tailed clips; these cannot.", "", head, rule]
        for name, (kind, label) in rtc.METRICS.items():
            cells = []
            for s in subsets:
                m = per_subset[s][mode]["per_clip"][name]
                if not np.isfinite(m["median"]):
                    cells.append("n/a")
                elif kind == "diff":
                    cells.append(f"{m['median']:+.4f} ({100 * m['better']:.0f}%)")
                else:
                    cells.append(f"{100 * m['median']:+.1f}% ({100 * m['better']:.0f}%)")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "Base values (unedited, mean over clips): "
        + "; ".join(f"`{s}` APD camera 0 {fmt(per_subset[s]['square']['apd_cam0']['base_mean'], 4)}" for s in subsets)
        + ".",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--limit", type=int, default=0, help="clips per subset (0 = all)")
    ap.add_argument("--out", type=Path, default=REPO / "results/l3d/focal_fix")
    ap.add_argument("--cache", type=Path, default=REPO / "output/l3d/focal_fix/per_clip.pkl")
    ap.add_argument("--from-cache", action="store_true", help="re-render from --cache only")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    subsets = args.subsets.split(",")
    if args.from_cache:
        clips = pickle.loads(args.cache.read_bytes())
    else:
        manifest = json.loads((args.dump / "manifest.json").read_text())
        seen = {s: 0 for s in subsets}
        paths = []
        for e in manifest["clips"]:
            if e["subset"] in seen and e.get("status") == "ok" and not (args.limit and seen[e["subset"]] >= args.limit):
                seen[e["subset"]] += 1
                paths.append(str(args.dump / e["file"]))
        clips = []
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for p, c in zip(paths, pool.map(clip_job, paths, chunksize=1)):
                    clips.append(c)
                    print(f"[focal_fix] {p}", flush=True)
        else:
            for p in paths:
                clips.append(clip_job(p))
                print(f"[focal_fix] {p}", flush=True)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_bytes(pickle.dumps(clips))
    per_subset = summarize(clips, subsets, args.boot, args.seed)
    runtime = time.time() - start
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "focal_fix.json").write_text(json.dumps(jsonable({"args": {k: _arg(v) for k, v in vars(args).items()},
                                                                  "per_subset": per_subset}), indent=1))
    write_md(per_subset, args.out / "focal_fix.md", sys.argv, runtime)
    print((args.out / "focal_fix.md").read_text())


if __name__ == "__main__":
    main()
