#!/usr/bin/env python
"""A3 detection within each clip: do the checks find bad points, or only bad clips?

`run_a3_detection.py` pools the rows of all clips of a subset and calls the top 20% of
errors positives. Much of the error is shared by a whole clip (the A1 gauge, the clip
scale), so a residual that is merely larger on hard clips can score well there without
ranking points inside a clip. This separates the two, on the same rows and checks:

- **pooled**: the A3 number (positives = top 20% of the subset's pooled errors);
- **clip only**: every row scored by its clip's median residual, so only the ranking of
  clips counts (pooled positives);
- **rank within clip**: every row scored by its residual's percentile rank inside its clip,
  so only the ranking inside clips counts (pooled positives);
- **within clip**: positives = the top 20% of each clip's own errors, AUROC per clip, mean
  over clips (95% CI from resampling clips).

The native confidence is scored the same way as ``-sigmoid(conf)`` in float64 (A3 stored it
as float32, where 97-99% of rows tie; `results/l3d/a3_combined/`). Writes
detection_within_clip.{json,md}.

Example:
    .venv/bin/python scripts/l3d/run_detection_within_clip.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from l3d import check_rows as cr  # noqa: E402
from l3d import detection as det  # noqa: E402
from l3d.decompose import table_scale  # noqa: E402
from l3d.report import SUBSETS, fmt, jsonable  # noqa: E402
from l3d.table import load_table  # noqa: E402

DEFAULT_DUMP = REPO / "output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48"


def _arg(v):
    """An argument as recorded in the result JSON: paths inside the repo are made repo-relative."""
    if isinstance(v, Path):
        try:
            return str(v.resolve().relative_to(REPO))
        except ValueError:
            return str(v)
    return str(v)
CHECKS = {
    "source_swap": "source swap, model u2 (design 5 vs 1)",
    "source_swap_gt_u2": "source swap, GT u2 control (design 1)",
    "camera_swap_se3": "camera swap, SE(3) fit (design 1)",
    "ray_center": "ray center, K fit + R* (design 1, t_s = t_t)",
}
MIN_ROWS = 50  # a clip needs this many rows of a check for its own AUROC
TOP = 0.2


def clip_job(path: str) -> dict[str, Any]:
    d = load_table(path)
    err = cr.row_errors(d, table_scale(d))
    ss = cr.source_swap_detection(d, err)
    cs = cr.camera_swap_detection(d, err)
    rc = cr.ray_center_detection(d, err, cr.fit_K(d, err))
    rows = {
        "source_swap": ss["model_u2"],
        "source_swap_gt_u2": ss["gt_u2"],
        "camera_swap_se3": {"residual": cs["residual_se3"], "error": cs["error"], "conf": cs["conf"]},
        "ray_center": {"residual": rc["residual"], "error": rc["error"], "conf": rc["conf"]},
    }
    out = {}
    for name, r in rows.items():
        res, e, c = (np.asarray(r[k], dtype=np.float64) for k in ("residual", "error", "conf"))
        ok = np.isfinite(res) & np.isfinite(e) & np.isfinite(c)
        out[name] = (res[ok].astype(np.float32), e[ok].astype(np.float32), c[ok])
    return {"subset": d["subset"], "file": path, "rows": out}


def _within(res: list[np.ndarray], err: list[np.ndarray]) -> np.ndarray:
    return np.array([det.auroc(r, e, TOP) if r.size >= MIN_ROWS else np.nan for r, e in zip(res, err)])


def score(per_clip: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    res = [p[0].astype(np.float64) for p in per_clip]
    err = [p[1].astype(np.float64) for p in per_clip]
    conf = [-p[2] for p in per_clip]  # suspicion = -sigmoid(conf)
    R, E, C = np.concatenate(res), np.concatenate(err), np.concatenate(conf)
    if R.size < 10:
        return {"n": int(R.size)}
    sizes = np.array([r.size for r in res])
    clip_id = np.repeat(np.arange(len(res)), sizes)
    pos = E >= np.quantile(E, 1.0 - TOP)
    pos_per_clip = np.bincount(clip_id, weights=pos.astype(np.float64), minlength=len(res))
    worst = np.argsort(-pos_per_clip)[: max(1, int(np.ceil(0.1 * len(res))))]
    out: dict[str, Any] = {"n": int(R.size), "n_clips": len(res),
                           "pos_share_worst10pct_clips": float(pos_per_clip[worst].sum() / max(pos.sum(), 1))}
    for key, S in (("residual", res), ("confidence", conf)):
        flat = R if key == "residual" else C
        med = np.array([np.median(s) if s.size else np.nan for s in S])
        ranks = np.concatenate([rankdata(s) / s.size if s.size else s for s in S])
        w = _within(S, err)
        ok = np.isfinite(w)
        boots = [np.nanmean(w[rng.integers(0, w.size, w.size)]) for _ in range(n_boot)]
        out[key] = {
            "pooled": det.auroc(flat, E, TOP),
            "clip_only": det.auroc(med[clip_id], E, TOP),
            "rank_within_clip": det.auroc(ranks, E, TOP),
            "within_mean": float(np.mean(w[ok])) if ok.any() else float("nan"),
            "within_median": float(np.median(w[ok])) if ok.any() else float("nan"),
            "within_ci": np.nanpercentile(boots, [2.5, 97.5]).tolist(),
            "within_share_above_0.6": float(np.mean(w[ok] > 0.6)) if ok.any() else float("nan"),
            "n_clips_within": int(ok.sum()),
        }
    w_r = _within(res, err)
    w_c = _within(conf, err)
    both = np.isfinite(w_r) & np.isfinite(w_c)
    out["within_residual_beats_conf"] = float(np.mean(w_r[both] > w_c[both])) if both.any() else float("nan")
    return out


def write_md(per_subset: dict[str, Any], path: Path, argv: list[str], runtime: float) -> None:
    subsets = list(per_subset)
    lines = [
        "# A3 detection within each clip (OpenD4RT 48CLIP, clip [0, 48))",
        "",
        f"`{' '.join(argv)}` ({runtime:.0f} s; code `scripts/l3d/run_detection_within_clip.py`). Same rows and residuals as",
        "`results/l3d/a3_detection/`; error `|s P - X| / |X|`; AUROC for the top 20% of errors. *Pooled*: positives over the",
        "subset's pooled rows (the A3 number). *Clip only*: each row scored by its clip's median score. *Rank within clip*:",
        "each row scored by its percentile inside its clip (pooled positives). *Within clip*: positives = each clip's own",
        "top 20%, mean AUROC over clips [95% CI]. Confidence = `-sigmoid(conf)` in float64.",
        "",
    ]
    for name, desc in CHECKS.items():
        lines += [f"## {desc}", "",
                  "| Subset | Rows | Score | Pooled | Clip only | Rank within clip | Within clip, mean [95% CI] | "
                  "Within, median | Clips with within > 0.6 |",
                  "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |"]
        for s in subsets:
            m = per_subset[s].get(name, {})
            if "residual" not in m:
                lines.append(f"| `{s}` | {m.get('n', 0)} | n/a | | | | | | |")
                continue
            for key, lab in (("residual", "check"), ("confidence", "confidence")):
                v = m[key]
                lines.append(
                    f"| `{s}` | {m['n'] if key == 'residual' else ''} | {lab} | {fmt(v['pooled'])} | {fmt(v['clip_only'])} | "
                    f"{fmt(v['rank_within_clip'])} | {fmt(v['within_mean'])} [{fmt(v['within_ci'][0])}, {fmt(v['within_ci'][1])}] | "
                    f"{fmt(v['within_median'])} | {100 * v['within_share_above_0.6']:.0f}% |"
                )
        lines.append("")
        lines.append("Share of the pooled positives in the 10% of clips that hold the most of them: "
                     + ", ".join(f"`{s}` {100 * per_subset[s][name]['pos_share_worst10pct_clips']:.0f}%"
                                 for s in subsets if "residual" in per_subset[s].get(name, {}))
                     + ". Clips where the check's within-clip AUROC beats the confidence's: "
                     + ", ".join(f"`{s}` {100 * per_subset[s][name]['within_residual_beats_conf']:.0f}%"
                                 for s in subsets if "residual" in per_subset[s].get(name, {})) + ".")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "results/l3d/detection_within_clip")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    rng = np.random.default_rng(args.seed)
    manifest = json.loads((args.dump / "manifest.json").read_text())
    per_subset: dict[str, Any] = {}
    for s in args.subsets.split(","):  # one subset at a time keeps the pooled rows in memory small
        paths = [str(args.dump / e["file"]) for e in manifest["clips"] if e["subset"] == s and e.get("status") == "ok"]
        paths = paths[: args.limit] if args.limit else paths
        clips = []
        with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
            for p, c in zip(paths, pool.map(clip_job, paths, chunksize=1)):
                clips.append(c)
                print(f"[det_within] {p}", flush=True)
        per_subset[s] = {name: score([c["rows"][name] for c in clips], args.boot, rng) for name in CHECKS}
    runtime = time.time() - start
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "detection_within_clip.json").write_text(
        json.dumps(jsonable({"args": {k: _arg(v) for k, v in vars(args).items()}, "per_subset": per_subset}), indent=1))
    write_md(per_subset, args.out / "detection_within_clip.md", sys.argv, runtime)
    print((args.out / "detection_within_clip.md").read_text())


if __name__ == "__main__":
    main()
