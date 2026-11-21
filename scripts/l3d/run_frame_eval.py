#!/usr/bin/env python3
"""Per-frame geometry of several models on the same design-6 rows: do 4D models beat 3D models on one frame?

    python scripts/l3d/run_frame_eval.py \
        --dump moge2=output/l3d/dumps/moge2_T48 --dump pi3=output/l3d/dumps/pi3_T48 \
        --dump flow3r=output/l3d/dumps/flow3r_T48_frame --out results/l3d_frame

Every dump must contain design 6 for the same clips (same seed): the script checks that the query rows match.
Each model is scored only on rows that every model answered (own rows), and, for the world metric, rows that
every model with poses answered. Metrics and alignment rules: ``l3d/frame_eval.py``. Pairwise verdicts compare
per-clip values with a paired bootstrap over clips (``frame_eval.paired_verdict``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval_track3d_in_worldtrack import PIXEL_TO_FIXED_METRIC_THRESH  # noqa: E402
from l3d import frame_eval as fe  # noqa: E402
from l3d.report import fmt, jsonable  # noqa: E402
from l3d.table import load_table  # noqa: E402

PRIMARY = "epe_clip"
SPLIT_METRICS = ("epe_clip", "epe_frame", "apd_clip", "absrel_clip", "absrel_frame", "delta125_clip", "px256_median")
HIGHER_BETTER = {"apd_clip", "delta125_clip"}
CLIP_METRICS = ("scale_drift", "jitter_static")


def load_manifest(path: Path) -> dict[tuple[str, str, int], str]:
    m = json.loads((path / "manifest.json").read_text())
    return {(c["subset"], c["sequence"], int(c["clip_start"])): c["file"] for c in m["clips"] if c.get("status") == "ok"}


def same_rows(rows: list[dict[str, np.ndarray]]) -> bool:
    ref = rows[0]
    return all(all(np.array_equal(ref[k], r[k]) for k in ("track", "tt", "tc")) for r in rows[1:])


def evaluate(dumps: dict[str, Path], subsets: list[str] | None, limit: int) -> dict[str, Any]:
    names = list(dumps)
    manifests = {n: load_manifest(p) for n, p in dumps.items()}
    common = sorted(set.intersection(*(set(m) for m in manifests.values())))
    if subsets:
        common = [k for k in common if k[0] in subsets]
    per_clip: list[dict[str, Any]] = []
    seen: dict[str, int] = defaultdict(int)
    for key in common:
        if limit and seen[key[0]] >= limit:
            continue
        tables = {n: load_table(dumps[n] / manifests[n][key]) for n in names}
        rows = {n: fe.frame_rows(t) for n, t in tables.items()}
        if not same_rows(list(rows.values())):
            raise ValueError(f"design-6 rows differ between dumps for {key}; dump them with the same seed and code")
        if rows[names[0]]["track"].size == 0:
            continue
        seen[key[0]] += 1
        r0 = rows[names[0]]
        fin = {n: np.isfinite(r["p"]).all(-1) for n, r in rows.items()}
        keep = np.logical_and.reduce(list(fin.values()))
        posed = [n for n in names if np.any(fin[n] & r0["world"])]
        world_keep = np.logical_and.reduce([fin[n] for n in posed]) if posed else None
        t0 = tables[names[0]]
        entry = {"subset": key[0], "sequence": key[1], "clip_start": key[2], "models": {}}
        for n in names:
            entry["models"][n] = fe.clip_metrics(
                r0, rows[n]["p"], keep, np.asarray(t0["K_gt"]), tuple(int(x) for x in t0["hw_native"]),
                PIXEL_TO_FIXED_METRIC_THRESH, world_keep if n in posed else None)
        per_clip.append(entry)
    return {"models": names, "clips": per_clip}


def values(res: dict[str, Any], model: str, subset: str, metric: str, split: str | None) -> np.ndarray:
    out = []
    for c in res["clips"]:
        if c["subset"] != subset:
            continue
        m = c["models"][model]
        if split is None:
            out.append(m.get(metric, np.nan))
        elif metric == "world":
            out.append(m.get("world", {}).get(split, np.nan))
        else:
            out.append(m.get("splits", {}).get(split, {}).get(metric, np.nan))
    return np.asarray(out, dtype=np.float64)


def _nanmean(v: np.ndarray) -> float:
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def summarize(res: dict[str, Any], margin: float) -> dict[str, Any]:
    names = res["models"]
    subsets = sorted({c["subset"] for c in res["clips"]})
    summary: dict[str, Any] = {"subsets": subsets, "means": {}, "pairs": {}}
    for s in subsets:
        mean = summary["means"].setdefault(s, {})
        for n in names:
            d = mean.setdefault(n, {"clips": int(np.isfinite(values(res, n, s, PRIMARY, "all")).sum())})
            for split in fe.SPLITS:
                for metric in (*SPLIT_METRICS, "world"):
                    d[f"{metric}|{split}"] = _nanmean(values(res, n, s, metric, split))
                v = values(res, n, s, PRIMARY, split)
                d[f"{PRIMARY}_median|{split}"] = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
            for metric in CLIP_METRICS:
                d[metric] = _nanmean(values(res, n, s, metric, None))
        for a, b in combinations(names, 2):
            for split in ("all", "static", "moving"):
                for metric in (PRIMARY, "epe_frame", "apd_clip"):
                    summary["pairs"].setdefault(s, {})[f"{b} vs {a}|{metric}|{split}"] = fe.paired_verdict(
                        values(res, a, s, metric, split), values(res, b, s, metric, split),
                        margin=margin, lower_is_better=metric not in HIGHER_BETTER)
    return summary


def report(res: dict[str, Any], summary: dict[str, Any], margin: float) -> str:
    names = res["models"]
    subsets = summary["subsets"]
    L = ["# One-frame geometry: per-frame point error on the same design-6 rows", "",
         "Error = mean 3D distance divided by the clip's median GT depth, after one scale per clip "
         "(primary) or per frame. Every model is scored on the rows all models answered. "
         "Lower is better except APD and delta < 1.25. Definitions: `l3d/frame_eval.py`.", ""]

    def table(title: str, key: str, splits: tuple[str, ...], p: int = 4) -> None:
        L.extend([f"## {title}", "", "| Subset | Split | " + " | ".join(names) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in names) + " |"])
        for s in subsets:
            for sp in splits:
                cells = [fmt(summary["means"][s][n].get(f"{key}|{sp}" if sp else key), p) for n in names]
                L.append(f"| `{s}` | {sp or '-'} | " + " | ".join(cells) + " |")
        L.append("")

    L.append("Clips per subset: " + ", ".join(f"`{s}` {summary['means'][s][names[0]]['clips']}" for s in subsets) + ".")
    L.append("")
    table("Primary: EPE / median depth, per-clip scale", PRIMARY, ("all", "static", "moving"))
    table("Robustness: median over clips of the primary metric (the tables above average over clips)",
          f"{PRIMARY}_median", ("all", "static", "moving"))
    table("EPE / median depth, per-frame scale", "epe_frame", ("all", "static", "moving"))
    table("APD (WorldTrack thresholds), per-clip scale", "apd_clip", ("all", "static", "moving"))
    table("Depth AbsRel, per-clip scale", "absrel_clip", ("all", "moving"))
    table("Depth delta < 1.25, per-clip scale", "delta125_clip", ("all", "moving"))
    table("Image-plane error, median px at 256 px", "px256_median", ("all", "moving"), p=2)
    table("Error vs point speed (per-clip scale)", PRIMARY, tuple(f"speed:{n}" for n in fe.SPEED_NAMES))
    table("Error vs depth (per-clip scale)", PRIMARY, tuple(f"depth:{n}" for n in fe.DEPTH_NAMES))
    table("World consistency: frame t in camera 0, per-clip Sim(3), EPE / median depth", "world", ("all", "moving"))
    L.extend(["## Consistency over time", "", "| Subset | Metric | " + " | ".join(names) + " |",
              "| --- | --- | " + " | ".join("---:" for _ in names) + " |"])
    for s in subsets:
        for metric, label in (("scale_drift", "scale drift (std log s_t)"), ("jitter_static", "static depth jitter")):
            L.append(f"| `{s}` | {label} | " + " | ".join(fmt(summary["means"][s][n][metric], 4) for n in names) + " |")
    L.extend(["", f"## Pairwise verdicts (paired bootstrap over clips, margin {margin:.0%})", "",
              "`better` / `worse`: B vs A, CI of the mean difference excludes 0 and the relative difference is at "
              f"least {margin:.0%}; `equal`: CI within +-{margin:.0%} of A's mean; otherwise `uncertain`.", "",
              "| Subset | B vs A | Metric | Split | A | B | rel | 95% CI of B - A | Verdict |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |"])
    for s in subsets:
        for key, v in summary["pairs"].get(s, {}).items():
            pair, metric, split = key.split("|")
            if v.get("verdict") == "too few clips":
                L.append(f"| `{s}` | {pair} | {metric} | {split} | | | | | too few clips |")
                continue
            L.append(f"| `{s}` | {pair} | {metric} | {split} | {fmt(v['mean_a'], 4)} | {fmt(v['mean_b'], 4)} | "
                     f"{v['rel']:+.1%} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['verdict']} |")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", action="append", required=True, help="name=path to a dump run directory (repeat)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subsets", default="", help="Comma-separated subsets (default: all common clips).")
    ap.add_argument("--limit", type=int, default=0, help="Clips per subset (0 = all).")
    ap.add_argument("--margin", type=float, default=0.05, help="Relative difference for 'better' / 'equal'.")
    args = ap.parse_args(argv)
    dumps = dict(item.split("=", 1) for item in args.dump)
    dumps = {k: Path(v) for k, v in dumps.items()}
    if len(dumps) < 1:
        raise SystemExit("need at least one --dump")
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()] or None
    res = evaluate(dumps, subsets, int(args.limit))
    if not res["clips"]:
        raise SystemExit("no common clips with design-6 rows")
    summary = summarize(res, float(args.margin))
    args.out.mkdir(parents=True, exist_ok=True)
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "frame_eval.json").write_text(json.dumps(jsonable({"args": run_args, **res, "summary": summary}),
                                                         indent=1))
    text = report(res, summary, float(args.margin))
    (args.out / "frame_eval.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
