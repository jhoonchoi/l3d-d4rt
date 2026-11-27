#!/usr/bin/env python
"""Per-clip view of a TTT comparison: median per-clip change, share of clips improved, and how much
of each pooled change the largest single clip accounts for. Reads `run_ttt_compare.py`'s ttt.json and
its `--cache` pickle (no dumps needed).

    python scripts/l3d/ttt_per_clip.py results/l3d/ttt/ttt.json output/l3d/ttt_cache_test.pkl \
        --out results/l3d/ttt/per_clip.md
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

TAG = "|designs=0,1,2"  # cache key suffix written by run_ttt_compare.py
# measure -> (count key or None, label). Pooled measures are per-clip mean squared error (sum / count).
MEASURES = {
    "apd_cam0": (None, "APD, camera 0"),
    "epe_cam0": (None, "EPE, camera 0"),
    "self_sq": (None, "self-frame squared error"),
    "cam_total": ("cam_n", "camera-frame error, total (RMS)"),
    "cam_gauge": ("cam_n", "camera-frame, gauge (RMS)"),
    "cam_nonrigid": ("cam_n", "camera-frame, non-rigid (RMS)"),
    "cs_residual": (None, "camera-swap residual"),
    "pose_rot": (None, "pose error, rotation"),
    "pose_trans": (None, "pose error, translation"),
    "tsc_T": ("tsc_n", "3D error, T"),
    "tsc_C": ("tsc_n", "3D error, C"),
    "tsc_total": ("tsc_n", "3D error, total"),
}


def per_clip(base: dict, run: dict, name: str) -> tuple[float, float]:
    """(per-clip change, pooled-sum delta). APD: difference; error: relative (RMS ratio for cam_*)."""
    cnt = MEASURES[name][0]
    b, r = base[name], run[name]
    if not (np.isfinite(b) and np.isfinite(r)):
        return float("nan"), 0.0
    if name.startswith("apd"):
        return r - b, r - b
    if cnt is not None:
        if base[cnt] <= 0 or run[cnt] <= 0 or b <= 0:
            return float("nan"), 0.0
        ratio = (r / run[cnt]) / (b / base[cnt])
        rel = np.sqrt(ratio) - 1 if name.startswith("cam_") else ratio - 1
        return float(rel), float(r - b)
    return (float(r / b - 1) if b > 0 else float("nan")), float(r - b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = json.loads(args.results.read_text())
    cache = pickle.loads(args.cache.read_bytes())
    base_dir = Path(res["base"])
    lines = [
        "# TTT per-clip view",
        "",
        f"From `{args.results}` and `{args.cache}` (`scripts/l3d/ttt_per_clip.py`). Per subset and measure: the median",
        "per-clip change (APD: difference; errors: relative, RMS ratio for camera-frame parts), the share of clips whose",
        "error went down (APD: went up), and the largest single clip's share of the pooled change (sum of |per-clip",
        "deltas|; near 100% means one clip decides the pooled number).",
        "",
    ]
    for run_name, r in res["runs"].items():
        subsets = [s for s, v in r["per_subset"].items() if v.get("n_clips")]
        lines += [f"## {run_name}", "", "| Measure | " + " | ".join(f"`{s}` median / better / top clip" for s in subsets) + " |",
                  "| --- | " + " | ".join("---:" for _ in subsets) + " |"]
        tops: dict[str, list[str]] = {}
        for name, (_, label) in MEASURES.items():
            cells = []
            for s in subsets:
                files = r["per_subset"][s]["files"]
                vals, deltas = [], []
                for f in files:
                    v, dlt = per_clip(cache[str(base_dir / f) + TAG], cache[str(Path(r["dir"]) / f) + TAG], name)
                    vals.append(v)
                    deltas.append(dlt)
                vals, deltas = np.array(vals), np.abs(np.array(deltas))
                ok = np.isfinite(vals)
                if not ok.any():
                    cells.append("n/a")
                    continue
                med = np.median(vals[ok])
                better = np.mean(vals[ok] > 0) if name.startswith("apd") else np.mean(vals[ok] < 0)
                top = deltas.max() / deltas.sum() if deltas.sum() > 0 else float("nan")
                tops.setdefault(s, []).append(f"{name}: {Path(files[int(np.argmax(deltas))]).name} ({100 * top:.0f}%)")
                med_s = f"{med:+.4f}" if name.startswith("apd") else f"{100 * med:+.1f}%"
                cells.append(f"{med_s} / {100 * better:.0f}% / {100 * top:.0f}%")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
        for s in subsets:
            heavy = [t for t in tops.get(s, []) if float(t.rsplit("(", 1)[1].rstrip("%)")) >= 40]
            if heavy:
                lines.append(f"- `{s}`, one clip has >= 40% of the pooled change: " + "; ".join(heavy))
        lines.append("")
    text = "\n".join(lines) + "\n"
    if args.out is not None:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
