#!/usr/bin/env python
"""B0 (source ensembling) by correspondence error: where does averaging over source frames stop hurting?

B0 with the model's own correspondences raises the error by 15-35% at k = 4, while the
GT-correspondence control lowers it by 2-3% (`results/l3d/b0/`). This splits the k = 2 case
by how wrong the correspondence is. Every source-swap triple (`l3d.table.source_swap_rows`,
the B0 pairs) gives the query's output ``a = P(u1, t1, t3, c)``, the partner from the model's
``u2 = uv_hat(u1, t1, t2, t2)`` (``b``, design 5) and the partner from the GT pixel at ``t2``
(``g``, design 1). As in B0, only partners the model calls visible at ``t2`` are used, and
errors are ``|P - X| / |X|`` after the clip's global median scale, in camera ``c``.

Two ways to bin the pairs:

- **u2 error** (needs GT): ``|u2 - u2_gt|`` in pixels of the 256x256 input (the design-4
  parent's ``p_uv`` against its ``g_uv``), Gate 3's quantity;
- **2D agreement** (label-free): the distance between the two outputs' own 2D positions at
  ``t3``, ``|uv_hat(a) - uv_hat(b)|`` (px at 256), which a filter could use at test time.

Gain = 1 - sum of ensemble errors / sum of single-output errors over the pairs of a bin
(positive: averaging helps). The filter tables keep the partner only when its bin value is
at most a threshold and fall back to the single output otherwise, scored on all pairs.
95% CIs: 1000 resamples of each subset's clips. Writes b0_u2err.{json,md}.

Example:
    .venv/bin/python scripts/l3d/run_b0_u2err.py --workers 6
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

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from l3d.decompose import table_scale  # noqa: E402
from l3d.report import SUBSETS, jsonable  # noqa: E402
from l3d.table import load_table, source_swap_rows  # noqa: E402

DEFAULT_DUMP = REPO / "output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48"


def _arg(v):
    """An argument as recorded in the result JSON: paths inside the repo are made repo-relative."""
    if isinstance(v, Path):
        try:
            return str(v.resolve().relative_to(REPO))
        except ValueError:
            return str(v)
    return str(v)
EDGES = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf])
BIN_LABELS = ["[0, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 4)", "[4, 8)", ">= 8"]
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)  # filter: keep partners with bin value <= threshold (= upper bin edges)
BINNINGS = ("u2_err", "uv_agree")
GROUPS = ("all", "static", "dynamic")
SUMS = ("n", "rel1", "rel_model", "rel_gt")


def pair_arrays(d: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per B0 pair (k = 2): bin values, single / ensemble errors and the motion label."""
    rows = source_swap_rows(d)
    a, b, g, parent = rows["a"], rows["b"], rows["g"], rows["parent"]
    P = d["p_xyz"].astype(np.float64) * table_scale(d)
    X = d["g_xyz"].astype(np.float64)
    uv = d["p_uv"].astype(np.float64)
    guv = d["g_uv"].astype(np.float64)
    keep = (np.isfinite(P[a]).all(-1) & np.isfinite(X[a]).all(-1) & np.isfinite(P[b]).all(-1)
            & np.isfinite(P[g]).all(-1) & (d["p_vis_logit"][parent] > 0))
    a, b, g, parent = a[keep], b[keep], g[keep], parent[keep]
    dist = np.linalg.norm(X[a], axis=-1)
    with np.errstate(invalid="ignore"):
        out = {
            "u2_err": np.linalg.norm(uv[parent] - guv[parent], axis=-1) * 255.0,
            "uv_agree": np.linalg.norm(uv[a] - uv[b], axis=-1) * 255.0,
            "rel1": np.linalg.norm(P[a] - X[a], axis=-1) / dist,
            "rel_model": np.linalg.norm(0.5 * (P[a] + P[b]) - X[a], axis=-1) / dist,
            "rel_gt": np.linalg.norm(0.5 * (P[a] + P[g]) - X[a], axis=-1) / dist,
            "dynamic": ~np.asarray(d["is_static"], dtype=bool)[d["q_track"][a]],
        }
    ok = np.isfinite(out["rel1"]) & np.isfinite(out["rel_model"]) & np.isfinite(out["rel_gt"]) & (dist > 0)
    return {k: v[ok] for k, v in out.items()}


def clip_job(path: str) -> dict[str, Any]:
    d = load_table(path)
    p = pair_arrays(d)
    nb = len(EDGES) - 1
    sums = {bn: {grp: {k: np.zeros(nb) for k in SUMS} for grp in GROUPS} for bn in BINNINGS}
    for bn in BINNINGS:
        v = p[bn]
        idx = np.clip(np.searchsorted(EDGES, np.where(np.isfinite(v), v, np.inf), side="right") - 1, 0, nb - 1)
        for grp in GROUPS:
            m = np.ones(v.size, bool) if grp == "all" else (p["dynamic"] if grp == "dynamic" else ~p["dynamic"])
            s = sums[bn][grp]
            s["n"] = np.bincount(idx[m], minlength=nb).astype(np.float64)
            for k in ("rel1", "rel_model", "rel_gt"):
                s[k] = np.bincount(idx[m], weights=p[k][m], minlength=nb)
    return {"subset": d["subset"], "sums": sums,
            "u2_err_median": float(np.median(p["u2_err"])) if p["u2_err"].size else float("nan"),
            "spearman_u2_vs_agree": float(np.corrcoef(np.argsort(np.argsort(p["u2_err"])),
                                                      np.argsort(np.argsort(p["uv_agree"])))[0, 1])
            if p["u2_err"].size > 3 else float("nan")}


def _gain(S: dict[str, np.ndarray], idx: np.ndarray, key: str, mask: np.ndarray) -> float:
    """1 - sum(ensemble) / sum(single) over clips ``idx`` and bins ``mask``; S arrays are [clips, bins]."""
    single = S["rel1"][idx][:, mask].sum()
    return float(1.0 - S[key][idx][:, mask].sum() / single) if single > 0 else float("nan")


def _filter_gain(S: dict[str, np.ndarray], idx: np.ndarray, key: str, n_keep: int) -> float:
    """Keep partners in the first ``n_keep`` bins, single output elsewhere; gain over all pairs."""
    single = S["rel1"][idx].sum()
    kept = S[key][idx][:, :n_keep].sum() + S["rel1"][idx][:, n_keep:].sum()
    return float(1.0 - kept / single) if single > 0 else float("nan")


def _ci(fn, n_clips: int, n_boot: int, rng: np.random.Generator) -> list[float]:
    vals = np.array([fn(rng.integers(0, n_clips, n_clips)) for _ in range(n_boot)])
    vals = vals[np.isfinite(vals)]
    return np.percentile(vals, [2.5, 97.5]).tolist() if vals.size else [float("nan")] * 2


def summarize(clips: list[dict[str, Any]], subsets: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nb = len(EDGES) - 1
    out: dict[str, Any] = {}
    for s in subsets:
        cs = [c for c in clips if c["subset"] == s]
        if not cs:
            continue
        n = len(cs)
        all_idx = np.arange(n)
        r: dict[str, Any] = {"n_clips": n, "u2_err_median": float(np.nanmedian([c["u2_err_median"] for c in cs])),
                             "spearman_u2_vs_agree": float(np.nanmedian([c["spearman_u2_vs_agree"] for c in cs]))}
        for bn in BINNINGS:
            r[bn] = {}
            for grp in GROUPS:
                S = {k: np.stack([c["sums"][bn][grp][k] for c in cs]) for k in SUMS}
                tot = S["n"].sum()
                g: dict[str, Any] = {"share": (S["n"].sum(0) / tot).tolist() if tot > 0 else [float("nan")] * nb,
                                     "n_pairs": float(tot), "bins": [], "filter": []}
                for i in range(nb):
                    m = np.zeros(nb, bool)
                    m[i] = True
                    g["bins"].append({
                        "model": _gain(S, all_idx, "rel_model", m),
                        "model_ci": _ci(lambda ix: _gain(S, ix, "rel_model", m), n, n_boot, rng),
                        "gt": _gain(S, all_idx, "rel_gt", m),
                    })
                allm = np.ones(nb, bool)
                g["total"] = {"model": _gain(S, all_idx, "rel_model", allm),
                              "model_ci": _ci(lambda ix: _gain(S, ix, "rel_model", allm), n, n_boot, rng),
                              "gt": _gain(S, all_idx, "rel_gt", allm)}
                for th in THRESHOLDS:
                    k = int(np.searchsorted(EDGES, th))  # bins [0, th)
                    g["filter"].append({
                        "threshold": th, "kept": float(S["n"][:, :k].sum() / tot) if tot > 0 else float("nan"),
                        "gain": _filter_gain(S, all_idx, "rel_model", k),
                        "gain_ci": _ci(lambda ix: _filter_gain(S, ix, "rel_model", k), n, n_boot, rng),
                    })
                r[bn][grp] = g
        out[s] = r
    return out


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.1f}%"


def _pct_ci(v: float, ci: list[float]) -> str:
    return "n/a" if not np.isfinite(v) else f"{100 * v:+.1f}% [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def write_md(per_subset: dict[str, Any], path: Path, argv: list[str], runtime: float) -> None:
    subsets = list(per_subset)
    title = {"u2_err": "correspondence error |u2 - u2_gt| (px at 256; needs GT)",
             "uv_agree": "2D agreement |uv_hat(a) - uv_hat(b)| at t3 (px at 256; label-free)"}
    lines = [
        "# B0 by correspondence error (OpenD4RT 48CLIP, design 5 vs 1, k = 2, clip [0, 48))",
        "",
        f"`{' '.join(argv)}` ({runtime:.0f} s; code `scripts/l3d/run_b0_u2err.py`). Gain = 1 - sum of ensemble errors /",
        "sum of single-output errors over the pairs of a bin (positive: averaging the two outputs helps); `|P - X| / |X|`",
        "after the clip scale. *Model u2*: the partner is decoded from the model's own correspondence (label-free B0).",
        "*GT u2*: the same pair with the partner decoded from the GT pixel (control). 95% CIs over clips.",
        "",
        "Median correspondence error of the kept pairs (median over clips, px at 256): "
        + ", ".join(f"`{s}` {per_subset[s]['u2_err_median']:.2f}" for s in subsets)
        + ". Spearman of correspondence error vs 2D agreement per clip (median): "
        + ", ".join(f"`{s}` {per_subset[s]['spearman_u2_vs_agree']:.2f}" for s in subsets) + ".",
        "",
    ]
    for bn in BINNINGS:
        for grp in ("all", "dynamic"):
            lines += [f"## Binned by {title[bn]}, {grp} points", "",
                      "Cells: share of pairs; gain with the model's u2 [95% CI]; gain with GT u2 on the same pairs.", "",
                      "| Bin (px) | " + " | ".join(f"`{s}`" for s in subsets) + " |",
                      "| --- | " + " | ".join("---" for _ in subsets) + " |"]
            for i, lab in enumerate(BIN_LABELS):
                cells = []
                for s in subsets:
                    g = per_subset[s][bn][grp]
                    b = g["bins"][i]
                    cells.append(f"{100 * g['share'][i]:.0f}%: {_pct_ci(b['model'], b['model_ci'])}; GT {_pct(b['gt'])}")
                lines.append(f"| {lab} | " + " | ".join(cells) + " |")
            lines.append("| all | " + " | ".join(
                f"{_pct_ci(per_subset[s][bn][grp]['total']['model'], per_subset[s][bn][grp]['total']['model_ci'])}; "
                f"GT {_pct(per_subset[s][bn][grp]['total']['gt'])}" for s in subsets) + " |")
            lines.append("")
        lines += [f"### Filter on {title[bn]}: keep the partner only below the threshold (all points)", "",
                  "Cells: share of pairs that keep their partner; gain over all pairs [95% CI].", "",
                  "| Keep if < (px) | " + " | ".join(f"`{s}`" for s in subsets) + " |",
                  "| --- | " + " | ".join("---" for _ in subsets) + " |"]
        for j, th in enumerate(THRESHOLDS):
            cells = []
            for s in subsets:
                f = per_subset[s][bn]["all"]["filter"][j]
                cells.append(f"{100 * f['kept']:.0f}%: {_pct_ci(f['gain'], f['gain_ci'])}")
            lines.append(f"| {th:g} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "results/l3d/b0_u2err")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    subsets = args.subsets.split(",")
    manifest = json.loads((args.dump / "manifest.json").read_text())
    seen = {s: 0 for s in subsets}
    paths = []
    for e in manifest["clips"]:
        if e["subset"] in seen and e.get("status") == "ok" and not (args.limit and seen[e["subset"]] >= args.limit):
            seen[e["subset"]] += 1
            paths.append(str(args.dump / e["file"]))
    clips = []
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        for p, c in zip(paths, pool.map(clip_job, paths, chunksize=1)):
            clips.append(c)
            print(f"[b0_u2err] {p}", flush=True)
    per_subset = summarize(clips, subsets, args.boot, args.seed)
    runtime = time.time() - start
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "b0_u2err.json").write_text(json.dumps(jsonable({"args": {k: _arg(v) for k, v in vars(args).items()},
                                                                 "edges": EDGES.tolist(), "per_subset": per_subset}),
                                                       indent=1))
    write_md(per_subset, args.out / "b0_u2err.md", sys.argv, runtime)
    print((args.out / "b0_u2err.md").read_text())


if __name__ == "__main__":
    main()
