"""Per-frame geometry metrics on design-6 rows (one frame at a time), for the "do 4D models beat 3D models on one
frame?" study.

Design 6 asks for each GT-visible track ``n`` at frame ``t`` at its GT pixel, with ``t_s = t_t = t`` and
``t_c in {t, 0}``. "Own" rows (``t_c = t``) measure the frame's own geometry; "world" rows (``t_c = 0``, ``t != 0``)
also need the model's poses.

Alignment rules (a model's geometry is known up to scale):

- per-clip scale (primary): one ``s = median |g| / median |p|`` over the clip's own rows, as the WorldTrack protocol;
- per-frame scale: one such ``s_t`` per frame (removes scale drift);
- per-clip Sim(3): Umeyama fit on the world rows.

All errors are divided by the clip's median GT depth (own rows), so clips of different size compare.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from l3d import geometry as geo
from l3d.table import DESIGNS, select

FRAME = DESIGNS["frame"]
SPEED_EDGES = (0.001, 0.005, 0.02)  # GT motion per frame / clip median depth
SPEED_NAMES = ("still", "slow", "medium", "fast")
DEPTH_EDGES = (0.75, 1.33)  # GT depth / clip median depth
DEPTH_NAMES = ("near", "mid", "far")
SPLITS = ("all", "static", "moving", *(f"speed:{n}" for n in SPEED_NAMES), *(f"depth:{n}" for n in DEPTH_NAMES))
MIN_ROWS_FRAME = 20  # rows a frame needs for its own scale
MIN_ROWS_STATIC = 10  # static rows a frame needs for the jitter metric
EPS = 1e-9


def track_speed(d: dict[str, Any]) -> np.ndarray:
    """``[T, N]`` GT speed of every track in world coordinates (central difference, one-sided at the ends),
    divided by the clip's median GT depth. ``T_w2c_gt`` is used as given (identity for fixed cameras)."""
    X = np.asarray(d["gt_xyz_cam"], dtype=np.float64)  # [T, N, 3]
    T_w2c = np.asarray(d["T_w2c_gt"], dtype=np.float64)
    c2w = np.linalg.inv(T_w2c)
    W = np.einsum("tij,tnj->tni", c2w[:, :3, :3], X) + c2w[:, None, :3, 3]
    if W.shape[0] < 2:
        return np.full(W.shape[:2], np.nan)
    vel = np.empty_like(W)
    vel[1:-1] = (W[2:] - W[:-2]) / 2.0
    vel[0] = W[1] - W[0]
    vel[-1] = W[-1] - W[-2]
    z = X[..., 2][np.asarray(d["gt_vis"], dtype=bool) & np.isfinite(X[..., 2])]
    med = float(np.median(z)) if z.size else float("nan")
    return np.linalg.norm(vel, axis=-1) / max(med, EPS)


def _bin(x: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    out = np.digitize(x, edges)
    return np.where(np.isfinite(x), out, -1)


def frame_rows(d: dict[str, Any]) -> dict[str, np.ndarray]:
    """Design-6 rows of one table with their labels (``own`` / ``world`` masks, static, speed and depth bins)."""
    r = select(d, design=FRAME)
    track = r["q_track"].astype(np.int64)
    tt = r["q_tt"].astype(np.int64)
    tc = r["q_tc"].astype(np.int64)
    g = r["g_xyz"].astype(np.float64)
    own = tc == tt
    gz = g[:, 2]
    med = float(np.median(gz[own & np.isfinite(gz)])) if np.any(own & np.isfinite(gz)) else float("nan")
    speed = track_speed(d)[tt, track]
    return {
        "track": track, "tt": tt, "tc": tc, "g": g, "p": r["p_xyz"].astype(np.float64),
        "own": own, "world": (tc == 0) & (tt != 0),
        "static": np.asarray(d["is_static"], dtype=bool)[track],
        "speed_bin": _bin(speed, SPEED_EDGES), "depth_bin": _bin(gz / max(med, EPS), DEPTH_EDGES),
        "med_depth": np.float64(med),
    }


def split_masks(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    m = {"all": np.ones(rows["track"].shape, dtype=bool), "static": rows["static"], "moving": ~rows["static"]}
    for i, n in enumerate(SPEED_NAMES):
        m[f"speed:{n}"] = rows["speed_bin"] == i
    for i, n in enumerate(DEPTH_NAMES):
        m[f"depth:{n}"] = rows["depth_bin"] == i
    return m


def _apd(err: np.ndarray, thresholds: dict[int, float]) -> float:
    err = err[np.isfinite(err)]
    if err.size == 0:
        return float("nan")
    return float(np.mean([np.mean(err <= thr) for thr in thresholds.values()]))


def clip_metrics(
    rows: dict[str, np.ndarray],
    p: np.ndarray,
    keep: np.ndarray,
    K: np.ndarray,
    hw_native: tuple[int, int],
    thresholds: dict[int, float],
    world_keep: np.ndarray | None = None,
) -> dict[str, Any]:
    """Metrics of one model on one clip. ``p`` is the model's ``p_xyz`` for ``rows``; ``keep`` marks the own rows
    every compared model answered (so models are scored on identical rows); ``world_keep`` the same for world
    rows (``None``: no world metric)."""
    g = rows["g"]
    med = float(rows["med_depth"])
    own = rows["own"] & keep & np.isfinite(g).all(-1) & np.isfinite(p).all(-1) & (g[:, 2] > EPS)
    out: dict[str, Any] = {"n_own": int(own.sum())}
    if own.sum() < 3 or not np.isfinite(med):
        return out
    s_clip = geo.median_scale(g[own], p[own])
    tt = rows["tt"]
    s_frame = np.full(int(tt.max()) + 1, np.nan)
    for t in np.unique(tt[own]):
        m = own & (tt == t)
        if m.sum() >= MIN_ROWS_FRAME:
            s_frame[t] = geo.median_scale(g[m], p[m])
    sf = s_frame[tt]
    err_c = np.linalg.norm(s_clip * p - g, axis=-1)
    err_f = np.linalg.norm(sf[:, None] * p - g, axis=-1)
    pz = p[:, 2]
    gz = g[:, 2]
    ratio = np.where(pz > EPS, s_clip * pz / np.maximum(gz, EPS), np.nan)
    absrel_c = np.abs(s_clip * pz - gz) / np.maximum(gz, EPS)
    absrel_f = np.abs(sf * pz - gz) / np.maximum(gz, EPS)
    d125 = np.maximum(ratio, 1.0 / ratio) < 1.25
    scale_256 = 256.0 / np.asarray(hw_native[::-1], dtype=np.float64)  # (W, H) -> 256-px units
    px = np.linalg.norm((geo.project(K, p) - geo.project(K, g)) * scale_256, axis=-1)

    splits = {}
    for name, m in split_masks(rows).items():
        sel = own & m
        if sel.sum() == 0:
            continue
        ok_f = sel & np.isfinite(err_f)
        splits[name] = {
            "n": int(sel.sum()),
            "epe_clip": float(np.mean(err_c[sel]) / med),
            "epe_frame": float(np.mean(err_f[ok_f]) / med) if ok_f.any() else float("nan"),
            "apd_clip": _apd(err_c[sel], thresholds),
            "absrel_clip": float(np.mean(absrel_c[sel])),
            "absrel_frame": float(np.mean(absrel_f[ok_f])) if ok_f.any() else float("nan"),
            "delta125_clip": float(np.mean(d125[sel])),
            "px256_median": float(np.nanmedian(px[sel])) if np.isfinite(px[sel]).any() else float("nan"),
        }
    out["splits"] = splits
    out["scale_clip"] = float(s_clip)
    fin = np.isfinite(s_frame) & (s_frame > 0)
    out["scale_drift"] = float(np.std(np.log(s_frame[fin]))) if fin.sum() >= 2 else float("nan")
    # Depth jitter: frame-to-frame spread of the mean log depth error of GT-static points.
    log_e = np.log(np.maximum(s_clip * pz, EPS) / np.maximum(gz, EPS))
    per_t = [np.mean(log_e[own & rows["static"] & (tt == t)]) for t in np.unique(tt[own])
             if (own & rows["static"] & (tt == t)).sum() >= MIN_ROWS_STATIC]
    out["jitter_static"] = float(np.std(per_t)) if len(per_t) >= 2 else float("nan")

    if world_keep is not None:
        w = rows["world"] & world_keep & np.isfinite(g).all(-1) & np.isfinite(p).all(-1)
        if w.sum() >= 3:
            s, R, t = geo.umeyama(p[w], g[w], with_scale=True)
            if np.isfinite(s):
                err_w = np.linalg.norm(geo.apply_sim3(p, s, R, t) - g, axis=-1) / med
                out["world"] = {name: float(np.mean(err_w[w & m])) for name, m in split_masks(rows).items()
                                if (w & m).any()}
                out["n_world"] = int(w.sum())
    return out


def paired_verdict(a: np.ndarray, b: np.ndarray, margin: float = 0.05, n_boot: int = 2000,
                   seed: int = 0, lower_is_better: bool = True) -> dict[str, Any]:
    """Compare per-clip metric values of model A and model B (same clips, paired).

    ``diff = mean(b - a)`` with a 95% bootstrap CI over clips; ``rel = diff / mean(a)``. Verdict for B vs A:
    ``better`` / ``worse`` when the CI excludes 0 and ``|rel| >= margin``; ``equal`` when the CI lies within
    ``+-margin * mean(a)``; otherwise ``uncertain``.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = a.size
    if n < 3:
        return {"n": int(n), "verdict": "too few clips"}
    d = b - a
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    base = float(np.mean(a))
    rel = float(np.mean(d) / base) if abs(base) > EPS else float("nan")
    band = margin * abs(base)
    if (lo > 0 or hi < 0) and abs(rel) >= margin:
        b_lower = np.mean(d) < 0
        verdict = "better" if b_lower == lower_is_better else "worse"
    elif -band <= lo and hi <= band:
        verdict = "equal"
    else:
        verdict = "uncertain"
    return {"n": int(n), "mean_a": base, "mean_b": float(np.mean(b)), "diff": float(np.mean(d)),
            "ci": [float(lo), float(hi)], "rel": rel, "verdict": verdict}
