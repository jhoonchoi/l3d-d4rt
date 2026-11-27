"""Table helpers shared by tests/l3d."""

from __future__ import annotations

from typing import Any

import numpy as np

from l3d import geometry as geo


def pad_behind_camera(d: dict[str, Any], n: int, seed: int = 0) -> dict[str, Any]:
    """Copy of table ``d`` with ``n`` extra GT tracks behind the camera in every frame.

    Like out-of-view WorldTrack entries: static, never visible, no query rows. With ``n``
    above the table's own track count, most finite GT ``z`` are negative.
    """
    rng = np.random.default_rng(seed)
    T_w2c = np.asarray(d["T_w2c_gt"], dtype=np.float64)
    Xw = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1, 1, n), rng.uniform(-6, -3, n)]
    Xc = geo.apply_transform(T_w2c[:, None], np.broadcast_to(Xw, (T_w2c.shape[0],) + Xw.shape))
    assert (Xc[..., 2] < 0).all()
    out = dict(d)
    out["gt_xyz_cam"] = np.concatenate([d["gt_xyz_cam"], Xc.astype(np.float32)], axis=1)
    out["gt_uv"] = np.concatenate([d["gt_uv"], np.full(Xc.shape[:2] + (2,), np.nan, np.float32)], axis=1)
    out["gt_vis"] = np.concatenate([d["gt_vis"], np.zeros(Xc.shape[:2], dtype=bool)], axis=1)
    out["is_static"] = np.r_[d["is_static"], np.ones(n, dtype=bool)]
    return out


def signed_median_z(d: dict[str, Any]) -> float:
    """The old reference depth: signed median of the finite GT ``z``."""
    z = np.asarray(d["gt_xyz_cam"], dtype=np.float64)[..., 2]
    return float(np.median(z[np.isfinite(z)]))
