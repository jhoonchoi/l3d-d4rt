from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from l3d import decompose as dec
from l3d import geometry as geo
from l3d import sensitivity as sens
from l3d import table


def _small_scene(seed: int = 0) -> sens.Scene:
    return sens.make_scene(seed, T=12, n_static=120, n_objects=2, n_per_object=40)


def _planted(seed: int, weights: tuple[float, float, float], n_groups: int = 6, T: int = 40, per_group: int = 300):
    """e_d = offset_g + jitter_gt + noise, with jitter centered over t and noise over each cell."""
    rng = np.random.default_rng(seed)
    so, sj, sn = weights
    labels = np.repeat(np.arange(n_groups), per_group)
    off = rng.normal(size=n_groups) * so
    jit = rng.normal(size=(T, n_groups)) * sj
    jit -= jit.mean(0)
    noise = rng.normal(size=(T, labels.size)) * sn
    for g in range(n_groups):
        cols = labels == g
        noise[:, cols] -= noise[:, cols].mean(1, keepdims=True)
    e = off[labels][None] + jit[:, labels] + noise
    n_tot = float(e.size)
    planted = {
        "offset": float((off[labels] ** 2).sum() * T / (e**2).sum()),
        "jitter": float((jit[:, labels] ** 2).sum() / (e**2).sum()),
        "residual": float((noise**2).sum() / (e**2).sum()),
    }
    return e, labels, planted, n_tot


@pytest.mark.parametrize("weights", [(1.0, 0.5, 0.3), (0.2, 1.0, 0.5), (0.3, 0.3, 1.0)])
def test_offset_jitter_split_recovers_planted_shares(weights: tuple[float, float, float]) -> None:
    e, labels, planted, _ = _planted(0, weights)
    out = dec.offset_jitter_split(e, labels)
    for k in planted:
        assert out["shares"][k] == pytest.approx(planted[k], abs=0.02)
    assert sum(out["shares"].values()) == pytest.approx(1.0, abs=1e-12)


def test_offset_jitter_split_noisy_draws_within_2pct() -> None:
    # Uncentered draws: leakage of noise into group means is ~1/per_group, well under 2%.
    rng = np.random.default_rng(1)
    n_groups, T, per_group = 8, 40, 400
    labels = np.repeat(np.arange(n_groups), per_group)
    off = rng.normal(size=n_groups) * 0.8
    jit = rng.normal(size=(T, n_groups)) * 0.6
    noise = rng.normal(size=(T, labels.size)) * 0.7
    e = off[labels][None] + jit[:, labels] + noise
    out = dec.offset_jitter_split(e, labels)
    eff_off = off + jit.mean(0)  # what the estimator can see as offset
    total = (e**2).sum()
    assert out["shares"]["offset"] == pytest.approx((eff_off[labels] ** 2).sum() * T / total, abs=0.02)
    assert out["shares"]["jitter"] == pytest.approx(((jit - jit.mean(0)) ** 2).sum() * per_group / total, abs=0.02)
    assert out["shares"]["residual"] == pytest.approx((noise**2).sum() / total, abs=0.02)


@pytest.mark.parametrize("weighting", ["points", "cells"])
def test_offset_jitter_split_sums_to_one_with_missing(weighting: str) -> None:
    rng = np.random.default_rng(2)
    e = rng.normal(size=(20, 90)) + 0.3
    e[rng.random(e.shape) < 0.3] = np.nan
    labels = rng.integers(-1, 5, size=90)
    out = dec.offset_jitter_split(e, labels, weighting=weighting)
    assert sum(out["shares"].values()) == pytest.approx(1.0, abs=1e-12)
    assert out["residual"].shape == e.shape


def test_self_frame_errors_depth_and_image_plane() -> None:
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-1, 1, 30), rng.uniform(-1, 1, 30), rng.uniform(2, 6, 30)]
    out = dec.self_frame_errors(X * np.exp(0.1), X, K=np.diag([200.0, 200.0, 1.0]))
    np.testing.assert_allclose(out["e_d"], 0.1, atol=1e-12)
    np.testing.assert_allclose(out["angle"], 0.0, atol=1e-12)
    np.testing.assert_allclose(out["px"], 0.0, atol=1e-9)
    r = X / np.linalg.norm(X, axis=-1, keepdims=True)
    perp = np.cross(r, [0.0, 1.0, 0.0])
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
    out = dec.self_frame_errors(X + 0.05 * np.linalg.norm(X, axis=-1, keepdims=True) * perp, X)
    np.testing.assert_allclose(out["e_d"], 0.0, atol=1e-12)
    np.testing.assert_allclose(out["angle"], 0.05, atol=1e-12)
    np.testing.assert_allclose(out["sq_err"], out["radial"] ** 2 + (out["perp"] ** 2).sum(-1), atol=1e-12)


def test_group_tracks_rigid_recovers_objects_and_knn_patches() -> None:
    scene = _small_scene(0)
    labels = dec.group_tracks(scene.X_world, scene.is_static, mode="rigid")
    assert (labels[scene.is_static] == 0).all()
    for g in range(1, int(scene.group.max()) + 1):
        lab = np.unique(labels[scene.group == g])
        assert lab.size == 1 and lab[0] > 0
    assert np.unique(labels[~scene.is_static]).size == int(scene.group.max())
    knn = dec.group_tracks(scene.X_world, scene.is_static, mode="knn", k=16)
    sizes = np.bincount(knn[~scene.is_static])[1:]
    assert sizes.size == round((~scene.is_static).sum() / 16)
    assert sizes.min() >= 1


def test_camera_frame_error_gauge_vs_nonrigid() -> None:
    rng = np.random.default_rng(4)
    Q = np.c_[rng.uniform(-2, 2, 200), rng.uniform(-1, 1, 200), rng.uniform(2, 8, 200)]
    R = geo.rotvec_to_matrix(np.array([0.0, 0.05, 0.0]))
    P = geo.apply_sim3(Q, 1.03, R, np.array([0.1, 0.0, 0.0]))
    pair = np.repeat([0, 1], 100)
    out = dec.camera_frame_error(P, Q, pair, pair + 5)
    assert out["nonrigid_share"] < 1e-12
    np.testing.assert_allclose(out["gauge_rot_deg"], np.degrees(0.05), atol=1e-8)
    np.testing.assert_allclose(out["gauge_log_scale"], np.log(1.03), atol=1e-10)
    out = dec.camera_frame_error(P + rng.normal(size=P.shape) * 0.2, Q, pair, pair + 5)
    assert 0.0 < out["nonrigid_share"] < 1.0


def test_table_roundtrip_validate_and_from_table(tmp_path: Path) -> None:
    scene = _small_scene(1)
    decoder = sens.VirtualDecoder(scene, sens.Injection("depth_offset", "T", 0.05), seed=3)
    d = sens.synthetic_table(scene, decoder, model_scale=0.37)
    path = tmp_path / "clip.npz"
    np.savez(path, **d)
    loaded = table.load_table(path)
    assert table.validate_table(loaded) == []
    assert isinstance(loaded["sequence"], str) and isinstance(loaded["T"], int)
    bad = dict(loaded)
    bad["p_xyz"] = bad["p_xyz"][:, :2]
    del bad["g_vis"]
    with pytest.raises(ValueError, match="p_xyz"):
        table.validate_table(bad)
    assert len(table.validate_table(bad, strict=False)) == 2
    sel = table.select(loaded, design="cross", self_frame=False)
    assert (sel["design"] == 1).all() and (sel["q_tc"] != sel["q_tt"]).all()

    a1 = dec.from_table(loaded)
    assert a1["scale"] == pytest.approx(1.0 / 0.37, rel=0.06)
    # A per-object depth offset is pure offset (the global scale only shifts it).
    assert a1["depth_split"]["shares"]["offset"] == pytest.approx(1.0, abs=1e-4)
    # It propagates rigidly into cross-frame outputs: no non-rigid camera-frame error. The
    # global scale does not undo the model scale exactly (s * m != 1), which leaves a
    # per-pair translation (s m - 1) t_rel: pure gauge.
    cam = a1["camera_frame"]
    assert np.max(cam["nonrigid_rms_rel"]) < 1e-5
    assert np.max(cam["total_rms_rel"]) > 1e-3 and cam["gauge_share"] > 0.999

    gauge = sens.synthetic_table(scene, sens.VirtualDecoder(scene, sens.Injection("gauge", "C"), seed=4))
    cam = dec.from_table(gauge)["camera_frame"]
    assert cam["gauge_share"] > 0.999
    assert np.median(cam["gauge_rot_deg"]) > 0.5


def test_from_table_groups_rigid_objects_when_most_gt_is_behind_camera() -> None:
    # Out-of-view GT entries can sit behind the camera. Where they are the majority the
    # signed median z is negative, and a cut at rel_thresh * (signed median) < 0 would make
    # every dynamic track its own group (no per-point residual left in the depth split).
    scene = _small_scene(0)  # its two objects separate at the default cut
    d = sens.synthetic_table(scene, sens.VirtualDecoder(scene, sens.Injection("nonrigid", "T", 0.05), seed=5))
    base = dec.from_table(d)

    rng = np.random.default_rng(5)
    n_behind = 3 * scene.N  # static, never visible, behind the camera in every frame
    Xw = np.c_[rng.uniform(-2, 2, n_behind), rng.uniform(-1, 1, n_behind), rng.uniform(-6, -3, n_behind)]
    Xc = geo.apply_transform(scene.T_w2c[:, None], np.broadcast_to(Xw, (scene.T,) + Xw.shape))
    assert (Xc[..., 2] < 0).all()
    aug = dict(d)
    aug["gt_xyz_cam"] = np.concatenate([d["gt_xyz_cam"], Xc.astype(np.float32)], axis=1)
    aug["gt_uv"] = np.concatenate([d["gt_uv"], np.full(Xc.shape[:2] + (2,), np.nan, np.float32)], axis=1)
    aug["gt_vis"] = np.concatenate([d["gt_vis"], np.zeros(Xc.shape[:2], dtype=bool)], axis=1)
    aug["is_static"] = np.r_[d["is_static"], np.ones(n_behind, dtype=bool)]
    z = aug["gt_xyz_cam"][..., 2].astype(np.float64)
    signed = float(np.median(z[np.isfinite(z)]))
    assert signed < 0
    assert dec.reference_depth(aug["gt_xyz_cam"]) == pytest.approx(dec.reference_depth(d["gt_xyz_cam"]))
    assert dec.reference_depth(aug["gt_xyz_cam"]) > 2.0

    out = dec.from_table(aug)
    labels = out["labels"][: scene.N]
    np.testing.assert_array_equal(labels, base["labels"])
    assert (labels[scene.is_static] == 0).all()
    for g in range(1, int(scene.group.max()) + 1):
        lab = np.unique(labels[scene.group == g])
        assert lab.size == 1 and lab[0] > 0
    assert np.unique(labels[~scene.is_static]).size == int(scene.group.max())
    assert out["depth_split"]["shares"] == pytest.approx(base["depth_split"]["shares"], abs=1e-12)
    dyn_only = lambda lab: np.where(lab > 0, lab, -1)  # noqa: E731 - depth split of the dynamic tracks
    assert dec.offset_jitter_split(out["e_d_grid"], dyn_only(out["labels"]))["shares"]["residual"] > 0.05

    # The signed median instead: singleton groups, so the dynamic tracks' residual is 0.
    traj = dec.world_trajectories(aug["gt_xyz_cam"], aug["T_w2c_gt"])
    old = dec.group_tracks(traj, aug["is_static"], mode="rigid", ref_depth=signed)
    dyn = ~aug["is_static"]
    assert np.unique(old[dyn]).size == int(dyn.sum())
    assert dec.offset_jitter_split(out["e_d_grid"], dyn_only(old))["shares"]["residual"] < 1e-12


def test_reference_depth_ignores_behind_camera_and_nonfinite() -> None:
    z = np.array([[-5.0, -4.0, -3.0, np.nan, 2.0, 3.0, 4.0]])
    xyz = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=-1)
    assert dec.reference_depth(xyz) == pytest.approx(3.0)
    assert np.isnan(dec.reference_depth(-np.abs(xyz)))
