"""Focal-length fit and correction of scripts/l3d/run_focal_fix.py on a synthetic table."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from l3d import sensitivity as sens

SMALL = dict(T=12, n_static=120, n_objects=2, n_per_object=40, occlusion_prob=0.2)


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/l3d/run_focal_fix.py"
    spec = importlib.util.spec_from_file_location("run_focal_fix", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tables() -> tuple[dict, dict]:
    scene = sens.make_scene(0, **SMALL)
    d = sens.synthetic_table(scene, sens.VirtualDecoder(scene), max_tracks=32, model_scale=0.5)
    squashed = dict(d)
    p = d["p_xyz"].copy()
    p[:, 1] *= 0.8  # vertical field of view too narrow: fy looks 1.25x too long
    squashed["p_xyz"] = p
    return d, squashed


def test_fit_sees_the_squash(tables):
    ff = _module()
    d, squashed = tables
    K, K_sq = ff.fitted_K(d), ff.fitted_K(squashed)
    assert K[1, 1] / K[0, 0] == pytest.approx(1.0, abs=1e-3)
    assert K_sq[1, 1] / K_sq[0, 0] == pytest.approx(1.25, abs=1e-3)
    assert K_sq[0, 0] == pytest.approx(K[0, 0], rel=1e-6)  # x is untouched


@pytest.mark.parametrize("mode", ["square", "oracle_k"])
def test_correction_restores_the_outputs(tables, mode):
    ff = _module()
    d, squashed = tables
    fixed = ff.corrected(squashed, ff.fitted_K(squashed), mode)
    ok = np.isfinite(d["p_xyz"]).all(-1)
    # oracle_k also rescales x and y by fx_fit / fx_gt, a global factor here (perfect decoder up to scale)
    ratio = fixed["p_xyz"][ok, :2] / np.where(np.abs(d["p_xyz"][ok, :2]) > 1e-6, d["p_xyz"][ok, :2], np.nan)
    ratio = ratio[np.isfinite(ratio)]
    assert np.nanstd(ratio) < 1e-3
    assert fixed["p_xyz"].dtype == d["p_xyz"].dtype
    np.testing.assert_array_equal(fixed["p_xyz"][:, 2], squashed["p_xyz"][:, 2])  # depth is never edited
    assert squashed["p_xyz"] is not fixed["p_xyz"]  # the input table is not modified


def test_unknown_mode(tables):
    ff = _module()
    with pytest.raises(ValueError):
        ff.corrected(tables[0], np.eye(3), "nope")
