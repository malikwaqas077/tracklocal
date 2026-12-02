"""Tests for TrackLocal geometry, sensors, fusion and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from tracklocal.fuse import map_match_gps, particle_filter_fuse
from tracklocal.geometry import Track, build_derby_corridor
from tracklocal.metrics import summarise
from tracklocal.sensors import simulate_run


@pytest.fixture(scope="module")
def corridor():
    return build_derby_corridor(seed=7)


@pytest.fixture(scope="module")
def run(corridor):
    up, down = corridor
    return simulate_run(up, down, seed=11)


@pytest.fixture(scope="module")
def fusion(run):
    return particle_filter_fuse(run, n_particles=300, seed=21)


def test_track_length_and_endpoints(corridor):
    up, down = corridor
    assert up.length > 4000
    assert down.length > 4000
    p0 = up.point_at(0)
    p1 = up.point_at(up.length)
    assert np.linalg.norm(p1 - p0) > 3000


def test_project_roundtrip(corridor):
    up, _ = corridor
    s = np.linspace(50, up.length - 50, 40)
    xy = up.point_at(s)
    s2, along, cross = up.project(xy)
    assert np.allclose(s2, s, atol=0.05)
    assert np.max(np.abs(cross)) < 0.05
    assert np.max(np.abs(along)) < 0.05


def test_down_line_offset(corridor):
    up, down = corridor
    # Mid-corridor points should be ~3.4 m apart
    s = 2000.0
    d = np.linalg.norm(up.point_at(s) - down.point_at(min(s, down.length)))
    assert 2.5 < d < 4.5


def test_simulate_shapes(run):
    assert len(run.t) == len(run.true_s) == len(run.gps_xy)
    assert len(run.landmarks) >= 8
    assert len(run.defects) >= 8
    assert len(run.landmark_obs) > 50
    assert len(run.inspection_hits) == len(run.defects)


def test_map_match_reduces_cross_track(run):
    s, cross = map_match_gps(run.track, run.gps_xy)
    horiz = np.linalg.norm(run.gps_xy - run.true_xy, axis=1)
    # After snapping, cross-track residual magnitude should be small vs free GPS error
    assert np.sqrt(np.mean(cross**2)) < np.sqrt(np.mean(horiz**2))
    assert len(s) == len(run.true_s)


def test_fusion_beats_mapmatch(run, fusion):
    m = summarise(run, fusion)
    assert m.fusion_along_rmse_m < m.mapmatch_along_rmse_m
    assert m.improvement_vs_mapmatch_pct > 5.0
    assert m.defect_fused_mae_m < m.defect_prior_mae_m


def test_fusion_error_reasonable(run, fusion):
    m = summarise(run, fusion)
    # Synthetic corridor: fusion should land well under 5 m RMSE along-track
    assert m.fusion_along_rmse_m < 5.0
    assert m.defect_fused_mae_m < 8.0


def test_particle_filter_deterministic(run):
    a = particle_filter_fuse(run, n_particles=200, seed=99)
    b = particle_filter_fuse(run, n_particles=200, seed=99)
    assert np.allclose(a.s_fusion, b.s_fusion)
    assert np.allclose(a.defect_chainage_fused, b.defect_chainage_fused)


def test_metrics_jsonable(run, fusion):
    m = summarise(run, fusion)
    d = m.as_dict()
    assert "fusion_along_rmse_m" in d
    assert d["n_defects"] == len(run.defects)
