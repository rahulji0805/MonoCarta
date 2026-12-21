"""Tests for the map-building rules."""

import numpy as np
import pytest

from monocarta.geometry import make_pose, parallax_cosines, triangulate_points
from monocarta.mapper import relative_depth_error


@pytest.mark.parametrize("baseline", [0.05, 0.1, 0.3])
def test_depth_error_formula_matches_simulated_noise(baseline):
    focal, noise_px, count = 500.0, 1.0, 20_000
    rng = np.random.default_rng(0)
    point = np.array([0.0, 0.0, 2.0])
    T_1w = np.eye(4)
    T_2w = make_pose(np.eye(3), np.array([-baseline, 0.0, 0.0]))
    rays1 = np.zeros((count, 2))
    rays2 = np.tile([-baseline / 2.0, 0.0], (count, 1))
    rays1 += rng.normal(0, noise_px / focal, (count, 2))
    rays2 += rng.normal(0, noise_px / focal, (count, 2))
    depths = triangulate_points(T_1w, T_2w, rays1, rays2)[:, 2]
    # Percentiles, because the error has a long tail towards far away.
    low, high = np.percentile(depths, [15.87, 84.13])
    simulated = (high - low) / 2 / point[2]

    cosines = parallax_cosines(point[None], np.zeros(3), np.array([baseline, 0.0, 0.0]))
    predicted = relative_depth_error(cosines, np.array([np.sqrt(2) * noise_px]), focal)[0]
    assert predicted == pytest.approx(simulated, rel=0.1)


def test_depth_error_is_huge_without_parallax():
    assert relative_depth_error(np.array([1.0]), np.array([1.0]), 500.0)[0] > 1e6
