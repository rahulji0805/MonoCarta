"""Tests for the map-building rules."""

import numpy as np
import pytest

from monocarta.features import Features
from monocarta.geometry import make_pose, parallax_cosines, triangulate_points
from monocarta.map import SlamMap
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


def _make_keyframe_features(count: int) -> Features:
    rng = np.random.default_rng(0)
    keypoints = rng.uniform(0, 100, (count, 2))
    descriptors = rng.integers(0, 256, (count, 32), dtype=np.uint8)
    sizes = np.ones(count, dtype=np.float64)
    colors = np.zeros((count, 3), dtype=np.uint8)
    return Features(keypoints, keypoints, descriptors, sizes, colors, has_scale=False)


def test_add_points_handles_empty_insert_and_replaced_array():
    slam_map = SlamMap()
    kf = slam_map.add_keyframe(
        type(
            "FrameStub",
            (),
            {
                "index": 0,
                "timestamp": 0.0,
                "features": _make_keyframe_features(4),
                "point_ids": np.full(4, -1, dtype=int),
                "T_cw": np.eye(4),
            },
        )(),
        None,
    )
    empty_ids = slam_map.add_points(np.empty((0, 3)), kf, np.empty(0, dtype=int))
    assert len(empty_ids) == 0
    assert slam_map.descriptors.shape == (0, 32)

    pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0]])
    ids1 = slam_map.add_points(pts, kf, np.array([0, 1]))
    assert list(ids1) == [0, 1]

    # Replacing a non-positions array must be preserved across the next add_points call.
    slam_map.alive = slam_map.alive.copy()
    slam_map.alive[0] = False
    ids2 = slam_map.add_points(pts, kf, np.array([2, 3]))
    assert list(ids2) == [2, 3]
    assert not slam_map.alive[0]
    assert slam_map.alive[1]
    assert slam_map.alive[2]
    assert slam_map.alive[3]
