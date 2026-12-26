"""What happens after tracking was lost for long: a second map, and joining it with the first."""

import csv

import numpy as np
import pytest

from monocarta.camera import Camera
from monocarta.diagnostics import TrackingLog
from monocarta.display import DisplayCloud, _KeyframeCloud
from monocarta.evaluate import Trajectory, evaluate_trajectory
from monocarta.features import Features
from monocarta.geometry import Sim3, invert_pose, make_pose, transform_points
from monocarta.map import SlamMap, TrackedFrame
from monocarta.matching import DescriptorMatcher
from monocarta.sources import Frame
from monocarta.system import Slam, Status
from synthetic import CAMERA, SyntheticExtractor, image_of, look_at_rotation, make_ring_scene

COVERED = 419  # this frame of the scene is shown while the camera is covered


@pytest.fixture(scope="module")
def ring():
    """The camera turns once in a room; frame 375 looks again where frame 0 did."""
    return make_ring_scene(420)


def run(scene, shown):
    """Show frames of the scene in any order. Also returns the true path and the log."""
    slam = Slam(CAMERA, SyntheticExtractor(scene, range(COVERED, COVERED + 1)), DescriptorMatcher())
    log, statuses = TrackingLog(), []
    for index, m in enumerate(shown):
        result = slam.process(Frame(index, index / 30, image_of(m)))
        assert (result.frame.T_cw is not None) == (result.status is Status.TRACKING)
        log.add(result)
        statuses.append(result.status)
    truth = Trajectory(np.arange(len(shown)) / 30, scene.trajectory.poses_cw[list(shown)])
    return slam, truth, log, statuses


def test_a_new_map_is_joined_when_the_first_place_is_seen_again(ring):
    shown = [*range(100), *[COVERED] * 40, *range(140, 419)]
    slam, truth, log, statuses = run(ring, shown)
    assert statuses[139] is Status.LOST
    assert statuses[160] is Status.TRACKING  # in a place that the first map does not show
    assert len(slam.maps) == 1
    assert not slam.finish()
    result = evaluate_trajectory(truth, slam.trajectory())
    assert result.tracked_percent > 80
    assert result.ate_rmse < 0.03  # the path is 10 m long
    assert not any(slam.in_other_map())
    log.finish(slam.has_pose(), slam.in_other_map())
    assert log.lost_intervals()[-1].recovery.startswith("new map from frame 1")


def test_the_longest_map_is_kept_if_they_never_meet(ring, tmp_path):
    shown = [*range(180), *[COVERED] * 40, *range(220, 300)]
    slam, truth, log, _ = run(ring, shown)
    assert len(slam.maps) == 2
    assert slam.has_pose()[-1]  # until the end, the map in use counts
    assert slam.finish()
    has_pose, in_other_map = slam.has_pose(), slam.in_other_map()
    assert has_pose[100] and not has_pose[-1]
    assert in_other_map[-1] and not in_other_map[100]
    # Mixing two maps with different scales would make this large.
    assert evaluate_trajectory(truth, slam.trajectory()).ate_rmse < 0.01
    log.finish(has_pose, in_other_map)
    assert log.lost_intervals()[-1].kind == "in another map"
    log.write_csv(tmp_path / "frames.csv")
    with open(tmp_path / "frames.csv", encoding="utf-8") as file:
        assert list(csv.DictReader(file))[-1]["in_other_map"] == "True"


def test_the_first_map_is_used_again_and_later_takes_in_the_second(ring):
    shown = [*range(100), *[COVERED] * 40, *range(180, 240), COVERED, *range(60, 240)]
    slam, truth, _, statuses = run(ring, shown)
    back = 100 + 40 + 60 + 1
    assert statuses[back - 1] is Status.LOST
    assert statuses[back] is Status.TRACKING
    assert len(slam.maps) == 1
    result = evaluate_trajectory(truth, slam.trajectory())
    assert result.tracked_percent > 80
    assert result.ate_rmse < 0.03


def test_a_failed_new_map_does_not_harm_the_first(ring):
    shown = [*range(100), *[COVERED] * 40, *range(140, 158), *[COVERED] * 3, *range(60, 100)]
    slam, truth, _, statuses = run(ring, shown)
    assert Status.TRACKING in statuses[140:158]
    assert statuses[158] is Status.LOST  # not INITIALIZING: the first map is still known
    assert statuses[161] is Status.TRACKING
    assert len(slam.maps) == 1
    has_pose = slam.has_pose()
    assert has_pose[50] and has_pose[-1] and not any(has_pose[100:161])
    assert evaluate_trajectory(truth, slam.trajectory()).ate_rmse < 0.01


def small_map(rng):
    """Two cameras that see 20 random points."""
    slam_map, points = SlamMap(), rng.uniform(-1, 1, (20, 3))
    for x in (0.0, 0.5):
        center = np.array([x, 0.0, -4.0])
        R_cw = look_at_rotation(center, np.zeros(3))
        T_cw = make_pose(R_cw, -R_cw @ center)
        pixels = CAMERA.project(transform_points(T_cw, points))
        descriptors = rng.integers(0, 256, (20, 32), np.uint8)
        colors = np.zeros((20, 3), np.uint8)
        features = Features(pixels, pixels, descriptors, np.ones(20), colors, has_scale=False)
        ids = np.arange(20) if slam_map.keyframes else np.full(20, -1)
        frame = TrackedFrame(len(slam_map.keyframes), 0.0, features, ids, T_cw)
        keyframe = slam_map.add_keyframe(frame, None)
        if keyframe.id == 0:
            keyframe.point_ids = slam_map.add_points(points, keyframe, np.arange(20))
    return slam_map


def test_absorbing_a_map_keeps_what_every_camera_sees():
    rng = np.random.default_rng(0)
    first, second = small_map(rng), small_map(rng)
    second.merge_points(np.array([3]), np.array([4]))
    moved = list(second.keyframes.values())
    before = [view(CAMERA, second, k) for k in moved]
    kept = first.positions.copy()
    R = look_at_rotation(np.array([1.0, 2.0, 3.0]), np.zeros(3))
    assert first.absorb(second, Sim3(2.5, R, np.array([1.0, -2.0, 0.5]))) == 20
    assert list(first.keyframes) == [0, 1, 2, 3]
    np.testing.assert_array_equal(first.positions[:20], kept)
    for keyframe, pixels in zip(moved, before, strict=True):
        assert first.keyframes[keyframe.id] is keyframe
        assert keyframe.scale == 2.5
        np.testing.assert_allclose(view(CAMERA, first, keyframe), pixels, atol=1e-9)
        ids = keyframe.point_ids[keyframe.tracked]
        assert ids.min() >= 20
        directions = first.positions[ids] - invert_pose(keyframe.T_cw)[:3, 3]
        assert np.all(np.sum(directions * first.normals[ids], axis=1) > 0)
    np.testing.assert_array_equal(first.resolve(np.array([3, 23])), [3, 24])


def test_display_cloud_shows_one_map_and_follows_a_join():
    rng = np.random.default_rng(0)
    first, second = small_map(rng), small_map(rng)
    cloud = DisplayCloud(CAMERA)
    white = np.full((20, 3), 255, np.uint8)
    for slam_map in (first, second):  # as add_keyframe does, but without images
        keyframe = slam_map.keyframes[0]
        points_cam = transform_points(keyframe.T_cw, slam_map.positions)
        cloud.clouds.append(_KeyframeCloud(keyframe, slam_map, 1.0, points_cam, white))
    np.testing.assert_allclose(cloud.points(first)[0], first.positions, atol=1e-12)
    np.testing.assert_allclose(cloud.points(second)[0], second.positions, atol=1e-12)
    first.absorb(second, Sim3(2.5, np.eye(3), np.array([1.0, -2.0, 0.5])))
    np.testing.assert_allclose(cloud.points(first)[0], first.positions, atol=1e-12)


def view(camera: Camera, slam_map: SlamMap, keyframe) -> np.ndarray:
    points = slam_map.positions[keyframe.point_ids[keyframe.tracked]]
    return camera.project(transform_points(keyframe.T_cw, points))
