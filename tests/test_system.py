"""Whole-system tests on synthetic features, where the true path is known."""

import numpy as np
import pytest

from monocarta.evaluate import evaluate_trajectory
from monocarta.geometry import invert_pose, rotation_angles
from monocarta.initializer import InitializerConfig, estimate_two_view
from monocarta.map import NO_POINT
from monocarta.matching import DescriptorMatcher
from monocarta.sources import Frame
from monocarta.system import Slam, Status
from monocarta.tracker import TrackerConfig, needs_keyframe
from synthetic import CAMERA, SyntheticExtractor, image_of, make_scene


def run(scene, blank=range(0)):
    slam = Slam(CAMERA, SyntheticExtractor(scene, blank), DescriptorMatcher())
    statuses = [
        slam.process(Frame(m, t, image_of(m))).status
        for m, t in enumerate(scene.trajectory.timestamps)
    ]
    return slam, statuses


@pytest.mark.parametrize("flat", [False, True], ids=["general", "planar"])
def test_two_view_accuracy_without_noise(flat):
    """M1 target: rotation below 0.1 deg, translation direction below 0.5 deg."""
    scene = make_scene(num_points=300, num_frames=90)
    if flat:
        scene = make_scene(num_points=300, num_frames=90, flat_z=0.2)
    extractor = SyntheticExtractor(scene)
    first, second = extractor.extract(image_of(0)), extractor.extract(image_of(30))
    matches = DescriptorMatcher().match(first, second)
    result = estimate_two_view(CAMERA, first, second, matches, InitializerConfig())
    poses = scene.trajectory.poses_cw
    truth = poses[30] @ invert_pose(poses[0])
    if flat and result is None:
        return  # a perfect plane has two valid motions, so refusing is correct
    angle = rotation_angles((result.T_21[:3, :3] @ truth[:3, :3].T)[None])[0]
    assert np.rad2deg(angle) < 0.1
    directions = [t / np.linalg.norm(t) for t in (result.T_21[:3, 3], truth[:3, 3])]
    assert np.rad2deg(np.arccos(np.clip(directions[0] @ directions[1], -1, 1))) < 0.5
    assert np.median(result.points[:, 2]) == pytest.approx(1.0)


def test_no_initialization_without_parallax():
    scene = make_scene()
    extractor = SyntheticExtractor(scene)
    first, same = extractor.extract(image_of(0)), extractor.extract(image_of(0))
    matches = DescriptorMatcher().match(first, same)
    assert estimate_two_view(CAMERA, first, same, matches, InitializerConfig()) is None


def test_slam_follows_the_synthetic_path():
    scene = make_scene(num_points=600, noise_px=0.5, outlier_ratio=0.05)
    slam, statuses = run(scene)
    result = evaluate_trajectory(scene.trajectory, slam.trajectory())
    # The path is 2.9 m long, so this is well below 1% of it.
    assert result.ate_rmse < 0.01
    assert result.tracked_percent > 80
    assert statuses[-1] is Status.TRACKING


def test_loss_is_reported_and_relocalization_recovers():
    """Spec trap 5: no invented poses while the camera is covered."""
    scene = make_scene(num_points=600, num_frames=150, noise_px=0.5)
    blank = range(100, 110)
    slam, statuses = run(scene, blank)
    assert all(statuses[m] is Status.LOST for m in blank)
    assert statuses[111] is Status.TRACKING
    trajectory = slam.trajectory()
    assert np.isin(scene.trajectory.timestamps[100:110], trajectory.lost_timestamps).all()
    assert evaluate_trajectory(scene.trajectory, trajectory).ate_rmse < 0.01


def test_same_input_gives_the_same_result():
    scene = make_scene(num_points=300, num_frames=50, noise_px=0.5)
    first, second = run(scene)[0].trajectory(), run(scene)[0].trajectory()
    np.testing.assert_array_equal(first.poses_cw, second.poses_cw)


def test_seed_changes_the_run():
    """Otherwise repeated benchmark runs would be copies of each other."""
    scene = make_scene(num_points=300, num_frames=50, noise_px=0.5, outlier_ratio=0.05)
    paths = []
    for seed in (0, 1):
        slam = Slam(
            CAMERA,
            SyntheticExtractor(scene),
            DescriptorMatcher(),
            InitializerConfig(seed=seed),
            TrackerConfig(seed=seed),
        )
        for m, t in enumerate(scene.trajectory.timestamps):
            slam.process(Frame(m, t, image_of(m)))
        paths.append(slam.trajectory().poses_cw)
    assert paths[0].shape != paths[1].shape or not np.array_equal(*paths)


def test_map_ids_survive_removal_and_merging():
    scene = make_scene(num_points=300, num_frames=50, noise_px=0.5)
    slam_map = run(scene)[0].map
    keyframe = next(iter(slam_map.keyframes.values()))
    dead, old, new = keyframe.point_ids[keyframe.tracked][:3]
    kept_position = slam_map.positions[new].copy()
    slam_map.remove_points(np.array([dead]))
    slam_map.merge_points(np.array([old]), np.array([new]))
    np.testing.assert_array_equal(
        slam_map.resolve(np.array([dead, old, new, NO_POINT])), [NO_POINT, new, new, NO_POINT]
    )
    np.testing.assert_array_equal(slam_map.positions[new], kept_position)
    for k in slam_map.keyframes.values():
        ids = k.point_ids[k.tracked]
        assert not np.isin([dead, old], ids).any()
        assert len(np.unique(ids)) == len(ids)


@pytest.mark.parametrize(
    "gap, tracked, expected",
    [(1, 10, False), (3, 100, False), (3, 59, True), (19, 100, False), (20, 100, True)],
)
def test_keyframe_decision(gap, tracked, expected):
    assert needs_keyframe(gap, tracked, reference_points=100, config=TrackerConfig()) is expected


def test_wrong_image_size_is_refused():
    slam = Slam(CAMERA, SyntheticExtractor(make_scene()), DescriptorMatcher())
    with pytest.raises(ValueError, match="calibration is for 640x480"):
        slam.process(Frame(0, 0.0, np.zeros((640, 480, 3), np.uint8)))
