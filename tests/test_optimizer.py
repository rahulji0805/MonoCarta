import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from monocarta.geometry import invert_pose, reprojection_error, update_pose
from monocarta.optimizer import (
    BundleProblem,
    bundle_adjust,
    bundle_adjust_scipy,
    refine_pose,
    reprojection_jacobians,
)
from synthetic import CAMERA, make_scene


def test_jacobians_match_finite_differences():
    rng = np.random.default_rng(0)
    scene = make_scene(num_points=20, num_frames=20)
    points = scene.points_w
    poses = scene.trajectory.poses_cw[rng.integers(0, 20, 20)]
    zero = np.zeros((20, 2))
    d_pose, d_point = reprojection_jacobians(CAMERA, poses, points)
    step = 1e-6
    close = {"rtol": 1e-5, "atol": 1e-4}
    for k in range(6):
        delta = np.zeros((20, 6))
        delta[:, k] = step
        plus = reprojection_error(CAMERA, update_pose(poses, delta), points, zero)
        minus = reprojection_error(CAMERA, update_pose(poses, -delta), points, zero)
        np.testing.assert_allclose(d_pose[:, :, k], (plus - minus) / (2 * step), **close)
    for k in range(3):
        delta = np.eye(3)[k] * step
        plus = reprojection_error(CAMERA, poses, points + delta, zero)
        minus = reprojection_error(CAMERA, poses, points - delta, zero)
        np.testing.assert_allclose(d_point[:, :, k], (plus - minus) / (2 * step), **close)


def test_refine_pose_recovers_from_a_bad_start_with_outliers():
    scene = make_scene(noise_px=0.5, outlier_ratio=0.2, num_frames=10)
    truth, seen = scene.trajectory.poses_cw[5], scene.visible[5]
    start = update_pose(truth, np.array([0.02, -0.03, 0.02, 0.05, -0.05, 0.08]))
    pose, inliers = refine_pose(
        CAMERA, start, scene.points_w[seen], scene.pixels[5][seen], np.ones(seen.sum())
    )
    np.testing.assert_allclose(pose, truth, atol=0.005)
    is_outlier = scene.is_outlier[5][seen]
    assert np.mean(inliers[is_outlier]) < 0.05
    assert np.mean(inliers[~is_outlier]) > 0.9


def test_refine_pose_rejects_a_pose_that_faces_away():
    """A diverging refinement can end with every point behind the camera; it must not crash."""
    scene = make_scene(num_frames=10)
    seen = scene.visible[5]
    half_turn = np.diag([-1.0, 1.0, -1.0, 1.0])
    _, inliers = refine_pose(
        CAMERA,
        half_turn @ scene.trajectory.poses_cw[5],
        scene.points_w[seen],
        scene.pixels[5][seen],
        np.ones(seen.sum()),
    )
    assert not inliers.any()


def make_problem(scene, frames, pose_noise, point_noise, seed=0) -> BundleProblem:
    rng = np.random.default_rng(seed)
    poses = scene.trajectory.poses_cw[frames]
    is_fixed = np.arange(len(frames)) < 2
    steps = rng.normal(0, pose_noise, (len(frames), 6)) * ~is_fixed[:, None]
    camera_index, point_index = np.nonzero(scene.visible[frames])
    return BundleProblem(
        poses_cw=update_pose(poses, steps),
        is_fixed=is_fixed,
        points_w=scene.points_w + rng.normal(0, point_noise, scene.points_w.shape),
        camera_index=camera_index,
        point_index=point_index,
        pixels=scene.pixels[frames][camera_index, point_index],
        sigmas=np.ones(len(camera_index)),
    )


def test_bundle_adjustment_recovers_a_perturbed_scene():
    """Spec trap 4: this fails if the optimizer is given T_wc instead of T_cw."""
    scene = make_scene(num_points=150)
    frames = np.arange(0, 90, 15)
    problem = make_problem(scene, frames, pose_noise=0.02, point_noise=0.05)
    result = bundle_adjust(CAMERA, problem, max_iterations=30, tolerance=1e-12)
    np.testing.assert_allclose(result.poses_cw, scene.trajectory.poses_cw[frames], atol=1e-6)
    np.testing.assert_allclose(result.points_w, scene.points_w, atol=1e-6)
    assert result.final_cost < 1e-6 < result.initial_cost


def test_bundle_adjustment_needs_the_right_pose_direction():
    scene = make_scene(num_points=150)
    frames = np.arange(0, 90, 15)
    problem = make_problem(scene, frames, pose_noise=0.0, point_noise=0.0)
    inverted = BundleProblem(**{**vars(problem), "poses_cw": invert_pose(problem.poses_cw)})
    assert bundle_adjust(CAMERA, inverted, max_iterations=30).final_cost > 1.0


def test_fixed_cameras_do_not_move_and_input_is_unchanged():
    scene = make_scene(num_points=150, noise_px=1.0)
    problem = make_problem(scene, np.arange(0, 90, 15), pose_noise=0.02, point_noise=0.05)
    before = problem.poses_cw.copy()
    result = bundle_adjust(CAMERA, problem)
    np.testing.assert_array_equal(result.poses_cw[:2], before[:2])
    np.testing.assert_array_equal(problem.poses_cw, before)


@pytest.mark.parametrize("outliers", [0.0, 0.05])
def test_our_solver_reaches_the_same_cost_as_scipy(outliers):
    scene = make_scene(num_points=60, noise_px=1.0, outlier_ratio=outliers)
    problem = make_problem(scene, np.arange(0, 90, 18), pose_noise=0.01, point_noise=0.02)
    ours = bundle_adjust(CAMERA, problem, max_iterations=60, tolerance=1e-10)
    reference = bundle_adjust_scipy(CAMERA, problem, max_iterations=60)
    assert ours.final_cost == pytest.approx(reference.final_cost, rel=0.01)


def test_update_pose_moves_in_the_camera_frame():
    T_cw = update_pose(np.eye(4), np.array([0, 0, np.pi / 2, 1.0, 0, 0]))
    np.testing.assert_allclose(T_cw[:3, 3], [1, 0, 0])
    np.testing.assert_allclose(
        T_cw[:3, :3], Rotation.from_euler("z", 90, degrees=True).as_matrix(), atol=1e-12
    )
