import numpy as np

from monocarta.geometry import invert_pose
from synthetic import make_scene


def test_clean_scene_matches_hand_written_projection():
    scene = make_scene(num_points=50, num_frames=5)
    frame, point = np.argwhere(scene.visible)[7]
    T_cw = scene.trajectory.poses_cw[frame]
    x, y, z = T_cw[:3, :3] @ scene.points_w[point] + T_cw[:3, 3]
    expected = [500 * x / z + 320, 500 * y / z + 240]
    np.testing.assert_allclose(scene.pixels[frame, point], expected, atol=1e-9)


def test_camera_looks_at_the_scene():
    scene = make_scene()
    assert scene.visible.mean() > 0.9
    # The origin must land on the principal point in every frame, in front of the camera.
    origin_cam = scene.trajectory.poses_cw[:, :3, 3]
    assert np.all(origin_cam[:, 2] > 0)
    np.testing.assert_allclose(origin_cam[:, :2], 0.0, atol=1e-12)


def test_poses_are_rigid():
    poses = make_scene().trajectory.poses_cw
    np.testing.assert_allclose(
        poses @ invert_pose(poses), np.tile(np.eye(4), (90, 1, 1)), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1.0)


def test_noise_and_outliers_have_the_requested_size():
    clean = make_scene()
    noisy = make_scene(noise_px=1.5, outlier_ratio=0.2)
    inlier = noisy.visible & ~noisy.is_outlier
    assert abs(np.std((noisy.pixels - clean.pixels)[inlier]) - 1.5) < 0.05
    assert abs(noisy.is_outlier.sum() / noisy.visible.sum() - 0.2) < 0.02


def test_same_seed_gives_same_scene():
    a, b = make_scene(noise_px=1.0, seed=3), make_scene(noise_px=1.0, seed=3)
    np.testing.assert_array_equal(a.pixels, b.pixels)
    assert not np.array_equal(a.points_w, make_scene(seed=4).points_w)
