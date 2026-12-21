import numpy as np
from scipy.spatial.transform import Rotation

from monocarta.camera import Camera
from monocarta.geometry import (
    Sim3,
    apply_sim3,
    essential_matrix,
    invert_pose,
    make_pose,
    parallax_cosines,
    quaternions_to_rotations,
    reprojection_error,
    rotation_angles,
    rotations_to_quaternions,
    triangulate_points,
)
from synthetic import make_scene

ROT_Z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_invert_pose_known_value():
    # Camera centre by hand: C = -R_cw^T t_cw = -(2, -1, 3) = (-2, 1, -3).
    T_wc = invert_pose(make_pose(ROT_Z_90, [1.0, 2.0, 3.0]))
    np.testing.assert_allclose(T_wc[:3, 3], [-2.0, 1.0, -3.0])
    np.testing.assert_allclose(T_wc[:3, :3], ROT_Z_90.T)


def test_invert_pose_on_a_batch():
    rng = np.random.default_rng(0)
    poses = make_pose(Rotation.random(20, rng=rng).as_matrix(), rng.normal(size=(20, 3)))
    np.testing.assert_allclose(invert_pose(poses), np.linalg.inv(poses), atol=1e-12)


def test_quaternion_order_is_xyzw():
    half = np.sqrt(0.5)
    # 90 degrees about z: only qz and qw are non-zero, and qw is the last entry.
    np.testing.assert_allclose(
        quaternions_to_rotations([[0, 0, half, half]])[0], ROT_Z_90, atol=1e-15
    )
    # The identity distinguishes the two orders: read as wxyz it would be a 180 degree turn.
    np.testing.assert_allclose(quaternions_to_rotations([[0, 0, 0, 1.0]])[0], np.eye(3))
    x_quarter = rotations_to_quaternions([[[1, 0, 0], [0, 0, -1], [0, 1, 0]]])[0]
    np.testing.assert_allclose(x_quarter * np.sign(x_quarter[3]), [half, 0, 0, half], atol=1e-15)


def test_q_and_minus_q_are_the_same_rotation():
    q = Rotation.random(10, rng=np.random.default_rng(1)).as_quat()
    np.testing.assert_allclose(
        quaternions_to_rotations(q), quaternions_to_rotations(-q), atol=1e-12
    )


def test_quaternion_round_trip_compares_rotations():
    R = Rotation.random(50, rng=np.random.default_rng(2)).as_matrix()
    R_back = quaternions_to_rotations(rotations_to_quaternions(R))
    np.testing.assert_allclose(R_back, R, atol=1e-12)


def test_rotation_angles():
    np.testing.assert_allclose(rotation_angles(np.stack([np.eye(3), ROT_Z_90])), [0.0, np.pi / 2])


def test_apply_sim3_scales_then_rotates_then_translates():
    sim3 = Sim3(2.0, ROT_Z_90, np.array([10.0, 0.0, 0.0]))
    np.testing.assert_allclose(apply_sim3(sim3, np.array([[1.0, 0.0, 5.0]])), [[10.0, 2.0, 10.0]])


# --- Two views ---


def two_views():
    scene = make_scene(num_points=200, num_frames=30)
    T1, T2 = scene.trajectory.poses_cw[[0, 25]]
    both = scene.visible[0] & scene.visible[25]
    rays = [scene.camera.rays(scene.pixels[m][both]) for m in (0, 25)]
    return scene.points_w[both], T1, T2, *rays


def test_triangulate_points_recovers_the_scene():
    points, T1, T2, rays1, rays2 = two_views()
    np.testing.assert_allclose(triangulate_points(T1, T2, rays1, rays2), points, atol=1e-9)


def test_triangulated_point_with_zero_parallax_is_not_silently_valid():
    """Same camera twice: depth is undefined, and callers rely on the parallax check."""
    points, T1, _, rays1, _ = two_views()
    center = invert_pose(T1)[:3, 3]
    np.testing.assert_allclose(parallax_cosines(points, center, center), 1.0)


def test_essential_matrix_constraint():
    _, T1, T2, rays1, rays2 = two_views()
    E = essential_matrix(T1, T2)
    ones = np.ones((len(rays1), 1))
    residual = np.sum(np.hstack([rays2, ones]) @ E * np.hstack([rays1, ones]), axis=1)
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)


def test_reprojection_error_direction_and_nan_behind_camera():
    camera = Camera(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
    points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
    errors = reprojection_error(camera, np.eye(4), points, np.array([[49.0, 53.0], [50.0, 50.0]]))
    np.testing.assert_allclose(errors[0], [1.0, -3.0])  # projected minus observed
    assert np.all(np.isnan(errors[1]))
