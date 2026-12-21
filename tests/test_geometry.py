import numpy as np
from scipy.spatial.transform import Rotation

from monocarta.geometry import (
    Sim3,
    apply_sim3,
    invert_pose,
    make_pose,
    quaternions_to_rotations,
    rotation_angles,
    rotations_to_quaternions,
)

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
