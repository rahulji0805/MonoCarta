"""Rigid and similarity transforms.

A pose T_cw is a (4, 4) float64 matrix with X_cam = R_cw * X_world + t_cw.
"""

from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation


class Sim3(NamedTuple):
    """Similarity transform: X_dst = scale * R_dst_src @ X_src + t_dst_src."""

    scale: float
    R_dst_src: np.ndarray  # (3, 3)
    t_dst_src: np.ndarray  # (3,)


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Stack rotations (..., 3, 3) and translations (..., 3) into poses (..., 4, 4).

    The result has the same direction as the inputs: R_cw and t_cw give T_cw.
    """
    R = np.asarray(R, dtype=np.float64)
    pose = np.zeros((*R.shape[:-2], 4, 4))
    pose[..., :3, :3] = R
    pose[..., :3, 3] = t
    pose[..., 3, 3] = 1.0
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """Invert rigid poses (..., 4, 4), turning T_cw into T_wc and back.

    Uses R^T instead of a general inverse, so the result is exactly rigid.
    """
    R_inv = np.swapaxes(pose[..., :3, :3], -1, -2)
    t_inv = -(R_inv @ pose[..., :3, 3:4])[..., 0]
    return make_pose(R_inv, t_inv)


def quaternions_to_rotations(quaternions_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternions (N, 4) in x, y, z, w order to rotation matrices (N, 3, 3)."""
    return Rotation.from_quat(quaternions_xyzw).as_matrix()


def rotations_to_quaternions(rotations: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (N, 3, 3) to unit quaternions (N, 4) in x, y, z, w order."""
    return Rotation.from_matrix(rotations).as_quat()


def rotation_angles(rotations: np.ndarray) -> np.ndarray:
    """Return the rotation angle in radians of each matrix (N, 3, 3), shape (N,)."""
    return Rotation.from_matrix(rotations).magnitude()


def apply_sim3(sim3: Sim3, points_src: np.ndarray) -> np.ndarray:
    """Transform points (N, 3) from the src frame to the dst frame, (N, 3)."""
    return sim3.scale * points_src @ sim3.R_dst_src.T + sim3.t_dst_src


def umeyama_sim3(points_src: np.ndarray, points_dst: np.ndarray) -> Sim3:
    """Find the similarity transform that best maps points_src onto points_dst.

    Minimizes sum_i || points_dst[i] - (scale * R_dst_src @ points_src[i] + t_dst_src) ||^2
    in closed form. R_dst_src must be a proper rotation (determinant +1), even when a
    reflection would fit better. Points in one plane are valid input.

    Reference: S. Umeyama, "Least-squares estimation of transformation parameters between
    two point patterns", IEEE TPAMI 13(4), 1991. Conventions: spec section 4, trap 3.

    Args:
        points_src: (N, 3) points in the src frame.
        points_dst: (N, 3) points in the dst frame; row i corresponds to points_src[i].

    Raises:
        ValueError: if the shapes differ or are not (N, 3); if there are fewer than
            3 points; if either set has zero variance (all points identical); or if either
            set lies on one line, which leaves the rotation about that line undetermined.
            The message must contain "shape", "3 points", "variance" or "line" respectively.
    """
    raise NotImplementedError("[ME] umeyama_sim3 is written by the project author")
