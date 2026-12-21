"""Rigid and similarity transforms.

A pose T_cw is a (4, 4) float64 matrix with X_cam = R_cw * X_world + t_cw.
"""

from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from monocarta.camera import Camera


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
    points_src = np.asarray(points_src, dtype=np.float64)
    points_dst = np.asarray(points_dst, dtype=np.float64)
    if points_src.shape != points_dst.shape or points_src.ndim != 2 or points_src.shape[1] != 3:
        raise ValueError(
            f"both inputs need the same shape (N, 3), got {points_src.shape} and {points_dst.shape}"
        )
    count = len(points_src)
    if count < 3:
        raise ValueError(f"at least 3 points are needed, got {count}")
    _check_spread(points_src, "points_src")
    _check_spread(points_dst, "points_dst")

    # Removing the means separates the translation from the rotation and scale.
    mean_src, mean_dst = points_src.mean(axis=0), points_dst.mean(axis=0)
    centered_src, centered_dst = points_src - mean_src, points_dst - mean_dst
    var_src = np.mean(np.sum(centered_src**2, axis=1))
    # Points are rows, so this product is the mean of dst_i * src_i^T.
    sigma = centered_dst.T @ centered_src / count

    U, singular_values, Vt = np.linalg.svd(sigma)
    # U * V^T alone may be a reflection. Flipping the weakest direction costs least.
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R_dst_src = (U * signs) @ Vt
    scale = float(np.sum(singular_values * signs) / var_src)
    t_dst_src = mean_dst - scale * R_dst_src @ mean_src
    return Sim3(scale, R_dst_src, t_dst_src)


def _check_spread(points: np.ndarray, name: str) -> None:
    """Raise if points (N, 3) are all identical or all on one line."""
    # Singular values measure the spread along the three principal directions.
    centered = points - points.mean(axis=0)
    spread = np.linalg.svd(centered, compute_uv=False)
    # Thresholds are relative to the coordinates, because rounding error is too.
    rounding = 1e-12 * np.linalg.norm(points)
    if spread[0] <= rounding:
        raise ValueError(f"{name} has zero variance: all points are identical")
    if spread[1] <= max(rounding, 1e-6 * spread[0]):
        raise ValueError(f"{name} lies on one line, so the rotation is undetermined")


def triangulate_points(
    T1_cw: np.ndarray, T2_cw: np.ndarray, rays1: np.ndarray, rays2: np.ndarray
) -> np.ndarray:
    """Triangulate matches seen by two cameras with the linear DLT method.

    A point X seen at normalized coordinates (x, y) by a camera with pose rows p1, p2, p3
    satisfies x * (p3 . X) - p1 . X = 0 and y * (p3 . X) - p2 . X = 0. Two views give four
    such equations; the solution is the singular vector with the smallest singular value.

    Args:
        T1_cw, T2_cw: camera poses (4, 4).
        rays1, rays2: normalized image coordinates (N, 2), i.e. ((u - cx) / fx, (v - cy) / fy).

    Returns:
        World points (N, 3). Points at infinity come out as inf or NaN; callers must check.
    """
    equations = np.stack(
        [
            rays1[:, :1] * T1_cw[2] - T1_cw[0],
            rays1[:, 1:] * T1_cw[2] - T1_cw[1],
            rays2[:, :1] * T2_cw[2] - T2_cw[0],
            rays2[:, 1:] * T2_cw[2] - T2_cw[1],
        ],
        axis=1,
    )  # (N, 4, 4)
    homogeneous = np.linalg.svd(equations)[2][:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :3] / homogeneous[:, 3:]


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a rigid pose (4, 4) to points (N, 3)."""
    return points @ pose[:3, :3].T + pose[:3, 3]


def parallax_cosines(
    points_w: np.ndarray, center1_w: np.ndarray, center2_w: np.ndarray
) -> np.ndarray:
    """Cosine of the angle between the viewing rays of two cameras at each point, (N,)."""
    ray1, ray2 = points_w - center1_w, points_w - center2_w
    lengths = np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1)
    return np.sum(ray1 * ray2, axis=1) / np.maximum(lengths, 1e-12)


def skew(vectors: np.ndarray) -> np.ndarray:
    """Cross-product matrices (..., 3, 3), so that skew(a) @ b equals a x b."""
    x, y, z = np.moveaxis(np.asarray(vectors, dtype=np.float64), -1, 0)
    zero = np.zeros_like(x)
    return np.stack(
        [
            np.stack([zero, -z, y], axis=-1),
            np.stack([z, zero, -x], axis=-1),
            np.stack([-y, x, zero], axis=-1),
        ],
        axis=-2,
    )


def essential_matrix(T1_cw: np.ndarray, T2_cw: np.ndarray) -> np.ndarray:
    """E with ray2^T * E * ray1 = 0 for homogeneous normalized rays of the same point."""
    T_21 = T2_cw @ invert_pose(T1_cw)
    return skew(T_21[:3, 3]) @ T_21[:3, :3]


def reprojection_error(
    camera: Camera, T_cw: np.ndarray, points_w: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """Projected minus observed position in pixels, (N, 2). NaN for points behind the camera.

    T_cw is one pose (4, 4), or one pose per point (N, 4, 4).
    """
    points_cam = np.einsum("...ij,...j->...i", T_cw[..., :3, :3], points_w) + T_cw[..., :3, 3]
    return camera.project(points_cam) - pixels


def update_pose(T_cw: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Apply small camera-frame motions (..., 6) = (rotation vector, translation) to T_cw."""
    rotation = Rotation.from_rotvec(step[..., :3]).as_matrix()
    return make_pose(rotation, step[..., 3:]) @ T_cw
