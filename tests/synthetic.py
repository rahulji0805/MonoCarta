"""Synthetic scene with exact ground truth: random 3D points seen from a known camera path."""

from dataclasses import dataclass

import numpy as np

from monocarta.camera import Camera
from monocarta.evaluate import Trajectory
from monocarta.geometry import make_pose

CAMERA = Camera(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


@dataclass(frozen=True)
class SyntheticScene:
    """M frames observing N points. Pixels are undistorted."""

    camera: Camera
    points_w: np.ndarray  # (N, 3)
    trajectory: Trajectory  # M poses
    pixels: np.ndarray  # (M, N, 2), NaN where not visible
    visible: np.ndarray  # (M, N) bool
    is_outlier: np.ndarray  # (M, N) bool, True where the pixel is deliberately wrong


def look_at_rotation(center_w: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    """R_cw of a camera at center_w looking at target_w; z forward, x right, y down."""
    z_axis = target_w - center_w
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_down = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(world_down, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    # Rows are the camera axes in world coordinates, so R_cw maps world to camera.
    return np.stack([x_axis, y_axis, z_axis])


def make_trajectory(num_frames: int = 90, fps: float = 30.0) -> Trajectory:
    """Smooth, non-planar path moving sideways in front of the origin."""
    phase = np.linspace(0.0, 1.0, num_frames)
    centers_w = np.column_stack(
        [
            2.0 * phase - 1.0,
            0.3 * np.sin(2 * np.pi * phase),
            -4.0 + 0.5 * np.cos(3 * np.pi * phase),
        ]
    )
    R_cw = np.stack([look_at_rotation(center, np.zeros(3)) for center in centers_w])
    t_cw = -np.einsum("mij,mj->mi", R_cw, centers_w)
    return Trajectory(np.arange(num_frames) / fps, make_pose(R_cw, t_cw))


def make_scene(
    num_points: int = 300,
    num_frames: int = 90,
    noise_px: float = 0.0,
    outlier_ratio: float = 0.0,
    seed: int = 0,
) -> SyntheticScene:
    """Project random points around the origin into every frame.

    noise_px is the standard deviation of Gaussian pixel noise. outlier_ratio is the chance
    that a visible observation is replaced by a uniformly random pixel.
    """
    rng = np.random.default_rng(seed)
    points_w = rng.uniform(-1.0, 1.0, size=(num_points, 3))
    trajectory = make_trajectory(num_frames)

    R_cw = trajectory.poses_cw[:, :3, :3]
    t_cw = trajectory.poses_cw[:, :3, 3]
    points_cam = np.einsum("mij,nj->mni", R_cw, points_w) + t_cw[:, None, :]
    pixels = CAMERA.project(points_cam.reshape(-1, 3)).reshape(num_frames, num_points, 2)

    image_size = np.array([CAMERA.width, CAMERA.height])
    visible = np.all((pixels >= 0) & (pixels < image_size), axis=2)
    pixels = pixels + rng.normal(0.0, noise_px, size=pixels.shape)
    is_outlier = visible & (rng.random(visible.shape) < outlier_ratio)
    random_pixels = rng.uniform(0.0, 1.0, size=pixels.shape) * image_size
    pixels = np.where(is_outlier[..., None], random_pixels, pixels)
    pixels[~visible] = np.nan
    return SyntheticScene(CAMERA, points_w, trajectory, pixels, visible, is_outlier)
