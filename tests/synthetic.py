"""Synthetic scene with exact ground truth: random 3D points seen from a known camera path."""

from dataclasses import dataclass

import numpy as np

from monocarta.camera import Camera
from monocarta.evaluate import Trajectory
from monocarta.features import Features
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
    flat_z: float | None = None,
) -> SyntheticScene:
    """Project random points around the origin into every frame.

    noise_px is the standard deviation of Gaussian pixel noise. outlier_ratio is the chance
    that a visible observation is replaced by a uniformly random pixel. flat_z puts all points
    on the plane z = flat_z.
    """
    rng = np.random.default_rng(seed)
    points_w = rng.uniform(-1.0, 1.0, size=(num_points, 3))
    if flat_z is not None:
        points_w[:, 2] = flat_z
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


class SyntheticExtractor:
    """Stands in for ORB: every visible scene point becomes a keypoint.

    Each point has its own random 256-bit descriptor, of which every view flips a few bits.
    Pass `image_of(m)` instead of a real image; frames in `blank` have no keypoints at all.
    """

    def __init__(self, scene: SyntheticScene, blank: range = range(0), seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.scene = scene
        self.blank = blank
        num_points = len(scene.points_w)
        self.descriptors = rng.integers(0, 256, (num_points, 32), dtype=np.uint8)
        self.rng = rng

    def extract(self, image: np.ndarray) -> Features:
        frame = int(image[0, 0, 0]) + 256 * int(image[0, 0, 1])
        seen = np.flatnonzero(self.scene.visible[frame]) if frame not in self.blank else []
        count = len(seen)
        descriptors = self.descriptors[np.asarray(seen, int)].copy()
        rows = np.arange(count)
        for _ in range(10):
            bits = (1 << self.rng.integers(0, 8, count)).astype(np.uint8)
            descriptors[rows, self.rng.integers(0, 32, count)] ^= bits
        pixels = self.scene.pixels[frame][np.asarray(seen, int)]
        colors = np.full((count, 3), 128, np.uint8)
        return Features(pixels, pixels, descriptors, np.ones(count), colors, has_scale=False)


def image_of(frame: int) -> np.ndarray:
    """A black image that carries its frame number, read back by SyntheticExtractor."""
    image = np.zeros((CAMERA.height, CAMERA.width, 3), np.uint8)
    image[0, 0, :2] = frame % 256, frame // 256
    return image


def make_ring_scene(num_frames: int = 420, noise_px: float = 0.7, seed: int = 0) -> SyntheticScene:
    """A camera on a circle looks outwards at the walls and turns a bit more than once."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, 4000)
    distances = rng.uniform(4.0, 7.0, 4000)
    points_w = np.column_stack(
        [distances * np.sin(angles), rng.uniform(-2.5, 2.5, 4000), distances * np.cos(angles)]
    )
    turn = np.linspace(0, 2 * np.pi * 1.12, num_frames)
    outwards = np.column_stack([np.sin(turn), 0 * turn, np.cos(turn)])
    centers_w = 1.5 * outwards
    R_cw = np.stack([look_at_rotation(c, c + d) for c, d in zip(centers_w, outwards, strict=True)])
    trajectory = Trajectory(
        np.arange(num_frames) / 30.0,
        make_pose(R_cw, -np.einsum("mij,mj->mi", R_cw, centers_w)),
    )
    points_cam = np.einsum("mij,nj->mni", R_cw, points_w) + trajectory.poses_cw[:, None, :3, 3]
    pixels = CAMERA.project(points_cam.reshape(-1, 3)).reshape(num_frames, -1, 2)
    visible = np.all((pixels >= 0) & (pixels < [CAMERA.width, CAMERA.height]), axis=2)
    pixels = pixels + rng.normal(0, noise_px, pixels.shape)
    pixels[~visible] = np.nan
    return SyntheticScene(CAMERA, points_w, trajectory, pixels, visible, np.zeros_like(visible))
