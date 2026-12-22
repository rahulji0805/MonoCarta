import cv2
import numpy as np
import pytest

from monocarta.camera import Camera
from monocarta.features import Features
from monocarta.geometry import transform_points
from monocarta.map import SlamMap, TrackedFrame

pytest.importorskip("torch")

from monocarta.dense import DenseConfig, dense_cloud  # noqa: E402

CAMERA = Camera(fx=200, fy=200, cx=79.5, cy=59.5, width=160, height=120, dist_coeffs=())
DEPTH = 2.0


def photograph_wall(texture: np.ndarray, x: float) -> np.ndarray:
    """A camera at (x, 0, 0) looking along z at a textured wall at z = DEPTH."""
    # The texture has 100 pixels per unit, and its centre is at x = y = 0.
    scale = CAMERA.fx / (100 * DEPTH)
    center = np.array([texture.shape[1] / 2, texture.shape[0] / 2])
    shift = np.array([CAMERA.cx - CAMERA.fx * x / DEPTH, CAMERA.cy]) - scale * center
    A = np.column_stack([scale * np.eye(2), shift])
    return cv2.warpAffine(texture, A, (CAMERA.width, CAMERA.height))


def make_map(texture: np.ndarray) -> SlamMap:
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-0.5, 0.5, (80, 2)), rng.uniform(1.8, 2.2, 80)])
    slam_map, ids = SlamMap(), None
    for index, x in enumerate(np.linspace(-0.4, 0.4, 6)):
        T_cw = np.eye(4)
        T_cw[0, 3] = -x
        in_camera = transform_points(T_cw, points)
        pixels = in_camera[:, :2] / in_camera[:, 2:] * CAMERA.fx + [CAMERA.cx, CAMERA.cy]
        features = Features(
            pixels, pixels, np.zeros((80, 32), np.uint8), np.ones(80), np.zeros((80, 3)), True
        )
        frame = TrackedFrame(index, float(index), features, np.full(80, -1), T_cw)
        keyframe = slam_map.add_keyframe(frame, photograph_wall(texture, x))
        if ids is None:
            ids = slam_map.add_points(points, keyframe, np.arange(80))
        keyframe.point_ids[:] = ids
    return slam_map


def test_textured_wall_is_reconstructed_with_its_colors():
    noise = np.random.default_rng(1).integers(0, 255, (400, 400), np.uint8)
    texture = np.zeros((400, 400, 3), np.uint8)
    texture[:, :, 2] = cv2.GaussianBlur(noise, (0, 0), 1.5)  # red, in BGR
    # In these small images a pixel covers 1 cm of the wall, so the cubes must be larger.
    config = DenseConfig(voxel_size=0.01)
    points, colors = dense_cloud(CAMERA, make_map(texture), config)
    # Every 10 cm square of the part that all cameras see is covered.
    squares = np.floor(points[:, :2] / 0.1).astype(int)
    seen = {(i, j) for i in range(-4, 4) for j in range(-4, 4)}
    assert seen <= set(map(tuple, squares.tolist()))
    assert np.median(np.abs(points[:, 2] - DEPTH)) < 0.02
    assert np.percentile(np.abs(points[:, 2] - DEPTH), 95) < 0.05
    assert colors[:, 0].mean() > 50 and colors[:, 2].max() < 10


def test_plain_wall_stays_empty():
    points, _ = dense_cloud(CAMERA, make_map(np.full((400, 400, 3), 128, np.uint8)))
    assert len(points) == 0
