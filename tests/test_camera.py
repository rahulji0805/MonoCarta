from pathlib import Path

import cv2
import numpy as np

from monocarta.camera import Camera
from monocarta.config import load_config

FR1_CONFIG = Path(__file__).parents[1] / "configs" / "tum_fr1_xyz.yaml"


def test_project_known_point():
    camera = Camera(fx=100, fy=200, cx=50, cy=60, width=100, height=120)
    np.testing.assert_allclose(camera.project([[1.0, -1.0, 2.0]]), [[100.0, -40.0]])


def test_points_behind_camera_give_nan():
    camera = Camera(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
    assert np.all(np.isnan(camera.project([[1.0, 1.0, -2.0], [1.0, 1.0, 0.0]])))


def test_undistort_inverts_freiburg1_distortion_over_the_whole_image():
    camera = Camera(**load_config(FR1_CONFIG)["camera"])
    # Project through the independent OpenCV forward model, then undo the distortion.
    u, v = np.meshgrid(np.linspace(0, 639, 30), np.linspace(0, 479, 30))
    ideal = np.column_stack([u.ravel(), v.ravel()])
    rays = np.column_stack(
        [(ideal[:, 0] - camera.cx) / camera.fx, (ideal[:, 1] - camera.cy) / camera.fy, np.ones(900)]
    )
    zero = np.zeros(3)
    distorted, _ = cv2.projectPoints(rays, zero, zero, camera.K, np.array(camera.dist_coeffs))
    distorted = distorted.reshape(-1, 2)
    assert np.abs(distorted - ideal).max() > 5  # the lens effect is not negligible
    np.testing.assert_allclose(camera.undistort_points(distorted), ideal, atol=1e-3)


def test_undistort_without_distortion_or_points():
    camera = Camera(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
    np.testing.assert_array_equal(camera.undistort_points([[3.0, 4.0]]), [[3.0, 4.0]])
    assert camera.undistort_points(np.empty((0, 2))).shape == (0, 2)
