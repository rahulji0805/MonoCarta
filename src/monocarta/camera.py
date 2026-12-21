"""Pinhole camera model with OpenCV lens distortion."""

from dataclasses import dataclass

import cv2
import numpy as np

# OpenCV's default (5 iterations) leaves visible error near the image corners
# for strongly distorted lenses such as TUM freiburg1.
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


@dataclass(frozen=True)
class Camera:
    """Intrinsics in pixels, and distortion in OpenCV order (k1, k2, p1, p2, k3)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist_coeffs: tuple[float, ...] = ()

    @property
    def K(self) -> np.ndarray:
        """Intrinsic matrix, shape (3, 3)."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Project camera-frame points (N, 3) to undistorted pixels (N, 2).

        Points on or behind the image plane have no projection and give NaN.
        Distortion is not applied: all pixels are undistorted at frame creation.
        """
        points_cam = np.asarray(points_cam, dtype=np.float64)
        depth = points_cam[:, 2]
        safe_depth = np.where(depth > 0, depth, np.nan)
        u = self.fx * points_cam[:, 0] / safe_depth + self.cx
        v = self.fy * points_cam[:, 1] / safe_depth + self.cy
        return np.column_stack([u, v])

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Normalized coordinates (N, 2) of undistorted pixels (N, 2): the point at depth 1."""
        return (pixels - [self.cx, self.cy]) / [self.fx, self.fy]

    def contains(self, pixels: np.ndarray) -> np.ndarray:
        """Whether each pixel (N, 2) lies inside the image, (N,) bool. NaN counts as outside."""
        return np.all((pixels >= 0) & (pixels < [self.width, self.height]), axis=1)

    def undistort_points(self, pixels: np.ndarray) -> np.ndarray:
        """Map raw pixels (N, 2) to where an ideal pinhole camera would see them, (N, 2)."""
        pixels = np.asarray(pixels, dtype=np.float64)
        if len(pixels) == 0 or not any(self.dist_coeffs):
            return pixels.copy()
        undistorted = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2),
            self.K,
            np.array(self.dist_coeffs),
            P=self.K,  # without P the result is in normalized coordinates, not pixels
            criteria=_UNDISTORT_CRITERIA,
        )
        return undistorted.reshape(-1, 2)
