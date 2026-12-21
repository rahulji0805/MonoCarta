"""Camera calibration from views of a chessboard."""

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from monocarta.camera import Camera


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated camera and how well it explains the detected corners."""

    camera: Camera
    rms_error: float  # pixels
    views_used: int


def find_board(image: np.ndarray, inner_corners: tuple[int, int]) -> np.ndarray | None:
    """Sub-pixel positions of the inner chessboard corners, (N, 2), or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, inner_corners, None)
    return corners.reshape(-1, 2) if found else None


def select_diverse_views(views: Iterable[np.ndarray], min_shift_px: float = 25) -> list[np.ndarray]:
    """Drop views (N, 2) in which the board barely moved since the last kept one.

    A video has hundreds of nearly identical views. They slow the solver down and give the
    camera's most common position too much weight.
    """
    kept: list[np.ndarray] = []
    for corners in views:
        if not kept or np.mean(np.linalg.norm(corners - kept[-1], axis=1)) > min_shift_px:
            kept.append(corners)
    return kept


def calibrate(
    views: list[np.ndarray], inner_corners: tuple[int, int], width: int, height: int
) -> CalibrationResult:
    """Estimate intrinsics and distortion from corner views (N, 2) in pixels.

    The square size does not matter: it only scales the board positions.
    """
    if len(views) < 8:
        raise ValueError(f"only {len(views)} different board views; at least 8 are needed")
    columns, rows = inner_corners
    board = np.zeros((rows * columns, 3), np.float32)
    board[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    corners = [v.astype(np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, distortion, _, _ = cv2.calibrateCamera(
        [board] * len(views), corners, (width, height), None, None
    )
    camera = Camera(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        width=width,
        height=height,
        dist_coeffs=tuple(float(d) for d in distortion.ravel()[:5]),
    )
    return CalibrationResult(camera, float(rms), len(views))
