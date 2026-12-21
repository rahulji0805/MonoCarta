import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from monocarta.calibration import calibrate, find_board, select_diverse_views

K = np.array([[610.0, 0, 330], [0, 605.0, 236], [0, 0, 1]])
CORNERS = (9, 6)


def render_board(rotation_deg, translation) -> np.ndarray:
    """Exact perspective view of a chessboard with unit squares, corner (0, 0) at the origin."""
    scale = 40
    squares = np.indices((CORNERS[1] + 1, CORNERS[0] + 1)).sum(axis=0) % 2 * 255
    board = np.kron(squares, np.ones((scale, scale))).astype(np.uint8)
    board = cv2.copyMakeBorder(board, scale, scale, scale, scale, cv2.BORDER_CONSTANT, value=255)
    # Texture pixel -> board coordinate, with pixel centres at half positions.
    offset = 0.5 / scale - 2
    to_board = np.array([[1 / scale, 0, offset], [0, 1 / scale, offset], [0, 0, 1]])
    R = Rotation.from_euler("xyz", rotation_deg, degrees=True).as_matrix()
    H = K @ np.column_stack([R[:, 0], R[:, 1], translation]) @ to_board
    view = cv2.warpPerspective(board, H, (640, 480), flags=cv2.INTER_AREA, borderValue=128)
    return cv2.cvtColor(cv2.GaussianBlur(view, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def test_calibration_recovers_known_intrinsics():
    rng = np.random.default_rng(0)
    views = []
    for _ in range(20):
        shift = [-4 + rng.uniform(-1.5, 1.5), -2.5 + rng.uniform(-1, 1), rng.uniform(11, 15)]
        corners = find_board(render_board(rng.uniform(-30, 30, 3), shift), CORNERS)
        if corners is not None:
            views.append(corners)
    result = calibrate(select_diverse_views(views), CORNERS, 640, 480)
    assert result.rms_error < 0.3
    assert result.camera.fx == pytest.approx(610, rel=0.01)
    assert result.camera.fy == pytest.approx(605, rel=0.01)
    assert result.camera.cx == pytest.approx(330, abs=5)
    assert result.camera.cy == pytest.approx(236, abs=5)


def test_similar_views_are_dropped_and_too_few_raise():
    view = np.random.default_rng(0).uniform(0, 400, (54, 2))
    kept = select_diverse_views([view, view + 1, view + 60])
    assert len(kept) == 2
    with pytest.raises(ValueError, match="at least 8"):
        calibrate(kept, CORNERS, 640, 480)
