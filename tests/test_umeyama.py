"""Tests for umeyama_sim3, which the project author writes by hand ([ME] in the spec)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from monocarta.geometry import Sim3, apply_sim3, umeyama_sim3

pytestmark = pytest.mark.me


def random_points(count: int = 40, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(count, 3)) * [1.0, 2.0, 0.5]


def assert_sim3_close(actual: Sim3, expected: Sim3, atol: float = 1e-9) -> None:
    np.testing.assert_allclose(actual.scale, expected.scale, atol=atol)
    np.testing.assert_allclose(actual.R_dst_src, expected.R_dst_src, atol=atol)
    np.testing.assert_allclose(actual.t_dst_src, expected.t_dst_src, atol=atol)


def squared_error(sim3: Sim3, src: np.ndarray, dst: np.ndarray) -> float:
    return float(np.sum((dst - apply_sim3(sim3, src)) ** 2))


def test_identity():
    points = random_points()
    assert_sim3_close(umeyama_sim3(points, points), Sim3(1.0, np.eye(3), np.zeros(3)))


def test_90_degree_rotation_and_scale_2():
    """Spec trap 3: trace(R @ Sigma) instead of trace(R.T @ Sigma) fails here."""
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    expected = Sim3(2.0, R, np.array([1.0, -2.0, 3.0]))
    src = random_points()
    assert_sim3_close(umeyama_sim3(src, apply_sim3(expected, src)), expected)


@pytest.mark.parametrize("seed", range(5))
def test_random_transforms(seed):
    rng = np.random.default_rng(seed)
    expected = Sim3(rng.uniform(0.1, 10), Rotation.random(rng=rng).as_matrix(), rng.normal(size=3))
    src = random_points(seed=seed + 100)
    assert_sim3_close(umeyama_sim3(src, apply_sim3(expected, src)), expected)


def test_three_points_are_enough():
    src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    R = Rotation.from_euler("xyz", [20, -50, 130], degrees=True).as_matrix()
    expected = Sim3(0.3, R, np.array([5.0, 6.0, 7.0]))
    assert_sim3_close(umeyama_sim3(src, apply_sim3(expected, src)), expected)


@pytest.mark.parametrize("seed", range(5))
def test_points_in_one_plane(seed):
    """A camera moved over a flat desk gives this. It is valid input, not degenerate."""
    rng = np.random.default_rng(seed)
    src = random_points(seed=seed) * [1.0, 1.0, 0.0]
    expected = Sim3(1.7, Rotation.random(rng=rng).as_matrix(), rng.normal(size=3))
    assert_sim3_close(umeyama_sim3(src, apply_sim3(expected, src)), expected)


def test_nearly_straight_path_is_accepted():
    """1 m forward with 1 cm of side motion still determines the rotation."""
    s = np.linspace(0, 1, 50)
    src = np.column_stack([s, 0.01 * np.sin(6 * s), 0.01 * np.cos(9 * s)])
    R = Rotation.from_euler("xyz", [70, 10, -40], degrees=True).as_matrix()
    expected = Sim3(3.0, R, np.array([0.0, 1.0, 0.0]))
    assert_sim3_close(umeyama_sim3(src, apply_sim3(expected, src)), expected, atol=1e-7)


def test_mirrored_points_still_give_a_proper_rotation():
    src = random_points()
    dst = src * [1.0, 1.0, -1.0]
    result = umeyama_sim3(src, dst)
    np.testing.assert_allclose(result.R_dst_src @ result.R_dst_src.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(result.R_dst_src) == pytest.approx(1.0)


@pytest.mark.parametrize("mirror", [1.0, -1.0], ids=["noisy", "mirrored"])
def test_result_is_the_least_squares_minimum(mirror):
    """Any small change to scale, rotation or translation must not reduce the error."""
    rng = np.random.default_rng(7)
    src = random_points()
    truth = Sim3(1.5, Rotation.random(rng=rng).as_matrix(), np.array([1.0, 2.0, 3.0]))
    dst = apply_sim3(truth, src * [1.0, 1.0, mirror]) + rng.normal(0, 0.05, size=src.shape)
    best = umeyama_sim3(src, dst)
    best_error = squared_error(best, src, dst)
    for _ in range(200):
        step = rng.normal(0, 1e-3, size=7)
        nearby = Sim3(
            best.scale + step[0],
            Rotation.from_rotvec(step[1:4]).as_matrix() @ best.R_dst_src,
            best.t_dst_src + step[4:7],
        )
        assert squared_error(nearby, src, dst) >= best_error


def test_inputs_are_not_modified():
    src, dst = random_points(), random_points(seed=1)
    src_copy, dst_copy = src.copy(), dst.copy()
    umeyama_sim3(src, dst)
    np.testing.assert_array_equal(src, src_copy)
    np.testing.assert_array_equal(dst, dst_copy)


@pytest.mark.parametrize("shape_src, shape_dst", [((5, 3), (4, 3)), ((5, 2), (5, 2)), ((3,), (3,))])
def test_wrong_shape_raises(shape_src, shape_dst):
    with pytest.raises(ValueError, match="shape"):
        umeyama_sim3(np.ones(shape_src), np.ones(shape_dst))


@pytest.mark.parametrize("count", [0, 1, 2])
def test_fewer_than_three_points_raises(count):
    points = random_points()[:count]
    with pytest.raises(ValueError, match="3 points"):
        umeyama_sim3(points, points)


@pytest.mark.parametrize("swap", [False, True], ids=["src", "dst"])
def test_zero_variance_raises(swap):
    # 0.1 is not exact in binary, so the computed variance may be tiny instead of zero.
    pair = (np.full((10, 3), 0.1), random_points(10))
    with pytest.raises(ValueError, match="variance"):
        umeyama_sim3(*(pair[::-1] if swap else pair))


@pytest.mark.parametrize("swap", [False, True], ids=["src", "dst"])
@pytest.mark.parametrize("size", [1e-3, 1.0, 1e3])
def test_points_on_one_line_raise(size, swap):
    """The check must not depend on units, and must survive rounding error."""
    direction = np.array([0.3, -0.7, 0.2])
    line = size * (np.array([1.0, 2.0, 3.0]) + np.linspace(0, 1, 20)[:, None] * direction)
    pair = (line, size * random_points(20))
    with pytest.raises(ValueError, match="line"):
        umeyama_sim3(*(pair[::-1] if swap else pair))
