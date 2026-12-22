"""Nonlinear refinement of poses and points by minimizing reprojection error.

Method: Triggs et al., "Bundle Adjustment - A Modern Synthesis", 2000.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.optimize
import scipy.sparse

from monocarta.camera import Camera
from monocarta.geometry import make_pose, reprojection_error, skew, transform_points, update_pose

# 95% quantile of a chi-square variable with 2 degrees of freedom: a correct match exceeds
# this squared error (in units of its own sigma) only one time in twenty.
CHI2_2D = 5.991
HUBER_DELTA = np.sqrt(CHI2_2D)
_BEHIND_CAMERA_ERROR = 1e3  # pixels; a finite penalty keeps the cost comparable
_MIN_POSE_POINTS = 4  # a pose has 6 unknowns, and 3 points leave no redundancy


def reprojection_jacobians(
    camera: Camera, T_cw: np.ndarray, points_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of `reprojection_error`.

    The pose moves as in `update_pose`: X_cam' = exp(omega) * X_cam + rho, so
    dX_cam/d(omega, rho) = [-skew(X_cam) | I]. A point moves in world coordinates, so
    dX_cam/dX_w = R_cw. The projection u = fx * x / z + cx has the derivative
    [fx / z, 0, -fx * x / z^2], and v likewise. The chain rule gives both results.

    Args:
        T_cw: one pose per point, (N, 4, 4).
        points_w: (N, 3).

    Returns:
        d(error)/d(pose step) with shape (N, 2, 6), d(error)/d(point) with shape (N, 2, 3).
    """
    R_cw = T_cw[:, :3, :3]
    points_cam = np.einsum("nij,nj->ni", R_cw, points_w) + T_cw[:, :3, 3]
    x, y, z = points_cam.T
    d_projection = np.zeros((len(points_w), 2, 3))
    d_projection[:, 0, 0] = camera.fx / z
    d_projection[:, 0, 2] = -camera.fx * x / z**2
    d_projection[:, 1, 1] = camera.fy / z
    d_projection[:, 1, 2] = -camera.fy * y / z**2
    d_pose = np.concatenate([-d_projection @ skew(points_cam), d_projection], axis=2)
    return d_pose, d_projection @ R_cw


def solve_pnp(
    camera: Camera,
    points_w: np.ndarray,
    pixels: np.ndarray,
    sizes: np.ndarray,
    max_error_px: float,
    seed: int | list[int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Pose T_cw from (N, 3) points and their (N, 2) pixels, some of them wrong.

    Returns the refined pose and the (N,) inlier mask, or None if RANSAC finds nothing.
    """
    if len(points_w) < 6:
        return None
    # OpenCV's RANSAC always draws the same positions and ignores cv2.setRNGSeed, so the
    # seed has to act through the order of the matches.
    order = np.random.default_rng(seed).permutation(len(points_w))
    ok, rotation_vector, t_cw, inlier_rows = cv2.solvePnPRansac(
        points_w[order],
        pixels[order],
        camera.K,
        None,
        iterationsCount=200,
        reprojectionError=max_error_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inlier_rows is None or len(inlier_rows) < 6:
        return None
    T_cw = make_pose(cv2.Rodrigues(rotation_vector)[0], t_cw.ravel())
    return refine_pose(camera, T_cw, points_w, pixels, sizes)


def refine_pose(
    camera: Camera,
    T_cw: np.ndarray,
    points_w: np.ndarray,
    pixels: np.ndarray,
    sigmas: np.ndarray,
    rounds: int = 3,
    iterations: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine one pose against fixed points with Huber-weighted Gauss-Newton.

    After each round, observations are re-classified; outliers sit out the next round but
    can return. Returns the pose and the inlier mask (N,).
    """
    inliers = np.ones(len(points_w), bool)
    for _ in range(rounds):
        used = np.flatnonzero(inliers)
        if len(used) < _MIN_POSE_POINTS:
            break
        for _ in range(iterations):
            in_front = transform_points(T_cw, points_w[used])[:, 2] > 1e-6
            active = used[in_front]
            if len(active) < _MIN_POSE_POINTS:  # diverged: the check below rejects the points
                break
            poses = np.broadcast_to(T_cw, (len(active), 4, 4))
            weight = 1.0 / sigmas[active]
            errors = (reprojection_error(camera, poses, points_w[active], pixels[active])) * (
                weight[:, None]
            )
            jacobian, _ = reprojection_jacobians(camera, poses, points_w[active])
            jacobian = jacobian * weight[:, None, None]
            robust = _huber_weights(np.sum(errors**2, axis=1))
            H = np.einsum("nki,n,nkj->ij", jacobian, robust, jacobian)
            g = np.einsum("nki,n,nk->i", jacobian, robust, errors)
            step = -np.linalg.solve(H + 1e-9 * np.trace(H) * np.eye(6), g)
            T_cw = update_pose(T_cw, step)
            if np.linalg.norm(step) < 1e-7:
                break
        inliers = squared_errors(camera, T_cw, points_w, pixels, sigmas) <= CHI2_2D
    return T_cw, inliers


def squared_errors(
    camera: Camera, T_cw: np.ndarray, points_w: np.ndarray, pixels: np.ndarray, sigmas: np.ndarray
) -> np.ndarray:
    """Squared reprojection error in units of sigma, (N,). Infinite behind the camera."""
    errors = reprojection_error(camera, T_cw, points_w, pixels)
    squared = np.sum(errors**2, axis=1) / sigmas**2
    return np.where(np.isnan(squared), np.inf, squared)


@dataclass(frozen=True)
class BundleProblem:
    """C cameras and P points linked by M observations."""

    poses_cw: np.ndarray  # (C, 4, 4)
    is_fixed: np.ndarray  # (C,) bool; at least two cameras must be fixed to hold the scale
    points_w: np.ndarray  # (P, 3)
    camera_index: np.ndarray  # (M,)
    point_index: np.ndarray  # (M,)
    pixels: np.ndarray  # (M, 2)
    sigmas: np.ndarray  # (M,)

    def errors(self, camera: Camera, poses_cw: np.ndarray, points_w: np.ndarray) -> np.ndarray:
        """Reprojection errors in units of sigma, (M, 2)."""
        errors = reprojection_error(
            camera, poses_cw[self.camera_index], points_w[self.point_index], self.pixels
        )
        errors = np.where(np.isnan(errors), _BEHIND_CAMERA_ERROR, errors)
        return errors / self.sigmas[:, None]


@dataclass(frozen=True)
class BundleResult:
    """Refined values, and the robust cost before and after."""

    poses_cw: np.ndarray
    points_w: np.ndarray
    initial_cost: float
    final_cost: float
    iterations: int


def bundle_adjust(
    camera: Camera, problem: BundleProblem, max_iterations: int = 10, tolerance: float = 1e-4
) -> BundleResult:
    """Levenberg-Marquardt with a Schur complement.

    The normal equations have the form [[A, W], [W^T, B]]. B is block diagonal, because no
    observation involves two points, so points can be eliminated cheaply. What remains is a
    small dense system with 6 unknowns per free camera. This is why BA is fast despite its
    thousands of points.
    """
    poses, points = problem.poses_cw.copy(), problem.points_w.copy()
    free_cameras = np.flatnonzero(~problem.is_fixed)
    column_of_camera = np.full(len(poses), -1)
    column_of_camera[free_cameras] = np.arange(len(free_cameras))
    columns = column_of_camera[problem.camera_index]

    errors = problem.errors(camera, poses, points)
    cost = initial_cost = _huber_cost(errors)
    damping = 1e-4
    iteration = 0
    for iteration in range(1, max_iterations + 1):  # noqa: B007 (reported in the result)
        system = _NormalEquations(camera, problem, poses, points, errors, columns)
        accepted = False
        for _ in range(6):  # raise the damping until a step lowers the cost
            camera_steps, point_steps = system.solve(damping)
            new_poses = poses.copy()
            new_poses[free_cameras] = update_pose(poses[free_cameras], camera_steps)
            new_points = points + point_steps
            new_errors = problem.errors(camera, new_poses, new_points)
            new_cost = _huber_cost(new_errors)
            if new_cost < cost:
                accepted = True
                break
            damping *= 10
        if not accepted:
            break
        converged = cost - new_cost < tolerance * cost
        poses, points, errors, cost = new_poses, new_points, new_errors, new_cost
        damping = max(damping / 10, 1e-8)
        if converged:
            break
    return BundleResult(poses, points, initial_cost, cost, iteration)


class _NormalEquations:
    """J^T J and J^T r of one iteration, in blocks."""

    def __init__(
        self,
        camera: Camera,
        problem: BundleProblem,
        poses: np.ndarray,
        points: np.ndarray,
        errors: np.ndarray,
        columns: np.ndarray,
    ) -> None:
        self.num_cameras = int(columns.max(initial=-1)) + 1
        self.num_points = len(points)
        # Points behind a camera contribute a constant penalty, hence no derivative.
        valid = np.abs(errors).max(axis=1) < _BEHIND_CAMERA_ERROR / problem.sigmas
        point_index, columns, errors = problem.point_index[valid], columns[valid], errors[valid]
        d_pose, d_point = reprojection_jacobians(
            camera, poses[problem.camera_index[valid]], points[point_index]
        )
        weights = np.sqrt(_huber_weights(np.sum(errors**2, axis=1)))
        scale = weights / problem.sigmas[valid]
        d_pose, d_point = d_pose * scale[:, None, None], d_point * scale[:, None, None]
        residuals = errors * weights[:, None]

        self.point_blocks = _sum_by_index(
            np.einsum("nki,nkj->nij", d_point, d_point), point_index, self.num_points
        )
        self.point_gradient = _sum_by_index(
            np.einsum("nki,nk->ni", d_point, residuals), point_index, self.num_points
        )
        free = columns >= 0
        d_pose, d_point, residuals = d_pose[free], d_point[free], residuals[free]
        columns, point_index = columns[free], point_index[free]
        self.camera_blocks = _sum_by_index(
            np.einsum("nki,nkj->nij", d_pose, d_pose), columns, self.num_cameras
        )
        self.camera_gradient = _sum_by_index(
            np.einsum("nki,nk->ni", d_pose, residuals), columns, self.num_cameras
        )
        cross_blocks = np.einsum("nki,nkj->nij", d_pose, d_point)  # (M, 6, 3)
        rows = 6 * columns[:, None, None] + np.arange(6)[None, :, None]
        cols = 3 * point_index[:, None, None] + np.arange(3)[None, None, :]
        rows, cols = np.broadcast_arrays(rows, cols)
        self.cross = scipy.sparse.csr_array(
            (cross_blocks.ravel(), (rows.ravel(), cols.ravel())),
            shape=(6 * self.num_cameras, 3 * self.num_points),
        )

    def solve(self, damping: float) -> tuple[np.ndarray, np.ndarray]:
        """Return camera steps (free cameras, 6) and point steps (P, 3)."""
        point_inverse = np.linalg.inv(_damped(self.point_blocks, damping))
        eliminated = self.cross @ _block_diagonal(point_inverse)
        reduced = _block_diagonal(_damped(self.camera_blocks, damping)) - eliminated @ self.cross.T
        right_side = -self.camera_gradient.ravel() + eliminated @ self.point_gradient.ravel()
        if self.num_cameras:
            camera_steps = np.linalg.solve(reduced.toarray(), right_side)
        else:
            camera_steps = np.empty(0)
        back_substituted = -self.point_gradient.ravel() - self.cross.T @ camera_steps
        point_steps = np.einsum("nij,nj->ni", point_inverse, back_substituted.reshape(-1, 3))
        return camera_steps.reshape(-1, 6), point_steps


def bundle_adjust_scipy(
    camera: Camera, problem: BundleProblem, max_iterations: int = 10
) -> BundleResult:
    """Same problem solved by scipy.optimize.least_squares: slower, used to verify ours."""
    free_cameras = np.flatnonzero(~problem.is_fixed)
    column_of_camera = np.full(len(problem.poses_cw), -1)
    column_of_camera[free_cameras] = np.arange(len(free_cameras))
    columns = column_of_camera[problem.camera_index]
    free = columns >= 0
    num_pose_values = 6 * len(free_cameras)
    count = len(problem.pixels)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        poses = problem.poses_cw.copy()
        poses[free_cameras] = update_pose(poses[free_cameras], x[:num_pose_values].reshape(-1, 6))
        return poses, problem.points_w + x[num_pose_values:].reshape(-1, 3)

    def residuals(x: np.ndarray) -> np.ndarray:
        errors = problem.errors(camera, *unpack(x))
        # The Huber loss applies to the 2D error length, not to u and v separately.
        return (errors * np.sqrt(_huber_ratio(np.sum(errors**2, axis=1)))[:, None]).ravel()

    observation = np.arange(count)
    rows_pose = np.repeat(2 * observation[free], 12) + np.tile(np.repeat([0, 1], 6), free.sum())
    cols_pose = np.repeat(6 * columns[free], 12) + np.tile(np.arange(6), 2 * free.sum())
    rows_point = np.repeat(2 * observation, 6) + np.tile(np.repeat([0, 1], 3), count)
    cols_point = (
        num_pose_values + np.repeat(3 * problem.point_index, 6) + np.tile(np.arange(3), 2 * count)
    )
    rows, cols = np.r_[rows_pose, rows_point], np.r_[cols_pose, cols_point]
    num_values = num_pose_values + 3 * len(problem.points_w)
    pattern = scipy.sparse.csr_array(
        (np.ones(len(rows)), (rows, cols)), shape=(2 * count, num_values)
    )
    start = np.zeros(num_values)
    solution = scipy.optimize.least_squares(
        residuals, start, jac_sparsity=pattern, method="trf", x_scale="jac", max_nfev=max_iterations
    )
    poses, points = unpack(solution.x)
    return BundleResult(
        poses,
        points,
        _huber_cost(problem.errors(camera, problem.poses_cw, problem.points_w)),
        _huber_cost(problem.errors(camera, poses, points)),
        solution.nfev,
    )


def _huber_weights(squared: np.ndarray) -> np.ndarray:
    """Weight that turns least squares into the Huber loss: 1 inside delta, delta/|r| outside."""
    return np.minimum(1.0, HUBER_DELTA / np.sqrt(np.maximum(squared, 1e-12)))


def _huber_ratio(squared: np.ndarray) -> np.ndarray:
    """Huber loss divided by the plain squared loss."""
    loss = np.where(squared <= CHI2_2D, squared, 2 * HUBER_DELTA * np.sqrt(squared) - CHI2_2D)
    return loss / np.maximum(squared, 1e-12)


def _huber_cost(errors: np.ndarray) -> float:
    squared = np.sum(errors**2, axis=1)
    return float(np.sum(_huber_ratio(squared) * squared))


def _sum_by_index(values: np.ndarray, index: np.ndarray, count: int) -> np.ndarray:
    """Sum the rows of values (N, ...) that share an index, (count, ...)."""
    flat = values.reshape(len(values), int(np.prod(values.shape[1:])))
    totals = [np.bincount(index, weights=column, minlength=count) for column in flat.T]
    # bincount returns integers when there is nothing to sum
    return np.stack(totals, axis=1).reshape(count, *values.shape[1:]).astype(np.float64)


def _damped(blocks: np.ndarray, damping: float) -> np.ndarray:
    """Scale up the diagonal of (N, K, K) blocks, plus a tiny constant so they stay invertible."""
    result = blocks.copy()
    diagonal = np.arange(blocks.shape[1])
    result[:, diagonal, diagonal] *= 1.0 + damping
    result[:, diagonal, diagonal] += 1e-9
    return result


def _block_diagonal(blocks: np.ndarray) -> scipy.sparse.csr_array:
    """Sparse matrix with the (N, K, K) blocks on its diagonal."""
    count = len(blocks)
    return scipy.sparse.csr_array(
        scipy.sparse.bsr_array(
            (blocks, np.arange(count), np.arange(count + 1)),
            shape=(count * blocks.shape[1], count * blocks.shape[2]),
        )
    )
