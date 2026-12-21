"""Two-view initialization: the first camera motion and the first 3D points.

Two models are tried. The essential matrix describes a general scene, and a homography a
planar one. Every pose either model allows is judged by the 3D points it produces, following
the idea in Mur-Artal et al., "ORB-SLAM", IEEE T-RO 2015 (own implementation).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from monocarta.camera import Camera
from monocarta.features import Features
from monocarta.geometry import invert_pose, make_pose, parallax_cosines, triangulate_points
from monocarta.map import TrackedFrame
from monocarta.matching import Matcher
from monocarta.optimizer import CHI2_2D, BundleProblem, bundle_adjust, squared_errors


@dataclass(frozen=True)
class InitializerConfig:
    """Thresholds for accepting an initial map."""

    min_matches: int = 80
    min_points: int = 60
    min_parallax_deg: float = 1.5
    max_reference_age: int = 60  # frames; an old reference may be blurred or out of view
    min_cost_margin: float = 20.0  # chi-square units between the best and a different motion
    confirmations: int = 3  # consecutive frames that must agree on the scene structure
    seed: int = 0


@dataclass(frozen=True)
class TwoViewResult:
    """Pose of view 2 relative to view 1, and the points in the frame of view 1."""

    T_21: np.ndarray  # (4, 4), scaled so that the median point depth in view 1 is 1
    points: np.ndarray  # (P, 3)
    matches: np.ndarray  # (P, 2) feature indices of the points


class Initializer:
    """Keeps a reference frame and retries with each new frame until parallax is sufficient."""

    def __init__(self, camera: Camera, matcher: Matcher, config: InitializerConfig) -> None:
        self.camera = camera
        self.matcher = matcher
        self.config = config
        self.reference: TrackedFrame | None = None
        self.agreeing: list[TwoViewResult] = []

    def process(self, frame: TrackedFrame) -> TwoViewResult | None:
        """Try to initialize with this frame. On success, `reference` is view 1."""
        if self.reference is None:
            self.restart(frame)
            return None
        matches = self.matcher.match(self.reference.features, frame.features)
        too_old = frame.index - self.reference.index > self.config.max_reference_age
        if len(matches) < self.config.min_matches or too_old:
            self.restart(frame)
            return None
        result = estimate_two_view(
            self.camera, self.reference.features, frame.features, matches, self.config
        )
        # One blurred frame can favour the wrong motion by a wide margin. The mistake does not
        # repeat with the same structure, so several frames in a row have to agree.
        if result is None:
            self.agreeing = []
        elif self.agreeing and not _same_structure(self.agreeing[-1], result):
            self.agreeing = [result]
        else:
            self.agreeing.append(result)
        return result if len(self.agreeing) >= self.config.confirmations else None

    def restart(self, reference: TrackedFrame) -> None:
        """Begin again with a new reference frame."""
        self.reference = reference
        self.agreeing = []


def estimate_two_view(
    camera: Camera,
    features1: Features,
    features2: Features,
    matches: np.ndarray,
    config: InitializerConfig,
) -> TwoViewResult | None:
    """Recover motion and points from matches (M, 2), or None if the geometry is too weak."""
    pixels1 = features1.keypoints[matches[:, 0]]
    pixels2 = features2.keypoints[matches[:, 1]]
    sigmas1 = features1.sizes[matches[:, 0]]
    sigmas2 = features2.sizes[matches[:, 1]]
    # Cheap test first: with nearly identical images there is nothing to triangulate.
    if np.median(np.linalg.norm(pixels1 - pixels2, axis=1)) < 0.01 * camera.width:
        return None

    views = _TwoViews(camera, pixels1, pixels2, sigmas1, sigmas2)
    judged = []
    for T_21 in _candidate_poses(camera, pixels1, pixels2, config.seed):
        if np.count_nonzero(views.triangulate(T_21)[1]) >= config.min_points:
            refined = views.refine(T_21)
            judged.append((views.cost(refined), refined))
    if not judged:
        return None
    judged.sort(key=lambda item: item[0])
    best_cost, T_21 = judged[0]
    # A flat scene allows two different motions with almost equal errors. The cost is a
    # negative log-likelihood (times 2), so a clear margin means one is far more probable.
    for cost, other_T_21 in judged[1:]:
        if cost < best_cost + config.min_cost_margin and not _similar_motion(T_21, other_T_21):
            return None

    points, good = views.triangulate(T_21)
    if np.count_nonzero(good) < config.min_points:
        return None
    cosines = parallax_cosines(points[good], np.zeros(3), invert_pose(T_21)[:3, 3])
    if np.median(cosines) > np.cos(np.deg2rad(config.min_parallax_deg)):
        return None
    # Monocular scale is arbitrary; median depth 1 keeps the numbers well conditioned.
    scale = 1.0 / np.median(points[good, 2])
    T_21 = make_pose(T_21[:3, :3], scale * T_21[:3, 3])
    return TwoViewResult(T_21, scale * points[good], matches[good])


def _candidate_poses(
    camera: Camera, pixels1: np.ndarray, pixels2: np.ndarray, seed: int
) -> list[np.ndarray]:
    """All poses T_21 (translation of length 1) allowed by the essential matrix or homography."""
    poses = []
    # OpenCV's RANSAC ignores cv2.setRNGSeed; shuffling makes the seed count (see tracker.py).
    order = np.random.default_rng(seed).permutation(len(pixels1))
    pixels1, pixels2 = pixels1[order], pixels2[order]
    E, _ = cv2.findEssentialMat(pixels1, pixels2, camera.K, cv2.RANSAC, 0.999, 1.0)
    if E is not None and E.shape == (3, 3):
        R_a, R_b, t = cv2.decomposeEssentialMat(E)
        poses += [make_pose(R, sign * t.ravel()) for R in (R_a, R_b) for sign in (1, -1)]
    H, _ = cv2.findHomography(pixels1, pixels2, cv2.RANSAC, 2.0)
    if H is not None:
        _, rotations, translations, _ = cv2.decomposeHomographyMat(H, camera.K)
        for R, t in zip(rotations, translations, strict=True):
            length = np.linalg.norm(t)
            if length > 1e-6:  # zero translation means pure rotation: nothing to triangulate
                poses.append(make_pose(R, t.ravel() / length))
    return poses


@dataclass(frozen=True)
class _TwoViews:
    """Matched pixels (M, 2) of two views, with helpers to judge a relative pose."""

    camera: Camera
    pixels1: np.ndarray
    pixels2: np.ndarray
    sigmas1: np.ndarray
    sigmas2: np.ndarray

    def triangulate(self, T_21: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points (M, 3) and a mask of those in front of both cameras with small error."""
        points, squared1, squared2 = self._points_and_errors(T_21)
        good = (squared1 < CHI2_2D) & (squared2 < CHI2_2D)
        # Rays that are almost parallel give an unreliable depth, even with a small error.
        good &= parallax_cosines(points, np.zeros(3), invert_pose(T_21)[:3, 3]) < 0.99998
        return points, good

    def cost(self, T_21: np.ndarray) -> float:
        """Sum of squared errors over all matches, each capped so outliers count equally."""
        _, squared1, squared2 = self._points_and_errors(T_21)
        return float(np.sum(np.minimum(squared1 + squared2, 2 * CHI2_2D)))

    def refine(self, T_21: np.ndarray) -> np.ndarray:
        """Two-view bundle adjustment; the result has a translation of length 1 again."""
        points, good = self.triangulate(T_21)
        count = np.count_nonzero(good)
        problem = BundleProblem(
            poses_cw=np.stack([np.eye(4), T_21]),
            is_fixed=np.array([True, False]),  # the scale is free, but damping holds it
            points_w=points[good],
            camera_index=np.repeat([0, 1], count),
            point_index=np.tile(np.arange(count), 2),
            pixels=np.vstack([self.pixels1[good], self.pixels2[good]]),
            sigmas=np.r_[self.sigmas1[good], self.sigmas2[good]],
        )
        refined = bundle_adjust(self.camera, problem, max_iterations=15).poses_cw[1]
        return make_pose(refined[:3, :3], refined[:3, 3] / np.linalg.norm(refined[:3, 3]))

    def _points_and_errors(self, T_21: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rays1, rays2 = self.camera.rays(self.pixels1), self.camera.rays(self.pixels2)
        points = triangulate_points(np.eye(4), T_21, rays1, rays2)
        points = np.where(np.isfinite(points), points, 0.0)  # depth 0 gives an infinite error
        squared1 = squared_errors(self.camera, np.eye(4), points, self.pixels1, self.sigmas1)
        squared2 = squared_errors(self.camera, T_21, points, self.pixels2, self.sigmas2)
        return points, squared1, squared2


def _similar_motion(T_a: np.ndarray, T_b: np.ndarray) -> bool:
    """True if two unit-translation poses differ by only a few degrees."""
    rotation_cosine = (np.trace(T_a[:3, :3].T @ T_b[:3, :3]) - 1) / 2
    limit = np.cos(np.deg2rad(5))
    return bool(rotation_cosine > limit and T_a[:3, 3] @ T_b[:3, 3] > np.cos(np.deg2rad(15)))


def _same_structure(a: TwoViewResult, b: TwoViewResult, tolerance: float = 0.05) -> bool:
    """True if two results with the same reference give its features the same relative depth."""
    _, rows_a, rows_b = np.intersect1d(a.matches[:, 0], b.matches[:, 0], return_indices=True)
    if len(rows_a) < 20:
        return False
    log_ratio = np.log(a.points[rows_a, 2] / b.points[rows_b, 2])
    # Subtracting the median removes the unknown scale between the two results.
    return bool(np.median(np.abs(log_ratio - np.median(log_ratio))) < tolerance)
