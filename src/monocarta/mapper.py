"""Grows and refines the map around each new keyframe."""

import time
from dataclasses import dataclass

import numpy as np

from monocarta.camera import Camera
from monocarta.features import Features
from monocarta.geometry import (
    essential_matrix,
    parallax_cosines,
    transform_points,
    triangulate_points,
)
from monocarta.map import NO_POINT, KeyFrame, SlamMap
from monocarta.matching import EpipolarGate, Matcher
from monocarta.optimizer import (
    CHI2_2D,
    BundleProblem,
    BundleResult,
    bundle_adjust,
    squared_errors,
)
from monocarta.tracker import predict_view


@dataclass(frozen=True)
class MapperConfig:
    """How far each new keyframe reaches into the map."""

    enable_ba: bool = True
    triangulation_neighbours: int = 6
    fuse_neighbours: int = 8
    fuse_radius_px: float = 3.0
    min_baseline_ratio: float = 0.01  # baseline divided by median scene depth
    max_parallax_cosine: float = 0.9998  # about 1.1 degrees
    max_depth_error: float = 0.25  # relative, one sigma; noisier points make the scale collapse
    ba_window: int = 8  # keyframes whose poses are refined
    ba_max_fixed: int = 12  # older keyframes that see the same points and hold the scale
    ba_iterations: int = 8
    min_found_ratio: float = 0.25
    cull_redundant_ratio: float = 0.92


class LocalMapper:
    """Triangulates, merges and culls points, then runs local bundle adjustment."""

    def __init__(self, camera: Camera, matcher: Matcher, config: MapperConfig) -> None:
        self.camera = camera
        self.matcher = matcher
        self.config = config
        self.ba_times_ms: list[float] = []

    def process(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Integrate a keyframe that was just added to the map."""
        slam_map.refresh_appearance(keyframe)
        self._cull_recent_points(slam_map, keyframe)
        neighbours = self._neighbours(slam_map, keyframe)
        for neighbour in neighbours[: self.config.triangulation_neighbours]:
            self._triangulate_with(slam_map, keyframe, neighbour)
        for neighbour in neighbours[: self.config.fuse_neighbours]:
            self.fuse(slam_map, source=keyframe, target=neighbour)
            self.fuse(slam_map, source=neighbour, target=keyframe)
        if self.config.enable_ba:
            start = time.perf_counter()
            self.local_bundle_adjustment(slam_map, keyframe)
            self.ba_times_ms.append(1000 * (time.perf_counter() - start))
        self._cull_redundant_keyframes(slam_map, keyframe)

    def _neighbours(self, slam_map: SlamMap, keyframe: KeyFrame) -> list[KeyFrame]:
        shared = slam_map.shared_points(keyframe.point_ids)
        return [slam_map.keyframes[k] for k, n in shared.items() if k != keyframe.id and n >= 15]

    def _triangulate_with(self, slam_map: SlamMap, a: KeyFrame, b: KeyFrame) -> None:
        """Create points from features of two keyframes that do not see a map point yet."""
        seen = a.point_ids[a.tracked]
        median_depth = np.median(transform_points(a.T_cw, slam_map.positions[seen])[:, 2])
        baseline = np.linalg.norm(a.center_w - b.center_w)
        if baseline < self.config.min_baseline_ratio * median_depth:
            return

        E = essential_matrix(a.T_cw, b.T_cw)
        gate = make_epipolar_gate(
            self.camera, E, a.features, b.features, a.point_ids == NO_POINT, b.point_ids == NO_POINT
        )
        rows, cols = self.matcher.match(a.features, b.features, gate).T
        pixels_a, pixels_b = a.features.keypoints[rows], b.features.keypoints[cols]
        points = triangulate_points(
            a.T_cw, b.T_cw, self.camera.rays(pixels_a), self.camera.rays(pixels_b)
        )
        good = np.all(np.isfinite(points), axis=1)
        points = np.where(good[:, None], points, 0.0)
        for keyframe, pixels, index in ((a, pixels_a, rows), (b, pixels_b, cols)):
            sigmas = keyframe.features.sizes[index]
            good &= squared_errors(self.camera, keyframe.T_cw, points, pixels, sigmas) < CHI2_2D
        cosines = parallax_cosines(points, a.center_w, b.center_w)
        good &= cosines < self.config.max_parallax_cosine
        sizes = np.hypot(a.features.sizes[rows], b.features.sizes[cols])
        depth_errors = relative_depth_error(cosines, sizes, self.camera.fx)
        good &= depth_errors < self.config.max_depth_error
        if a.features.has_scale:
            # The image size of a surface patch shrinks with distance. A wrong match breaks this.
            world_a = a.features.sizes[rows] * np.linalg.norm(points - a.center_w, axis=1)
            world_b = b.features.sizes[cols] * np.linalg.norm(points - b.center_w, axis=1)
            ratio = world_a / np.maximum(world_b, 1e-12)
            good &= (ratio > 1 / 1.8) & (ratio < 1.8)
        ids = slam_map.add_points(points[good], a, rows[good])
        a.point_ids[rows[good]] = ids
        b.point_ids[cols[good]] = ids

    def fuse(self, slam_map: SlamMap, source: KeyFrame, target: KeyFrame) -> None:
        """Find the points of `source` in `target`: add observations and merge duplicates."""
        ids = np.setdiff1d(source.point_ids[source.tracked], target.point_ids)
        pixels, sizes, visible = predict_view(
            self.camera, slam_map, ids, target.T_cw, target.features.has_scale
        )
        ids = ids[visible]
        matches = self.matcher.match_projected(
            slam_map.descriptors[ids],
            pixels[visible],
            sizes[visible],
            self.config.fuse_radius_px,
            target.features,
        )
        new_ids, indices = ids[matches[:, 0]], matches[:, 1]
        old_ids = target.point_ids[indices]
        is_free = old_ids == NO_POINT
        target.point_ids[indices[is_free]] = new_ids[is_free]

        # The feature already has a point, so both are the same: keep the source's point.
        # Skip chains (a point on both sides), which could merge into something removed.
        replaced, kept = old_ids[~is_free], new_ids[~is_free]
        no_chain = ~np.isin(replaced, kept)
        if np.any(no_chain):
            slam_map.merge_points(replaced[no_chain], kept[no_chain])

    def _cull_recent_points(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Remove young points that tracking rarely finds again, or that few keyframes see."""
        age = keyframe.id - slam_map.created_by
        recent = slam_map.alive & (age >= 1) & (age <= 3)
        rarely_found = slam_map.found_count < self.config.min_found_ratio * slam_map.visible_count
        few_views = (age >= 2) & (slam_map.observation_counts() < 3)
        slam_map.remove_points(np.flatnonzero(recent & (rarely_found | few_views)))

    def _cull_redundant_keyframes(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Drop keyframes whose points are nearly all seen by at least three others."""
        counts = slam_map.observation_counts()
        for neighbour in self._neighbours(slam_map, keyframe):
            is_recent = keyframe.id - neighbour.id <= 2
            if neighbour.id == min(slam_map.keyframes) or is_recent:
                continue
            ids = neighbour.point_ids[neighbour.tracked]
            if np.mean(counts[ids] >= 4) > self.config.cull_redundant_ratio:
                counts[ids] -= 1
                self.on_keyframe_removed(slam_map, neighbour)
                slam_map.remove_keyframe(neighbour.id)

    def on_keyframe_removed(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Hook called before a keyframe disappears; the system re-attaches its frames."""

    def local_bundle_adjustment(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Refine the newest keyframe, its neighbours and all points they see."""
        shared = slam_map.shared_points(keyframe.point_ids)
        window = list(shared)[: self.config.ba_window]
        point_ids = slam_map.points_seen_by(window)
        others = [k for k in slam_map.shared_points(point_ids) if k not in window]
        optimize_map(
            self.camera,
            slam_map,
            window,
            others[: self.config.ba_max_fixed],
            self.config.ba_iterations,
        )


def relative_depth_error(
    parallax_cosines: np.ndarray, pixel_errors: np.ndarray, focal_length: float
) -> np.ndarray:
    """Expected depth error of triangulated points, as a fraction of the depth (N,).

    Two rays that meet at an angle, one of them turned by error / focal_length: the crossing
    moves along the other ray by about that error divided by the angle.
    """
    angles = np.arccos(np.clip(parallax_cosines, -1.0, 1.0))
    return pixel_errors / np.maximum(focal_length * angles, 1e-12)


def optimize_map(
    camera: Camera,
    slam_map: SlamMap,
    free_ids: list[int],
    fixed_ids: list[int],
    iterations: int,
) -> BundleResult | None:
    """Bundle-adjust keyframes and their points, write back, and drop outlier observations."""
    # Two fixed poses are needed: one removes the free position, the second the free scale.
    keyframe_ids = sorted(free_ids) + sorted(fixed_ids)
    fixed = set(fixed_ids)
    for candidate in sorted(free_ids):
        if len(fixed) >= 2:
            break
        fixed.add(candidate)
    if len(fixed) == len(keyframe_ids):
        return None

    problem, point_ids, feature_index = build_bundle_problem(
        slam_map, keyframe_ids, fixed, slam_map.points_seen_by(free_ids)
    )
    result = bundle_adjust(camera, problem, iterations)
    slam_map.positions[point_ids] = result.points_w
    for row, keyframe_id in enumerate(keyframe_ids):
        slam_map.keyframes[keyframe_id].T_cw = result.poses_cw[row]

    squared = np.sum(problem.errors(camera, result.poses_cw, result.points_w) ** 2, axis=1)
    is_outlier = squared > CHI2_2D
    for row, keyframe_id in enumerate(keyframe_ids):
        rejected = feature_index[is_outlier & (problem.camera_index == row)]
        slam_map.keyframes[keyframe_id].point_ids[rejected] = NO_POINT
    # A point seen only once has no defined depth any more.
    too_few = slam_map.observation_counts()[point_ids] < 2
    slam_map.remove_points(point_ids[too_few])
    return result


def build_bundle_problem(
    slam_map: SlamMap, keyframe_ids: list[int], fixed: set[int], point_ids: np.ndarray
) -> tuple[BundleProblem, np.ndarray, np.ndarray]:
    """Collect observations. Also returns the point IDs (P,) and feature indices (M,)."""
    row_of_point = np.full(len(slam_map.positions) + 1, -1)
    row_of_point[point_ids] = np.arange(len(point_ids))
    camera_index, point_index, feature_index, pixels, sigmas = [], [], [], [], []
    for row, keyframe_id in enumerate(keyframe_ids):
        keyframe = slam_map.keyframes[keyframe_id]
        points = row_of_point[keyframe.point_ids]
        used = np.flatnonzero(points >= 0)
        camera_index.append(np.full(len(used), row))
        point_index.append(points[used])
        feature_index.append(used)
        pixels.append(keyframe.features.keypoints[used])
        sigmas.append(keyframe.features.sizes[used])
    problem = BundleProblem(
        poses_cw=np.stack([slam_map.keyframes[k].T_cw for k in keyframe_ids]),
        is_fixed=np.array([k in fixed for k in keyframe_ids]),
        points_w=slam_map.positions[point_ids],
        camera_index=np.concatenate(camera_index),
        point_index=np.concatenate(point_index),
        pixels=np.concatenate(pixels),
        sigmas=np.concatenate(sigmas),
    )
    return problem, point_ids, np.concatenate(feature_index)


def make_epipolar_gate(
    camera: Camera,
    E: np.ndarray,
    a: Features,
    b: Features,
    is_free_a: np.ndarray,
    is_free_b: np.ndarray,
) -> EpipolarGate:
    """Allow only pairs within 2 sigma of the epipolar line. E maps rays of a to lines in b."""
    K_inverse = np.linalg.inv(camera.K)
    F = K_inverse.T @ E @ K_inverse
    lines = np.column_stack([a.keypoints, np.ones(len(a))]) @ F.T
    lines /= np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-12)
    return EpipolarGate(
        lines=lines.astype(np.float32),
        points=b.keypoints.astype(np.float32),
        max_distances=(2.0 * b.sizes).astype(np.float32),
        is_free_a=is_free_a,
        is_free_b=is_free_b,
    )
