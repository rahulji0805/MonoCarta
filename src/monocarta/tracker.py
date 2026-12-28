"""Estimates the camera pose of each new frame against the map."""

from dataclasses import dataclass

import cv2
import numpy as np

from monocarta.camera import Camera
from monocarta.diagnostics import LossReason, TrackingReport
from monocarta.geometry import invert_pose, transform_points
from monocarta.map import NO_POINT, KeyFrame, SlamMap, TrackedFrame
from monocarta.matching import Matcher
from monocarta.optimizer import refine_pose, solve_pnp


@dataclass(frozen=True)
class TrackerConfig:
    """Search windows, acceptance thresholds and the keyframe rule."""

    search_radius_px: float = 15.0  # after motion prediction
    refine_radius_px: float = 4.0  # after the pose is roughly known
    min_inliers: int = 25
    min_inliers_relocalize: int = 40
    local_keyframes: int = 12
    extended_keyframes: int = 50  # including neighbours of those neighbours
    ransac_error_px: float = 4.0
    min_keyframe_gap: int = 3  # frames
    max_keyframe_gap: int = 20  # frames
    keyframe_point_ratio: float = 0.6
    frames_before_new_map: int = 30  # without a pose; until then only known places are searched
    seed: int = 0


class Tracker:
    """Constant-velocity prediction, projection-guided matching, PnP and pose refinement."""

    def __init__(self, camera: Camera, matcher: Matcher, config: TrackerConfig) -> None:
        self.camera = camera
        self.matcher = matcher
        self.config = config
        self.last_frame: TrackedFrame | None = None
        self.velocity = np.eye(4)  # T_current_last, assumed equal for the next frame
        self.last_dt: float | None = None
        self.report = TrackingReport()  # what happened in the last frame; only for display

    def track(self, frame: TrackedFrame, slam_map: SlamMap, reference: KeyFrame) -> bool:
        """Set the pose and point IDs of the frame. Returns False if tracking failed."""
        self.report = TrackingReport()
        last = self.last_frame
        last.point_ids = slam_map.resolve(last.point_ids)
        local_ids = self.local_point_ids(slam_map, last.point_ids)
        dt = frame.timestamp - last.timestamp
        predicted = _scale_velocity(self.velocity, dt, self.last_dt) @ last.T_cw

        method = "prediction"
        found = self._track_from_prediction(frame, slam_map, local_ids, predicted)
        if not found:
            method = "keyframe"
            # A sudden motion breaks the prediction, but the view still overlaps the keyframe.
            found = self._track_from_keyframe(frame, slam_map, reference)
        if found:
            found = self._track_local_map(frame, slam_map, self.config.min_inliers)
        if found:
            self.velocity = frame.T_cw @ invert_pose(last.T_cw)
            self.last_dt = dt if dt > 0 else None
            self.last_frame = frame
            self.report.succeed(method)
        else:
            self._explain_failure(frame)
        return found

    def relocalize(
        self, frame: TrackedFrame, maps: list[SlamMap], max_candidates: int = 4
    ) -> tuple[SlamMap, KeyFrame] | None:
        """Find the pose without any prediction, by recognizing a keyframe of any map.

        Returns that map and the keyframe.
        """
        self.report = TrackingReport(relocalization_tried=True)
        known = [(slam_map, k) for slam_map in maps for k in slam_map.keyframes.values()]
        votes = self.matcher.similarity_votes(
            frame.features, [k.features.descriptors[k.tracked] for _, k in known]
        )
        for index in np.argsort(-votes)[:max_candidates]:
            slam_map, keyframe = known[index]
            if self._track_from_keyframe(frame, slam_map, keyframe) and self._track_local_map(
                frame, slam_map, self.config.min_inliers_relocalize
            ):
                self.last_frame = frame
                self.velocity = np.eye(4)
                self.last_dt = None
                self.report.succeed("relocalization")
                self.report.relocalized_with = keyframe.id
                return slam_map, keyframe
        self._explain_failure(frame)
        return None

    def _explain_failure(self, frame: TrackedFrame) -> None:
        """With hardly any keypoints, every attempt had to fail: name the cause, not the effect."""
        if len(frame.features) < self.config.min_inliers or self.report.reason is None:
            self.report.reason = LossReason.FEW_KEYPOINTS

    def local_point_ids(self, slam_map: SlamMap, seen_ids: np.ndarray) -> np.ndarray:
        """Points around the camera: those of overlapping keyframes, and of their neighbours.

        The second step matters when the camera returns to a place. The best overlaps are then
        all recent keyframes, and only their neighbours lead to the older points. Without
        those, the place would be mapped a second time, with the drift built in.
        """
        overlapping = list(slam_map.shared_points(seen_ids))[: self.config.local_keyframes]
        around = slam_map.shared_points(slam_map.points_seen_by(overlapping))
        return slam_map.points_seen_by(list(around)[: self.config.extended_keyframes])

    def _track_from_prediction(
        self,
        frame: TrackedFrame,
        slam_map: SlamMap,
        local_ids: np.ndarray,
        predicted: np.ndarray,
    ) -> bool:
        for widen in (1.0, 2.5):
            matches = self._match_points(
                frame, slam_map, local_ids, predicted, widen * self.config.search_radius_px
            )[0]
            if self._solve_pnp(frame, slam_map, matches):
                return True
        return False

    def _track_from_keyframe(
        self, frame: TrackedFrame, slam_map: SlamMap, keyframe: KeyFrame
    ) -> bool:
        matches = self.matcher.match(keyframe.features, frame.features)
        ids = keyframe.point_ids[matches[:, 0]]
        has_point = ids != NO_POINT
        return self._solve_pnp(
            frame, slam_map, np.column_stack([ids[has_point], matches[has_point, 1]])
        )

    def _track_local_map(self, frame: TrackedFrame, slam_map: SlamMap, min_inliers: int) -> bool:
        """Match every nearby map point around the now accurate pose, and refine."""
        local_ids = self.local_point_ids(slam_map, frame.point_ids)
        matches, visible_ids = self._match_points(
            frame, slam_map, local_ids, frame.T_cw, self.config.refine_radius_px
        )
        if len(matches) < min_inliers:
            self.report.fail(LossReason.FEW_NEARBY_POINTS, len(matches))
            return False
        ids, indices = matches.T
        features = frame.features
        T_cw, inliers = refine_pose(
            self.camera,
            frame.T_cw,
            slam_map.positions[ids],
            features.keypoints[indices],
            features.sizes[indices],
        )
        count, rejected = np.count_nonzero(inliers), indices[~inliers]
        if count < min_inliers:
            self.report.fail(LossReason.FEW_NEARBY_POINTS, len(matches), count, rejected)
            return False
        self.report.matches, self.report.inliers = len(matches), count
        self.report.rejected = rejected
        frame.T_cw = T_cw
        self._assign(frame, matches[inliers])
        slam_map.visible_count[visible_ids] += 1
        slam_map.found_count[ids[inliers]] += 1
        return True

    def _match_points(
        self,
        frame: TrackedFrame,
        slam_map: SlamMap,
        ids: np.ndarray,
        T_cw: np.ndarray,
        radius: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project map points and match them. Returns (point ID, feature index) pairs (M, 2),
        and the IDs of all points that should be visible."""
        pixels, sizes, visible = predict_view(
            self.camera, slam_map, ids, T_cw, frame.features.has_scale
        )
        visible_ids = ids[visible]
        matches = self.matcher.match_projected(
            slam_map.descriptors[visible_ids],
            pixels[visible],
            sizes[visible],
            radius,
            frame.features,
        )
        return np.column_stack([visible_ids[matches[:, 0]], matches[:, 1]]), visible_ids

    def _solve_pnp(self, frame: TrackedFrame, slam_map: SlamMap, matches: np.ndarray) -> bool:
        """Pose from (point ID, feature index) pairs with RANSAC, then refinement."""
        if len(matches) < self.config.min_inliers:
            self.report.fail(LossReason.FEW_MATCHES, len(matches))
            return False
        ids, indices = matches.T
        solution = solve_pnp(
            self.camera,
            slam_map.positions[ids],
            frame.features.keypoints[indices],
            frame.features.sizes[indices],
            self.config.ransac_error_px,
            seed=[self.config.seed, frame.index],
        )
        if solution is None:
            self.report.fail(LossReason.PNP_FAILED, len(matches))
            return False
        T_cw, inliers = solution
        count = np.count_nonzero(inliers)
        if count < 0.6 * self.config.min_inliers:
            self.report.fail(LossReason.FEW_INLIERS, len(matches), count, indices[~inliers])
            return False
        frame.T_cw = T_cw
        self._assign(frame, matches[inliers])
        return True

    @staticmethod
    def _assign(frame: TrackedFrame, matches: np.ndarray) -> None:
        frame.point_ids = np.full(len(frame.features), NO_POINT)
        frame.point_ids[matches[:, 1]] = matches[:, 0]


def _scale_velocity(velocity: np.ndarray, dt: float, last_dt: float | None) -> np.ndarray:
    """Scale relative pose by dt / last_dt for variable-FPS videos."""
    if last_dt is None or dt <= 0:
        return velocity
    ratio = float(np.clip(dt / last_dt, 0.25, 4.0))
    if abs(ratio - 1.0) < 0.05:
        return velocity
    rvec = cv2.Rodrigues(velocity[:3, :3])[0] * ratio
    scaled = np.eye(4)
    scaled[:3, :3] = cv2.Rodrigues(rvec)[0]
    scaled[:3, 3] = velocity[:3, 3] * ratio
    return scaled


def predict_view(
    camera: Camera, slam_map: SlamMap, ids: np.ndarray, T_cw: np.ndarray, has_scale: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict where points (P,) appear: pixels (P, 2), keypoint sizes (P,), visible mask (P,)."""
    positions = slam_map.positions[ids]
    pixels = camera.project(transform_points(T_cw, positions))
    directions = positions - invert_pose(T_cw)[:3, 3]
    distances = np.linalg.norm(directions, axis=1)
    view_cosine = np.sum(directions * slam_map.normals[ids], axis=1) / distances
    # Descriptors change too much when a point is seen from more than 60 degrees to the side.
    visible = camera.contains(pixels) & (view_cosine > 0.5)
    if not has_scale:
        return pixels, np.ones(len(ids)), visible
    sizes = slam_map.world_sizes[ids] / distances
    # Outside this range the point is too small or too large for any pyramid level.
    visible &= (sizes > 0.7) & (sizes < 6.0)
    return pixels, np.clip(sizes, 1.0, None), visible


def needs_keyframe(
    frames_since_keyframe: int, tracked_points: int, reference_points: int, config: TrackerConfig
) -> bool:
    """Decide whether the current frame should enter the map.

    A keyframe is due when the view has changed so much that a good part of the reference
    keyframe's points is gone, or when a long time has passed. The minimum gap stops a burst
    of near-identical keyframes, which adds cost but no parallax.
    """
    if frames_since_keyframe < config.min_keyframe_gap:
        return False
    if frames_since_keyframe >= config.max_keyframe_gap:
        return True
    return tracked_points < config.keyframe_point_ratio * reference_points
