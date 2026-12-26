"""Extras that only make the map nicer to look at. Nothing here feeds back into tracking."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from monocarta.camera import Camera
from monocarta.features import sample_colors
from monocarta.geometry import (
    invert_pose,
    make_pose,
    parallax_cosines,
    reprojection_error,
    transform_points,
    triangulate_points,
)
from monocarta.map import KeyFrame, SlamMap


@dataclass(frozen=True)
class DisplayCloudConfig:
    """Quality checks for the extra points."""

    max_corners: int = 15000
    min_parallax_deg: float = 4.0  # one pixel of error then moves a point by about 3%
    max_error_px: float = 0.8
    max_depth_ratio: float = 4.0  # relative to the median depth of the tracked points


@dataclass
class _KeyframeCloud:
    keyframe: KeyFrame  # keeps its last pose if it is removed from the map
    slam_map: SlamMap  # changes when maps are joined
    scale: float  # of the keyframe when the points were made
    points_cam: np.ndarray  # (N, 3) in the keyframe's camera, so corrections move them along
    colors: np.ndarray  # (N, 3) RGB uint8


class DisplayCloud:
    """Denser cloud from corners tracked between keyframes with known poses.

    The poses are given, so each corner needs only a consistent position in two other
    keyframes. Requires `Slam(keep_images=True)`.
    """

    def __init__(self, camera: Camera, config: DisplayCloudConfig | None = None) -> None:
        self.camera = camera
        self.config = config or DisplayCloudConfig()
        self.clouds: list[_KeyframeCloud] = []

    def add_keyframe(self, slam_map: SlamMap, keyframe: KeyFrame) -> None:
        """Triangulate corners of one keyframe against its two best neighbours."""
        partners = self._choose_partners(slam_map, keyframe)
        if keyframe.image is None or len(partners) < 2:
            return
        gray = cv2.cvtColor(keyframe.image, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, self.config.max_corners, 0.0005, 2)
        if corners is None:
            return
        corners = corners.reshape(-1, 2)
        pixels = self.camera.undistort_points(corners)
        found1, pixels1 = self._follow(gray, partners[0], corners)
        found2, pixels2 = self._follow(gray, partners[1], corners)

        points_w = triangulate_points(
            keyframe.T_cw, partners[0].T_cw, self.camera.rays(pixels), self.camera.rays(pixels1)
        )
        good = found1 & found2 & np.all(np.isfinite(points_w), axis=1)
        points_w = np.where(good[:, None], points_w, 0.0)
        # The third view did not take part in the triangulation, so it is a real check.
        views = ((keyframe, pixels), (partners[0], pixels1), (partners[1], pixels2))
        for view, observed in views:
            errors = reprojection_error(self.camera, view.T_cw, points_w, observed)
            with np.errstate(invalid="ignore"):
                good &= np.linalg.norm(errors, axis=1) < self.config.max_error_px
        cosines = parallax_cosines(points_w, keyframe.center_w, partners[0].center_w)
        good &= cosines < np.cos(np.deg2rad(self.config.min_parallax_deg))
        points_cam = transform_points(keyframe.T_cw, points_w)
        good &= points_cam[:, 2] < self.config.max_depth_ratio * _median_depth(slam_map, keyframe)
        good[good] = ~is_isolated(points_cam[good])
        colors = sample_colors(keyframe.image, corners[good])
        self.clouds.append(
            _KeyframeCloud(keyframe, slam_map, keyframe.scale, points_cam[good], colors)
        )

    def rebuild(self, slam_map: SlamMap) -> None:
        """Triangulate everything again with the final poses."""
        self.clouds = []
        for keyframe in slam_map.keyframes.values():
            self.add_keyframe(slam_map, keyframe)

    def points(self, slam_map: SlamMap) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) and RGB colors (N, 3) of one map at the current keyframe poses."""
        positions, colors = [np.empty((0, 3))], [np.empty((0, 3), np.uint8)]
        for cloud in self.clouds:
            keyframe = cloud.keyframe
            if slam_map.keyframes.get(keyframe.id) is keyframe:
                cloud.slam_map = slam_map
            if cloud.slam_map is not slam_map:
                continue
            points_cam = cloud.points_cam * (keyframe.scale / cloud.scale)
            positions.append(transform_points(invert_pose(keyframe.T_cw), points_cam))
            colors.append(cloud.colors)
        return np.vstack(positions), np.vstack(colors)

    def _choose_partners(self, slam_map: SlamMap, keyframe: KeyFrame) -> list[KeyFrame]:
        """Two overlapping keyframes, widest baseline first."""
        shared = slam_map.shared_points(keyframe.point_ids)
        overlapping = [
            slam_map.keyframes[k]
            for k, count in shared.items()
            if k != keyframe.id and count > 0.4 * len(keyframe.tracked)
        ]
        overlapping = [k for k in overlapping if k.image is not None]
        overlapping.sort(key=lambda k: -np.linalg.norm(k.center_w - keyframe.center_w))
        return overlapping[:2]

    def _follow(
        self, gray: np.ndarray, partner: KeyFrame, corners: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Track corners into another keyframe and back. Returns found (N,), pixels (N, 2)."""
        other = cv2.cvtColor(partner.image, cv2.COLOR_BGR2GRAY)
        window = {"winSize": (21, 21), "maxLevel": 4}
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, corners, None, **window)
        returned, ok_back, _ = cv2.calcOpticalFlowPyrLK(other, gray, moved, None, **window)
        round_trip = np.linalg.norm(returned - corners, axis=1)
        found = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (round_trip < 0.7)
        found &= self.camera.contains(moved)
        return found, self.camera.undistort_points(moved)


def is_isolated(points: np.ndarray, neighbours: int = 8, factor: float = 2.5) -> np.ndarray:
    """Points (N, 3) whose nearest neighbours are unusually far away, (N,) bool."""
    if len(points) <= neighbours:
        return np.ones(len(points), bool)
    distances = cKDTree(points).query(points, k=neighbours + 1)[0][:, -1]
    return distances > factor * np.median(distances)


def fit_floor(points_w: np.ndarray, centers_w: np.ndarray, seed: int = 0) -> np.ndarray:
    """Pose T_display_w that puts the dominant plane at z = 0 with the cameras above it.

    A monocular map does not know where down is. For a desk scene the largest plane is the
    desk, which is a sensible floor to draw. Used for display only.
    """
    rng = np.random.default_rng(seed)
    extent = np.median(np.linalg.norm(points_w - np.median(points_w, axis=0), axis=1))
    best_mask = np.zeros(len(points_w), bool)
    for _ in range(500):
        a, b, c = points_w[rng.choice(len(points_w), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        mask = np.abs((points_w - a) @ (normal / length)) < 0.03 * extent
        if mask.sum() > best_mask.sum():
            best_mask = mask
    on_plane = points_w[best_mask]
    origin = on_plane.mean(axis=0)
    up = np.linalg.svd(on_plane - origin, full_matrices=False)[2][2]
    if np.median((centers_w - origin) @ up) < 0:
        up = -up
    # Keep the first camera's direction towards the scene as the horizontal reference.
    forward = origin - centers_w[0]
    forward = forward - (forward @ up) * up
    forward = forward / np.linalg.norm(forward)
    R_display_w = np.stack([np.cross(forward, up), forward, up])
    return make_pose(R_display_w, -R_display_w @ origin)


def _median_depth(slam_map: SlamMap, keyframe: KeyFrame) -> float:
    ids = keyframe.point_ids[keyframe.tracked]
    return float(np.median(transform_points(keyframe.T_cw, slam_map.positions[ids])[:, 2]))
