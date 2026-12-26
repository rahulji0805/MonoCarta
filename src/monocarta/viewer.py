"""Live viewer based on Rerun. It only reads results and can be left out entirely."""

from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from monocarta.camera import Camera
from monocarta.display import fit_floor
from monocarta.geometry import invert_pose
from monocarta.map import SlamMap
from monocarta.system import FrameResult

APPLICATION_ID = "monocarta"
BACKGROUND = [15, 17, 21]
GRID = [32, 36, 44]
KEYFRAME = [91, 127, 174]
CURRENT = [255, 183, 77]
MAPPED = [106, 224, 122]
UNMAPPED = [255, 154, 60]
REJECTED = [240, 70, 70]
STATUS_COLORS = {"INITIALIZING": KEYFRAME, "TRACKING": MAPPED, "LOST": REJECTED}
# Name, eye position and direction that points up on the screen. The floor is at z = 0.
VIEW_PRESETS = (
    ("Map", (0.0, -2.2, 1.6), (0.0, 0.0, 1.0)),
    ("Top", (0.0, 0.0, 3.2), (0.0, 1.0, 0.0)),
    ("Front", (0.0, -2.8, 0.3), (0.0, 0.0, 1.0)),
)
# Keyframe counts at which the floor is fitted. The second fit sees more of the scene. After
# that the map must not turn any more, because the user may be dragging it.
FLOOR_FITS = (1, 10)
PATH_START, PATH_END = np.array([60, 138, 224]), np.array([255, 144, 48])


def make_blueprint() -> rrb.Blueprint:
    """Layout: camera feed and counters at the left (30%), the 3D map filling the rest.

    Rerun cannot place one view on top of another, so the feed sits beside the map instead
    of inside its corner. The recorded video (recorder.py) has the overlay. The preset views are
    tabs: each has its own eye, so turning one does not change the others.
    """
    maps = [_map_view(name, position, up) for name, position, up in VIEW_PRESETS]
    maps.append(_map_view("Through the camera", (0.0, -2.2, 1.6), (0.0, 0.0, 1.0), follow=True))
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="feed", name="Camera"),
                rrb.TextDocumentView(origin="counters", name="Status"),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Tabs(*maps, active_tab=0),
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin="tracking/inliers", name="Inliers"),
                    rrb.StateTimelineView(origin="tracking/state", name="Status and loss reason"),
                ),
                row_shares=[4, 1],
            ),
            column_shares=[3, 7],
        ),
        collapse_panels=True,
    )


def _map_view(
    name: str,
    position: tuple[float, float, float],
    up: tuple[float, float, float],
    follow: bool = False,
) -> rrb.Spatial3DView:
    # Rerun puts the eye into a followed camera. The path and the frames around it, seen from
    # their own centre line, would then cover the picture.
    hidden = ["path", "keyframes", "rays"] if follow else []
    # The desk is the floor, z points up, and the walk starts at negative y.
    return rrb.Spatial3DView(
        origin="map",
        contents=["+ $origin/**", *[f"- $origin/world/{name}/**" for name in hidden]],
        name=name,
        eye_controls=rrb.EyeControls3D(
            kind=rrb.Eye3DKind.Orbital,
            position=position,
            look_target=[0.0, 0.0, 0.0],
            eye_up=up,
            tracking_entity="map/world/camera" if follow else None,
        ),
        background=BACKGROUND,
        line_grid=rrb.LineGrid3D(color=GRID),
    )


class RerunViewer:
    """Sends each result to a Rerun window, or to a file if a path is given."""

    def __init__(self, camera: Camera, save_path: str | Path | None = None) -> None:
        self.camera = camera
        self.path: list[np.ndarray] = []
        self.shown_keyframes: set[int] = set()
        self.shown_map: SlamMap | None = None
        self.keyframe_updates = 0
        rr.init(APPLICATION_ID, spawn=save_path is None)
        if save_path is not None:
            rr.save(save_path)
        rr.send_blueprint(make_blueprint())
        self.last_state: tuple[str, str] | None = None
        rr.log(
            "tracking/state/status",
            rr.StateConfiguration(
                values=list(STATUS_COLORS), colors=np.array(list(STATUS_COLORS.values()), np.uint8)
            ),
            static=True,
        )

    def show(
        self,
        result: FrameResult,
        slam_map: SlamMap,
        image: np.ndarray,
        display_cloud: tuple[np.ndarray, np.ndarray] | None = None,
        corrected_path: np.ndarray | None = None,
    ) -> None:
        """Log one processed frame. `image` is BGR.

        Mapping and loop closure also move past poses. `corrected_path` holds all camera
        centres (N, 3) up to this frame, and replaces the line drawn so far.
        """
        map_changed = slam_map is not self.shown_map
        if map_changed:  # the first map, a new one, or an earlier one that was found again
            self.shown_map = slam_map
            self.keyframe_updates = 0
            self.path.clear()
        frame = result.frame
        rr.set_time("camera_time", duration=frame.timestamp)
        rr.log("feed", rr.Image(image, color_model="BGR").compress(jpeg_quality=80))
        is_mapped = frame.point_ids >= 0
        colors = np.where(is_mapped[:, None], MAPPED, UNMAPPED)
        rr.log(
            "feed/keypoints", rr.Points2D(frame.features.raw_keypoints, colors=colors, radii=1.5)
        )
        rejected = frame.features.raw_keypoints[result.report.rejected]
        rr.log("feed/rejected", rr.Points2D(rejected, colors=REJECTED, radii=3.0))
        self._show_tracking(result)
        self._show_counters(result, slam_map, display_cloud)
        if result.is_keyframe or (map_changed and slam_map.keyframes):
            self.keyframe_updates += 1
            if self.keyframe_updates in FLOOR_FITS:
                self._lay_flat(slam_map)
            self._show_map(slam_map, display_cloud)
        if frame.T_cw is None:
            rr.log("map/world/camera", rr.Clear(recursive=True))
            return
        T_wc = invert_pose(frame.T_cw)
        if corrected_path is not None:
            self.path = list(corrected_path)
        else:
            self.path.append(T_wc[:3, 3])
        self._show_path()
        self._show_frustum("map/world/camera", T_wc, 0.15, CURRENT)
        targets = slam_map.positions[frame.point_ids[frame.tracked]][::6]
        rays = np.stack([np.broadcast_to(T_wc[:3, 3], targets.shape), targets], axis=1)
        rr.log("map/world/rays", rr.LineStrips3D(rays, colors=[*CURRENT, 25], radii=0.0005))

    def show_other_map(
        self,
        slam_map: SlamMap,
        display_cloud: tuple[np.ndarray, np.ndarray] | None,
        path: np.ndarray,
    ) -> None:
        """Replace the last map by the one that is saved. Call after the last frame."""
        rr.log("map/world/camera", rr.Clear(recursive=True))
        rr.log("map/world/rays", rr.Clear(recursive=True))
        self._lay_flat(slam_map)
        self._show_map(slam_map, display_cloud)
        self.path = list(path)
        self._show_path()

    def show_detailed(self, points: np.ndarray, colors: np.ndarray, radius: float) -> None:
        """Replace the sparse points by the detailed cloud. Call once, after the last frame."""
        for name in ("points", "display_cloud", "rays"):
            rr.log(f"map/world/{name}", rr.Clear(recursive=True))
        rr.log("map/world/detailed", rr.Points3D(points, colors=colors, radii=radius))

    def _lay_flat(self, slam_map: SlamMap) -> None:
        """Turn the map so that its floor is level. Orbiting needs to know where up is."""
        centers = [invert_pose(k.T_cw)[:3, 3] for k in slam_map.keyframes.values()]
        T_display_w = fit_floor(slam_map.positions[slam_map.alive], np.array(centers))
        # Static: it applies to the whole timeline, so scrubbing back does not tilt the map.
        rr.log(
            "map/world",
            rr.Transform3D(translation=T_display_w[:3, 3], mat3x3=T_display_w[:3, :3]),
            static=True,
        )

    def _show_map(
        self, slam_map: SlamMap, display_cloud: tuple[np.ndarray, np.ndarray] | None
    ) -> None:
        alive = np.flatnonzero(slam_map.alive)
        is_new = slam_map.created_by[alive] == max(slam_map.keyframes)
        colors = np.where(is_new[:, None], 255, slam_map.colors[alive])
        points = rr.Points3D(slam_map.positions[alive], colors=colors, radii=0.004)
        rr.log("map/world/points", points)
        for removed in self.shown_keyframes - slam_map.keyframes.keys():
            rr.log(f"map/world/keyframes/{removed}", rr.Clear(recursive=True))
        self.shown_keyframes = set(slam_map.keyframes)
        for keyframe in slam_map.keyframes.values():
            name = f"map/world/keyframes/{keyframe.id}"
            self._show_frustum(name, invert_pose(keyframe.T_cw), 0.05, KEYFRAME)
        if display_cloud is not None:
            positions, colors = display_cloud
            rr.log("map/world/display_cloud", rr.Points3D(positions, colors=colors, radii=0.002))

    def _show_path(self) -> None:
        if len(self.path) < 2:
            return
        points = np.array(self.path)
        segments = np.stack([points[:-1], points[1:]], axis=1)
        blend = np.linspace(0, 1, len(segments))[:, None]
        colors = ((1 - blend) * PATH_START + blend * PATH_END).astype(np.uint8)
        rr.log("map/world/path", rr.LineStrips3D(segments, colors=colors, radii=0.003))

    def _show_frustum(self, name: str, T_wc: np.ndarray, depth: float, color: list[int]) -> None:
        rr.log(name, rr.Transform3D(translation=T_wc[:3, 3], mat3x3=T_wc[:3, :3]))
        rr.log(
            name,
            rr.Pinhole(
                image_from_camera=self.camera.K,
                resolution=[self.camera.width, self.camera.height],
                image_plane_distance=depth,
                color=color,
            ),
        )

    def _show_tracking(self, result: FrameResult) -> None:
        rr.log("tracking/inliers", rr.Scalars(result.report.inliers))
        reason = result.report.reason.value if result.report.reason else ""
        state = result.status.value, reason
        if state == self.last_state:
            return  # a state lasts until the next change
        self.last_state = state
        rr.log("tracking/state/status", rr.StateChange(state=state[0]))
        rr.log("tracking/state/reason", rr.StateChange(state=reason))  # empty ends the state

    def _show_counters(
        self,
        result: FrameResult,
        slam_map: SlamMap,
        display_cloud: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        lines = [
            f"## {result.status.value}",
            f"- map points: {slam_map.num_points}",
            f"- keyframes: {len(slam_map.keyframes)}",
            f"- time per frame: {result.milliseconds:.0f} ms",
            f"- matches: {result.report.inliers} inliers, {len(result.report.rejected)} rejected",
        ]
        if result.report.reason is not None:
            lines.append(f"- **no pose: {result.report.reason.value}**")
        if result.report.relocalization:
            lines.append(f"- relocalization: {result.report.relocalization}")
        if display_cloud is not None:
            lines.append(f"- display cloud: {len(display_cloud[0])} points (not used for tracking)")
        lines += ["", "Feed: green is in the map, orange is not, red is a rejected match."]
        rr.log("counters", rr.TextDocument("\n".join(lines), media_type="text/markdown"))
