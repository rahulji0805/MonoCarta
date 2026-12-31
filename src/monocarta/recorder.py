"""Renders a finished run to video with a slowly orbiting camera.

This is a small software renderer. Rerun is the interactive viewer, but it cannot export a
video from a script, and this way the recording needs no display.
"""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from monocarta.camera import Camera
from monocarta.geometry import invert_pose, make_pose, transform_points

# Colors are BGR, as everywhere in OpenCV.
BACKGROUND = (0x15, 0x11, 0x0F)
GRID = (0x2C, 0x24, 0x20)
KEYFRAME = (0xAE, 0x7F, 0x5B)
CURRENT = (0x4D, 0xB7, 0xFF)
PATH_START = np.array([0xE0, 0x8A, 0x3C])
PATH_END = np.array([0x30, 0x90, 0xFF])
MAPPED = (0x7A, 0xE0, 0x6A)
UNMAPPED = (0x3C, 0x9A, 0xFF)
TEXT = (0xD8, 0xD8, 0xD8)
NEAR = 0.05
GIF_SECONDS = 14


@dataclass(frozen=True)
class Snapshot:
    """Everything shown for one frame, copied from the live system at that moment."""

    image: np.ndarray  # BGR
    status: str
    T_cw: np.ndarray | None
    keypoints: np.ndarray  # (K, 2) raw pixels
    is_mapped: np.ndarray  # (K,) bool
    tracked_points: np.ndarray  # (T, 3)
    points: np.ndarray  # (N, 3)
    colors: np.ndarray  # (N, 3) RGB
    is_new: np.ndarray  # (N,) bool, drawn white
    display_points: np.ndarray  # (D, 3), the optional display cloud
    display_colors: np.ndarray  # (D, 3) RGB
    path: np.ndarray  # (P, 3) camera centres so far
    keyframe_poses: np.ndarray  # (F, 4, 4) T_cw
    milliseconds: float
    is_detailed: bool = False  # display_points are the detailed cloud, shown on its own


class SceneRenderer:
    """Draws snapshots in display coordinates (z up, floor at z = 0)."""

    def __init__(
        self,
        camera: Camera,
        T_display_w: np.ndarray,
        focus: np.ndarray,
        radius: float,
        size: tuple[int, int] = (1280, 720),
        color_by_height: bool = False,
    ) -> None:
        self.camera = camera
        self.T_display_w = T_display_w
        self.focus = focus
        self.radius = radius
        self.width, self.height = size
        self.color_by_height = color_by_height
        focal = 0.9 * self.width
        self.view = Camera(
            focal, focal, self.width * 0.55, self.height * 0.52, self.width, self.height
        )

    def draw(self, snapshot: Snapshot, angle_deg: float, note: str = "") -> np.ndarray:
        """Render one frame (H, W, 3) BGR from an orbit angle."""
        canvas = np.full((self.height, self.width, 3), BACKGROUND, np.uint8)
        T_vw = orbit_pose(self.focus, self.radius, angle_deg) @ self.T_display_w
        self._draw_grid(canvas, T_vw @ invert_pose(self.T_display_w))
        self._draw_points(canvas, T_vw, snapshot.display_points, snapshot.display_colors, 0.6)
        if not snapshot.is_detailed:
            colors = np.where(snapshot.is_new[:, None], 255, snapshot.colors)
            self._draw_points(canvas, T_vw, snapshot.points, colors, 0.9)
        for T_cw in snapshot.keyframe_poses:
            self._draw_frustum(canvas, T_vw, T_cw, 0.02 * self.radius, KEYFRAME, 1)
        self._draw_path(canvas, T_vw, snapshot.path)
        if snapshot.T_cw is not None:
            self._draw_rays(canvas, T_vw, snapshot)
            self._draw_frustum(canvas, T_vw, snapshot.T_cw, 0.05 * self.radius, CURRENT, 2)
        self._draw_feed(canvas, snapshot)
        self._draw_counters(canvas, snapshot, note)
        return canvas

    def _draw_points(
        self, canvas: np.ndarray, T_vw: np.ndarray, points: np.ndarray, rgb: np.ndarray, size: float
    ) -> None:
        points_view = transform_points(T_vw, points)
        pixels = self.view.project(points_view)
        visible = (points_view[:, 2] > NEAR) & self.view.contains(pixels)
        if self.color_by_height:
            rgb = _height_colors(transform_points(self.T_display_w, points)[:, 2], self.radius)
        points_view, pixels, bgr = points_view[visible], pixels[visible], rgb[visible][:, ::-1]
        # Painting from far to near makes closer points cover those behind them.
        order = np.argsort(-points_view[:, 2])
        columns, rows = pixels[order].astype(int).T
        bgr = bgr[order]
        half = np.clip(np.rint(size * self.radius / points_view[order, 2]), 0, 3).astype(int)
        reach = range(-half.max(initial=0), half.max(initial=0) + 1)
        for dy in reach:
            for dx in reach:
                covers = max(abs(dx), abs(dy)) <= half
                y = np.clip(rows[covers] + dy, 0, self.height - 1)
                x = np.clip(columns[covers] + dx, 0, self.width - 1)
                canvas[y, x] = bgr[covers]

    def _draw_segments(
        self,
        canvas: np.ndarray,
        T_vw: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        colors: np.ndarray | tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        """Draw 3D segments (S, 3) to (S, 3), cut at the near plane."""
        a, b = transform_points(T_vw, starts), transform_points(T_vw, ends)
        keep = (a[:, 2] > NEAR) | (b[:, 2] > NEAR)
        a, b = a[keep], b[keep]
        colors = np.broadcast_to(np.asarray(colors), (len(starts), 3))[keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (NEAR * 1.01 - a[:, 2]) / (b[:, 2] - a[:, 2])
            cut = a + t[:, None] * (b - a)  # only used where one end is behind the near plane
        a, b = (
            np.where(a[:, 2:] > NEAR, a, cut),
            np.where(b[:, 2:] > NEAR, b, cut),
        )
        limit = 20_000  # OpenCV overflows on far-away end points
        first = np.clip(np.nan_to_num(self.view.project(a)), -limit, limit)
        second = np.clip(np.nan_to_num(self.view.project(b)), -limit, limit)
        # OpenCV takes sub-pixel positions as integers with 4 fractional bits here.
        for p, q, color in zip(first * 16, second * 16, colors, strict=True):
            cv2.line(
                canvas,
                (int(p[0]), int(p[1])),
                (int(q[0]), int(q[1])),
                [int(c) for c in color],
                thickness,
                cv2.LINE_AA,
                shift=4,
            )

    def _draw_grid(self, canvas: np.ndarray, T_vd: np.ndarray) -> None:
        reach, count = 2.0 * self.radius, 12
        ticks = np.linspace(-reach, reach, 2 * count + 1)
        low, high, zero = np.full_like(ticks, -reach), np.full_like(ticks, reach), 0 * ticks
        center = np.array([self.focus[0], self.focus[1], 0.0])
        for start, end in (
            (np.column_stack([ticks, low, zero]), np.column_stack([ticks, high, zero])),
            (np.column_stack([low, ticks, zero]), np.column_stack([high, ticks, zero])),
        ):
            self._draw_segments(canvas, T_vd, start + center, end + center, GRID)

    def _draw_path(self, canvas: np.ndarray, T_vw: np.ndarray, path: np.ndarray) -> None:
        if len(path) < 2:
            return
        blend = np.linspace(0, 1, len(path) - 1)[:, None]
        colors = (1 - blend) * PATH_START + blend * PATH_END
        self._draw_segments(canvas, T_vw, path[:-1], path[1:], colors, 2)

    def _draw_frustum(
        self,
        canvas: np.ndarray,
        T_vw: np.ndarray,
        T_cw: np.ndarray,
        depth: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        w, h = self.camera.width, self.camera.height
        corners = self.camera.rays(np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
        # `depth` is in display units, which equal map units because the floor pose is rigid.
        corners_w = transform_points(
            invert_pose(T_cw), depth * np.column_stack([corners, np.ones(4)])
        )
        center = np.broadcast_to(invert_pose(T_cw)[:3, 3], (4, 3))
        self._draw_segments(canvas, T_vw, center, corners_w, color, thickness)
        self._draw_segments(canvas, T_vw, corners_w, np.roll(corners_w, -1, 0), color, thickness)

    def _draw_rays(self, canvas: np.ndarray, T_vw: np.ndarray, snapshot: Snapshot) -> None:
        targets = snapshot.tracked_points[::6]  # every ray would hide the map
        layer = canvas.copy()
        center = np.broadcast_to(invert_pose(snapshot.T_cw)[:3, 3], targets.shape)
        self._draw_segments(layer, T_vw, center, targets, CURRENT)
        cv2.addWeighted(layer, 0.12, canvas, 0.88, 0, dst=canvas)

    def _draw_feed(self, canvas: np.ndarray, snapshot: Snapshot) -> None:
        image = snapshot.image.copy()
        scale = 0.3 * self.width / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for mapped, color in ((False, UNMAPPED), (True, MAPPED)):
            for x, y in snapshot.keypoints[snapshot.is_mapped == mapped] * scale:
                cv2.circle(image, (int(x), int(y)), 1, color, -1, cv2.LINE_AA)
        h, w = image.shape[:2]
        h = min(h, self.height - 32)
        canvas[16 : 16 + h, 16 : 16 + w] = image[:h]
        cv2.rectangle(canvas, (15, 15), (16 + w, 16 + h), KEYFRAME, 1)

    def _draw_counters(self, canvas: np.ndarray, snapshot: Snapshot, note: str) -> None:
        lines = [
            (snapshot.status, CURRENT if snapshot.status == "TRACKING" else (0x50, 0x50, 0xFF)),
            (f"map points  {len(snapshot.points)}", TEXT),
            (f"keyframes   {len(snapshot.keyframe_poses)}", TEXT),
            (f"time/frame  {snapshot.milliseconds:.0f} ms", TEXT),
        ]
        if len(snapshot.display_points):
            name = "detailed view" if snapshot.is_detailed else "display cloud"
            lines.append((f"{name}  {len(snapshot.display_points)}", (0x90, 0x90, 0x90)))
        for row, (text, color) in enumerate(lines):
            self._text(canvas, text, (self.width - 215, 34 + 24 * row), color)
        self._text(canvas, note, (18, self.height - 18), (0x90, 0x90, 0x90))

    @staticmethod
    def _text(canvas: np.ndarray, text: str, origin: tuple[int, int], color: tuple) -> None:
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def orbit_pose(
    focus: np.ndarray, radius: float, angle_deg: float, pitch_deg: float = 32
) -> np.ndarray:
    """T_view_display of a camera circling the focus point, looking at it, with z up."""
    yaw, pitch = np.deg2rad(angle_deg), np.deg2rad(pitch_deg)
    # Angle 0 looks along +y, the direction in which the first camera saw the scene.
    offset = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    center = focus + radius * offset
    z_axis = -offset
    x_axis = np.cross(z_axis, [0.0, 0.0, 1.0])
    x_axis = x_axis / np.linalg.norm(x_axis)
    R = np.stack([x_axis, np.cross(z_axis, x_axis), z_axis])
    return make_pose(R, -R @ center)


class VideoWriter:
    """Streams BGR frames to ffmpeg as H.264, which browsers and GitHub can play."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("recording needs ffmpeg")
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        command += ["-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-"]
        command += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        """Append one frame."""
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        """Finish the file."""
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def export_gif(video: Path, gif: Path, seconds: float = GIF_SECONDS, width: int = 560) -> None:
    """Make a README-sized GIF by speeding up the whole video to the given length."""
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    duration = float(subprocess.run([*probe, video], capture_output=True, check=True).stdout)
    filters = (
        f"setpts=PTS*{min(seconds / duration, 1.0):.5f},fps=8,scale={width}:-1:flags=lanczos,"
        "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", filters, gif], check=True)


def _height_colors(heights: np.ndarray, radius: float) -> np.ndarray:
    """Blue (low) to red (high) RGB colors."""
    level = np.clip(heights / (0.5 * radius) + 0.1, 0, 1)
    ramp = cv2.applyColorMap((255 * level).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    return ramp.reshape(-1, 3)[:, ::-1]
