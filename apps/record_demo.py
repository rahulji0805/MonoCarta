"""Run SLAM and export the demo video (MP4) and a GIF. All data comes from the run itself."""

import argparse
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from monocarta.config import load_config
from monocarta.display import DisplayCloud, fit_floor
from monocarta.geometry import invert_pose, transform_points
from monocarta.recorder import GIF_SECONDS, SceneRenderer, Snapshot, VideoWriter, export_gif
from monocarta.sources import make_source
from monocarta.system import FrameResult, Slam, build_slam

SIZE = (1280, 720)
NEW_POINT_KEYFRAMES = 1  # points stay white until this many further keyframes exist
FINAL_ORBIT_SECONDS = 12  # one full turn around the finished map


def main() -> None:
    """Collect a snapshot per frame, then render them in a common floor-aligned view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="runs/demo", help="folder for demo.mp4 and demo.gif")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-display-cloud", action="store_true", help="show only the SLAM map")
    parser.add_argument(
        "--detailed", action="store_true", help="end with the detailed cloud (needs PyTorch)"
    )
    parser.add_argument("--color-by-height", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config(args.config)
    # All frames are drawn in the coordinates of the final map, so there must be only one.
    config.setdefault("tracker", {})["frames_before_new_map"] = sys.maxsize
    slam = build_slam(config, keep_images=True)
    cloud = None if args.no_display_cloud else DisplayCloud(slam.camera)
    snapshots, timestamps, path = [], [], []
    for frame in make_source(config["source"]):
        if args.max_frames is not None and frame.index >= args.max_frames:
            break
        result = slam.process(frame)
        if cloud is not None and result.is_keyframe:
            cloud.add_keyframe(slam.map, slam.reference)
        if result.frame.T_cw is not None:
            path.append(invert_pose(result.frame.T_cw)[:3, 3])
        snapshots.append(take_snapshot(slam, cloud, result, frame.image, np.array(path)))
        timestamps.append(frame.timestamp)
    if not slam.map.keyframes:
        raise SystemExit("the map was never initialized; nothing to record")

    final = final_snapshot(slam, cloud, snapshots[-1])
    final_note = "final map"
    if args.detailed:
        # Imported here because PyTorch is optional.
        from monocarta.dense import dense_cloud

        points, colors = dense_cloud(slam.camera, slam.map)
        final = replace(
            final, display_points=points, display_colors=colors, T_cw=None, is_detailed=True
        )
        final_note = "detailed view, computed after the last frame"
    centers = slam.trajectory().centers_w
    renderer = make_renderer(slam, final, centers, args.color_by_height)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fps = 1 / np.median(np.diff(timestamps))
    slowdown = np.mean([s.milliseconds for s in snapshots]) * fps / 1000
    seconds = len(snapshots) / fps + FINAL_ORBIT_SECONDS
    gif_speed = max(seconds / GIF_SECONDS, 1.0)
    note = (
        f"playback: MP4 at camera speed, GIF at {gif_speed:.1f}x; "
        f"processing took {slowdown:.1f}x as long as the recording"
    )
    writer = VideoWriter(output / "demo.mp4", SIZE, fps)
    for index, snapshot in enumerate(snapshots):
        writer.write(renderer.draw(snapshot, orbit_angle(index / fps), note))
    end = len(snapshots) / fps
    for index in range(int(FINAL_ORBIT_SECONDS * fps)):
        angle = orbit_angle(end) + 360 * index / fps / FINAL_ORBIT_SECONDS
        writer.write(renderer.draw(final, angle, final_note))
    writer.close()
    export_gif(output / "demo.mp4", output / "demo.gif")
    print(f"wrote {output / 'demo.mp4'} and {output / 'demo.gif'}")


def orbit_angle(seconds: float) -> float:
    """Slow swing, so the map is seen from several sides without making viewers dizzy."""
    return -25 + 35 * np.sin(2 * np.pi * seconds / 30)


def take_snapshot(
    slam: Slam, cloud: DisplayCloud | None, result: FrameResult, image: np.ndarray, path: np.ndarray
) -> Snapshot:
    """Copy what the viewer shows, because the map keeps changing."""
    frame, slam_map = result.frame, slam.map
    alive = np.flatnonzero(slam_map.alive)
    newest = max(slam_map.keyframes, default=0)
    display_points, display_colors = (
        cloud.points(slam_map) if cloud is not None else (np.empty((0, 3)), np.empty((0, 3), int))
    )
    poses = [k.T_cw.copy() for k in slam_map.keyframes.values()]
    return Snapshot(
        image=image,
        status=result.status.value,
        T_cw=None if frame.T_cw is None else frame.T_cw.copy(),
        keypoints=frame.features.raw_keypoints,
        is_mapped=frame.point_ids >= 0,
        tracked_points=slam_map.positions[frame.point_ids[frame.tracked]],
        points=slam_map.positions[alive].copy(),
        colors=slam_map.colors[alive],
        is_new=slam_map.created_by[alive] > newest - NEW_POINT_KEYFRAMES,
        display_points=display_points,
        display_colors=display_colors,
        path=path.reshape(-1, 3),
        keyframe_poses=np.array(poses).reshape(-1, 4, 4),
        milliseconds=result.milliseconds,
    )


def final_snapshot(slam: Slam, cloud: DisplayCloud | None, last: Snapshot) -> Snapshot:
    """The finished map: corrected path, and the display cloud rebuilt with the final poses."""
    fields = {**vars(last), "path": slam.trajectory().centers_w}
    fields["is_new"] = np.zeros(len(last.points), bool)
    if cloud is not None:
        cloud.rebuild(slam.map)
        fields["display_points"], fields["display_colors"] = cloud.points(slam.map)
    return Snapshot(**fields)


def make_renderer(
    slam: Slam, final: Snapshot, centers: np.ndarray, color_by_height: bool
) -> SceneRenderer:
    """Choose floor, focus and distance from the final map."""
    T_display_w = fit_floor(final.points, centers)
    points = transform_points(T_display_w, final.points)
    path = transform_points(T_display_w, centers)
    # Looking between the scene and the path keeps the camera itself in the picture.
    focus = 0.75 * np.median(points, axis=0) + 0.25 * np.median(path, axis=0)
    spread = np.percentile(np.linalg.norm(points - focus, axis=1), 85)
    reach = np.percentile(np.linalg.norm(path - focus, axis=1), 95)
    radius = 1.5 * max(spread, reach)
    return SceneRenderer(slam.camera, T_display_w, focus, radius, SIZE, color_by_height)


if __name__ == "__main__":
    main()
