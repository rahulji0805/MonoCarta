"""Run Monocarta on a video, an image folder or a dataset, as described by a config file."""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

# Our matrices are small. With one thread per core, BLAS spends its time synchronizing.
# This must be set before NumPy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from monocarta.cloud import CleanupConfig
from monocarta.config import load_config
from monocarta.diagnostics import TrackingLog
from monocarta.display import DisplayCloud
from monocarta.evaluate import write_tum_trajectory
from monocarta.export import camera_source, export_results
from monocarta.profiles import list_profiles, load_profile, use_profile
from monocarta.profiling import attach_timer
from monocarta.quickstart import GUESSED_CAMERA, config_for_video
from monocarta.sources import make_source
from monocarta.system import Status, build_slam


def parse_arguments() -> argparse.Namespace:
    """Read the command line, and refuse options that would have no effect."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="YAML file, see configs/")
    source.add_argument("--video", type=Path, help="a video; without --camera, a guess is used")
    source.add_argument(
        "--list-cameras", action="store_true", help="show the stored camera profiles and stop"
    )
    parser.add_argument("--camera", metavar="NAME", help="camera profile, see apps/calibrate.py")
    parser.add_argument("--output", default="runs/latest", help="folder for the results")
    parser.add_argument("--max-frames", type=int, help="stop early")
    parser.add_argument(
        "--frontend", choices=["orb", "aliked_lightglue"], help="override the config"
    )
    parser.add_argument("--viewer", action="store_true", help="open the live Rerun viewer")
    parser.add_argument("--save-rrd", metavar="FILE", help="write a Rerun recording instead")
    parser.add_argument("--display-cloud", action="store_true", help="add denser points (viewer)")
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="after the last frame, build a detailed cloud (needs PyTorch, best on a GPU)",
    )
    parser.add_argument(
        "--export", action="store_true", help="save the clouds as PLY, and metadata.json"
    )
    parser.add_argument(
        "--profile", action="store_true", help="measure the time of every stage (profile.json)"
    )
    clean = parser.add_argument_group(
        "clean-up of the exported clouds",
        "Off by default. The raw files are kept, and the map itself never changes. "
        "FRACTION is relative to the size of the scene.",
    )
    clean.add_argument(
        "--clean-outliers",
        metavar="STD",
        type=float,
        nargs="?",
        const=2.0,
        help="drop points unusually far from their neighbours (default 2 deviations)",
    )
    clean.add_argument(
        "--clean-radius",
        metavar="FRACTION",
        type=float,
        nargs="?",
        const=0.05,
        help="drop points with hardly any neighbours within this distance (default 0.05)",
    )
    clean.add_argument(
        "--voxel",
        metavar="FRACTION",
        type=float,
        nargs="?",
        const=0.01,
        help="average the points in cubes of this size (default 0.01)",
    )
    args = parser.parse_args()
    try:
        args.cleanup = CleanupConfig(
            outlier_std=args.clean_outliers, radius=args.clean_radius, voxel=args.voxel
        )
    except ValueError as error:
        parser.error(str(error))
    if args.cleanup.enabled and not args.export:
        parser.error("the clean-up options change exported files only: add --export")
    if args.detailed and not (args.export or args.viewer or args.save_rrd):
        parser.error("--detailed needs --viewer, --save-rrd or --export")
    return args


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    """The config of the run: from a file or for a video, with the chosen camera and frontend."""
    profile = load_profile(args.camera) if args.camera else None
    if args.video:
        config = config_for_video(args.video, profile)
    else:
        config = load_config(args.config)
        if profile is not None:
            size = config["camera"]["width"], config["camera"]["height"]
            config = use_profile(config, profile, *size)
    if args.frontend is not None:
        config["frontend"] = {"type": args.frontend}
    if camera_source(config) == "guessed":
        print(f"WARNING: {GUESSED_CAMERA}")
    return config


def main() -> None:
    """Process every frame, then save the results and print a summary."""
    args = parse_arguments()
    if args.list_cameras:
        for profile in list_profiles():
            print(profile.describe())
        return
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = make_config(args)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    show = args.viewer or args.save_rrd is not None
    cloud = None
    slam = build_slam(config, keep_images=args.detailed or (show and args.display_cloud))
    if show:
        # Imported here so that Rerun is needed only when it is used.
        from monocarta.viewer import RerunViewer

        viewer = RerunViewer(slam.camera, args.save_rrd)
        cloud = DisplayCloud(slam.camera) if args.display_cloud else None
    timer = attach_timer(slam) if args.profile else None
    times = []
    log = TrackingLog()
    for frame in make_source(config["source"]):
        if args.max_frames is not None and frame.index >= args.max_frames:
            break
        result = slam.process(frame)
        times.append(result.milliseconds)
        log.add(result)
        if show:
            if cloud is not None and result.is_keyframe:
                cloud.add_keyframe(slam.map, slam.reference)
            points = cloud.points(slam.map) if cloud is not None else None
            path = slam.trajectory().centers_w if result.is_keyframe else None
            viewer.show(result, slam.map, frame.image, points, path)
        if frame.index % 100 == 0:
            print(
                f"frame {frame.index:5d}  {result.status.value:12s}  "
                f"{len(slam.map.keyframes):4d} keyframes  {slam.map.num_points:6d} points  "
                f"{np.mean(times[-100:]):6.1f} ms"
            )

    trajectory = slam.trajectory()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_tum_trajectory(output / "trajectory.txt", trajectory)
    log.finish(slam.has_pose())
    log.write_csv(output / "frames.csv")
    total = len(times)
    print(f"final status     {slam.status.value if total else Status.LOST.value}")
    print(f"tracked frames   {len(trajectory.timestamps)}/{total}")
    print(f"time per frame   {np.mean(times):.1f} ms mean, {np.median(times):.1f} ms median")
    if slam.mapper.ba_times_ms:
        print(f"local BA         {np.mean(slam.mapper.ba_times_ms):.1f} ms per keyframe")
    print(f"loops closed     {len(slam.loop_closer.closed)}")
    print("\n".join(log.summary()))
    print(f"trajectory       {output / 'trajectory.txt'}")
    print(f"frame details    {output / 'frames.csv'}")
    if timer is not None:
        (output / "profile.json").write_text(json.dumps(timer.report(), indent=1) + "\n")
        print(timer.table())
    detailed = None
    if args.detailed:
        # Imported here because PyTorch is optional.
        from monocarta.dense import dense_cloud

        print("detailed view    building")
        start = time.perf_counter()
        detailed = dense_cloud(slam.camera, slam.map)
        if show:
            viewer.show_detailed(*detailed, radius=0.002)
        print(f"detailed view    {len(detailed[0])} points in {time.perf_counter() - start:.0f} s")
    if args.export:
        print_export(output, export_results(output, slam, config, detailed, args.cleanup))


def print_export(folder: Path, metadata: dict[str, Any]) -> None:
    """List the written files and what the clean-up removed."""
    for name, cloud in metadata["clouds"].items():
        if cloud["file"] is None:
            print(f"exported         no {name} cloud: it has no points")
            continue
        print(f"exported         {folder / cloud['file']} ({cloud['points']} points)")
        if "cleaned" in cloud:
            cleaned = cloud["cleaned"]
            removed = ", ".join(f"{k} -{n}" for k, n in cleaned["removed"].items())
            path = folder / cleaned["file"]
            print(f"exported         {path} ({cleaned['points']} points: {removed})")
    print(f"exported         {folder / 'metadata.json'}")


if __name__ == "__main__":
    main()
