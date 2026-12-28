"""Run Monocarta on a video, an image folder or a dataset, as described by a config file."""

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

# Our matrices are small. With one thread per core, BLAS spends its time synchronizing.
# This must be set before NumPy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from monocarta.cloud import CleanupConfig, clean_cloud
from monocarta.config import load_config
from monocarta.diagnostics import TrackingLog
from monocarta.display import DisplayCloud
from monocarta.evaluate import write_tum_trajectory
from monocarta.export import camera_source, export_results
from monocarta.mesh import Mesh, build_mesh
from monocarta.paths import CALIBRATE_COMMAND, allow_any_file_name, install_hint
from monocarta.profiles import load_profile, print_profiles, use_profile
from monocarta.profiling import attach_timer
from monocarta.quickstart import GUESSED_CAMERA, config_for_video, config_for_webcam
from monocarta.sources import FrameSource, make_source
from monocarta.system import Slam, Status, build_slam
from monocarta.webcam import WebcamSource


def parse_arguments() -> argparse.Namespace:
    """Read the command line, and refuse options that would have no effect."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="YAML file, see configs/")
    source.add_argument("--video", type=Path, help="a video; without --camera, a guess is used")
    source.add_argument(
        "--webcam",
        metavar="DEVICE",
        nargs="?",
        const="0",
        help="a live camera: its number (default 0) or address. Stop with Ctrl+C",
    )
    source.add_argument(
        "--list-cameras", action="store_true", help="show the stored camera profiles and stop"
    )
    parser.add_argument("--camera", metavar="NAME", help=f"camera profile, see {CALIBRATE_COMMAND}")
    parser.add_argument(
        "--webcam-size", metavar="WIDTHxHEIGHT", help="ask the camera for this image size"
    )
    parser.add_argument("--output", default="runs/latest", help="folder for the results")
    parser.add_argument("--max-frames", type=int, help="stop early")
    parser.add_argument(
        "--frontend", choices=["orb", "aliked_lightglue", "xfeat"], help="override the config"
    )
    parser.add_argument("--viewer", action="store_true", help="open the live Rerun viewer")
    parser.add_argument("--save-rrd", metavar="FILE", help="write a Rerun recording instead")
    parser.add_argument("--display-cloud", action="store_true", help="add denser points (viewer)")
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="after the last frame, build a detailed cloud (needs PyTorch, best on a GPU)",
    )
    parser.add_argument("--stop-on-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--export", action="store_true", help="save the clouds as PLY, and metadata.json"
    )
    parser.add_argument(
        "--profile", action="store_true", help="measure the time of every stage (profile.json)"
    )
    parser.add_argument(
        "--mesh",
        action="store_true",
        help="also export a surface of the detailed cloud (needs --detailed --export)",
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
    # Checked now, because the detailed view would otherwise fail only after the last frame.
    if (args.viewer or args.save_rrd) and find_spec("rerun") is None:
        parser.error(f"the 3D view needs Rerun: {install_hint('viewer')}")
    if args.detailed and find_spec("torch") is None:
        parser.error(f"--detailed needs PyTorch: {install_hint('learned')}")
    if args.mesh:
        if not (args.detailed and args.export):
            parser.error("--mesh is made from the detailed cloud: add --detailed --export")
        if find_spec("skimage") is None:
            parser.error(f"--mesh needs scikit-image: {install_hint('mesh')}")
    if args.cleanup.enabled and not args.export:
        parser.error("the clean-up options change exported files only: add --export")
    if args.detailed and not (args.export or args.viewer or args.save_rrd):
        parser.error("--detailed needs --viewer, --save-rrd or --export")
    return args


class StopRequest:
    """The first Ctrl+C ends the run after the current frame, and everything is still saved.
    The second one stops the program at once."""

    def __init__(self, source: FrameSource, listen: bool) -> None:
        """With `listen`, the line "stop" on the standard input does the same. The start screen
        uses this, because Windows has no gentle way to end another program."""
        self.source = source
        self.requested = False
        signal.signal(signal.SIGINT, self._handle)
        if listen:
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for line in sys.stdin:
            if line.strip() == "stop":
                self.request()

    def _handle(self, *_: object) -> None:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        self.request()

    def request(self) -> None:
        """End the run after the current frame."""
        self.requested = True
        if isinstance(self.source, WebcamSource):
            self.source.stop()  # it may be waiting for an image


def open_webcam(args: argparse.Namespace) -> WebcamSource:
    """Open the camera first, because its image size is needed for the config."""
    device = int(args.webcam) if args.webcam.isdecimal() else args.webcam
    try:
        size = tuple(int(n) for n in args.webcam_size.split("x")) if args.webcam_size else None
        if size is not None and len(size) != 2:
            raise ValueError
    except ValueError:
        raise ValueError(f"--webcam-size must look like 1280x720, got {args.webcam_size}") from None
    return WebcamSource(device, capture_size=size)


def make_config(args: argparse.Namespace, webcam: WebcamSource | None) -> dict[str, Any]:
    """The config of the run: from a file or for a video, with the chosen camera and frontend."""
    profile = load_profile(args.camera) if args.camera else None
    if webcam is not None:
        config = config_for_webcam(webcam.device, *webcam.capture_size, profile)
        webcam.width = config["source"]["width"]
    elif args.video:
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
    allow_any_file_name()
    args = parse_arguments()
    if args.list_cameras:
        print_profiles()
        return
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    webcam = None
    try:
        webcam = open_webcam(args) if args.webcam is not None else None
        config = make_config(args, webcam)
    except (OSError, ValueError) as error:
        if webcam is not None:
            webcam.stop()
        raise SystemExit(f"error: {error}") from error
    show = args.viewer or args.save_rrd is not None
    cloud = None
    slam = build_slam(
        config,
        keep_images=args.detailed or (show and args.display_cloud),
    )
    if show:
        # Imported here so that Rerun is needed only when it is used.
        from monocarta.viewer import RerunViewer

        viewer = RerunViewer(slam.camera, args.save_rrd)
        cloud = DisplayCloud(slam.camera) if args.display_cloud else None
    timer = attach_timer(slam) if args.profile else None
    times = []
    shown_map = slam.map
    log = TrackingLog()
    source = webcam or make_source(config["source"])
    stop = StopRequest(source, args.stop_on_stdin)
    for frame in source:
        if stop.requested or (args.max_frames is not None and frame.index >= args.max_frames):
            break
        result = slam.process(frame)
        times.append(result.milliseconds)
        log.add(result)
        if show:
            if cloud is not None and result.is_keyframe:
                cloud.add_keyframe(slam.map, slam.reference)
            points = cloud.points(slam.map) if cloud is not None else None
            new_path = result.is_keyframe or slam.map is not shown_map
            path = slam.trajectory().centers_w if new_path else None
            shown_map = slam.map
            viewer.show(result, slam.map, frame.image, points, path)
        if frame.index % 100 == 0:
            print(
                f"frame {frame.index:5d}  {result.status.value:12s}  "
                f"{len(slam.map.keyframes):4d} keyframes  {slam.map.num_points:6d} points  "
                f"{np.mean(times[-100:]):6.1f} ms"
            )

    stop.request()  # a webcam would go on otherwise
    map_changed = slam.finish()
    trajectory = slam.trajectory()
    if show and map_changed:
        points = cloud.points(slam.map) if cloud is not None else None
        viewer.show_other_map(slam.map, points, trajectory.centers_w)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_tum_trajectory(output / "trajectory.txt", trajectory)
    log.finish(slam.has_pose(), slam.in_other_map())
    log.write_csv(output / "frames.csv")
    total = len(times)
    print(f"final status     {slam.status.value if total else Status.LOST.value}")
    print(f"tracked frames   {len(trajectory.timestamps)}/{total}")
    if times:
        print(f"time per frame   {np.mean(times):.1f} ms mean, {np.median(times):.1f} ms median")
    if webcam is not None:
        print(f"dropped frames   {webcam.dropped} (the camera was faster than the processing)")
        if webcam.failure:
            print(f"camera           {webcam.failure}")
    if slam.mapper.ba_times_ms:
        print(f"local BA         {np.mean(slam.mapper.ba_times_ms):.1f} ms per keyframe")
    print(f"loops closed     {len(slam.loop_closer.closed)}")
    if len(slam.maps) > 1:
        print(f"maps             {len(slam.maps)} without a connection; only the longest is saved")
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
        dropped = None if webcam is None else webcam.dropped
        mesh = make_mesh(slam, detailed, args.cleanup) if args.mesh else None
        metadata = export_results(output, slam, config, detailed, args.cleanup, dropped, mesh)
        print_export(output, metadata)


def make_mesh(slam: Slam, detailed: tuple[np.ndarray, np.ndarray], cleanup: CleanupConfig) -> Mesh:
    """Surface of the detailed cloud, cleaned first if the user asked for that."""
    print("mesh             building")
    start = time.perf_counter()
    cloud = clean_cloud(*detailed, cleanup)
    centers = np.array([k.center_w for k in slam.map.keyframes.values()]).reshape(-1, 3)
    mesh = build_mesh(cloud.points, cloud.colors, centers)
    print(f"mesh             {len(mesh.faces)} faces in {time.perf_counter() - start:.0f} s")
    return mesh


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
    if "mesh" in metadata:
        mesh = metadata["mesh"]
        if mesh["file"] is None:
            print("exported         no mesh: the detailed cloud has too few points")
        else:
            print(f"exported         {folder / mesh['file']} ({mesh['faces']} faces)")
    print(f"exported         {folder / 'metadata.json'}")


if __name__ == "__main__":
    main()
