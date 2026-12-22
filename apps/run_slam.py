"""Run Monocarta on a video, an image folder or a dataset, as described by a config file."""

import argparse
import logging
import os
import time
from pathlib import Path

# Our matrices are small. With one thread per core, BLAS spends its time synchronizing.
# This must be set before NumPy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from monocarta.config import load_config
from monocarta.display import DisplayCloud
from monocarta.evaluate import write_tum_trajectory
from monocarta.sources import make_source
from monocarta.system import Status, build_slam


def main() -> None:
    """Process every frame, then save the trajectory and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file, see configs/")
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
        help="after the last frame, show a detailed cloud (viewer; needs PyTorch, best on a GPU)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config(args.config)
    if args.frontend is not None:
        config["frontend"] = {"type": args.frontend}
    show = args.viewer or args.save_rrd is not None
    cloud = None
    slam = build_slam(config, keep_images=show and (args.display_cloud or args.detailed))
    if show:
        # Imported here so that Rerun is needed only when it is used.
        from monocarta.viewer import RerunViewer

        viewer = RerunViewer(slam.camera, args.save_rrd)
        cloud = DisplayCloud(slam.camera) if args.display_cloud else None
    times = []
    for frame in make_source(config["source"]):
        if args.max_frames is not None and frame.index >= args.max_frames:
            break
        result = slam.process(frame)
        times.append(result.milliseconds)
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
    total = len(times)
    print(f"final status     {slam.status.value if total else Status.LOST.value}")
    print(f"tracked frames   {len(trajectory.timestamps)}/{total}")
    print(f"time per frame   {np.mean(times):.1f} ms mean, {np.median(times):.1f} ms median")
    if slam.mapper.ba_times_ms:
        print(f"local BA         {np.mean(slam.mapper.ba_times_ms):.1f} ms per keyframe")
    print(f"loops closed     {len(slam.loop_closer.closed)}")
    print(f"trajectory       {output / 'trajectory.txt'}")
    if show and args.detailed:
        # Imported here because PyTorch is optional.
        from monocarta.dense import dense_cloud

        print("detailed view    building")
        start = time.perf_counter()
        points, colors = dense_cloud(slam.camera, slam.map)
        viewer.show_detailed(points, colors, radius=0.002)
        print(f"detailed view    {len(points)} points in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
