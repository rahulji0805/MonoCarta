"""Calibrate a camera from a video of a chessboard and print the config section.

Record 20 to 40 seconds with the same phone settings as the SLAM video (focus, zoom,
resolution, orientation, stabilization off). Tilt the board and cover the image corners.
"""

import argparse
from dataclasses import asdict

import yaml

from monocarta.calibration import calibrate, find_board, select_diverse_views
from monocarta.sources import VideoSource


def main() -> None:
    """Detect the board in every n-th frame, calibrate, and print YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--corners", default="9x6", help="INNER corners, columns x rows")
    parser.add_argument("--width", type=int, default=960, help="must match source.width")
    parser.add_argument("--every", type=int, default=10, help="use every n-th frame")
    args = parser.parse_args()
    columns, rows = (int(n) for n in args.corners.split("x"))

    views, checked, size = [], 0, (0, 0)
    for frame in VideoSource(args.video, args.width):
        if frame.index % args.every:
            continue
        checked += 1
        size = frame.image.shape[1], frame.image.shape[0]
        corners = find_board(frame.image, (columns, rows))
        if corners is not None:
            views.append(corners)
    kept = select_diverse_views(views)
    print(f"# board found in {len(views)} of {checked} frames, {len(kept)} different views used")
    result = calibrate(kept, (columns, rows), *size)
    print(f"# RMS error {result.rms_error:.3f} px (below 0.5 is good, above 1.0 record again)")
    camera = {**asdict(result.camera), "dist_coeffs": list(result.camera.dist_coeffs)}
    print(yaml.safe_dump({"camera": camera}, sort_keys=False))


if __name__ == "__main__":
    main()
