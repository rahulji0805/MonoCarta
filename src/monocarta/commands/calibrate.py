"""Calibrate a camera from a video of a chessboard. Print the result, or save it under a name.

Record 20 to 40 seconds with the same phone settings as the SLAM video (focus, zoom,
resolution, orientation, stabilization off). Tilt the board and cover the image corners.
"""

import argparse
from dataclasses import asdict

import yaml

from monocarta.calibration import calibrate, find_board, select_diverse_views
from monocarta.paths import allow_any_file_name
from monocarta.profiles import print_profiles, save_profile
from monocarta.sources import VideoSource


def main() -> None:
    """Detect the board in every n-th frame, calibrate, and print YAML or save a profile."""
    allow_any_file_name()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?")
    parser.add_argument("--save", metavar="NAME", help="store as a camera profile")
    parser.add_argument("--overwrite", action="store_true", help="replace a profile of that name")
    parser.add_argument("--list", action="store_true", help="show the stored profiles and stop")
    parser.add_argument("--corners", default="9x6", help="INNER corners, columns x rows")
    parser.add_argument("--width", type=int, default=960, help="width to calibrate at")
    parser.add_argument("--every", type=int, default=10, help="use every n-th frame")
    args = parser.parse_args()
    if args.list:
        print_profiles()
        return
    if args.video is None:
        parser.error("give the chessboard video")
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
    try:
        result = calibrate(kept, (columns, rows), *size)
    except ValueError as error:
        hint = f"does the board have {columns}x{rows} INNER corners? If not, set --corners"
        raise SystemExit(f"error: {error} ({hint})") from error
    print(f"# RMS error {result.rms_error:.3f} px (below 0.5 is good, above 1.0 record again)")
    if args.save:
        try:
            path = save_profile(
                args.save, result.camera, result.rms_error, overwrite=args.overwrite
            )
        except (FileExistsError, ValueError) as error:
            raise SystemExit(f"{error} (add --overwrite, or choose another name)") from error
        print(f"# saved as {path}; use it with --camera {args.save!r}")
        return
    camera = {**asdict(result.camera), "dist_coeffs": list(result.camera.dist_coeffs)}
    print(yaml.safe_dump({"camera": camera}, sort_keys=False))


if __name__ == "__main__":
    main()
