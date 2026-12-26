"""Check an installed copy of Monocarta. Run it with the Python of that installation.

Starts SLAM in the same way as the start screen does, on a short video made here.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import monocarta
from monocarta import app, paths


def main() -> None:
    """Fail if the copy is not an installed one, or if it cannot process a video."""
    if paths.IN_CLONE:
        raise SystemExit(f"this is a clone, not an installed copy: {monocarta.__file__}")
    bin_folder = Path(sys.executable).parent
    for name in ("monocarta-run", "monocarta-calibrate"):
        subprocess.run([bin_folder / name, "--help"], check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        video = folder / "video.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
        for _ in range(5):
            writer.write(np.zeros((240, 320, 3), np.uint8))
        writer.release()
        command = [sys.executable, "-m", app.RUN_MODULE, "--video", str(video), "--export"]
        subprocess.run([*command, "--output", str(folder / "out")], cwd=folder, check=True)
        if not (folder / "out" / "metadata.json").is_file():
            raise SystemExit("the run wrote no results")
    print("the installed copy works")


if __name__ == "__main__":
    main()
