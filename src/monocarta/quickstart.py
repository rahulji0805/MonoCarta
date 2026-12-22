"""Chooses sensible settings, so that the start screen needs only a video."""

import re
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from monocarta.config import load_config
from monocarta.profiles import CameraProfile, use_profile
from monocarta.sources import VideoSource

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = {
    "My desk (phone video)": "phone_desk.yaml",
    "Office desk (TUM fr1_desk)": "tum_fr1_desk.yaml",
    "Small movements (TUM fr1_xyz)": "tum_fr1_xyz.yaml",
    "Walk around a desk (TUM fr2_desk)": "tum_fr2_desk.yaml",
    "Large office loop (TUM fr3_office)": "tum_fr3_long_office_household.yaml",
}
LONG_SIDE = 960  # pixels; larger images are slower and hardly more accurate
# Focal length divided by the long image side. Phone main cameras have about 0.75, and video
# stabilization crops the image, which raises it.
TYPICAL_FOCAL_RATIO = 0.85
GUESSED_CAMERA = (
    "The camera is guessed, not calibrated: the map may be bent, and tracking may fail. "
    "Choose a camera profile for a better map."
)


def available_examples(repo: Path = REPO) -> dict[str, Path]:
    """Names and config files of the examples whose data has been downloaded."""
    found = {}
    for name, file in EXAMPLES.items():
        config = repo / "configs" / file
        if config.is_file() and (repo / load_config(config)["source"]["path"]).exists():
            found[name] = config
    return found


def config_for_video(path: Path, profile: CameraProfile | None = None) -> dict[str, Any]:
    """A config for a video. Without a profile the camera values are a guess, not a calibration."""
    height, width = _first_image(path).shape[:2]
    return _config_for_images(
        {"type": "video", "path": str(path.resolve())}, width, height, profile
    )


def config_for_webcam(
    device: int | str, width: int, height: int, profile: CameraProfile | None = None
) -> dict[str, Any]:
    """The same for a live camera that delivers images of this size."""
    source = {"type": "webcam", "path": device, "capture_size": [width, height]}
    return _config_for_images(source, width, height, profile)


def _config_for_images(
    source: dict[str, Any], width: int, height: int, profile: CameraProfile | None
) -> dict[str, Any]:
    scale = min(1.0, LONG_SIDE / max(width, height))
    new_width = round(width * scale)
    new_height = round(height * new_width / width)  # rounded as in sources.shrink
    source = {**source, "width": new_width}
    if profile is not None:
        return use_profile({"source": source}, profile, new_width, new_height)
    return {"source": source, **guessed_camera(new_width, new_height)}


def guessed_camera(width: int, height: int) -> dict[str, Any]:
    """Camera section of a config for images of this size, marked as a guess."""
    focal = TYPICAL_FOCAL_RATIO * max(width, height)
    return {
        "camera_source": "guessed",
        "camera": {
            "fx": focal,
            "fy": focal,
            "cx": (width - 1) / 2,
            "cy": (height - 1) / 2,
            "width": width,
            "height": height,
            "dist_coeffs": [],
        },
    }


def choose_frontend(config: dict[str, Any], can_use_learned: bool) -> dict[str, Any]:
    """Use learned features if this computer can run them quickly, and ORB otherwise."""
    if can_use_learned:
        return {"frontend": {"type": "aliked_lightglue"}, **config}
    return {**config, "frontend": {"type": "orb"}}


def can_use_learned_features() -> bool:
    """True if the optional packages are installed and there is an NVIDIA GPU."""
    if find_spec("torch") is None or find_spec("lightglue") is None:
        return False
    import torch  # a slow import, so only when needed

    return torch.cuda.is_available()


def describe_progress(line: str) -> str | None:
    """Turn a line printed by run_slam.py into a sentence, or None if it is not for users."""
    match = re.match(r"frame +(\d+) +(\w+) +(\d+) keyframes +(\d+) points", line)
    if match:
        frame, status, _, points = match.groups()
        meaning = {
            "INITIALIZING": "looking for a start; move sideways",
            "TRACKING": "tracking",
            "LOST": "lost; looking for a known place",
        }
        return f"Frame {frame}: {meaning[status]}, {points} map points"
    match = re.match(r"tracked frames +(\d+)/(\d+)", line)
    if match:
        tracked, total = map(int, match.groups())
        return (
            f"Finished. The camera was tracked in {100 * tracked / max(total, 1):.0f}% of frames."
        )
    if line.startswith("detailed view    building"):
        return "Building the detailed view; the 3D window changes when it is ready..."
    match = re.match(r"detailed view +(\d+) points", line)
    if match:
        return f"Finished. The detailed view has {int(match.group(1)):,} points."
    return None


def _first_image(path: Path) -> np.ndarray:
    frames = iter(VideoSource(path))
    try:
        return next(frames).image
    finally:
        frames.close()
