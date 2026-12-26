"""Named camera calibrations, stored as one YAML file each in configs/cameras."""

import re
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from monocarta.camera import Camera
from monocarta.paths import CALIBRATE_COMMAND, WORKSPACE

FOLDER = WORKSPACE / "configs" / "cameras"


@dataclass(frozen=True)
class CameraProfile:
    """A calibrated camera. It is valid only for the same lens, zoom and stabilization."""

    name: str
    camera: Camera
    rms_error: float  # pixels, at the calibrated image size
    created: str  # ISO date

    def describe(self) -> str:
        """One line for lists."""
        c = self.camera
        return f"{self.name}: {c.width}x{c.height}, RMS {self.rms_error:.2f} px, {self.created}"


def save_profile(
    name: str, camera: Camera, rms_error: float, folder: Path = FOLDER, overwrite: bool = False
) -> Path:
    """Store a calibration under a name. An existing one is kept unless `overwrite` is set."""
    path = _path(name, folder)
    if path.exists() and not overwrite:
        raise FileExistsError(f"there is already a camera profile {name!r}: {path}")
    profile = CameraProfile(name, camera, float(rms_error), date.today().isoformat())
    data = asdict(profile)
    data["camera"]["dist_coeffs"] = list(camera.dist_coeffs)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def load_profile(name: str, folder: Path = FOLDER) -> CameraProfile:
    """Read one profile by name."""
    path = _path(name, folder)
    if not path.is_file():
        known = ", ".join(p.stem for p in sorted(folder.glob("*.yaml"))) or "none"
        raise FileNotFoundError(f"no camera profile {name!r}; known profiles: {known}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        values = {**data["camera"], "dist_coeffs": tuple(data["camera"]["dist_coeffs"])}
        return CameraProfile(
            path.stem, Camera(**values), float(data["rms_error"]), str(data["created"])
        )
    except (yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is not a valid camera profile: {error!r}") from error


def list_profiles(folder: Path = FOLDER) -> list[CameraProfile]:
    """All profiles that can be read, by name. A damaged file does not hide the others."""
    profiles = []
    for path in sorted(folder.glob("*.yaml")):
        try:
            profiles.append(load_profile(path.stem, folder))
        except ValueError:
            continue
    return profiles


def scale_camera(camera: Camera, width: int, height: int) -> Camera:
    """The same camera at another resolution. The image must show the same area.

    A different aspect ratio means that the image was cropped, stretched or turned. How cannot be
    known, so it is refused.
    """
    if (width, height) == (camera.width, camera.height):
        return camera
    size, wanted = f"{camera.width}x{camera.height}", f"{width}x{height}"
    scale = width / camera.width
    # Both heights are whole numbers, so each may be half a pixel off.
    if abs(height - scale * camera.height) > 0.5 + 0.5 * scale + 1e-9:
        turned = abs(width / height - camera.height / camera.width) < 0.01
        hint = (
            "the video is turned by 90 degrees; calibrate in the same orientation"
            if turned
            else "the aspect ratio differs; calibrate with the same video format"
        )
        raise ValueError(
            f"the camera was calibrated at {size}, but the images are {wanted}: {hint}"
        )
    scale_y = height / camera.height
    # Pixel centres lie at whole numbers, so the image starts at -0.5.
    return replace(
        camera,
        fx=camera.fx * scale,
        fy=camera.fy * scale_y,
        cx=(camera.cx + 0.5) * scale - 0.5,
        cy=(camera.cy + 0.5) * scale_y - 0.5,
        width=width,
        height=height,
    )


def use_profile(
    config: dict[str, Any], profile: CameraProfile, width: int, height: int
) -> dict[str, Any]:
    """A copy of the config with the camera of the profile, scaled to the image size."""
    camera = asdict(scale_camera(profile.camera, width, height))
    camera["dist_coeffs"] = list(camera["dist_coeffs"])
    return {
        **config,
        "camera_source": "calibrated",
        "camera_profile": profile.name,
        "camera": camera,
    }


def _path(name: str, folder: Path) -> Path:
    if not re.fullmatch(r"\w[\w .-]*", name) or name != name.strip():
        raise ValueError(
            f"{name!r} cannot be a profile name; use letters, digits, spaces, '-', '_' and '.'"
        )
    return folder / f"{name}.yaml"


def print_profiles() -> None:
    """Show the stored profiles, or say how to make one."""
    profiles = list_profiles()
    for profile in profiles:
        print(profile.describe())
    if not profiles:
        print(f"no camera profiles yet; make one with: {CALIBRATE_COMMAND} VIDEO --save NAME")
