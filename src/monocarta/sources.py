"""Frame sources: anything that yields timestamped images in order."""

import logging
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Frame:
    """One input image. The image is BGR uint8, shape (H, W, 3)."""

    index: int
    timestamp: float  # seconds, strictly increasing within a source
    image: np.ndarray


class FrameSource(Protocol):
    """Yields frames in time order. Each call to iter() starts from the first frame."""

    def __iter__(self) -> Iterator[Frame]: ...


class VideoSource:
    """Reads a video file, turned upright and with the timestamps stored in the file.

    `width` shrinks the frames, keeping the aspect ratio. Calibrate with the same width.
    """

    def __init__(self, path: str | Path, width: int | None = None) -> None:
        self.path = Path(path)
        self.width = width
        if not self.path.is_file():
            raise FileNotFoundError(f"no such video: {self.path}")

    def __iter__(self) -> Iterator[Frame]:
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise ValueError(f"cannot open video: {self.path}")
            # Phones store portrait video sideways plus a rotation tag. Calibration images
            # must be rotated the same way, or cx/cy and fx/fy will be swapped.
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = capture.get(cv2.CAP_PROP_FPS)

            previous: float | None = None
            warned = False
            index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                # Read after read(): the property describes the frame just decoded.
                stored = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                timestamp, used_fps = next_timestamp(stored, previous, fps)
                if used_fps and not warned:
                    logger.warning(
                        "%s: timestamp missing or not increasing at frame %d; using %.3f fps",
                        self.path,
                        index,
                        fps,
                    )
                    warned = True
                yield Frame(index, timestamp, shrink(image, self.width))
                previous = timestamp
                index += 1
            if index == 0:
                raise ValueError(f"no frames could be decoded from {self.path}")
        finally:
            capture.release()


def next_timestamp(stored: float, previous: float | None, fps: float) -> tuple[float, bool]:
    """Return a timestamp later than `previous`, and whether fps was needed to make it.

    The stored timestamp is used whenever it is valid, because phone videos have a variable
    frame rate and frame_index / fps would drift. A file without timestamps reports 0 for
    every frame, so it fails the "increasing" check from the second frame on.
    """
    if math.isfinite(stored) and (previous is None or stored > previous):
        return stored, False
    if previous is None:
        return 0.0, True
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("video has neither usable timestamps nor a valid frame rate")
    return previous + 1.0 / fps, True


class ImageFolderSource:
    """Reads all images of a folder in natural name order, at a given frame rate."""

    def __init__(self, path: str | Path, fps: float) -> None:
        if not fps > 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.fps = fps
        files = [p for p in Path(path).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if not files:
            raise ValueError(f"no images in {path}")
        self.files = sorted(files, key=_natural_sort_key)

    def __iter__(self) -> Iterator[Frame]:
        for index, file in enumerate(self.files):
            yield Frame(index, index / self.fps, _read_image(file))


class TumRgbdSource:
    """Reads the color images of a TUM RGB-D sequence. Depth is ignored: we are monocular."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: list[tuple[float, Path]] = []
        with open(self.path / "rgb.txt", encoding="utf-8") as file:
            for line in file:
                if line.startswith("#") or not line.strip():
                    continue
                timestamp, name = line.split()
                self.entries.append((float(timestamp), self.path / name))
        if not self.entries:
            raise ValueError(f"no images listed in {self.path / 'rgb.txt'}")

    def __iter__(self) -> Iterator[Frame]:
        for index, (timestamp, file) in enumerate(self.entries):
            yield Frame(index, timestamp, _read_image(file))


def make_source(source_config: dict[str, Any]) -> FrameSource:
    """Build the frame source described by the `source` section of a config."""
    kind = source_config["type"]
    path = source_config["path"]
    if kind == "video":
        return VideoSource(path, source_config.get("width"))
    if kind == "image_folder":
        return ImageFolderSource(path, fps=source_config["fps"])
    if kind == "tum_rgbd":
        return TumRgbdSource(path)
    if kind == "webcam":
        # Imported here because that module needs this one.
        from monocarta.webcam import WebcamSource

        size = source_config.get("capture_size")
        return WebcamSource(path, source_config.get("width"), tuple(size) if size else None)
    raise ValueError(f"unknown source type: {kind!r}")


def _natural_sort_key(path: Path) -> list[tuple[int, int, str]]:
    """Sort 2.png before 10.png, which plain string order gets wrong."""
    parts = re.findall(r"\d+|\D+", path.name)
    return [(0, int(p), "") if p.isdecimal() else (1, 0, p) for p in parts]


def _read_image(path: Path) -> np.ndarray:
    # cv2.imread returns None instead of raising, which would fail far from the cause.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return image


def shrink(image: np.ndarray, width: int | None) -> np.ndarray:
    """Reduce an image to this width, keeping the aspect ratio. It is never enlarged."""
    if width is None or width >= image.shape[1]:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    # Area averaging prevents aliasing, which would create false corners.
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
