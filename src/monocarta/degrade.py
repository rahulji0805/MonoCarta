"""Simulated bad recording conditions for the robustness study."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import cv2
import numpy as np

from monocarta.sources import Frame, FrameSource

# Four fixed levels per effect. Level 0 means unchanged.
LIGHT_FACTORS = (1.0, 0.4, 0.15, 0.06, 0.025)  # share of the original light
BLUR_LENGTHS = (0, 5, 10, 16, 24)  # pixels
FULL_WELL = 2000.0  # electrons at white: a small sensor at short exposure
READ_NOISE = 4.0  # electrons, standard deviation


@dataclass(frozen=True)
class DegradedSource:
    """Wraps a source and degrades every frame. The same seed gives the same images."""

    source: FrameSource
    kind: str  # "dark" or "blur"
    level: int  # 0 to 4
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("dark", "blur") or not 0 <= self.level <= 4:
            raise ValueError(f"unknown degradation: {self.kind!r} level {self.level}")

    def __iter__(self) -> Iterator[Frame]:
        for frame in self.source:
            yield replace(frame, image=self._apply(frame))

    def _apply(self, frame: Frame) -> np.ndarray:
        if self.level == 0:
            return frame.image
        rng = np.random.default_rng([self.seed, frame.index])
        if self.kind == "dark":
            return darken(frame.image, LIGHT_FACTORS[self.level], rng)
        return motion_blur(frame.image, BLUR_LENGTHS[self.level], rng.uniform(0, 180))


def darken(image: np.ndarray, light: float, rng: np.random.Generator) -> np.ndarray:
    """Reduce the light on a BGR uint8 image and add the noise a real sensor would have.

    Photons arrive at random (Poisson noise) and reading the sensor adds Gaussian noise.
    Both act on linear light, so the display gamma is removed first and restored after.
    """
    linear = (image / 255.0) ** 2.2
    electrons = rng.poisson(linear * light * FULL_WELL) + rng.normal(0, READ_NOISE, image.shape)
    noisy = np.clip(electrons / FULL_WELL, 0, 1) ** (1 / 2.2)
    return np.rint(255 * noisy).astype(np.uint8)


def motion_blur(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Average the image along a line, as if the camera moved during the exposure."""
    size = length + 3 - length % 2 if length % 2 == 0 else length + 2
    center = size // 2
    offset = length / 2 * np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))])
    kernel = np.zeros((size, size), np.float32)
    start, end = np.rint((center - offset) * 256), np.rint((center + offset) * 256)
    cv2.line(
        kernel, start.astype(int).tolist(), end.astype(int).tolist(), 1.0, 1, cv2.LINE_8, shift=8
    )
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
