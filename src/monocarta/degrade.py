"""Simulated low light for the robustness study."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from monocarta.sources import Frame, FrameSource

# Four fixed levels. Level 0 means unchanged.
LIGHT_FACTORS = (1.0, 0.4, 0.15, 0.06, 0.025)  # share of the original light
FULL_WELL = 2000.0  # electrons at white: a small sensor at short exposure
READ_NOISE = 4.0  # electrons, standard deviation
GAMMA = 2.2  # display gamma, removed to get linear light


@dataclass(frozen=True)
class DegradedSource:
    """Wraps a source and degrades every frame. The same seed gives the same images."""

    source: FrameSource
    kind: str  # only "dark" so far
    level: int  # 0 to 4
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind != "dark" or not 0 <= self.level <= 4:
            raise ValueError(f"unknown degradation: {self.kind!r} level {self.level}")

    def __iter__(self) -> Iterator[Frame]:
        for frame in self.source:
            if self.level > 0:
                rng = np.random.default_rng([self.seed, frame.index])
                frame = replace(frame, image=darken(frame.image, LIGHT_FACTORS[self.level], rng))
            yield frame


def darken(image: np.ndarray, light: float, rng: np.random.Generator) -> np.ndarray:
    """Reduce the light on a BGR uint8 image and add the noise a real sensor would have.

    Photons arrive at random (Poisson noise) and reading the sensor adds Gaussian noise.
    Both act on linear light, so the display gamma is removed first and restored after.
    """
    linear = (image / 255.0) ** GAMMA
    electrons = rng.poisson(linear * light * FULL_WELL) + rng.normal(0, READ_NOISE, image.shape)
    noisy = np.clip(electrons / FULL_WELL, 0, 1) ** (1 / GAMMA)
    return np.rint(255 * noisy).astype(np.uint8)
