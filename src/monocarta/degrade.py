"""Simulated bad recording conditions for the robustness study.

The blur follows the image motion between consecutive clean frames, but it stays a simple model:

- One direction and one length per frame. Blur that varies with depth or comes from camera
  rotation is not modelled.
- The length is set by the level, not by the speed, so a frame of a still camera is blurred too.
- When the camera rolls, opposite motions can cancel out in the median, and the direction is
  then unreliable.
- Highlights that are clipped in the input cannot be recovered, so blur around bright areas is
  only approximate.
"""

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
GAMMA = 2.2  # display gamma, removed to get linear light
MIN_MOTION = 1.0  # pixels between frames; below this the direction is mostly noise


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
        if self.level == 0:
            yield from self.source
        elif self.kind == "dark":
            for frame in self.source:
                rng = np.random.default_rng([self.seed, frame.index])
                yield replace(frame, image=darken(frame.image, LIGHT_FACTORS[self.level], rng))
        else:
            yield from self._blurred()

    def _blurred(self) -> Iterator[Frame]:
        """Blur every frame along the image motion since the previous clean frame.

        The first frame has no previous one and uses the motion to the second. If the motion is
        too small to have a clear direction, the last clear one is kept, or 0 degrees (horizontal)
        if there was none yet. Nothing here is random, so the seed has no effect.
        """
        length = BLUR_LENGTHS[self.level]
        angle = 0.0
        previous = None
        waiting = []  # the first frame, until the second one arrives
        for frame in self.source:
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            waiting.append(frame)
            if previous is not None:
                motion = image_motion(previous, gray)
                if np.hypot(*motion) >= MIN_MOTION:
                    angle = float(np.rad2deg(np.arctan2(motion[1], motion[0])))
                for ready in waiting:
                    yield replace(ready, image=motion_blur(ready.image, length, angle))
                waiting = []
            previous = gray
        for ready in waiting:  # a source with a single frame
            yield replace(ready, image=motion_blur(ready.image, length, angle))


def image_motion(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Median optical flow (x, y) in pixels between two gray uint8 images.

    The flow is dense and uses no keypoints, so it does not depend on either SLAM frontend.
    """
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(previous, current, None)
    return np.median(flow.reshape(-1, 2), axis=0)


def darken(image: np.ndarray, light: float, rng: np.random.Generator) -> np.ndarray:
    """Reduce the light on a BGR uint8 image and add the noise a real sensor would have.

    Photons arrive at random (Poisson noise) and reading the sensor adds Gaussian noise.
    Both act on linear light, so the display gamma is removed first and restored after.
    """
    linear = (image / 255.0) ** GAMMA
    electrons = rng.poisson(linear * light * FULL_WELL) + rng.normal(0, READ_NOISE, image.shape)
    noisy = np.clip(electrons / FULL_WELL, 0, 1) ** (1 / GAMMA)
    return np.rint(255 * noisy).astype(np.uint8)


def motion_blur(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Average a BGR uint8 image along a line, as if the camera moved during the exposure.

    The sensor adds up linear light, so the display gamma is removed first and restored after.
    The angle is measured from the x axis towards the y axis, which points down.
    """
    size = length + 3 - length % 2 if length % 2 == 0 else length + 2
    center = size // 2
    offset = length / 2 * np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))])
    kernel = np.zeros((size, size), np.float32)
    start, end = np.rint((center - offset) * 256), np.rint((center + offset) * 256)
    cv2.line(
        kernel, start.astype(int).tolist(), end.astype(int).tolist(), 1.0, 1, cv2.LINE_8, shift=8
    )
    linear = (image / 255.0) ** GAMMA
    blurred = cv2.filter2D(linear, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    # Large kernels are applied with a Fourier transform, which can give values just below 0.
    return np.rint(255 * np.clip(blurred, 0, 1) ** (1 / GAMMA)).astype(np.uint8)
