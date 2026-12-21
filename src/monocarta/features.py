"""Keypoint detection and description."""

from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from monocarta.camera import Camera


@dataclass(frozen=True)
class Features:
    """Keypoints of one image. N is the number of keypoints."""

    keypoints: np.ndarray  # (N, 2) undistorted pixels, float64
    raw_keypoints: np.ndarray  # (N, 2) pixels in the original image, for drawing only
    descriptors: np.ndarray  # (N, 32) uint8 for ORB, (N, D) unit-length float32 if learned
    sizes: np.ndarray  # (N,) keypoint scale relative to the finest level; also its pixel sigma
    colors: np.ndarray  # (N, 3) RGB uint8
    has_scale: bool  # False if the detector works at one scale only (then sizes are all 1)
    cache: dict = field(default_factory=dict, compare=False)  # matcher-owned, e.g. GPU tensors

    def __len__(self) -> int:
        return len(self.keypoints)


class FeatureExtractor(Protocol):
    """Turns a BGR image into Features."""

    def extract(self, image: np.ndarray) -> Features: ...


class OrbExtractor:
    """ORB with keypoints spread evenly over the image.

    Plain ORB keeps the strongest corners, which cluster on a few textured objects and make
    the pose poorly constrained. We detect too many, then keep the strongest per grid cell.
    """

    def __init__(
        self,
        camera: Camera,
        num_features: int = 1500,
        num_levels: int = 8,
        scale_factor: float = 1.2,
        fast_threshold: int = 7,
        cell_size: int = 32,
    ) -> None:
        self.camera = camera
        self.num_features = num_features
        self.scale_factor = scale_factor
        self.cell_size = cell_size
        self.orb = cv2.ORB_create(
            nfeatures=4 * num_features,
            scaleFactor=scale_factor,
            nlevels=num_levels,
            fastThreshold=fast_threshold,
        )

    def extract(self, image: np.ndarray) -> Features:
        """Detect, thin out and describe keypoints."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        candidates = self.orb.detect(gray, None)
        if candidates:
            positions = cv2.KeyPoint.convert(candidates)
            responses = np.array([k.response for k in candidates])
            keep = select_evenly(positions, responses, self.cell_size, self.num_features)
            candidates = [candidates[i] for i in keep]
        kept, descriptors = self.orb.compute(gray, candidates)
        if not kept:
            return _empty_orb_features()
        raw = cv2.KeyPoint.convert(kept).astype(np.float64)
        octaves = np.array([k.octave for k in kept])
        return Features(
            keypoints=self.camera.undistort_points(raw),
            raw_keypoints=raw,
            descriptors=descriptors,
            sizes=self.scale_factor**octaves,
            colors=sample_colors(image, raw),
            has_scale=True,
        )


def select_evenly(
    positions: np.ndarray, responses: np.ndarray, cell_size: int, max_count: int
) -> np.ndarray:
    """Pick up to max_count points (N, 2), taking the best of every grid cell in turn.

    Returns indices. A point's rank is its position within its cell when ordered by
    response, so all cell winners come first, then all second places, and so on.
    """
    cells = (positions // cell_size).astype(int)
    cell_ids = cells[:, 1] * 100_000 + cells[:, 0]
    order = np.lexsort((-responses, cell_ids))
    sorted_ids = cell_ids[order]
    is_first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
    group_start = np.maximum.accumulate(np.where(is_first, np.arange(len(order)), 0))
    rank = np.arange(len(order)) - group_start
    best_first = np.lexsort((-responses[order], rank))
    return order[best_first[:max_count]]


def sample_colors(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """RGB color (N, 3) of a BGR image at the nearest pixel to each (N, 2) position."""
    height, width = image.shape[:2]
    columns = np.clip(np.rint(pixels[:, 0]).astype(int), 0, width - 1)
    rows = np.clip(np.rint(pixels[:, 1]).astype(int), 0, height - 1)
    return image[rows, columns, ::-1]


def _empty_orb_features() -> Features:
    return Features(
        keypoints=np.empty((0, 2)),
        raw_keypoints=np.empty((0, 2)),
        descriptors=np.empty((0, 32), np.uint8),
        sizes=np.empty(0),
        colors=np.empty((0, 3), np.uint8),
        has_scale=True,
    )
