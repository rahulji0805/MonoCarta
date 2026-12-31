"""Learned features: ALIKED keypoints and the LightGlue matcher, on the GPU.

ALIKED: Zhao et al., IEEE TIM 2023 (code and weights: BSD-3-Clause).
LightGlue: Lindenberger et al., ICCV 2023 (code and weights: Apache-2.0).
Both come from the `lightglue` package; weights are downloaded on first use.
"""

import numpy as np
import torch
from lightglue import ALIKED, LightGlue

from monocarta.camera import Camera
from monocarta.features import Features, sample_colors
from monocarta.matching import NO_MATCHES, DescriptorMatcher, EpipolarGate


def _pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AlikedExtractor:
    """ALIKED keypoints at the original image size. It works at a single scale."""

    def __init__(
        self,
        camera: Camera,
        num_features: int = 1024,
        detection_threshold: float = 0.01,
        keypoint_sigma_px: float = 1.0,
    ) -> None:
        self.camera = camera
        self.keypoint_sigma_px = keypoint_sigma_px
        self.device = _pick_device()
        self.network = ALIKED(
            max_num_keypoints=num_features, detection_threshold=detection_threshold
        )
        self.network = self.network.eval().to(self.device)

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> Features:
        """Detect and describe keypoints of a BGR image."""
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255
        output = self.network.extract(tensor, resize=None)
        raw = output["keypoints"][0].cpu().numpy().astype(np.float64)
        descriptors = output["descriptors"][0].cpu().numpy().astype(np.float32)
        return Features(
            keypoints=self.camera.undistort_points(raw),
            raw_keypoints=raw,
            descriptors=descriptors,
            sizes=np.full(len(raw), self.keypoint_sigma_px),
            colors=sample_colors(image, raw),
            has_scale=False,
            # LightGlue needs the same data again, so leave a copy on the GPU.
            cache={k: output[k] for k in ("keypoints", "descriptors", "image_size")},
        )


class LightGlueMatcher(DescriptorMatcher):
    """LightGlue for image pairs; plain descriptor distance for projected map points.

    LightGlue looks at two whole images, so it cannot be used for a list of map points. The
    limits here are for unit-length descriptors, whose distance lies between 0 and 2.
    """

    def __init__(
        self, max_distance: float = 0.8, ratio: float = 0.9, filter_threshold: float = 0.1
    ) -> None:
        super().__init__(max_distance, ratio)
        self.network = LightGlue(features="aliked", filter_threshold=filter_threshold)
        self.network = self.network.eval().to(_pick_device())

    @torch.inference_mode()
    def match(self, a: Features, b: Features, gate: EpipolarGate | None = None) -> np.ndarray:
        """Match two images, then drop pairs that the gate forbids."""
        if len(a) == 0 or len(b) == 0:
            return NO_MATCHES
        output = self.network({"image0": a.cache, "image1": b.cache})
        matches = output["matches"][0].cpu().numpy().astype(np.int64)
        if gate is not None:
            rows, cols = matches.T
            keep = gate.is_free_a[rows] & gate.is_free_b[cols] & gate.allowed(rows, cols)
            matches = matches[keep]
        return matches
