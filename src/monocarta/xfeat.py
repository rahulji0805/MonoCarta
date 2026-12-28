"""Fast learned features: XFeat (Apache-2.0) keypoints and descriptors.

XFeat: Potje et al., CVPR 2024 (https://github.com/verlab/accelerated_features, Apache-2.0).
Weights are fetched on first use via torch.hub.
"""

import numpy as np
import torch

from monocarta._torch import autocast, pick_device
from monocarta.camera import Camera
from monocarta.features import Features, sample_colors
from monocarta.matching import DescriptorMatcher


class XFeatExtractor:
    """XFeat keypoints at one scale, with 64-D unit-length float32 descriptors."""

    def __init__(
        self,
        camera: Camera,
        num_features: int = 1024,
        keypoint_sigma_px: float = 1.0,
        use_amp: bool = True,
        model: object | None = None,
    ) -> None:
        self.camera = camera
        self.num_features = num_features
        self.keypoint_sigma_px = keypoint_sigma_px
        self.use_amp = use_amp
        self.device = pick_device()
        if model is None:
            model = torch.hub.load(
                "verlab/accelerated_features:e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
                "XFeat",
                pretrained=True,
                top_k=num_features,
            )
            model = model.eval().to(self.device)
        self.network = model

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> Features:
        """Detect and describe keypoints of a BGR image."""
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().unsqueeze(0) / 255
        with autocast(self.device, self.use_amp):
            output = self.network.detectAndCompute(tensor, top_k=self.num_features)[0]
        raw = output["keypoints"].float().cpu().numpy().astype(np.float64)
        descriptors = output["descriptors"].float().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
        descriptors = descriptors / np.maximum(norms, 1e-12)
        return Features(
            keypoints=self.camera.undistort_points(raw),
            raw_keypoints=raw,
            descriptors=descriptors,
            sizes=np.full(len(raw), self.keypoint_sigma_px),
            colors=sample_colors(image, raw),
            has_scale=False,
        )


class XFeatMatcher(DescriptorMatcher):
    """Mutual nearest-neighbour matching for XFeat unit-length float32 descriptors."""

    def __init__(self, max_distance: float = 0.85, ratio: float = 0.9) -> None:
        super().__init__(max_distance=max_distance, ratio=ratio)
