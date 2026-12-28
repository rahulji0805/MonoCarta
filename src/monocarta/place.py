"""Global image descriptors for fast loop-closure retrieval.

EigenPlaces: Berton et al., ICCV 2023 (https://github.com/gmberton/EigenPlaces, MIT).
"""

from typing import Protocol

import numpy as np
import torch

from monocarta._torch import autocast, pick_device
from monocarta.features import Features


class GlobalDescriptorExtractor(Protocol):
    """Turns a BGR image into a unit-length float32 embedding (D,)."""

    def describe(self, image: np.ndarray) -> np.ndarray: ...


def attach_global_descriptor(
    features: Features, image: np.ndarray, extractor: GlobalDescriptorExtractor
) -> None:
    """Compute and store a global place descriptor in features.cache."""
    features.cache["global_descriptor"] = extractor.describe(image)


class EigenPlacesExtractor:
    """Compact viewpoint-robust global descriptor via EigenPlaces (MIT)."""

    def __init__(
        self,
        backbone: str = "ResNet50",
        fc_output_dim: int = 512,
        use_amp: bool = True,
        model: object | None = None,
    ) -> None:
        self.use_amp = use_amp
        self.device = pick_device()
        if model is None:
            model = torch.hub.load(
                "gmberton/EigenPlaces:a2969f71d5ea31017443af490b15273ca4c50af1",
                "get_trained_model",
                backbone=backbone,
                fc_output_dim=fc_output_dim,
            )
            model = model.eval().to(self.device)
        self.network = model
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def describe(self, image: np.ndarray) -> np.ndarray:
        """Return a unit-length float32 global descriptor (D,) for a BGR image."""
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().unsqueeze(0) / 255
        tensor = (tensor - self._mean) / self._std
        with autocast(self.device, self.use_amp):
            embedding = self.network(tensor)[0]
        vector = embedding.float().cpu().numpy().astype(np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)
