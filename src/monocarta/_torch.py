"""Shared PyTorch device and mixed-precision helpers for optional GPU modules."""

from contextlib import AbstractContextManager, nullcontext

import torch


def pick_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool) -> AbstractContextManager[None]:
    """Use FP16 autocast on CUDA when enabled."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()
