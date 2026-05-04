"""Device selection helpers."""

from __future__ import annotations

import torch


def get_default_device_name() -> str:
    """Return the best available torch device name."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
