"""Torch device selection for the local models (ADR-0012, GPU measurement).

``auto`` picks CUDA when torch sees a GPU. The default is ``cpu``: CPU scores and timings are
reproducible across machines, and the CI images have no GPU.
"""

from __future__ import annotations

from documind.core.config import Device


def resolve_device(device: Device) -> str:
    if device != "auto":
        return device
    import torch  # optional extra; only imported when a local model is built

    return "cuda" if torch.cuda.is_available() else "cpu"
