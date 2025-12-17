from __future__ import annotations
import torch
import numpy as np


def recursive_todevice(x, device):
    """Move nested tensors/lists/dicts of tensors onto a device."""
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: recursive_todevice(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [recursive_todevice(c, device) for c in x]
    return x
