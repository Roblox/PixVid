# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from pixvid._util.weight import load_state_dict

from .config import config_wan2p2_pixel
from .model import model_3d_causal_pixel_wan2p2


def load_model_3d_causal_pixel_wan2p2(
    path: str, config: config_wan2p2_pixel, device: torch.device, dtype: torch.dtype
) -> model_3d_causal_pixel_wan2p2:
    """Build the world model and load release weights (see ``pixvid._util.weight.load_state_dict``) into it.

    The keys of the weights must equal ``model.state_dict()`` keys exactly.
    """
    with torch.device("meta"):
        model = model_3d_causal_pixel_wan2p2(config)
    model = model.to_empty(device=device).to(dtype=dtype)
    model.load_state_dict(load_state_dict(path), strict=True)
    return model.eval().requires_grad_(False)
