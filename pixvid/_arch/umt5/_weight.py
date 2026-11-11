# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from pixvid._util.weight import converter, load_state_dict

from .config import config_umt5
from .model import umt5_encoder


def _build_wan_converter(config: config_umt5) -> converter:
    c = converter()

    c.rename("token_embedding", "embedding")
    c.rename("norm", "norm_out")

    for i in range(config.num_layers):
        o = f"blocks.{i}"
        p = f"block_list.{i}"

        c.rename(f"{o}.norm1", f"{p}.norm_attn")
        c.rename(f"{o}.norm2", f"{p}.norm_mlp")
        for w in ("q", "k", "v", "o"):
            c.rename(f"{o}.attn.{w}", f"{p}.attn.w{w}")
        c.rename(f"{o}.pos_embedding.embedding", f"{p}.attn.relative_attention_bias")
        c.rename(f"{o}.ffn.gate.0", f"{p}.mlp.w_gate")
        c.rename(f"{o}.ffn.fc1", f"{p}.mlp.w_in")
        c.rename(f"{o}.ffn.fc2", f"{p}.mlp.wo")

    return c


def wan_to_pixvid(state_dict: dict, config: config_umt5) -> dict:
    """Rename the keys of the original Wan2.1 umT5 encoder checkpoint (``models_t5_umt5-xxl-enc-bf16.pth``)."""
    return _build_wan_converter(config).forward(state_dict)


def load_umt5_encoder(path: str, config: config_umt5, device: torch.device, dtype: torch.dtype) -> umt5_encoder:
    with torch.device("meta"):
        model = umt5_encoder(config)
    model = model.to_empty(device=device).to(dtype=dtype)
    model.load_state_dict(wan_to_pixvid(load_state_dict(path), config), strict=True)
    return model.eval().requires_grad_(False)
