# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import dataclasses


@dataclasses.dataclass(frozen=True)
class config_wan2p2_pixel:
    patch_size: int
    dim: int
    dim_mlp: int
    dim_freq: int
    dim_text: int
    num_heads: int
    num_layers: int
    text_len: int
    eps: float
    head_channels: tuple[int, ...]
    head_kernel_t: int
    local_attn_frames: int
    sink_frames: int
    sigma_min: float


config_wan2p2_pixel_5b = config_wan2p2_pixel(
    patch_size=32,
    dim=3072,
    dim_mlp=14336,
    dim_freq=256,
    dim_text=4096,
    num_heads=24,
    num_layers=30,
    text_len=512,
    eps=1e-6,
    head_channels=(1024, 512, 256, 128, 64),
    head_kernel_t=3,
    local_attn_frames=9,
    sink_frames=4,
    sigma_min=0.05,
)
