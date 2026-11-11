# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import dataclasses


@dataclasses.dataclass(frozen=True)
class config_wan2p1_pixel:
    patch_size: int
    pool: int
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
    head_chunk: int
    sigma_min: float
    height: int
    width: int
    num_frames: int
    shift: float


config_wan2p1_pixel_t2v_14b_480p = config_wan2p1_pixel(
    patch_size=16,
    pool=1,
    dim=5120,
    dim_mlp=13824,
    dim_freq=256,
    dim_text=4096,
    num_heads=40,
    num_layers=40,
    text_len=512,
    eps=1e-6,
    head_channels=(1024, 256, 64, 64),
    head_kernel_t=3,
    head_chunk=21,
    sigma_min=0.05,
    height=480,
    width=832,
    num_frames=21,
    shift=11.0,
)

config_wan2p1_pixel_t2v_14b_960p = dataclasses.replace(
    config_wan2p1_pixel_t2v_14b_480p,
    patch_size=32,
    pool=2,
    head_channels=(4096, 1024, 256, 64, 64),
    head_chunk=3,
    height=960,
    width=1664,
    shift=22.0,
)

config_wan2p1_pixel_t2v_1p3b_480p = dataclasses.replace(
    config_wan2p1_pixel_t2v_14b_480p,
    dim=1536,
    dim_mlp=8960,
    num_heads=12,
    num_layers=30,
    head_channels=(512, 256, 128, 64),
    shift=15.0,
)
