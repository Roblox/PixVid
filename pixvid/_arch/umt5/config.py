# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import dataclasses


@dataclasses.dataclass(frozen=True)
class config_umt5:
    vocab_size: int
    dim: int
    dim_mlp: int
    num_heads: int
    num_layers: int
    num_buckets: int
    max_distance: int
    text_len: int
    eps: float


config_umt5_xxl = config_umt5(
    vocab_size=256384,
    dim=4096,
    dim_mlp=10240,
    num_heads=64,
    num_layers=24,
    num_buckets=32,
    max_distance=128,
    text_len=512,
    eps=1e-6,
)
