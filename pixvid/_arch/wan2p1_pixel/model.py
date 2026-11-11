# Copyright 2026 Roblox Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Portions adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1) and Wan2.2
# (https://github.com/Wan-Video/Wan2.2), Copyright 2024-2025 The Alibaba Wan Team Authors, licensed
# under the Apache License, Version 2.0; modified by Roblox.

import torch

import pixvid
from pixvid._arch.wan2p2_pixel.lift import lift
from pixvid._arch.wan2p2_pixel.model import (
    cross_attention,
    gate,
    head_dip,
    mlp,
    modulate,
    modulation,
    patch_embedding,
    sinusoidal_embedding_1d,
    time_projection,
)
from pixvid._arch.wan2p2_pixel.rope import rope_apply, rope_freqs
from pixvid._util.kernelized import provider

from .config import config_wan2p1_pixel

T = torch.Tensor


class self_attention(pixvid.module):
    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()

        self._num_heads = num_heads
        self._head_dim = dim // num_heads

        self.wq = pixvid.linear(dim, dim)
        self.wk = pixvid.linear(dim, dim)
        self.wv = pixvid.linear(dim, dim)
        self.wo = pixvid.linear(dim, dim)
        self.norm_q = pixvid.rms_norm(dim, eps)
        self.norm_k = pixvid.rms_norm(dim, eps)

    @pixvid.kernelized
    def forward(self, x: T, grid: tuple[int, int, int]) -> T:
        B, S, N, D = x.shape[0], x.shape[1], self._num_heads, self._head_dim
        cos, sin = rope_freqs(D, 0, *grid, x.device)
        q = self.wq(x)
        q = self.norm_q(q)
        q = rope_apply(q.view(B, S, N, D), cos, sin)
        k = self.wk(x)
        k = self.norm_k(k)
        k = rope_apply(k.view(B, S, N, D), cos, sin)
        v = self.wv(x)
        v = v.view(B, S, N, D)
        x = pixvid.attention(q, k, v)
        x = x.flatten(2)
        x = self.wo(x)
        return x


class block(pixvid.module):
    def __init__(self, config: config_wan2p1_pixel):
        super().__init__()

        dim = config.dim

        self.self_attn = self_attention(dim, config.num_heads, config.eps)
        self.cross_attn = cross_attention(dim, config.num_heads, config.eps)
        self.mlp_x = mlp(dim, config.dim_mlp, dim, pixvid.gelu_tanh)
        self.modulation_x = modulation(6, dim)
        self.norm_attn_x = pixvid.layer_norm(dim, False, config.eps)
        self.norm_cross_attn_x = pixvid.layer_norm(dim, True, config.eps)
        self.norm_mlp_x = pixvid.layer_norm(dim, False, config.eps)

    @pixvid.kernelized
    def forward(self, x: T, e: T, grid: tuple[int, int, int], context: tuple[T, T]) -> T:
        (shift_attn_x, scale_attn_x, gate_attn_x, shift_mlp_x, scale_mlp_x, gate_mlp_x) = self.modulation_x(e)
        y = self.norm_attn_x(x)
        y = modulate(y, shift_attn_x, scale_attn_x)
        y = self.self_attn(y, grid)
        x = gate(x, y, gate_attn_x)
        y = self.norm_cross_attn_x(x)
        y = self.cross_attn(y, *context)
        x = x + y
        y = self.norm_mlp_x(x)
        y = modulate(y, shift_mlp_x, scale_mlp_x)
        y = self.mlp_x(y)
        x = gate(x, y, gate_mlp_x)
        return x


class model_3d_pixel_wan2p1(pixvid.module):
    def __init__(self, config: config_wan2p1_pixel):
        super().__init__()

        dim = config.dim
        self.config = config

        self.lift = lift()
        self.w_x = patch_embedding(dim, config.patch_size)
        self.w_text = mlp(config.dim_text, dim, dim, pixvid.gelu_tanh)
        self.w_time = mlp(config.dim_freq, dim, dim, pixvid.silu, compute_dtype=torch.float32)
        self.w_modulation = time_projection(dim, 6)
        self.block_list = torch.nn.ModuleList([block(config) for _ in range(config.num_layers)])
        self.head = head_dip(config)

    def encode_context(self, context: T) -> list[tuple[T, T]]:
        c = self.w_text(context)
        return [blk.cross_attn.project_context(c) for blk in self.block_list]

    def time_map(self, sigma: T) -> tuple[T, T]:
        r = self.config.pool
        if r == 1:
            return self.lift.time_map(sigma)
        gain = 1.0 / (1.0 - sigma + sigma / r)
        k, tau = self.lift.time_map(sigma / r * gain)
        return gain * k, tau

    def forward(self, x: T, t: T, context: list[tuple[T, T]]) -> T:
        assert x.ndim == 5, f"Expected x.ndim == 5 [B, F, 3, H, W], but got {x.ndim=}."
        assert t.shape == x.shape[:2], f"Expected t.shape == {tuple(x.shape[:2])}, but got {tuple(t.shape)}."

        config = self.config
        B, F = x.shape[:2]

        sigma = t.float() / 1000
        k, tau = self.time_map(sigma)
        h = x * k.view(B, F, 1, 1, 1).to(x.dtype)
        h = h.permute(0, 2, 1, 3, 4).to(self.w_x.weight.dtype)
        h = self.w_x(h)
        grid = tuple(h.shape[2:])
        h = h.flatten(2).transpose(1, 2)

        e = sinusoidal_embedding_1d(config.dim_freq, (tau * 1000).flatten()).float()
        e = self.w_time(e)
        e0 = self.w_modulation(e)
        e0 = e0.unflatten(1, (6, config.dim)).unflatten(0, (B, F))
        e = e.unflatten(0, (B, F))

        for blk, c in zip(self.block_list, context):
            h = blk(h, e0, grid, c)

        caches, x0 = [None] * (len(self.head.conv_list) + 2), []
        hw = grid[1] * grid[2]
        for f in range(0, F, config.head_chunk):
            n = min(config.head_chunk, F - f)
            y, caches = self.head(h[:, f * hw : (f + n) * hw].contiguous(), e[:, f : f + n], (n, *grid[1:]), caches)
            x0.append(y)
        x0 = torch.cat(x0, dim=1)
        v = (x.float() - x0.float()) / sigma.view(B, F, 1, 1, 1).clamp_min(config.sigma_min)
        return v


# The kernel implementations import the optional kernel libraries, so they load the first time kernels are used.
provider(f"{__package__}._kernelized")
