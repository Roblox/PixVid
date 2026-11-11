# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import functools

import torch

import pixvid
from pixvid._arch.wan2p2_pixel.rope import rope_freqs
from pixvid._kernel.head_transform import head_transform
from pixvid._kernel.residual_norm import residual_norm

from .model import block, self_attention

T = torch.Tensor


@functools.cache
def _rope_table(head_dim: int, frames: int, height: int, width: int, device: torch.device) -> tuple[T, T, T]:
    cos, sin = rope_freqs(head_dim, 0, frames, height, width, device)
    shape = (frames, height * width, head_dim // 2)
    return cos.view(shape), sin.view(shape), torch.zeros(1, dtype=torch.int32, device=device)


@functools.cache
def _qkv(attn: self_attention) -> tuple[T, T]:
    layers = attn.wq, attn.wk, attn.wv
    return torch.cat([layer.weight for layer in layers]), torch.cat([layer.bias for layer in layers])


@self_attention.forward.register
def _(self: self_attention, x: T, grid: tuple[int, int, int]) -> T:
    B, S, N, D = x.shape[0], x.shape[1], self._num_heads, self._head_dim
    hw = grid[1] * grid[2]
    rope = _rope_table(D, *grid, x.device)
    q, k, v = torch.nn.functional.linear(x, *_qkv(self)).split(N * D, dim=-1)
    q = head_transform(q, x.new_empty(B, S, N * D), D, self.norm_q.weight, self.norm_q._eps, *rope, rows_per_frame=hw)
    k = head_transform(k, x.new_empty(B, S, N * D), D, self.norm_k.weight, self.norm_k._eps, *rope, rows_per_frame=hw)
    y = pixvid.attention(q.view(B, S, N, D), k.view(B, S, N, D), v.unflatten(2, (N, D)))
    return self.wo(y.flatten(2))


@block.forward.register
def _(self: block, x: T, e: T, grid: tuple[int, int, int], context: tuple[T, T]) -> T:
    modulation = self.modulation_x.weight[0], e
    hw = x.shape[1] // e.shape[1]
    eps = self.norm_attn_x._eps
    _, y = residual_norm(x, eps=eps, modulation=modulation, shift=0, scale=1, rows_per_frame=hw)
    y = self.self_attn(y, grid)
    norm = self.norm_cross_attn_x
    x, y = residual_norm(x, y, True, norm.weight, norm.bias, eps, modulation, gate=2, rows_per_frame=hw)
    y = self.cross_attn(y, *context)
    x, y = residual_norm(x, y, eps=eps, modulation=modulation, shift=3, scale=4, rows_per_frame=hw)
    y = self.mlp_x(y)
    x, _ = residual_norm(x, y, False, modulation=modulation, gate=5, rows_per_frame=hw)
    return x
