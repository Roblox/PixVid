# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import functools

import torch

T = torch.Tensor


@functools.lru_cache(maxsize=8)
def _axis_tables(head_dim: int, device: torch.device) -> tuple[tuple[T, T], ...]:
    dim_hw = 2 * (head_dim // 6)
    dims = (head_dim - 2 * dim_hw, dim_hw, dim_hw)
    pos = torch.arange(1024, dtype=torch.float64, device=device)
    tables = []
    for dim in dims:
        freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim))
        angles = torch.outer(pos, freqs)
        tables.append((angles.cos().float(), angles.sin().float()))
    return tuple(tables)


@functools.lru_cache(maxsize=64)
def rope_freqs(head_dim: int, frame_start: int, f: int, h: int, w: int, device: torch.device) -> tuple[T, T]:
    (cos_t, sin_t), (cos_h, sin_h), (cos_w, sin_w) = _axis_tables(head_dim, device)

    def grid(t: T, y: T, x: T) -> T:
        t = t[frame_start : frame_start + f].view(f, 1, 1, -1).expand(f, h, w, -1)
        y = y[:h].view(1, h, 1, -1).expand(f, h, w, -1)
        x = x[:w].view(1, 1, w, -1).expand(f, h, w, -1)
        return torch.cat([t, y, x], dim=-1).flatten(0, 2).unsqueeze(1)

    return grid(cos_t, cos_h, cos_w), grid(sin_t, sin_h, sin_w)


def rope_apply(x: T, cos: T, sin: T) -> T:
    x_pairs = x.unflatten(-1, (-1, 2))
    x1 = x_pairs[..., 0].float()
    x2 = x_pairs[..., 1].float()
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    y = torch.stack([y1, y2], dim=-1).flatten(-2)
    y = y.to(x.dtype)
    return y
