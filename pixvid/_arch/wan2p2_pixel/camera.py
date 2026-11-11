# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

T = torch.Tensor


def invert_se3(m: T) -> T:
    m = m.float()
    rt = m[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(m)
    out[..., :3, :3] = rt
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", rt, m[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_intrinsics(intrinsics: T) -> tuple[T, T]:
    fx = intrinsics[..., 0, 0]
    fy = intrinsics[..., 1, 1]
    cx = intrinsics[..., 0, 2] - 0.5
    cy = intrinsics[..., 1, 2] - 0.5
    k = torch.zeros(*intrinsics.shape[:-2], 4, 4, device=intrinsics.device, dtype=torch.float32)
    k[..., 0, 0] = fx
    k[..., 1, 1] = fy
    k[..., 0, 2] = cx
    k[..., 1, 2] = cy
    k[..., 2, 2] = 1.0
    k[..., 3, 3] = 1.0
    k_inv = torch.zeros_like(k)
    k_inv[..., 0, 0] = 1.0 / fx
    k_inv[..., 1, 1] = 1.0 / fy
    k_inv[..., 0, 2] = -cx / fx
    k_inv[..., 1, 2] = -cy / fy
    k_inv[..., 2, 2] = 1.0
    k_inv[..., 3, 3] = 1.0
    return k, k_inv


def projective_transforms(viewmats: T, intrinsics: T, dtype: torch.dtype) -> tuple[T, T]:
    k, k_inv = _lift_intrinsics(intrinsics.float())
    p = torch.matmul(k.to(dtype), viewmats.to(dtype))
    p_inv = torch.matmul(invert_se3(viewmats).to(dtype), k_inv.to(dtype))
    return p, p_inv


def window_transforms(cache, viewmats: T, intrinsics: T, offset: int, dtype: torch.dtype) -> tuple[T, T]:
    F, R = viewmats.shape[1], cache.length
    cache.viewmats[:, offset : offset + F] = viewmats
    cache.intrinsics[:, offset : offset + F] = intrinsics
    base = invert_se3(cache.viewmats[:, R - 1 : R])
    p, p_inv = projective_transforms(cache.viewmats[:, :R] @ base, cache.intrinsics[:, :R], dtype)
    return p[:, offset : offset + F].contiguous(), p_inv


def apply_projective(x: T, m: T) -> T:
    B, L, N, D = x.shape
    F = m.shape[1]
    x = x.reshape(B, F, L // F, N, D // 4, 4)
    x = torch.einsum("bfij,bfsnpj->bfsnpi", m, x)
    x = x.reshape(B, L, N, D)
    return x
