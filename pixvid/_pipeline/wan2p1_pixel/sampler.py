# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import numpy as np
import torch

from pixvid._arch.wan2p1_pixel import model_3d_pixel_wan2p1

T = torch.Tensor


def sigma_schedule(num_steps: int, shift: float) -> tuple[list[int], T]:
    sigma_max = float(np.float32(0.999))
    sigmas = np.linspace(sigma_max, 0.0, num_steps + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = (sigmas * 1000).astype(np.int64).tolist()
    return timesteps, torch.from_numpy(np.append(sigmas, 0.0).astype(np.float32))


def gamut_clamp(model: model_3d_pixel_wan2p1, x: T, v: T, sigma: float) -> T:
    x0 = x.float() - sigma * v
    srgb = model.lift.denormalize(x0, torch.float32).clamp(0.0, 1.0)
    x0 = model.lift.normalize(srgb, torch.float32)
    return (x.float() - x0) / max(sigma, model.config.sigma_min)


def sample(
    model: model_3d_pixel_wan2p1,
    noise: T,
    context: list[tuple[T, T]],
    negative: list[tuple[T, T]],
    timesteps: list[int],
    sigmas: T,
    guidance_scale: float,
    callback: Callable[[int], None] | None = None,
) -> T:
    x = noise
    for i, t in enumerate(timesteps):
        t = torch.full(x.shape[:2], t, device=x.device)
        v = model(x, t, context)
        if guidance_scale > 1.0:
            v = v + (v - model(x, t, negative)) * (guidance_scale - 1.0)
        v = gamut_clamp(model, x, v, float(sigmas[i]))
        x = x + (sigmas[i + 1].to(x.device, x.dtype) - sigmas[i].to(x.device, x.dtype)) * v
        if callback is not None:
            callback(i)
    return x
