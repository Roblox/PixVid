# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

import pixvid

T = torch.Tensor

_RGB_TO_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_LMS_TO_LAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
_LAB_TO_LMS = (
    (1.0, 0.3963377774, 0.2158037573),
    (1.0, -0.1055613458, -0.0638541728),
    (1.0, -0.0894841775, -1.2914855480),
)
_LMS_TO_RGB = (
    (4.0767416621, -3.3077115913, 0.2309699292),
    (-1.2684380046, 2.6097574011, -0.3413193965),
    (-0.0041960863, -0.7034186147, 1.7076147010),
)


def _matmul(x: T, m: tuple, dtype: torch.dtype) -> T:
    m = torch.tensor(m, dtype=torch.float32, device=x.device)
    return x.to(dtype) @ m.t().to(dtype)


def srgb_to_oklab(srgb: T, dtype: torch.dtype) -> T:
    x = srgb.float().movedim(-3, -1)
    x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0.0).pow(2.4))
    x = _matmul(x, _RGB_TO_LMS, dtype)
    x = torch.sign(x) * x.abs().float().pow(1.0 / 3.0)
    x = _matmul(x, _LMS_TO_LAB, dtype)
    return x.movedim(-1, -3)


def oklab_to_srgb(oklab: T, dtype: torch.dtype) -> T:
    x = oklab.float().movedim(-3, -1)
    x = _matmul(x, _LAB_TO_LMS, dtype).float().pow(3)
    x = _matmul(x, _LMS_TO_RGB, dtype)
    x = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0).float().pow(1.0 / 2.4) - 0.055)
    return x.movedim(-1, -3)


class lift(pixvid.module):
    _compute_dtype = torch.float32

    def __init__(self):
        super().__init__()

        self.scale = pixvid.buffer(torch.ones(()))
        self.mean = pixvid.buffer(torch.zeros(3))
        self.std = pixvid.buffer(torch.ones(3))

    def time_map(self, sigma: T) -> tuple[T, T]:
        k = (self.scale * (1.0 - sigma) + sigma).reciprocal()
        tau = sigma * k
        return k, tau

    def normalize(self, srgb: T, dtype: torch.dtype) -> T:
        x = srgb_to_oklab(srgb, dtype)
        x = (x - self.mean.to(x.dtype).view(3, 1, 1)) / self.std.to(x.dtype).view(3, 1, 1)
        return x

    def denormalize(self, x: T, dtype: torch.dtype) -> T:
        x = x * self.std.view(3, 1, 1) + self.mean.view(3, 1, 1)
        x = oklab_to_srgb(x, dtype)
        return x
