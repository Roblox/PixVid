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

import torch

import pixvid
from pixvid._arch.wan2p2_pixel.cache import causal_cache
from pixvid._arch.wan2p2_pixel.camera import invert_se3
from pixvid._arch.wan2p2_pixel.model import model_3d_causal_pixel_wan2p2

T = torch.Tensor

FX = 969.6969696969696 / (960.0 * 2)
FY = 969.6969696969696 / (540.0 * 2)


def sigma_schedule(num_steps: int, shift: float) -> list[float]:
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return sigmas.tolist()


def relative_viewmats(c2w: T) -> T:
    c2w = c2w.float()
    viewmats = torch.matmul(invert_se3(c2w), c2w[:, :1])
    viewmats[:, 0] = torch.eye(4, dtype=torch.float32, device=c2w.device)
    return viewmats


def normalized_intrinsics(batch_size: int, num_frames: int, device: torch.device) -> T:
    k = torch.zeros(batch_size, num_frames, 3, 3, device=device, dtype=torch.float32)
    k[..., 0, 0] = FX
    k[..., 1, 1] = FY
    k[..., 0, 2] = 0.5
    k[..., 1, 2] = 0.5
    k[..., 2, 2] = 1.0
    return k


def denoise_frame(
    model: model_3d_causal_pixel_wan2p2,
    x: T,
    cameras: tuple[T, T],
    cache: causal_cache,
    frame_start: int,
    sigmas: list[float],
    generator: torch.Generator | None = None,
    pending: tuple[T, tuple[T, T]] | None = None,
) -> T:
    for i, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        t = torch.full(x.shape[:2], sigma * 1000, dtype=torch.float64, device=x.device)
        if i == 0 and pending is not None:
            x_prev, cameras_prev = pending
            xs = torch.cat([x_prev, x], dim=1)
            ts = torch.cat([torch.zeros_like(t), t], dim=1)
            cams = [torch.cat(pair, dim=1) for pair in zip(cameras_prev, cameras)]
            v = model(xs, ts, *cams, cache, frame_start - 1, 1)[:, 1:]
            cache.commit()
        else:
            v = model(x, t, *cameras, cache, frame_start)
        x0 = (x.double() - v.double() * sigma).to(x.dtype)
        if sigma_next > 0:
            eps = torch.randn_like(x0, generator=generator)
            x = (x0.double() * (1.0 - sigma_next) + eps.double() * sigma_next).to(x0.dtype)
    return x0


def commit_frame(
    model: model_3d_causal_pixel_wan2p2,
    x0: T,
    cameras: tuple[T, T],
    cache: causal_cache,
    frame_start: int,
    noisy_kv: bool = False,
):
    if needs_commit(model, frame_start, noisy_kv):
        model(x0, torch.zeros(x0.shape[:2], device=x0.device), *cameras, cache, frame_start)
    cache.commit()


def needs_commit(model: model_3d_causal_pixel_wan2p2, frame_start: int, noisy_kv: bool) -> bool:
    return not noisy_kv or frame_start < model.config.sink_frames


@pixvid.kernelized
def rollout(
    model: model_3d_causal_pixel_wan2p2,
    noise: T,
    context: T,
    viewmats: T,
    intrinsics: T,
    sigmas: list[float],
    noisy_kv: bool = False,
    generator: torch.Generator | None = None,
) -> T:
    cache = model.init_cache(context, *noise.shape[-2:])
    frames = [noise[:, :1]]
    commit_frame(model, frames[0], (viewmats[:, :1], intrinsics[:, :1]), cache, 0)
    pending = None
    for f in range(1, noise.shape[1]):
        cameras = viewmats[:, f : f + 1], intrinsics[:, f : f + 1]
        x0 = denoise_frame(model, noise[:, f : f + 1], cameras, cache, f, sigmas, generator, pending)
        pending = defer_commit(model, x0, cameras, cache, f, noisy_kv)
        frames.append(x0)
    return torch.cat(frames, dim=1)


def defer_commit(
    model: model_3d_causal_pixel_wan2p2,
    x0: T,
    cameras: tuple[T, T],
    cache: causal_cache,
    frame_start: int,
    noisy_kv: bool,
) -> tuple[T, tuple[T, T]] | None:
    if needs_commit(model, frame_start, noisy_kv):
        return x0, cameras
    cache.commit()
    return None


from . import _kernelized  # noqa: E402, F401
