# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from pixvid._arch.wan2p2_pixel.model import model_3d_causal_pixel_wan2p2
from pixvid._util.graphs import graph_cache

from .sampler import commit_frame, defer_commit, denoise_frame, rollout

T = torch.Tensor


def graphed_denoise(run: graph_cache, model, x, cameras, cache, frame_start, sigmas, generator, pending):
    def denoise(x, viewmats, intrinsics, *prev):
        prev = (prev[0], tuple(prev[1:])) if prev else None
        return denoise_frame(model, x, (viewmats, intrinsics), cache, frame_start, sigmas, generator, prev)

    if pending is None:
        return run("denoise", denoise, x, *cameras)
    return run("denoise_commit", denoise, x, *cameras, pending[0], *pending[1])


@rollout.register
def _(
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
    graphs, eager = graph_cache(True, generator), graph_cache(False)
    pending = None
    for f in range(1, noise.shape[1]):
        run = graphs if f > model.config.local_attn_frames else eager
        cameras = viewmats[:, f : f + 1], intrinsics[:, f : f + 1]
        x0 = graphed_denoise(run, model, noise[:, f : f + 1], cameras, cache, f, sigmas, generator, pending).clone()
        pending = defer_commit(model, x0, cameras, cache, f, noisy_kv)
        frames.append(x0)
    return torch.cat(frames, dim=1)
