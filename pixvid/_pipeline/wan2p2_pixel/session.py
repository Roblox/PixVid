# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

import pixvid
from pixvid._util.graphs import graph_cache

from ._kernelized import graphed_denoise
from .pipeline import pipeline_wan2p2_pixel
from .sampler import commit_frame, defer_commit, normalized_intrinsics, relative_viewmats, sigma_schedule

T = torch.Tensor


class session_wan2p2_pixel:
    max_frames = None

    @torch.inference_mode()
    def __init__(
        self,
        pipeline: pipeline_wan2p2_pixel,
        image: T,
        prompt: str,
        seed: int = 0,
        num_steps: int = 4,
        shift: float = 5.0,
        noisy_kv: bool = False,
    ):
        assert image.ndim == 4 and image.shape[:2] == (1, 3), f"Expected image [1, 3, H, W], got {tuple(image.shape)}."
        self.pipeline = pipeline
        self.noisy_kv = noisy_kv
        self.sigmas = sigma_schedule(num_steps, shift)
        device, model = pipeline.device, pipeline.model
        self.generator = torch.Generator(device).manual_seed(seed)
        self.x0 = model.lift.normalize(image.to(device).float().div(255.0).unsqueeze(1), pipeline.dtype)
        self.cache = model.init_cache(pipeline.encode_prompt([prompt]), *image.shape[-2:])
        self.graphs = graph_cache(pixvid.kernels_enabled(), self.generator)
        self.eager = graph_cache(False)
        self.c2w0 = None
        self.pending = None
        self.frame = 0

    @property
    def frames_per_step(self) -> int:
        return 1

    def pose_indices(self) -> list[int]:
        return [self.frame]

    @torch.inference_mode()
    def step(self, c2w: T) -> T:
        model, cache, f = self.pipeline.model, self.cache, self.frame
        device = self.pipeline.device
        c2w = c2w.to(device).float().view(1, 1, 4, 4)
        if f == 0:
            self.c2w0 = c2w
        viewmats = relative_viewmats(torch.cat([self.c2w0, c2w], dim=1))[:, 1:]
        intrinsics = normalized_intrinsics(1, 1, device)
        if f == 0:
            x0 = self.x0
            commit_frame(model, x0, (viewmats, intrinsics), cache, 0)
        else:
            run = self.graphs if f > model.config.local_attn_frames else self.eager
            shape = (1, 1, *self.x0.shape[-2:], 3)
            noise = torch.randn(shape, generator=self.generator, device=device, dtype=self.x0.dtype).movedim(-1, 2)
            cameras = viewmats, intrinsics
            x0 = graphed_denoise(run, model, noise, cameras, cache, f, self.sigmas, self.generator, self.pending)
            x0 = x0.clone()
            self.pending = defer_commit(model, x0, cameras, cache, f, self.noisy_kv)
        self.frame += 1
        x = model.lift.denormalize(x0, self.pipeline.dtype).clamp(0.0, 1.0)
        return x.mul(255.0).round().to(torch.uint8)[0]
