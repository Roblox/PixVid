# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1) and Wan2.2
# (https://github.com/Wan-Video/Wan2.2), Copyright 2024-2025 The Alibaba Wan Team Authors, licensed
# under the Apache License, Version 2.0; modified by Roblox.

from collections.abc import Callable

import torch

from pixvid._arch.umt5 import config_umt5_xxl, load_umt5_encoder, umt5_encoder, umt5_tokenizer
from pixvid._arch.wan2p1_pixel import config_wan2p1_pixel, load_model_3d_pixel_wan2p1, model_3d_pixel_wan2p1
from pixvid._util.hub import default_device, read_release_config, resolve_model_path, resolve_text_encoder
from pixvid._util.release import config_from_release

from .sampler import sample, sigma_schedule

T = torch.Tensor

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
    "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


class pipeline_wan2p1_pixel:
    def __init__(
        self,
        model: model_3d_pixel_wan2p1,
        text_encoder: umt5_encoder,
        tokenizer: umt5_tokenizer,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model = model
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.dtype = dtype

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | None = None,
        config: config_wan2p1_pixel | None = None,
        text_encoder_path: str | None = None,
        tokenizer_path: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        subfolder: str | None = None,
    ) -> "pipeline_wan2p1_pixel":
        """Load a text-to-video model and the umT5 text encoder.

        ``model_path`` is a local folder (or ``.safetensors`` file) or a Hugging Face repo id (default
        ``pixvid.HF_REPO_ID``) used with ``subfolder``, for example ``subfolder="t2v-14b-480p"``. Without ``config``
        the preset is read from the folder's ``config.json``. Without ``text_encoder_path`` and ``tokenizer_path``
        the text encoder and tokenizer are downloaded from Wan-AI/Wan2.1-T2V-14B (only those files).
        """
        model_path = resolve_model_path(model_path, subfolder)
        if config is None:
            config = config_from_release(read_release_config(model_path, "pixvid-t2v"), config_wan2p1_pixel)
        text_encoder_path, tokenizer_path = resolve_text_encoder(text_encoder_path, tokenizer_path)
        device = default_device() if device is None else device
        model = load_model_3d_pixel_wan2p1(model_path, config, device, dtype)
        text_encoder = load_umt5_encoder(text_encoder_path, config_umt5_xxl, device, dtype)
        tokenizer = umt5_tokenizer(tokenizer_path, config_umt5_xxl.text_len)
        return cls(model, text_encoder, tokenizer, dtype)

    @property
    def device(self) -> torch.device:
        return self.model.device

    @torch.inference_mode()
    def encode_prompt(self, prompts: list[str]) -> list[tuple[T, T]]:
        ids, mask = self.tokenizer(prompts)
        return self.model.encode_context(self.text_encoder(ids.to(self.device), mask.to(self.device)))

    @torch.inference_mode()
    def __call__(
        self,
        prompts: list[str],
        seed: int = 0,
        num_steps: int = 50,
        guidance_scale: float = 4.0,
        negative_prompt: str = NEGATIVE_PROMPT,
        noise: T | None = None,
        callback: Callable[[int], None] | None = None,
    ) -> T:
        config = self.model.config
        device = self.device
        B = len(prompts)
        context = self.encode_prompt(prompts)
        negative = self.encode_prompt([negative_prompt] * B)
        if noise is None:
            generator = torch.Generator(device).manual_seed(seed)
            shape = (B, config.num_frames, 3, config.height, config.width)
            noise = torch.randn(shape, generator=generator, device=device, dtype=self.dtype)
        timesteps, sigmas = sigma_schedule(num_steps, config.shift)
        x = sample(self.model, noise.to(device), context, negative, timesteps, sigmas, guidance_scale, callback)
        x = self.model.lift.denormalize(x, torch.float32).clamp(0.0, 1.0)
        return x.mul(255.0).round().to(torch.uint8)
