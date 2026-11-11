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

from pixvid._arch.umt5 import config_umt5_xxl, load_umt5_encoder, umt5_encoder, umt5_tokenizer
from pixvid._arch.wan2p2_pixel import (
    config_wan2p2_pixel,
    load_model_3d_causal_pixel_wan2p2,
    model_3d_causal_pixel_wan2p2,
)
from pixvid._util.hub import default_device, read_release_config, resolve_model_path, resolve_text_encoder
from pixvid._util.release import config_from_release

from .sampler import normalized_intrinsics, relative_viewmats, rollout, sigma_schedule

T = torch.Tensor


class pipeline_wan2p2_pixel:
    def __init__(
        self,
        model: model_3d_causal_pixel_wan2p2,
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
        text_encoder_path: str | None = None,
        tokenizer_path: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        subfolder: str | None = None,
        config: config_wan2p2_pixel | None = None,
    ) -> "pipeline_wan2p2_pixel":
        """Load the world model and the umT5 text encoder.

        ``model_path`` is a local folder (or ``.safetensors`` file) or a Hugging Face repo id (default
        ``pixvid.HF_REPO_ID``) used with ``subfolder``, for example ``subfolder="world-model-5b"``. Without ``config``
        the preset is read from the folder's ``config.json``. Without ``text_encoder_path`` and ``tokenizer_path``
        the text encoder and tokenizer are downloaded from Wan-AI/Wan2.1-T2V-14B (only those files).
        """
        model_path = resolve_model_path(model_path, subfolder)
        if config is None:
            config = config_from_release(read_release_config(model_path, "pixvid-world-model"), config_wan2p2_pixel)
        text_encoder_path, tokenizer_path = resolve_text_encoder(text_encoder_path, tokenizer_path)
        device = default_device() if device is None else device
        model = load_model_3d_causal_pixel_wan2p2(model_path, config, device, dtype)
        text_encoder = load_umt5_encoder(text_encoder_path, config_umt5_xxl, device, dtype)
        tokenizer = umt5_tokenizer(tokenizer_path, config_umt5_xxl.text_len)
        return cls(model, text_encoder, tokenizer, dtype)

    @property
    def device(self) -> torch.device:
        return self.model.device

    @torch.inference_mode()
    def encode_prompt(self, prompts: list[str]) -> T:
        ids, mask = self.tokenizer(prompts)
        return self.text_encoder(ids.to(self.device), mask.to(self.device))

    @torch.inference_mode()
    def __call__(
        self,
        image: T,
        prompts: list[str],
        c2w: T,
        seed: int = 0,
        num_steps: int = 4,
        shift: float = 5.0,
        noisy_kv: bool = False,
    ) -> T:
        """Generate a video frame by frame from an image, a prompt and one camera pose per frame.

        Args:
            image: uint8 ``[B, 3, H, W]`` with values 0 to 255. It becomes frame 0 of the video. The model was trained
                at 480x864 (``H`` x ``W``).
            prompts: One prompt per batch item.
            c2w: float ``[B, F, 4, 4]`` camera-to-world poses, one per output frame. ``F`` is the number of output
                frames, and the pose at index 0 is the camera that took ``image``.
            seed: Seed for the noise.
            num_steps: Denoising steps for each frame.
            shift: Shift of the sigma schedule.
            noisy_kv: If True, frames after the first ``sink_frames`` are cached from the keys and values of their last
                denoising step, which skips the extra pass that re-encodes each finished frame. Faster. The default,
                False, runs that pass.

        Camera convention:
            * Axes are OpenCV style and right-handed: x points right, y points down, z points forward along the
              viewing direction. Column 2 of a pose's rotation is the direction the camera looks in. With the identity
              rotation, a camera that moves forward has an increasing z translation; for a rotated camera, move along
              column 2. To convert OpenGL poses (y up, looking down -z), right-multiply each by ``diag(1, -1, -1, 1)``.
            * ``c2w`` maps points from camera coordinates to world coordinates. Do not pass world-to-camera matrices.
            * Only motion relative to frame 0 matters: the pipeline multiplies by the inverse of the first pose. Frame 0
              does not need to be the identity (the bundled presets start far from the origin), and the world origin
              and orientation are free. Equal matrices on every frame mean a static camera.
            * Translation is in the units of your world coordinates, and the model reads its scale directly from the
              numbers; the inference code does not rescale it. How the training trajectories were scaled is not
              recorded in this repository, so take the bundled trajectories in
              ``pixvid/presets/world_model_5b/presets.json`` as the reference: they move between 0 and 0.27 units per
              frame, and the demo walks at 0.02 to 0.18 per frame.
            * The intrinsics are fixed and are not an input: a pinhole camera with a focal length of 969.7 px at
              1920x1080, which is about 89 degrees across and 58 degrees up and down, principal point at the image
              centre.

        Returns:
            uint8 ``[B, F, 3, H, W]``. Frame 0 is the input image.
        """
        assert image.ndim == 4 and image.shape[1] == 3, f"Expected image [B, 3, H, W], got {tuple(image.shape)}."
        assert c2w.ndim == 4 and c2w.shape[0] == image.shape[0], f"Expected c2w [B, F, 4, 4], got {tuple(c2w.shape)}."
        assert len(prompts) == image.shape[0], f"Expected {image.shape[0]} prompts, got {len(prompts)}."

        B, _, H, W = image.shape
        F = c2w.shape[1]
        device = self.device

        context = self.encode_prompt(prompts)
        srgb = image.to(device).float().div(255.0).unsqueeze(1)
        x0 = self.model.lift.normalize(srgb, self.dtype)
        generator = torch.Generator(device).manual_seed(seed)
        noise = torch.randn((B, F, H, W, 3), generator=generator, device=device, dtype=self.dtype).movedim(-1, 2)
        noise[:, :1] = x0
        viewmats = relative_viewmats(c2w.to(device))
        intrinsics = normalized_intrinsics(B, F, device)
        sigmas = sigma_schedule(num_steps, shift)

        x = rollout(self.model, noise, context, viewmats, intrinsics, sigmas, noisy_kv, generator)
        x = self.model.lift.denormalize(x, self.dtype).clamp(0.0, 1.0)
        return x.mul(255.0).round().to(torch.uint8)
