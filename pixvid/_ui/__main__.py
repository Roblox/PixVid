# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import os

import torch
import uvicorn

from pixvid._arch import wan2p1_pixel, wan2p2_pixel
from pixvid._arch.umt5 import config_umt5_xxl, load_umt5_encoder, umt5_tokenizer
from pixvid._pipeline.wan2p1_pixel import pipeline_wan2p1_pixel
from pixvid._pipeline.wan2p2_pixel import pipeline_wan2p2_pixel, session_wan2p2_pixel

from .server import create_app, model_entry

_PRESETS_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "presets")
_T2V = {
    "t2v_14b_960p": ("PixVid T2V 14B · 960p", wan2p1_pixel.config_wan2p1_pixel_t2v_14b_960p),
    "t2v_14b_480p": ("PixVid T2V 14B · 480p", wan2p1_pixel.config_wan2p1_pixel_t2v_14b_480p),
    "t2v_1p3b_480p": ("PixVid T2V 1.3B · 480p", wan2p1_pixel.config_wan2p1_pixel_t2v_1p3b_480p),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pixvid._ui",
        description="Interactive PixVid demo. Pass at least one model; any of them can be left out.",
    )
    parser.add_argument("--world-model", help="release weights of the world model: a .safetensors file or a folder")
    for name in _T2V:
        parser.add_argument(f"--{name.replace('_', '-')}", help="release weights: a .safetensors file or a folder")
    parser.add_argument("--text-encoder", required=True, help="models_t5_umt5-xxl-enc-bf16.pth from Wan2.1-T2V-14B")
    parser.add_argument("--tokenizer", required=True, help="the google/umt5-xxl folder from Wan2.1-T2V-14B")
    parser.add_argument("--presets", default=os.path.join(_PRESETS_ROOT, "world_model_5b"))
    parser.add_argument("--t2v-presets", default=os.path.join(_PRESETS_ROOT, "t2v"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    models = {}
    t2v = {name: getattr(args, name) for name in _T2V if getattr(args, name)}
    if t2v or args.world_model:
        text_encoder = load_umt5_encoder(args.text_encoder, config_umt5_xxl, device, torch.bfloat16)
        tokenizer = umt5_tokenizer(args.tokenizer, config_umt5_xxl.text_len)
    for name, path in t2v.items():
        label, config = _T2V[name]
        model = wan2p1_pixel.load_model_3d_pixel_wan2p1(path, config, device, torch.bfloat16)
        models[name] = model_entry(
            name,
            label,
            pipeline_wan2p1_pixel(model, text_encoder, tokenizer),
            None,
            {"num_steps": 50, "guidance_scale": 4.0},
            0,
        )
    if args.world_model:
        model = wan2p2_pixel.load_model_3d_causal_pixel_wan2p2(
            args.world_model, wan2p2_pixel.config_wan2p2_pixel_5b, device, torch.bfloat16
        )
        pipeline = pipeline_wan2p2_pixel(model, text_encoder, tokenizer)
        models["world"] = model_entry(
            "world", "PixVid World Model", pipeline, session_wan2p2_pixel, {"noisy_kv": False}, 6
        )
    assert models, "Pass at least one model."
    uvicorn.run(create_app(models, args.presets, args.t2v_presets, not args.no_warmup), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
