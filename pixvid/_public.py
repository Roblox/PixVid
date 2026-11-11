# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""The public names of the package; ``pixvid/__init__.py`` loads them on first access."""

from pixvid._arch.wan2p1_pixel import (
    config_wan2p1_pixel,
    config_wan2p1_pixel_t2v_1p3b_480p,
    config_wan2p1_pixel_t2v_14b_480p,
    config_wan2p1_pixel_t2v_14b_960p,
)
from pixvid._arch.wan2p2_pixel import config_wan2p2_pixel, config_wan2p2_pixel_5b
from pixvid._pipeline.wan2p1_pixel import NEGATIVE_PROMPT, pipeline_wan2p1_pixel
from pixvid._pipeline.wan2p2_pixel import pipeline_wan2p2_pixel, session_wan2p2_pixel

# Pipelines
WorldModelPipeline = pipeline_wan2p2_pixel
WorldModelSession = session_wan2p2_pixel
TextToVideoPipeline = pipeline_wan2p1_pixel

# Configs
WorldModelConfig = config_wan2p2_pixel
TextToVideoConfig = config_wan2p1_pixel
WORLD_MODEL_5B = config_wan2p2_pixel_5b
T2V_14B_480P = config_wan2p1_pixel_t2v_14b_480p
T2V_14B_960P = config_wan2p1_pixel_t2v_14b_960p
T2V_1P3B_480P = config_wan2p1_pixel_t2v_1p3b_480p

__all__ = [
    "NEGATIVE_PROMPT",
    "T2V_14B_480P",
    "T2V_14B_960P",
    "T2V_1P3B_480P",
    "WORLD_MODEL_5B",
    "TextToVideoConfig",
    "TextToVideoPipeline",
    "WorldModelConfig",
    "WorldModelPipeline",
    "WorldModelSession",
]
