# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._layer.activation import gelu_tanh as gelu_tanh
    from ._layer.activation import silu as silu
    from ._layer.attention import attention as attention
    from ._layer.common import buffer as buffer
    from ._layer.common import module as module
    from ._layer.common import parameter as parameter
    from ._layer.linear import linear as linear
    from ._layer.normalization import layer_norm as layer_norm
    from ._layer.normalization import rms_norm as rms_norm
    from ._public import NEGATIVE_PROMPT as NEGATIVE_PROMPT
    from ._public import T2V_1P3B_480P as T2V_1P3B_480P
    from ._public import T2V_14B_480P as T2V_14B_480P
    from ._public import T2V_14B_960P as T2V_14B_960P
    from ._public import WORLD_MODEL_5B as WORLD_MODEL_5B
    from ._public import TextToVideoConfig as TextToVideoConfig
    from ._public import TextToVideoPipeline as TextToVideoPipeline
    from ._public import WorldModelConfig as WorldModelConfig
    from ._public import WorldModelPipeline as WorldModelPipeline
    from ._public import WorldModelSession as WorldModelSession
    from ._util.hub import HF_REPO_ID as HF_REPO_ID
    from ._util.kernelized import kernelized as kernelized
    from ._util.kernelized import kernels_available as kernels_available
    from ._util.kernelized import kernels_enabled as kernels_enabled
    from ._util.kernelized import use_kernels as use_kernels

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        "._layer.activation": ("gelu_tanh", "silu"),
        "._layer.attention": ("attention",),
        "._layer.common": ("buffer", "module", "parameter"),
        "._layer.linear": ("linear",),
        "._layer.normalization": ("layer_norm", "rms_norm"),
        "._public": (
            "NEGATIVE_PROMPT",
            "T2V_1P3B_480P",
            "T2V_14B_480P",
            "T2V_14B_960P",
            "WORLD_MODEL_5B",
            "TextToVideoConfig",
            "TextToVideoPipeline",
            "WorldModelConfig",
            "WorldModelPipeline",
            "WorldModelSession",
        ),
        "._util.hub": ("HF_REPO_ID",),
        "._util.kernelized": (
            "kernelized",
            "kernels_available",
            "kernels_enabled",
            "use_kernels",
        ),
    },
)
