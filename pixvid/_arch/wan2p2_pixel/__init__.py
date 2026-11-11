# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._weight import load_model_3d_causal_pixel_wan2p2 as load_model_3d_causal_pixel_wan2p2
    from .cache import causal_cache as causal_cache
    from .config import config_wan2p2_pixel as config_wan2p2_pixel
    from .config import config_wan2p2_pixel_5b as config_wan2p2_pixel_5b
    from .model import model_3d_causal_pixel_wan2p2 as model_3d_causal_pixel_wan2p2

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        "._weight": ("load_model_3d_causal_pixel_wan2p2",),
        ".cache": ("causal_cache",),
        ".config": ("config_wan2p2_pixel", "config_wan2p2_pixel_5b"),
        ".model": ("model_3d_causal_pixel_wan2p2",),
    },
)
