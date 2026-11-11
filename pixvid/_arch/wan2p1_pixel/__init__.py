# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._weight import load_model_3d_pixel_wan2p1 as load_model_3d_pixel_wan2p1
    from .config import config_wan2p1_pixel as config_wan2p1_pixel
    from .config import config_wan2p1_pixel_t2v_1p3b_480p as config_wan2p1_pixel_t2v_1p3b_480p
    from .config import config_wan2p1_pixel_t2v_14b_480p as config_wan2p1_pixel_t2v_14b_480p
    from .config import config_wan2p1_pixel_t2v_14b_960p as config_wan2p1_pixel_t2v_14b_960p
    from .model import model_3d_pixel_wan2p1 as model_3d_pixel_wan2p1

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        "._weight": ("load_model_3d_pixel_wan2p1",),
        ".config": (
            "config_wan2p1_pixel",
            "config_wan2p1_pixel_t2v_1p3b_480p",
            "config_wan2p1_pixel_t2v_14b_480p",
            "config_wan2p1_pixel_t2v_14b_960p",
        ),
        ".model": ("model_3d_pixel_wan2p1",),
    },
)
