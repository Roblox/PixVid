# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._weight import load_umt5_encoder as load_umt5_encoder
    from ._weight import wan_to_pixvid as wan_to_pixvid
    from .config import config_umt5 as config_umt5
    from .config import config_umt5_xxl as config_umt5_xxl
    from .model import umt5_encoder as umt5_encoder
    from .tokenizer import umt5_tokenizer as umt5_tokenizer

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        "._weight": ("load_umt5_encoder", "wan_to_pixvid"),
        ".config": ("config_umt5", "config_umt5_xxl"),
        ".model": ("umt5_encoder",),
        ".tokenizer": ("umt5_tokenizer",),
    },
)
