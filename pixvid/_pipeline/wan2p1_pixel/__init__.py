# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import NEGATIVE_PROMPT as NEGATIVE_PROMPT
    from .pipeline import pipeline_wan2p1_pixel as pipeline_wan2p1_pixel
    from .sampler import sample as sample
    from .sampler import sigma_schedule as sigma_schedule

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        ".pipeline": ("NEGATIVE_PROMPT", "pipeline_wan2p1_pixel"),
        ".sampler": ("sample", "sigma_schedule"),
    },
)
