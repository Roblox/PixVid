# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import pipeline_wan2p2_pixel as pipeline_wan2p2_pixel
    from .sampler import commit_frame as commit_frame
    from .sampler import denoise_frame as denoise_frame
    from .sampler import normalized_intrinsics as normalized_intrinsics
    from .sampler import relative_viewmats as relative_viewmats
    from .sampler import rollout as rollout
    from .sampler import sigma_schedule as sigma_schedule
    from .session import session_wan2p2_pixel as session_wan2p2_pixel

from pixvid._util.lazy import lazy_module

lazy_module(
    __name__,
    globals(),
    {
        ".session": ("session_wan2p2_pixel",),
        ".pipeline": ("pipeline_wan2p2_pixel",),
        ".sampler": (
            "commit_frame",
            "denoise_frame",
            "normalized_intrinsics",
            "relative_viewmats",
            "rollout",
            "sigma_schedule",
        ),
    },
)
