# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import torch

T = torch.Tensor


@dataclasses.dataclass
class layer_cache:
    k: T
    v: T
    context_k: T
    context_v: T
    k_rot: T | None = None
    v_rot: T | None = None


@dataclasses.dataclass
class causal_cache:
    layers: list[layer_cache]
    viewmats: T
    intrinsics: T
    frame_seqlen: int
    sink_frames: int
    max_frames: int
    head: list[T | None]
    head_next: list[T | None] = None
    length: int = 0
    end: int = 0

    def update(self, frame_start: int, num_frames: int) -> int:
        end = frame_start + num_frames
        new = end - self.end
        if new > 0:
            evict = self.length + new - self.max_frames
            if evict > 0:
                self._roll(evict)
                self.length -= evict
            self.length += new
            self.end = end
        return self.length - num_frames

    def commit(self) -> None:
        if self.head[0] is None:
            self.head = self.head_next
            return
        for head, head_next in zip(self.head, self.head_next):
            head.copy_(head_next)

    def _roll(self, evict: int) -> None:
        dst = self.sink_frames
        src = self.sink_frames + evict
        n = self.length - src
        S = self.frame_seqlen
        for layer in self.layers:
            layer.k[:, dst * S : (dst + n) * S] = layer.k[:, src * S : (src + n) * S].clone()
            layer.v[:, dst * S : (dst + n) * S] = layer.v[:, src * S : (src + n) * S].clone()
        self.viewmats[:, dst : dst + n] = self.viewmats[:, src : src + n].clone()
        self.intrinsics[:, dst : dst + n] = self.intrinsics[:, src : src + n].clone()
