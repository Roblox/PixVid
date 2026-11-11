# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

buffer = torch.nn.Buffer
parameter = torch.nn.Parameter


class module(torch.nn.Module):
    _compute_dtype: torch.dtype | None = None

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if self._compute_dtype is not None:
            for p in self._parameters.values():
                if p is not None and p.dtype != self._compute_dtype:
                    p.data = p.data.to(self._compute_dtype)
            for name, buf in self._buffers.items():
                if buf is not None and buf.dtype != self._compute_dtype:
                    self._buffers[name] = buf.to(self._compute_dtype)
        return result

    @property
    def dtype(self) -> torch.dtype:
        p = next(self.parameters(), None)
        return p.dtype if p is not None else torch.float32

    @property
    def device(self) -> torch.device:
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")
