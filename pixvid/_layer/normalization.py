# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from .common import module, parameter

T = torch.Tensor


class layer_norm(module):
    _compute_dtype = torch.float32

    def __init__(self, dim: int, elementwise_affine: bool, eps: float):
        super().__init__()

        self._dim = dim
        self._eps = eps

        if elementwise_affine:
            self.weight = parameter(torch.empty(dim))
            self.bias = parameter(torch.empty(dim))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: T) -> T:
        y = torch.nn.functional.layer_norm(x.float(), (self._dim,), self.weight, self.bias, self._eps)
        y = y.type_as(x)
        return y


class rms_norm(module):
    _compute_dtype = torch.float32

    def __init__(self, dim: int, eps: float):
        super().__init__()

        self._dim = dim
        self._eps = eps

        self.weight = parameter(torch.empty(dim))

    def forward(self, x: T) -> T:
        y = torch.nn.functional.rms_norm(x.float(), (self._dim,), self.weight, self._eps)
        y = y.type_as(x)
        return y
