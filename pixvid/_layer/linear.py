# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from pixvid._util.kernelized import kernelized, provider

from .common import module, parameter

T = torch.Tensor


class linear(module):
    def __init__(self, dim_in: int, dim_out: int, bias: bool = True, compute_dtype: torch.dtype = None):
        super().__init__()

        self.dim_in = dim_in
        self.dim_out = dim_out
        self._compute_dtype = compute_dtype

        self.weight = parameter(torch.empty((dim_out, dim_in)))
        if bias:
            self.bias = parameter(torch.empty(dim_out))
        else:
            self.register_parameter("bias", None)

    @kernelized
    def forward(self, x: T) -> T:
        x = x.to(self.weight.dtype)
        x = torch.nn.functional.linear(x, self.weight, self.bias)
        return x


# The kernel implementations import the optional kernel libraries, so they load the first time kernels are used.
provider(f"{__package__}._kernelized")
