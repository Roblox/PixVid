# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

from pixvid._kernel.gemm import linear as gemm_linear

from .linear import linear

T = torch.Tensor


@linear.forward.register
def _(self: linear, x: T) -> T:
    if self.weight.dtype != torch.bfloat16:
        return linear.forward._fn(self, x)
    return gemm_linear(x.to(torch.bfloat16), self.weight, self.bias)
