# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch
from quack.gemm_interface import gemm, gemm_act

T = torch.Tensor


def linear(x: T, weight: T, bias: T | None = None, activation: str | None = None) -> T:
    a = x.reshape(-1, x.shape[-1])
    if activation is None:
        y = gemm(a, weight.T, bias=bias)
    else:
        _, y = gemm_act(a, weight.T, bias=bias, activation=activation, store_preact=False)
    return y.view(*x.shape[:-1], weight.shape[0])
