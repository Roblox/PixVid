# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import torch

T = torch.Tensor


def gelu_tanh(x: T) -> T:
    return torch.nn.functional.gelu(x, approximate="tanh")


def silu(x: T) -> T:
    return torch.nn.functional.silu(x)
