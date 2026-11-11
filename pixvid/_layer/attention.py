# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import functools
import importlib

import torch

from pixvid._util.kernelized import kernels_enabled

T = torch.Tensor


@functools.cache
def _flash_attn_func():
    return importlib.import_module("flash_attn.cute").flash_attn_func


def _use_flash(q: T) -> bool:
    return q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and kernels_enabled()


def attention(q: T, k: T, v: T, num_splits: int = 1) -> T:
    """Attention over ``q`` ``[B, Sq, H, D]``, ``k`` and ``v`` ``[B, Skv, H, D]``; returns ``[B, Sq, H, D]``.

    Uses FlashAttention 4 when the kernel path is on (see ``pixvid.use_kernels``) and the tensors are bf16 or fp16 on a
    GPU, otherwise ``scaled_dot_product_attention``. ``num_splits`` is a FlashAttention 4 launch option (1 = no
    split-KV, 0 = choose automatically); it does not change the result beyond rounding, and the PyTorch path ignores it.
    """
    if _use_flash(q):
        out, _ = _flash_attn_func()(q, k, v, num_splits=num_splits)
        return out
    out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).contiguous()
