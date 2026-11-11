# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32

VEC = 8
DTYPES = {torch.bfloat16: BFloat16, torch.float32: Float32, torch.int32: Int32}


def round_bf16(v: Float32) -> Float32:
    return Float32(BFloat16(v))


@cute.jit
def block_sum(v: Float32, red: cute.Tensor, num_warps: cutlass.Constexpr) -> Float32:
    tidx, _, _ = cute.arch.thread_idx()
    v = cute.arch.warp_reduction_sum(v)
    cute.arch.barrier()
    if tidx % 32 == 0:
        red[tidx // 32] = v
    cute.arch.barrier()
    total = Float32(0.0)
    for w in cutlass.range_constexpr(num_warps):
        total += red[w]
    return total


def load_row(m: cute.Tensor, tidx) -> list:
    g = cute.local_tile(m, (VEC,), (tidx,))
    r = cute.make_fragment_like(g)
    cute.autovec_copy(g, r)
    v = r.load().to(Float32)
    return [v[i] for i in range(VEC)]


def store_row(m: cute.Tensor, tidx, x: list):
    g = cute.local_tile(m, (VEC,), (tidx,))
    r = cute.make_fragment_like(g)
    for i in range(VEC):
        r[i] = x[i].to(m.element_type)
    cute.autovec_copy(r, g)


def fake_tensor(dtype: torch.dtype, shape: tuple, divisibility: int = VEC):
    stride = tuple(1 if i == len(shape) - 1 else cute.sym_int64(divisibility=divisibility) for i in range(len(shape)))
    align = divisibility * DTYPES[dtype].width // 8
    return cute.runtime.make_fake_tensor(DTYPES[dtype], shape, stride=stride, assumed_align=align)


def fake_stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
