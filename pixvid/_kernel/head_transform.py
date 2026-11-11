# Copyright 2026 Roblox Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, const_expr

from ._common import VEC, block_sum, fake_stream, fake_tensor, load_row, round_bf16, store_row

T = torch.Tensor


@cute.kernel
def _head_transform_kernel(
    mX: cute.Tensor,
    mO: cute.Tensor,
    mW: cute.Tensor | None,
    mCos: cute.Tensor | None,
    mSin: cute.Tensor | None,
    mM: cute.Tensor | None,
    mPos: cute.Tensor | None,
    eps: Float32,
    rows_per_frame: Int32,
    frame_offset: Int32,
    head_dim: cutlass.Constexpr,
    transpose: cutlass.Constexpr,
    weight_after_round: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    row, b, _ = cute.arch.block_idx()
    dim = const_expr(mX.shape[2])
    num_warps = const_expr(dim // VEC // 32)

    x = load_row(mX[b, row, None], tidx)

    if const_expr(mW is not None):
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(num_warps), byte_alignment=16)
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(VEC):
            ss += x[i] * x[i]
        rstd = cute.math.rsqrt(block_sum(ss, red, num_warps) / Float32(dim) + eps)
        w = load_row(mW, tidx)
        if const_expr(weight_after_round):
            x = [round_bf16(x[i] * rstd) * w[i] for i in range(VEC)]
        else:
            x = [round_bf16(x[i] * rstd * w[i]) for i in range(VEC)]

    if const_expr(mCos is not None):
        pair = (tidx * VEC) % head_dim // 2
        t = mPos[0] + frame_offset + row // rows_per_frame
        j = row % rows_per_frame
        for i in cutlass.range_constexpr(VEC // 2):
            c = mCos[t, j, pair + i]
            s = mSin[t, j, pair + i]
            x1, x2 = x[2 * i], x[2 * i + 1]
            x[2 * i] = round_bf16(x1 * c - x2 * s)
            x[2 * i + 1] = round_bf16(x1 * s + x2 * c)

    if const_expr(mM is not None):
        f = row // rows_per_frame
        y = []
        for g in cutlass.range_constexpr(VEC // 4):
            for i in cutlass.range_constexpr(4):
                acc = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    m = mM[b, f, j, i] if const_expr(transpose) else mM[b, f, i, j]
                    acc += Float32(m) * x[4 * g + j]
                y.append(acc)
        x = y

    store_row(mO[b, row, None], tidx, x)


@cute.jit
def _head_transform(
    mX: cute.Tensor,
    mO: cute.Tensor,
    mW: cute.Tensor | None,
    mCos: cute.Tensor | None,
    mSin: cute.Tensor | None,
    mM: cute.Tensor | None,
    mPos: cute.Tensor | None,
    eps: Float32,
    rows_per_frame: Int32,
    frame_offset: Int32,
    head_dim: cutlass.Constexpr,
    transpose: cutlass.Constexpr,
    weight_after_round: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    B, L, dim = mX.shape
    _head_transform_kernel(
        mX, mO, mW, mCos, mSin, mM, mPos, eps, rows_per_frame, frame_offset, head_dim, transpose, weight_after_round
    ).launch(grid=(L, B, 1), block=(dim // VEC, 1, 1), smem=128, stream=stream)


@functools.lru_cache(maxsize=None)
def _compile(dim, head_dim, x_dtype, o_dtype, has_weight, has_rope, has_m, transpose, weight_after_round):
    rows = cute.sym_int()
    mX = fake_tensor(x_dtype, (cute.sym_int(), rows, dim))
    mO = fake_tensor(o_dtype, (cute.sym_int(), rows, dim))
    mW = fake_tensor(torch.float32, (dim,)) if has_weight else None
    table = (cute.sym_int(), cute.sym_int(), head_dim // 2)
    mCos = fake_tensor(torch.float32, table) if has_rope else None
    mSin = fake_tensor(torch.float32, table) if has_rope else None
    mPos = fake_tensor(torch.int32, (1,), 1) if has_rope else None
    mM = (
        cute.runtime.make_fake_tensor(
            BFloat16, (cute.sym_int(), cute.sym_int(), 4, 4), stride=(cute.sym_int64(), 16, 4, 1), assumed_align=2
        )
        if has_m
        else None
    )
    return cute.compile(
        _head_transform,
        mX,
        mO,
        mW,
        mCos,
        mSin,
        mM,
        mPos,
        Float32(0.0),
        Int32(1),
        Int32(0),
        head_dim,
        transpose,
        weight_after_round,
        fake_stream(),
        options="--enable-tvm-ffi",
    )


def head_transform(
    x: T,
    out: T,
    head_dim: int,
    weight: T | None = None,
    eps: float = 1e-6,
    cos: T | None = None,
    sin: T | None = None,
    position: T | None = None,
    m: T | None = None,
    rows_per_frame: int = 1,
    frame_offset: int = 0,
    transpose: bool = False,
    weight_after_round: bool = False,
) -> T:
    assert x.ndim == 3 and x.shape == out.shape, (
        f"Expected matching [B, L, C], got {tuple(x.shape)}, {tuple(out.shape)}."
    )
    assert x.shape[2] % (32 * VEC) == 0 and x.shape[2] // VEC <= 1024, f"Unsupported row width {x.shape[2]}."
    if cos is not None:
        assert cos.ndim == 3 and position is not None, "Expected [T, rows_per_frame, P] tables and a frame position."
    if m is not None:
        assert m.dtype == torch.bfloat16 and m.stride()[1:] == (16, 4, 1), "Expected contiguous bf16 [B, F, 4, 4]."
    compiled = _compile(
        x.shape[2],
        head_dim,
        x.dtype,
        out.dtype,
        weight is not None,
        cos is not None,
        m is not None,
        transpose,
        weight_after_round,
    )
    compiled(x, out, weight, cos, sin, m, position, eps, rows_per_frame, frame_offset)
    return out
