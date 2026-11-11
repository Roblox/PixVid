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
def _residual_norm_kernel(
    mX: cute.Tensor,
    mY: cute.Tensor | None,
    mXOut: cute.Tensor | None,
    mOut: cute.Tensor | None,
    mNormW: cute.Tensor | None,
    mNormB: cute.Tensor | None,
    mModW: cute.Tensor | None,
    mModE: cute.Tensor | None,
    eps: Float32,
    rows_per_frame: Int32,
    gate: cutlass.Constexpr,
    shift: cutlass.Constexpr,
    scale: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    row, b, _ = cute.arch.block_idx()
    dim = const_expr(mX.shape[2])
    num_warps = const_expr(dim // VEC // 32)
    f = row // rows_per_frame

    def modulation(index):
        w = load_row(mModW[index, None], tidx)
        e = load_row(mModE[b, f, index, None], tidx)
        return [w[i] + e[i] for i in range(VEC)]

    x = load_row(mX[b, row, None], tidx)
    if const_expr(mY is not None):
        y = load_row(mY[b, row, None], tidx)
        if const_expr(gate >= 0):
            g = modulation(gate)
            y = [y[i] * g[i] for i in range(VEC)]
        x = [x[i] + y[i] for i in range(VEC)]
        if const_expr(mXOut.element_type == BFloat16):
            x = [round_bf16(x[i]) for i in range(VEC)]
        store_row(mXOut[b, row, None], tidx, x)

    if const_expr(mOut is not None):
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(num_warps), byte_alignment=16)
        s = Float32(0.0)
        for i in cutlass.range_constexpr(VEC):
            s += x[i]
        mean = block_sum(s, red, num_warps) / Float32(dim)
        d = [x[i] - mean for i in range(VEC)]
        s = Float32(0.0)
        for i in cutlass.range_constexpr(VEC):
            s += d[i] * d[i]
        rstd = cute.math.rsqrt(block_sum(s, red, num_warps) / Float32(dim) + eps)
        y = [d[i] * rstd for i in range(VEC)]
        if const_expr(mNormW is not None):
            w = load_row(mNormW, tidx)
            bias = load_row(mNormB, tidx)
            y = [y[i] * w[i] + bias[i] for i in range(VEC)]
        residual = mXOut if const_expr(mY is not None) else mX
        if const_expr(residual.element_type == BFloat16):
            y = [round_bf16(y[i]) for i in range(VEC)]
        if const_expr(shift >= 0):
            sh, sc = modulation(shift), modulation(scale)
            y = [y[i] * (Float32(1.0) + sc[i]) + sh[i] for i in range(VEC)]
        store_row(mOut[b, row, None], tidx, y)


@cute.jit
def _residual_norm(
    mX: cute.Tensor,
    mY: cute.Tensor | None,
    mXOut: cute.Tensor | None,
    mOut: cute.Tensor | None,
    mNormW: cute.Tensor | None,
    mNormB: cute.Tensor | None,
    mModW: cute.Tensor | None,
    mModE: cute.Tensor | None,
    eps: Float32,
    rows_per_frame: Int32,
    gate: cutlass.Constexpr,
    shift: cutlass.Constexpr,
    scale: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    B, L, dim = mX.shape
    _residual_norm_kernel(
        mX, mY, mXOut, mOut, mNormW, mNormB, mModW, mModE, eps, rows_per_frame, gate, shift, scale
    ).launch(grid=(L, B, 1), block=(dim // VEC, 1, 1), smem=128, stream=stream)


@functools.lru_cache(maxsize=None)
def _compile(dim, x_dtype, y_dtype, residual_dtype, has_norm, affine, has_mod, gate, shift, scale):
    B, L = cute.sym_int(), cute.sym_int()
    mod_count = cute.sym_int()

    def row(dtype):
        return fake_tensor(dtype, (B, L, dim)) if dtype is not None else None

    return cute.compile(
        _residual_norm,
        row(x_dtype),
        row(y_dtype),
        row(residual_dtype if y_dtype is not None else None),
        row(torch.bfloat16 if has_norm else None),
        fake_tensor(torch.float32, (dim,)) if affine else None,
        fake_tensor(torch.float32, (dim,)) if affine else None,
        fake_tensor(torch.float32, (mod_count, dim)) if has_mod else None,
        fake_tensor(torch.float32, (B, cute.sym_int(), mod_count, dim)) if has_mod else None,
        Float32(0.0),
        Int32(1),
        gate,
        shift,
        scale,
        fake_stream(),
        options="--enable-tvm-ffi",
    )


def residual_norm(
    x: T,
    y: T | None = None,
    norm: bool = True,
    norm_weight: T | None = None,
    norm_bias: T | None = None,
    eps: float = 1e-6,
    modulation: tuple[T, T] | None = None,
    gate: int = -1,
    shift: int = -1,
    scale: int = -1,
    rows_per_frame: int = 1,
    residual_dtype: torch.dtype | None = None,
) -> tuple[T | None, T | None]:
    assert x.ndim == 3 and x.shape[2] % (32 * VEC) == 0, f"Unsupported shape {tuple(x.shape)}."
    residual_dtype = x.dtype if residual_dtype is None else residual_dtype
    x_out = torch.empty_like(x, dtype=residual_dtype) if y is not None else None
    out = torch.empty_like(x, dtype=torch.bfloat16) if norm else None
    mod_w, mod_e = modulation if modulation is not None else (None, None)
    compiled = _compile(
        x.shape[2],
        x.dtype,
        y.dtype if y is not None else None,
        residual_dtype,
        norm,
        norm_weight is not None,
        modulation is not None,
        gate,
        shift,
        scale,
    )
    compiled(x, y, x_out, out, norm_weight, norm_bias, mod_w, mod_e, eps, rows_per_frame)
    return x_out, out
