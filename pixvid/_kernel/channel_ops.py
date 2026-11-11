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
from cutlass import Float32, Int32, const_expr

from ._common import VEC, fake_stream, fake_tensor, load_row, round_bf16, store_row

T = torch.Tensor

_THREADS = 256


def _rows_per_block(dim: int) -> int:
    return max(1, _THREADS // (dim // VEC))


@cute.jit
def _row_sum(v: Float32, red: cute.Tensor, warps_per_row: cutlass.Constexpr) -> Float32:
    tidx, tidy, _ = cute.arch.thread_idx()
    v = cute.arch.warp_reduction_sum(v)
    total = v
    if const_expr(warps_per_row > 1):
        cute.arch.barrier()
        if tidx % 32 == 0:
            red[tidy, tidx // 32] = v
        cute.arch.barrier()
        total = Float32(0.0)
        for w in cutlass.range_constexpr(warps_per_row):
            total += red[tidy, w]
    return total


@cute.kernel
def _channel_norm_kernel(
    mX: cute.Tensor,
    mB: cute.Tensor | None,
    mO: cute.Tensor,
    mW: cute.Tensor,
    scale: Float32,
    silu: cutlass.Constexpr,
    rows_per_block: cutlass.Constexpr,
):
    tidx, tidy, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    rows, dim = mX.shape
    warps_per_row = const_expr(max(1, dim // VEC // 32))
    row = cutlass.min(bidx * rows_per_block + tidy, rows - 1)

    x = load_row(mX[row, None], tidx)
    if const_expr(mB is not None):
        b = load_row(mB, tidx)
        x = [round_bf16(x[i] + b[i]) for i in range(VEC)]
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=16)
    ss = Float32(0.0)
    for i in cutlass.range_constexpr(VEC):
        ss += x[i] * x[i]
    norm = cute.math.sqrt(_row_sum(ss, red, warps_per_row))
    inv = scale / cute.arch.fmax(norm, Float32(1e-12))
    w = load_row(mW, tidx)
    y = [x[i] * inv * w[i] for i in range(VEC)]
    if const_expr(silu):
        y = [y[i] / (Float32(1.0) + cute.math.exp(-y[i])) for i in range(VEC)]
    store_row(mO[row, None], tidx, y)


@cute.jit
def _channel_norm(
    mX: cute.Tensor,
    mB: cute.Tensor | None,
    mO: cute.Tensor,
    mW: cute.Tensor,
    scale: Float32,
    silu: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    rows, dim = mX.shape
    rpb = const_expr(_rows_per_block(dim))
    _channel_norm_kernel(mX, mB, mO, mW, scale, silu, rpb).launch(
        grid=(cute.ceil_div(rows, rpb), 1, 1), block=(dim // VEC, rpb, 1), smem=1024, stream=stream
    )


@cute.kernel
def _channel_add_kernel(
    mX: cute.Tensor,
    mB: cute.Tensor,
    mR: cute.Tensor | None,
    mD: cute.Tensor | None,
    mO: cute.Tensor,
    height: Int32,
    width: Int32,
    ft: cutlass.Constexpr,
    fs: cutlass.Constexpr,
    rep: cutlass.Constexpr,
    rows_per_block: cutlass.Constexpr,
):
    tidx, tidy, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    rows, dim = mX.shape
    row = cutlass.min(bidx * rows_per_block + tidy, rows - 1)

    x = load_row(mX[row, None], tidx)
    b = load_row(mB, tidx)
    x = [round_bf16(x[i] + b[i]) for i in range(VEC)]
    if const_expr(mR is not None):
        r = load_row(mR[row, None], tidx)
        x = [x[i] + r[i] for i in range(VEC)]
    if const_expr(mD is not None):
        w2 = row % (width * fs)
        h2 = row // (width * fs) % (height * fs)
        n2 = row // (width * fs * height * fs)
        src = ((n2 // ft) * height + h2 // fs) * width + w2 // fs
        sub = (n2 % ft * fs + h2 % fs) * fs + w2 % fs
        for i in cutlass.range_constexpr(VEC):
            c = tidx * VEC + i
            x[i] = x[i] + Float32(mD[src, (c * (ft * fs * fs) + sub) // rep])
    store_row(mO[row, None], tidx, x)


@cute.jit
def _channel_add(
    mX: cute.Tensor,
    mB: cute.Tensor,
    mR: cute.Tensor | None,
    mD: cute.Tensor | None,
    mO: cute.Tensor,
    height: Int32,
    width: Int32,
    ft: cutlass.Constexpr,
    fs: cutlass.Constexpr,
    rep: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    rows, dim = mX.shape
    rpb = const_expr(_rows_per_block(dim))
    _channel_add_kernel(mX, mB, mR, mD, mO, height, width, ft, fs, rep, rpb).launch(
        grid=(cute.ceil_div(rows, rpb), 1, 1), block=(dim // VEC, rpb, 1), stream=stream
    )


@functools.lru_cache(maxsize=None)
def _compile_norm(dim, x_dtype, bias_dtype, silu):
    rows = cute.sym_int()
    return cute.compile(
        _channel_norm,
        fake_tensor(x_dtype, (rows, dim)),
        fake_tensor(bias_dtype, (dim,)) if bias_dtype is not None else None,
        fake_tensor(torch.bfloat16, (rows, dim)),
        fake_tensor(torch.float32, (dim,)),
        Float32(1.0),
        silu,
        fake_stream(),
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=None)
def _compile_add(dim, bias_dtype, has_residual, dup_dim, ft, fs, rep):
    rows = cute.sym_int()
    return cute.compile(
        _channel_add,
        fake_tensor(torch.bfloat16, (rows, dim)),
        fake_tensor(bias_dtype, (dim,)),
        fake_tensor(torch.bfloat16, (rows, dim)) if has_residual else None,
        fake_tensor(torch.bfloat16, (cute.sym_int(), dup_dim)) if dup_dim else None,
        fake_tensor(torch.bfloat16, (rows, dim)),
        Int32(1),
        Int32(1),
        ft,
        fs,
        rep,
        fake_stream(),
        options="--enable-tvm-ffi",
    )


def _rows(x: T) -> T:
    return x.permute(0, 2, 3, 4, 1).view(-1, x.shape[1])


def _check(x: T) -> None:
    C = x.shape[1]
    assert x.is_contiguous(memory_format=torch.channels_last_3d), "Expected channels-last [B, C, N, H, W]."
    assert C % (32 * VEC) == 0 and C // VEC <= 1024, f"Unsupported channel count {C}."


def channel_norm(x: T, weight: T, bias: T | None = None, silu: bool = True) -> T:
    _check(x)
    C = x.shape[1]
    out = torch.empty_like(x, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    _compile_norm(C, x.dtype, bias.dtype if bias is not None else None, silu)(
        _rows(x), bias, _rows(out), weight, C**0.5
    )
    return out


def channel_add(x: T, bias: T, residual: T | None = None, dup: tuple[T, int, int] | None = None) -> T:
    _check(x)
    B, C, N, H, W = x.shape
    out = torch.empty_like(x, memory_format=torch.channels_last_3d)
    if dup is None:
        _compile_add(C, bias.dtype, residual is not None, 0, 1, 1, 1)(
            _rows(x), bias, _rows(residual) if residual is not None else None, None, _rows(out), H, W
        )
        return out
    d, ft, fs = dup
    assert B == 1 and d.is_contiguous(memory_format=torch.channels_last_3d), "Expected channels-last shortcut."
    assert d.shape[2:] == (N // ft, H // fs, W // fs), f"Shortcut shape {tuple(d.shape)} mismatches {tuple(x.shape)}."
    rep = C * ft * fs * fs // d.shape[1]
    _compile_add(C, bias.dtype, residual is not None, d.shape[1], ft, fs, rep)(
        _rows(x), bias, _rows(residual) if residual is not None else None, _rows(d), _rows(out), H // fs, W // fs
    )
    return out
