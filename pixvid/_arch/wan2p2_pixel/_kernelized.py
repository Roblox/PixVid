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

import torch

import pixvid
from pixvid._kernel.gemm import linear
from pixvid._kernel.head_transform import head_transform
from pixvid._kernel.residual_norm import residual_norm

from .cache import causal_cache, layer_cache
from .camera import window_transforms
from .model import (
    block,
    causal_conv_3d,
    causal_self_attention,
    causal_state,
    cross_attention,
    frame_causal_attention,
    mlp,
    model_3d_causal_pixel_wan2p2,
    patch_embedding,
    upsample_2x,
)
from .rope import rope_freqs

T = torch.Tensor


@functools.cache
def _rope_table(head_dim: int, frames: int, height: int, width: int, device: torch.device) -> tuple[T, T, T]:
    cos, sin = rope_freqs(head_dim, 0, frames, height, width, device)
    shape = (frames, height * width, head_dim // 2)
    positions = torch.arange(frames, dtype=torch.int32, device=device)
    return cos.view(shape), sin.view(shape), positions


@model_3d_causal_pixel_wan2p2._causal_state.register
def _(
    self: model_3d_causal_pixel_wan2p2,
    viewmats: T,
    intrinsics: T,
    cache: causal_cache,
    frame_start: int,
    grid: tuple[int, int, int],
    dtype: torch.dtype,
) -> causal_state:
    F, H, W = grid
    S = H * W
    fresh = frame_start + F > cache.end
    offset = cache.update(frame_start, F)
    p, p_inv = window_transforms(cache, viewmats, intrinsics, offset, dtype)
    cos, sin, positions = _rope_table(self._head_dim, cache.max_frames, H, W, viewmats.device)
    return causal_state(
        cos=cos,
        sin=sin,
        k_cos=None,
        k_sin=None,
        write=slice(offset * S, (offset + F) * S),
        length=cache.length * S,
        p=p,
        p_inv=p_inv,
        fresh=fresh,
        positions=positions,
    )


@functools.cache
def _qkv(attn: causal_self_attention) -> tuple[T, T]:
    layers = attn.wq, attn.wk, attn.wv
    return torch.cat([layer.weight for layer in layers]), torch.cat([layer.bias for layer in layers])


@causal_self_attention.forward.register
def _(self: causal_self_attention, x: T, state: causal_state, cache: layer_cache) -> T:
    B, S, N, D = x.shape[0], x.shape[1], self._num_heads, self._head_dim
    hw = S // state.p.shape[1]
    start, stop, length = state.write.start, state.write.stop, state.length
    eps = self.norm_q._eps
    if cache.k_rot is None:
        cache.k_rot = torch.empty_like(cache.k)
        cache.v_rot = torch.empty_like(cache.v)

    q, k, v = torch.nn.functional.linear(x, *_qkv(self)).split(N * D, dim=-1)
    q_rope = state.cos, state.sin, state.positions[start // hw : start // hw + 1]
    q = head_transform(q, x.new_empty(B, S, N * D), D, self.norm_q.weight, eps, *q_rope, state.p, hw, transpose=True)
    head_transform(k, cache.k[:, start:stop].flatten(2), D, self.norm_k.weight, eps)
    cache.v[:, start:stop].flatten(2).copy_(v)
    first = 0 if state.fresh else start
    k_rope = state.cos, state.sin, state.positions[first // hw : first // hw + 1]
    rows = slice(first, length)
    p_inv = state.p_inv[:, first // hw :]
    head_transform(cache.k[:, rows].flatten(2), cache.k_rot[:, rows].flatten(2), D, None, eps, *k_rope, p_inv, hw)
    head_transform(cache.v[:, rows].flatten(2), cache.v_rot[:, rows].flatten(2), D, m=p_inv, rows_per_frame=hw)

    F = state.p.shape[1]
    y = frame_causal_attention(q.view(B, S, N, D), cache.k_rot[:, :length], cache.v_rot[:, :length], F, 0)
    y = y.flatten(2)
    y = head_transform(y, torch.empty_like(y), D, m=state.p, rows_per_frame=hw)
    return self.wo(y)


@cross_attention.forward.register
def _(self: cross_attention, x: T, k: T, v: T) -> T:
    B, N, D = x.shape[0], self._num_heads, self._head_dim
    q = self.wq(x)
    q = head_transform(q, torch.empty_like(q), D, self.norm_q.weight, self.norm_q._eps)
    y = pixvid.attention(q.view(B, -1, N, D), k, v)
    return self.wo(y.flatten(2))


@mlp.forward.register
def _(self: mlp, x: T) -> T:
    if self.activation is not pixvid.gelu_tanh or self.w1.weight.dtype != torch.bfloat16:
        return mlp.forward._fn(self, x)
    return self.w2(linear(x.to(torch.bfloat16), self.w1.weight, self.w1.bias, "gelu_tanh_approx"))


_CHANNELS_LAST = torch.channels_last_3d


@functools.cache
def _channels_last_weight(weight: torch.nn.Parameter) -> T:
    return weight.detach().contiguous(memory_format=_CHANNELS_LAST)


@functools.cache
def _padded_conv(conv: causal_conv_3d) -> tuple[T, T]:
    weight, bias = conv.weight.detach(), conv.bias.detach()
    pad = -weight.shape[0] % 8
    weight = torch.cat([weight, weight.new_zeros(pad, *weight.shape[1:])])
    bias = torch.cat([bias, bias.new_zeros(pad)])
    return weight.contiguous(memory_format=_CHANNELS_LAST), bias


@causal_conv_3d.forward.register
def _(self: causal_conv_3d, x: T, cache: T | None, end: int | None = None) -> tuple[T, T]:
    x = x.contiguous(memory_format=_CHANNELS_LAST)
    pad = self._kernel_size[0] - 1
    if cache is None:
        cache = x.new_zeros(x.shape[0], x.shape[1], pad, *x.shape[3:]).contiguous(memory_format=_CHANNELS_LAST)
    x = torch.cat([cache, x], dim=2)
    n = x.shape[2] if end is None else pad + end
    cache = x[:, :, n - pad : n]
    dim_out = self.weight.shape[0]
    if dim_out % 8:
        weight, bias = _padded_conv(self)
        return torch.nn.functional.conv3d(x, weight, bias, padding=self._padding)[:, :dim_out], cache
    weight = _channels_last_weight(self.weight)
    return torch.nn.functional.conv3d(x, weight, self.bias, padding=self._padding), cache


@patch_embedding.forward.register
def _(self: patch_embedding, x: T) -> T:
    if self.weight.dtype != torch.bfloat16:
        return patch_embedding.forward._fn(self, x)
    B, C, F, H, W = x.shape
    p = self._patch_size
    patches = x.reshape(B, C, F, H // p, p, W // p, p).permute(0, 2, 3, 5, 1, 4, 6).reshape(-1, C * p * p)
    y = linear(patches.to(torch.bfloat16), self.weight.view(self.weight.shape[0], -1), self.bias)
    return y.view(B, F, H // p, W // p, -1).permute(0, 4, 1, 2, 3)


@upsample_2x.forward.register
def _(self: upsample_2x, x: T) -> T:
    x = x.contiguous(memory_format=_CHANNELS_LAST)
    weight = _channels_last_weight(self.weight)
    return torch.nn.functional.conv_transpose3d(x, weight, self.bias, stride=(1, 2, 2))


@block.forward.register
def _(self: block, x: T, e: T, state: causal_state, cache: layer_cache) -> T:
    modulation = self.modulation_x.weight[0], e
    hw = x.shape[1] // e.shape[1]
    eps = self.norm_attn_x._eps
    _, y = residual_norm(x, eps=eps, modulation=modulation, shift=0, scale=1, rows_per_frame=hw)
    y = self.self_attn(y, state, cache)
    norm = self.norm_cross_attn_x
    x, y = residual_norm(x, y, True, norm.weight, norm.bias, eps, modulation, gate=2, rows_per_frame=hw)
    y = self.cross_attn(y, cache.context_k, cache.context_v)
    x, y = residual_norm(x, y, eps=eps, modulation=modulation, shift=3, scale=4, rows_per_frame=hw)
    y = self.mlp_x(y)
    x, _ = residual_norm(x, y, False, modulation=modulation, gate=5, rows_per_frame=hw)
    return x
