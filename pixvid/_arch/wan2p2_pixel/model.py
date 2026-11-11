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
#
# Portions adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1) and Wan2.2
# (https://github.com/Wan-Video/Wan2.2), Copyright 2024-2025 The Alibaba Wan Team Authors, licensed
# under the Apache License, Version 2.0; modified by Roblox.

import dataclasses

import torch

import pixvid
from pixvid._util.kernelized import provider

from .cache import causal_cache, layer_cache
from .camera import apply_projective, window_transforms
from .config import config_wan2p2_pixel
from .lift import lift
from .rope import rope_apply, rope_freqs

T = torch.Tensor


@dataclasses.dataclass(frozen=True)
class causal_state:
    cos: T
    sin: T
    k_cos: T
    k_sin: T
    write: slice
    length: int
    p: T
    p_inv: T
    fresh: bool = True
    positions: T | None = None


def sinusoidal_embedding_1d(dim: int, position: T) -> T:
    half = dim // 2
    position = position.double()
    freqs = torch.pow(10000, -torch.arange(half, dtype=torch.float64, device=position.device).div(half))
    sinusoid = torch.outer(position, freqs)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def modulate(x: T, shift: T, scale: T) -> T:
    x = x.unflatten(1, (scale.shape[1], -1))
    x = (x.float() * (1 + scale) + shift).type_as(x)
    return x.flatten(1, 2)


def frame_causal_attention(q: T, k: T, v: T, num_frames: int, num_splits: int = 1) -> T:
    if num_frames == 1:
        return pixvid.attention(q, k, v, num_splits)
    S = q.shape[1] // num_frames
    L = k.shape[1] - q.shape[1]
    out = []
    for j in range(num_frames):
        end = L + (j + 1) * S
        out.append(pixvid.attention(q[:, j * S : (j + 1) * S], k[:, :end], v[:, :end], num_splits))
    return torch.cat(out, dim=1)


def gate(x: T, y: T, g: T) -> T:
    y = y.unflatten(1, (g.shape[1], -1))
    y = y.float() * g
    return (x.float() + y.flatten(1, 2)).type_as(x)


class mlp(pixvid.module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, activation, compute_dtype: torch.dtype = None):
        super().__init__()

        self.w1 = pixvid.linear(dim_in, dim_hidden, compute_dtype=compute_dtype)
        self.activation = activation
        self.w2 = pixvid.linear(dim_hidden, dim_out, compute_dtype=compute_dtype)

    @pixvid.kernelized
    def forward(self, x: T) -> T:
        x = self.w1(x)
        x = self.activation(x)
        x = self.w2(x)
        return x


class modulation(pixvid.module):
    _compute_dtype = torch.float32

    def __init__(self, count: int, dim: int):
        super().__init__()

        self._count = count
        self.weight = pixvid.parameter(torch.empty(1, count, dim))

    def forward(self, e: T) -> tuple[T, ...]:
        return (self.weight.unsqueeze(1) + e).chunk(self._count, dim=2)


class time_projection(pixvid.module):
    def __init__(self, dim: int, count: int):
        super().__init__()

        self.w = pixvid.linear(dim, dim * count, compute_dtype=torch.float32)

    def forward(self, x: T) -> T:
        x = pixvid.silu(x)
        x = self.w(x)
        return x


class causal_self_attention(pixvid.module):
    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()

        self._num_heads = num_heads
        self._head_dim = dim // num_heads

        self.wq = pixvid.linear(dim, dim)
        self.wk = pixvid.linear(dim, dim)
        self.wv = pixvid.linear(dim, dim)
        self.wo = pixvid.linear(dim, dim)
        self.norm_q = pixvid.rms_norm(dim, eps)
        self.norm_k = pixvid.rms_norm(dim, eps)

    @pixvid.kernelized
    def forward(self, x: T, state: causal_state, cache: layer_cache) -> T:
        B, S, N, D = x.shape[0], x.shape[1], self._num_heads, self._head_dim
        q = self.wq(x)
        q = self.norm_q(q)
        q = q.view(B, S, N, D)
        k = self.wk(x)
        k = self.norm_k(k)
        k = k.view(B, S, N, D)
        v = self.wv(x)
        v = v.view(B, S, N, D)
        q = rope_apply(q, state.cos, state.sin)
        cache.k[:, state.write] = k
        cache.v[:, state.write] = v
        k = rope_apply(cache.k[:, : state.length], state.k_cos, state.k_sin)
        v = cache.v[:, : state.length]
        q = apply_projective(q, state.p.transpose(-1, -2))
        k = apply_projective(k, state.p_inv)
        v = apply_projective(v, state.p_inv)
        x = frame_causal_attention(q, k, v, state.p.shape[1])
        x = apply_projective(x, state.p)
        x = x.flatten(2)
        x = self.wo(x)
        return x


class cross_attention(pixvid.module):
    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()

        self._num_heads = num_heads
        self._head_dim = dim // num_heads

        self.wq = pixvid.linear(dim, dim)
        self.wk = pixvid.linear(dim, dim)
        self.wv = pixvid.linear(dim, dim)
        self.wo = pixvid.linear(dim, dim)
        self.norm_q = pixvid.rms_norm(dim, eps)
        self.norm_k = pixvid.rms_norm(dim, eps)

    def project_context(self, c: T) -> tuple[T, T]:
        B, N, D = c.shape[0], self._num_heads, self._head_dim
        k = self.wk(c)
        k = self.norm_k(k)
        k = k.view(B, -1, N, D)
        v = self.wv(c)
        v = v.view(B, -1, N, D)
        return k, v

    @pixvid.kernelized
    def forward(self, x: T, k: T, v: T) -> T:
        B, N, D = x.shape[0], self._num_heads, self._head_dim
        q = self.wq(x)
        q = self.norm_q(q)
        q = q.view(B, -1, N, D)
        x = pixvid.attention(q, k, v)
        x = x.flatten(2)
        x = self.wo(x)
        return x


class block(pixvid.module):
    def __init__(self, config: config_wan2p2_pixel):
        super().__init__()

        dim = config.dim

        self.self_attn = causal_self_attention(dim, config.num_heads, config.eps)
        self.cross_attn = cross_attention(dim, config.num_heads, config.eps)
        self.mlp_x = mlp(dim, config.dim_mlp, dim, pixvid.gelu_tanh)
        self.modulation_x = modulation(6, dim)
        self.norm_attn_x = pixvid.layer_norm(dim, False, config.eps)
        self.norm_cross_attn_x = pixvid.layer_norm(dim, True, config.eps)
        self.norm_mlp_x = pixvid.layer_norm(dim, False, config.eps)

    @pixvid.kernelized
    def forward(self, x: T, e: T, state: causal_state, cache: layer_cache) -> T:
        (shift_attn_x, scale_attn_x, gate_attn_x, shift_mlp_x, scale_mlp_x, gate_mlp_x) = self.modulation_x(e)
        y = self.norm_attn_x(x)
        y = modulate(y, shift_attn_x, scale_attn_x)
        y = self.self_attn(y, state, cache)
        x = gate(x, y, gate_attn_x)
        y = self.norm_cross_attn_x(x)
        y = self.cross_attn(y, cache.context_k, cache.context_v)
        x = x + y
        y = self.norm_mlp_x(x)
        y = modulate(y, shift_mlp_x, scale_mlp_x)
        y = self.mlp_x(y)
        x = gate(x, y, gate_mlp_x)
        return x


class causal_conv_3d(pixvid.module):
    def __init__(self, dim_in: int, dim_out: int, kernel_size: tuple[int, int, int]):
        super().__init__()

        self._kernel_size = kernel_size
        self._padding = (0, kernel_size[1] // 2, kernel_size[2] // 2)

        self.weight = pixvid.parameter(torch.empty(dim_out, dim_in, *kernel_size))
        self.bias = pixvid.parameter(torch.empty(dim_out))

    @pixvid.kernelized
    def forward(self, x: T, cache: T | None, end: int | None = None) -> tuple[T, T]:
        pad = self._kernel_size[0] - 1
        if cache is None:
            cache = x.new_zeros(x.shape[0], x.shape[1], pad, *x.shape[3:])
        x = torch.cat([cache, x], dim=2)
        n = x.shape[2] if end is None else pad + end
        cache = x[:, :, n - pad : n]
        x = torch.nn.functional.conv3d(x, self.weight, self.bias, padding=self._padding)
        return x, cache


class upsample_2x(pixvid.module):
    def __init__(self, dim: int):
        super().__init__()

        self.weight = pixvid.parameter(torch.empty(dim, dim, 1, 2, 2))
        self.bias = pixvid.parameter(torch.empty(dim))

    @pixvid.kernelized
    def forward(self, x: T) -> T:
        return torch.nn.functional.conv_transpose3d(x, self.weight, self.bias, stride=(1, 2, 2))


class head_dip(pixvid.module):
    def __init__(self, config: config_wan2p2_pixel):
        super().__init__()

        dim = config.dim
        kt = config.head_kernel_t
        channels = (dim, *config.head_channels)

        self.bottleneck = causal_conv_3d(dim, dim, (kt, 1, 1))
        self.up_list = torch.nn.ModuleList([upsample_2x(c) for c in channels[:-1]])
        self.conv_list = torch.nn.ModuleList(
            [causal_conv_3d(c_in, c_out, (kt, 3, 3)) for c_in, c_out in zip(channels[:-1], channels[1:])]
        )
        self.out = causal_conv_3d(channels[-1], 3, (kt, 1, 1))

    def forward(
        self, x: T, e: T, grid: tuple[int, int, int], caches: list[T | None], end: int | None = None
    ) -> tuple[T, list[T]]:
        B = x.shape[0]
        F, H, W = grid
        new_caches = []
        x = x.view(B, F, H * W, -1).float() + e.unsqueeze(2).float()
        x = pixvid.silu(x)
        x = x.view(B, F, H, W, -1).permute(0, 4, 1, 2, 3)
        x = x.to(self.bottleneck.weight.dtype)
        x, cache = self.bottleneck(x, caches[0], end)
        new_caches.append(cache)
        x = pixvid.silu(x)
        for i, (up, conv) in enumerate(zip(self.up_list, self.conv_list)):
            x = up(x)
            x, cache = conv(x, caches[i + 1], end)
            new_caches.append(cache)
            x = pixvid.silu(x)
        x, cache = self.out(x, caches[-1], end)
        new_caches.append(cache)
        x = x.permute(0, 2, 1, 3, 4)
        return x, new_caches


class patch_embedding(pixvid.module):
    def __init__(self, dim: int, patch_size: int):
        super().__init__()

        self._patch_size = patch_size

        self.weight = pixvid.parameter(torch.empty(dim, 3, 1, patch_size, patch_size))
        self.bias = pixvid.parameter(torch.empty(dim))

    @pixvid.kernelized
    def forward(self, x: T) -> T:
        p = self._patch_size
        return torch.nn.functional.conv3d(x, self.weight, self.bias, stride=(1, p, p))


class model_3d_causal_pixel_wan2p2(pixvid.module):
    def __init__(self, config: config_wan2p2_pixel):
        super().__init__()

        dim = config.dim
        self.config = config
        self._head_dim = dim // config.num_heads

        self.lift = lift()
        self.w_x = patch_embedding(dim, config.patch_size)
        self.w_text = mlp(config.dim_text, dim, dim, pixvid.gelu_tanh)
        self.w_time = mlp(config.dim_freq, dim, dim, pixvid.silu, compute_dtype=torch.float32)
        self.w_modulation = time_projection(dim, 6)
        self.block_list = torch.nn.ModuleList([block(config) for _ in range(config.num_layers)])
        self.head = head_dip(config)

    def init_cache(self, context: T, height: int, width: int) -> causal_cache:
        config = self.config
        B = context.shape[0]
        S = (height // config.patch_size) * (width // config.patch_size)
        max_frames = config.local_attn_frames
        c = self.w_text(context)
        layers = []
        for blk in self.block_list:
            context_k, context_v = blk.cross_attn.project_context(c)
            kv_shape = (B, max_frames * S, config.num_heads, self._head_dim)
            k = torch.empty(kv_shape, device=c.device, dtype=c.dtype)
            v = torch.empty(kv_shape, device=c.device, dtype=c.dtype)
            layers.append(layer_cache(k, v, context_k, context_v))
        viewmats = torch.empty(B, max_frames, 4, 4, device=c.device, dtype=torch.float32)
        intrinsics = torch.empty(B, max_frames, 3, 3, device=c.device, dtype=torch.float32)
        head = [None] * (len(self.head.conv_list) + 2)
        return causal_cache(layers, viewmats, intrinsics, S, config.sink_frames, max_frames, head)

    def forward(
        self,
        x: T,
        t: T,
        viewmats: T,
        intrinsics: T,
        cache: causal_cache,
        frame_start: int,
        head_end: int | None = None,
    ) -> T:
        assert x.ndim == 5, f"Expected x.ndim == 5 [B, F, 3, H, W], but got {x.ndim=}."
        assert t.shape == x.shape[:2], f"Expected t.shape == {tuple(x.shape[:2])}, but got {tuple(t.shape)}."
        assert viewmats.shape == (*x.shape[:2], 4, 4), f"Expected viewmats [B, F, 4, 4], got {tuple(viewmats.shape)}."
        assert intrinsics.shape == (*x.shape[:2], 3, 3), (
            f"Expected intrinsics [B, F, 3, 3], got {tuple(intrinsics.shape)}."
        )

        config = self.config
        B, F = x.shape[:2]

        sigma = t.float() / 1000
        k, tau = self.lift.time_map(sigma)
        h = x * k.view(B, F, 1, 1, 1).to(x.dtype)
        h = h.permute(0, 2, 1, 3, 4)
        h = self.w_x(h)
        grid = tuple(h.shape[2:])
        h = h.flatten(2).transpose(1, 2)

        e = sinusoidal_embedding_1d(config.dim_freq, (tau * 1000).flatten()).float()
        e = self.w_time(e)
        e0 = self.w_modulation(e)
        e0 = e0.unflatten(1, (6, config.dim)).unflatten(0, (B, F))
        e = e.unflatten(0, (B, F))

        state = self._causal_state(viewmats, intrinsics, cache, frame_start, grid, h.dtype)
        for blk, layer in zip(self.block_list, cache.layers):
            h = blk(h, e0, state, layer)

        x0, cache.head_next = self.head(h, e, grid, cache.head, head_end)
        v = (x.float() - x0.float()) / sigma.view(B, F, 1, 1, 1).clamp_min(config.sigma_min)
        return v

    @pixvid.kernelized
    def _causal_state(
        self,
        viewmats: T,
        intrinsics: T,
        cache: causal_cache,
        frame_start: int,
        grid: tuple[int, int, int],
        dtype: torch.dtype,
    ) -> causal_state:
        F, H, W = grid
        S = H * W
        device = viewmats.device
        fresh = frame_start + F > cache.end
        offset = cache.update(frame_start, F)
        p, p_inv = window_transforms(cache, viewmats, intrinsics, offset, dtype)
        cos, sin = rope_freqs(self._head_dim, offset, F, H, W, device)
        k_cos, k_sin = rope_freqs(self._head_dim, 0, cache.length, H, W, device)
        return causal_state(
            cos=cos,
            sin=sin,
            k_cos=k_cos,
            k_sin=k_sin,
            write=slice(offset * S, (offset + F) * S),
            length=cache.length * S,
            p=p,
            p_inv=p_inv,
            fresh=fresh,
        )


# The kernel implementations import the optional kernel libraries, so they load the first time kernels are used.
provider(f"{__package__}._kernelized")
