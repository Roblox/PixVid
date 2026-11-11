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

import math

import torch

import pixvid

from .config import config_umt5

T = torch.Tensor


def relative_position_bucket(position: T, num_buckets: int, max_distance: int) -> T:
    num_buckets = num_buckets // 2
    bucket = (position > 0).long() * num_buckets
    position = position.abs()
    max_exact = num_buckets // 2
    large = (
        max_exact
        + (
            torch.log(position.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
        ).long()
    )
    large = large.clamp_max(num_buckets - 1)
    return bucket + torch.where(position < max_exact, position, large)


def gelu_tanh(x: T) -> T:
    cube = x.float().pow(3)
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * cube)))


class rms_norm(pixvid.module):
    def __init__(self, dim: int, eps: float):
        super().__init__()

        self._eps = eps

        self.weight = pixvid.parameter(torch.empty(dim))

    def forward(self, x: T) -> T:
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self._eps)
        return self.weight * x.type_as(self.weight)


class attention(pixvid.module):
    def __init__(self, config: config_umt5):
        super().__init__()

        self._num_heads = config.num_heads
        self._head_dim = config.dim // config.num_heads
        self._num_buckets = config.num_buckets
        self._max_distance = config.max_distance

        self.wq = pixvid.linear(config.dim, config.dim, False)
        self.wk = pixvid.linear(config.dim, config.dim, False)
        self.wv = pixvid.linear(config.dim, config.dim, False)
        self.wo = pixvid.linear(config.dim, config.dim, False)
        self.relative_attention_bias = torch.nn.Embedding(config.num_buckets, config.num_heads)

    def _bias(self, S: int, device: torch.device) -> T:
        position = torch.arange(S, device=device)
        bucket = relative_position_bucket(position[None, :] - position[:, None], self._num_buckets, self._max_distance)
        return self.relative_attention_bias(bucket).permute(2, 0, 1).unsqueeze(0)

    def forward(self, x: T, mask: T) -> T:
        B, S, N, D = x.shape[0], x.shape[1], self._num_heads, self._head_dim
        q = self.wq(x).view(B, S, N, D)
        k = self.wk(x).view(B, S, N, D)
        v = self.wv(x).view(B, S, N, D)
        bias = self._bias(S, x.device).expand(B, -1, -1, -1)
        bias = bias.masked_fill(mask.view(B, 1, 1, S) == 0, torch.finfo(x.dtype).min)
        w = torch.einsum("binc,bjnc->bnij", q, k) + bias
        w = torch.softmax(w.float(), dim=-1).type_as(w)
        x = torch.einsum("bnij,bjnc->binc", w, v)
        x = x.flatten(2)
        x = self.wo(x)
        return x


class mlp(pixvid.module):
    def __init__(self, config: config_umt5):
        super().__init__()

        self.w_gate = pixvid.linear(config.dim, config.dim_mlp, False)
        self.w_in = pixvid.linear(config.dim, config.dim_mlp, False)
        self.wo = pixvid.linear(config.dim_mlp, config.dim, False)

    def forward(self, x: T) -> T:
        y = self.w_in(x)
        y = (y * gelu_tanh(self.w_gate(x))).type_as(y)
        y = self.wo(y)
        return y


class block(pixvid.module):
    def __init__(self, config: config_umt5):
        super().__init__()

        self.norm_attn = rms_norm(config.dim, config.eps)
        self.attn = attention(config)
        self.norm_mlp = rms_norm(config.dim, config.eps)
        self.mlp = mlp(config)

    def forward(self, x: T, mask: T) -> T:
        x = x + self.attn(self.norm_attn(x), mask)
        x = x + self.mlp(self.norm_mlp(x))
        return x


class umt5_encoder(pixvid.module):
    def __init__(self, config: config_umt5):
        super().__init__()

        self.config = config

        self.embedding = torch.nn.Embedding(config.vocab_size, config.dim)
        self.block_list = torch.nn.ModuleList([block(config) for _ in range(config.num_layers)])
        self.norm_out = rms_norm(config.dim, config.eps)

    def forward(self, ids: T, mask: T) -> T:
        x = self.embedding(ids)
        for blk in self.block_list:
            x = blk(x, mask)
        x = self.norm_out(x)
        return x.masked_fill(mask.unsqueeze(-1) == 0, 0.0)
