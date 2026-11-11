# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch


class graph_cache:
    def __init__(self, enabled: bool, generator: torch.Generator | None = None):
        self.enabled = enabled
        self.generator = generator
        self.graphs = {}

    def __call__(self, name: str, fn: Callable, *inputs: torch.Tensor):
        if not self.enabled:
            return fn(*inputs)
        if name not in self.graphs:
            static = [t.clone() for t in inputs]
            graph = torch.cuda.CUDAGraph()
            if self.generator is not None:
                graph.register_generator_state(self.generator)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                out = fn(*static)
            self.graphs[name] = graph, static, out
        graph, static, out = self.graphs[name]
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        return out
