# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os

import torch


class converter:
    """Renames and drops the keys of a state dict, for loading checkpoints that use other key names."""

    def __init__(self) -> None:
        self._renames: list[tuple[str, str]] = []
        self._drops: list[str] = []

    def rename(self, old: str, new: str) -> "converter":
        self._renames.append((old, new))
        return self

    def drop(self, prefix: str) -> "converter":
        self._drops.append(prefix)
        return self

    def forward(self, state_dict: dict) -> dict:
        state_dict = {k: v for k, v in state_dict.items() if not any(_matches(k, p) for p in self._drops)}
        return _rename(state_dict, self._renames)


def _matches(key: str, prefix: str) -> bool:
    return key == prefix or key.startswith(prefix + ".")


def _rename(state_dict: dict, rules: list[tuple[str, str]]) -> dict:
    result = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in rules:
            if _matches(key, old):
                new_key = new + key[len(old) :]
                break
        result[new_key] = value
    return result


INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


def load_state_dict(path: str) -> dict:
    """Load a state dict from release weights.

    ``path`` is one of:

    - a ``.safetensors`` file;
    - a folder with ``model.safetensors.index.json`` and the shards it lists (Hugging Face sharded format);
    - a folder with a single ``model.safetensors``;
    - a ``.pth`` or ``.pt`` file of plain tensors (only the Wan text encoder is distributed this way).

    The tensors are loaded on the CPU.
    """
    path = os.fspath(path)
    if os.path.isdir(path):
        index = os.path.join(path, INDEX_NAME)
        if os.path.isfile(index):
            return _load_sharded(path, index)
        single = os.path.join(path, SINGLE_NAME)
        if os.path.isfile(single):
            return _load_file(single)
        raise FileNotFoundError(f"{path} has neither {INDEX_NAME} nor {SINGLE_NAME}.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No weights at {path}.")
    return _load_file(path)


def _load_file(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_sharded(folder: str, index: str) -> dict:
    from safetensors.torch import load_file

    with open(index) as f:
        weight_map = json.load(f)["weight_map"]
    state_dict = {}
    for shard in sorted(set(weight_map.values())):
        tensors = load_file(os.path.join(folder, shard))
        for key, tensor in tensors.items():
            if weight_map.get(key) != shard:
                raise ValueError(f"{shard} holds {key!r}, which {INDEX_NAME} does not map to it.")
            state_dict[key] = tensor
    missing = set(weight_map) - set(state_dict)
    if missing:
        raise ValueError(f"{INDEX_NAME} lists keys that its shards do not hold: {sorted(missing)[:5]}")
    return state_dict
