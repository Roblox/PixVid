# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib


def lazy_module(name: str, module_dict: dict, attrs: dict[str, tuple[str, ...]]) -> None:
    reverse = {n: submod for submod, names in attrs.items() for n in names}

    def __getattr__(attr: str):
        if attr not in reverse:
            raise AttributeError(f"module {name!r} has no attribute {attr!r}")
        val = getattr(importlib.import_module(reverse[attr], name), attr)
        module_dict[attr] = val
        return val

    def __dir__():
        return sorted(set(module_dict) | set(reverse))

    module_dict["__getattr__"] = __getattr__
    module_dict["__dir__"] = __dir__
