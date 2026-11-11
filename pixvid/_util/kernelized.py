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

"""The switch for the optional fast kernels.

PixVid has two paths. The plain path uses PyTorch operators everywhere, including ``scaled_dot_product_attention``,
and runs on any CUDA GPU (and on CPU for small models). The kernel path uses custom CuTe DSL / quack kernels (fused
GEMM, norm and rotary kernels), CUDA graphs and FlashAttention 4 (``flash_attn.cute``). It needs a Blackwell GPU
(compute capability 10 or newer) and the ``kernels`` extra.

``use_kernels(True | False | None)``
    ``True`` forces the kernel path and raises an error when this GPU or this install cannot run it. ``False`` forces
    the plain path. ``None`` (the default) is automatic: the kernel path when the GPU is compute capability 10 or newer
    and the extra's libraries import, the plain path otherwise. The environment variable ``PIXVID_KERNELS`` (``1``,
    ``0`` or ``auto``) sets the starting value.

Nothing from the kernel libraries is imported until it is needed, so the package imports and runs with PyTorch alone.
"""

import contextlib
import functools
import importlib
import importlib.util
import os
import warnings

import torch


def _parse(name: str) -> bool | None:
    value = os.environ.get(name, "auto").strip().lower()
    if value in ("", "auto"):
        return None
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 1, 0 or auto, got {value!r}.")


_state = {"kernels": _parse("PIXVID_KERNELS")}

# Import names of the libraries in the `kernels` extra: the kernel library, its dependency, and FlashAttention 4.
KERNEL_PACKAGES = ("cutlass", "quack", "flash_attn.cute")
MIN_COMPUTE_CAPABILITY = 10

# Modules that register kernel implementations. They import the kernel libraries, so they load on first use.
_pending: list[str] = []


def provider(module: str) -> None:
    """Register a module that holds kernel implementations; it is imported the first time kernels are used."""
    _pending.append(module)


def _find(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except ImportError:  # the parent package of a dotted name is missing
        return False


def _load_providers() -> None:
    while _pending:
        importlib.import_module(_pending.pop(0))


def _install_hint() -> str:
    return (
        "Install the extra with `pip install --pre 'pixvid[kernels]'` (PyTorch 2.12 or newer with CUDA 13, "
        "Python 3.11 or newer), or use the plain path with pixvid.use_kernels(False) or PIXVID_KERNELS=0."
    )


def _gpu_problem() -> str | None:
    """Why the current GPU cannot run the kernel path, or None when it can."""
    if not torch.cuda.is_available():
        return "there is no CUDA GPU"
    major, minor = torch.cuda.get_device_capability()
    if major < MIN_COMPUTE_CAPABILITY:
        return (
            f"the GPU {torch.cuda.get_device_name()} has compute capability {major}.{minor}, "
            f"and the kernels need {MIN_COMPUTE_CAPABILITY}.0 or newer (Blackwell, for example B200)"
        )
    return None


_verified = False  # set once the requirements held, so forced-on kernels do not re-check on every call


def _require_kernels() -> None:
    """Raise a clear error when the kernel path cannot run here."""
    global _verified
    if _verified:
        return
    problem = _gpu_problem()
    if problem is not None:
        raise RuntimeError(f"The kernels were requested but {problem}. Use the plain path: pixvid.use_kernels(False).")
    missing = [p for p in KERNEL_PACKAGES if not _find(p)]
    if missing:
        raise ImportError(f"The kernels were requested but {', '.join(missing)} is not installed. {_install_hint()}")
    _verified = True


@functools.cache
def kernels_available() -> bool:
    """Whether the kernel path can run: a GPU with compute capability 10 or newer and the extra's libraries."""
    if _gpu_problem() is not None:
        return False
    for package in KERNEL_PACKAGES:
        try:
            importlib.import_module(package)
        except Exception as error:
            warnings.warn(
                f"This is a Blackwell GPU, but the kernels are off because importing {package} failed "
                f"({type(error).__name__}: {error}). PixVid runs with PyTorch operators instead. "
                "To get the kernels, install pixvid[kernels]; to silence this, set PIXVID_KERNELS=0.",
                stacklevel=2,
            )
            return False
    return True


def kernels_enabled() -> bool:
    """Whether the kernel path (kernels, CUDA graphs and FlashAttention 4) is in use right now."""
    setting = _state["kernels"]
    if setting is None:
        return kernels_available()
    if setting:
        _require_kernels()
    return setting


@contextlib.contextmanager
def _switch(enabled: bool | None):
    previous = _state["kernels"]
    _state["kernels"] = enabled
    try:
        yield
    finally:
        _state["kernels"] = previous


def use_kernels(enabled: bool | None = True):
    """Context manager that turns the kernel path on, off, or back to automatic (``None``).

    ``use_kernels(True)`` raises ``RuntimeError`` when the GPU is below compute capability 10 and ``ImportError`` when
    the ``kernels`` extra is not installed.
    """
    if enabled:
        _require_kernels()
    return _switch(enabled)


class kernelized:
    """A function with a pure PyTorch body and an optional faster implementation added with ``register``.

    The registered implementation runs when ``kernels_enabled()`` is true; otherwise the body runs.
    """

    def __init__(self, fn):
        functools.update_wrapper(self, fn)
        self._fn = fn
        self._kernel = None

    def register(self, kernel):
        self._kernel = kernel
        return kernel

    def _select(self):
        if kernels_enabled():
            if _pending:
                _load_providers()
            if self._kernel is not None:
                return self._kernel
        return self._fn

    def __call__(self, *args, **kwargs):
        return self._select()(*args, **kwargs)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return self._select().__get__(obj, objtype)
