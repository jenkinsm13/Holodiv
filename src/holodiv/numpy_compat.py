"""NumPy compatibility layer for Holodiv.

This module exposes the full NumPy API but transparently converts
``DimensionalArray`` arguments to plain ``numpy.ndarray`` objects and back.
It is primarily used internally when importing ``holodiv`` as a
drop-in replacement for NumPy, but it can also be accessed explicitly via
``hd.numpy_compat``.
"""

from __future__ import annotations

import inspect as _inspect
import types as _types
import numpy as _np

from .numpy_registry import wrap_and_register_numpy_function as _wrap_function


def _wrap_module(
    np_module: _types.ModuleType,
    visited: dict[_types.ModuleType, _types.ModuleType] | None = None,
) -> _types.ModuleType:
    """Recursively wrap a NumPy module.

    Callables are wrapped so they understand ``DimensionalArray`` inputs
    and outputs. Submodules are processed recursively so that functions
    like ``numpy.linalg.pinv`` are available and behave correctly.
    """

    if visited is None:
        visited = {}
    if np_module in visited:
        return visited[np_module]

    module = _types.ModuleType(np_module.__name__)
    visited[np_module] = module

    names = [name for name in dir(np_module) if not name.startswith("_")]

    # Register callables and other objects first
    for name in names:
        obj = getattr(np_module, name)

        if callable(obj) and not _inspect.isclass(obj) and not _inspect.ismodule(obj) and hasattr(obj, "__name__"):
            try:
                qualified_name = f"{np_module.__name__}.{name}"
                setattr(module, name, _wrap_function(obj, qualified_name))
            except (AttributeError, TypeError):
                setattr(module, name, obj)
        elif not _inspect.ismodule(obj):
            setattr(module, name, obj)

    # Process submodules afterwards so they don't override top-level registrations
    for name in names:
        obj = getattr(np_module, name)
        if _inspect.ismodule(obj):
            setattr(module, name, _wrap_module(obj, visited))

    module.__all__ = [name for name in dir(module) if not name.startswith("_")]
    return module


# Populate the module namespace with the wrapped NumPy API
_wrapped_np = _wrap_module(_np)
__all__ = _wrapped_np.__all__
globals().update({name: getattr(_wrapped_np, name) for name in __all__})
