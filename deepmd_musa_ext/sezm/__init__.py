# SPDX-License-Identifier: LGPL-3.0-or-later
"""Route C native SEZM operator package for MUSA ``PrivateUse1`` dispatch."""
from __future__ import annotations

from typing import Any

import torch

from . import _abi, attention, geometry, norm, policy, so2_value
from ._abi import preallocate_workspace, sezm_available

_SCHEMA_LIBS: list[Any] = []
_IMPL_LIBS: list[Any] = []

__all__ = [
    "attention",
    "geometry",
    "norm",
    "policy",
    "preallocate_workspace",
    "register_deepmd_ops",
    "sezm_available",
    "so2_value",
]


def _ensure_schemas() -> None:
    ops = getattr(torch.ops, "deepmd", None)
    all_schemas: dict[str, str] = {}
    for mod in (so2_value, geometry, attention, norm):
        all_schemas.update(mod.SCHEMAS)

    missing = [
        schema
        for op_name, schema in all_schemas.items()
        if ops is None or not hasattr(ops, op_name)
    ]
    if missing:
        kind = "FRAGMENT" if ops is not None else "DEF"
        lib_def = torch.library.Library("deepmd", kind)
        for schema in missing:
            lib_def.define(schema)
        _SCHEMA_LIBS.append(lib_def)

    has_comp = False
    has_kernel_fn = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
    if callable(has_kernel_fn):
        has_comp = bool(
            has_kernel_fn("deepmd::sezm_so2_value_supports_float64", "CompositeExplicitAutograd")
        )
    if not has_comp:
        try:
            lib_comp = torch.library.Library("deepmd", "IMPL", "CompositeExplicitAutograd")
            lib_comp.impl("sezm_so2_value_supports_float64", _abi.supports_float64)
            _IMPL_LIBS.append(lib_comp)
        except RuntimeError:
            pass


def register_deepmd_ops(library: Any = None) -> dict[str, Any]:
    """Ensure ``deepmd::*`` schemas exist and bind all SEZM ops to ``PrivateUse1``."""
    if not sezm_available():
        return {}

    _ensure_schemas()
    impls: dict[str, Any] = {}
    for mod in (so2_value, geometry, attention, norm):
        impls.update(mod.IMPLS)

    target = library
    if target is None:
        target = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
        _IMPL_LIBS.append(target)

    for op_name, impl_fn in impls.items():
        target.impl(op_name, impl_fn, "PrivateUse1")
    return impls
