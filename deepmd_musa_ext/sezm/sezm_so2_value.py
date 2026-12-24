# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compatibility re-exports for ``deepmd_musa_ext.sezm``."""
from __future__ import annotations

from . import _abi
from .__init__ import preallocate_workspace, register_deepmd_ops, sezm_available


def register_musa_sezm() -> bool:
    """Register native SEZM ops on ``PrivateUse1`` if the ``.so`` libs are present."""
    if not _abi.init_libs():
        return False
    return bool(register_deepmd_ops(None))


__all__ = [
    "preallocate_workspace",
    "register_deepmd_ops",
    "register_musa_sezm",
    "sezm_available",
]
