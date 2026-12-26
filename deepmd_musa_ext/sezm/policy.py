# SPDX-License-Identifier: LGPL-3.0-or-later
"""Declarative S5000 cost-model admission policy for native SEZM operators."""
from __future__ import annotations

import os
from typing import Any

POLICY_ENV = "DP_MUSA_POLICY"
VALID_POLICIES = frozenset({"speed", "memory"})
GRID_PAIR_ADMITTED_SLOTS = frozenset({9, 12})

_L16_OPS = frozenset({
    "zonal_scatter",
    "dpa4_zonal_scatter",
    "dpa4_zonal_scatter_backward",
    "flash_atten",
    "dpa4_flash_atten",
    "dpa4_flash_atten_fwd",
    "dpa4_flash_atten_bwd",
    "dpa4_flash_atten_bwd2",
    "segment_softmax",
    "dpa4_segment_softmax",
    "dpa4_segment_softmax_fwd",
    "dpa4_segment_softmax_bwd",
    "dpa4_segment_softmax_bwd2",
    "equiv_rmsnorm",
    "dpa4_equiv_rmsnorm",
    "dpa4_equiv_rmsnorm_fwd",
    "dpa4_equiv_rmsnorm_bwd",
    "dpa4_equiv_rmsnorm_bwd2",
})


def get_policy() -> str:
    """Return the active admission policy (``'speed'`` or ``'memory'``)."""
    raw = os.environ.get(POLICY_ENV)
    if raw is None or not raw.strip():
        return "speed"
    mode = raw.strip().lower()
    if mode not in VALID_POLICIES:
        raise ValueError(f"{POLICY_ENV}={raw!r} must be one of {sorted(VALID_POLICIES)}")
    return mode


def allow_op(op_name: str, **kwargs: Any) -> bool:
    """Return True if ``op_name`` is admitted under the S5000 cost model."""
    name = op_name.removeprefix("deepmd::")
    mode = get_policy()

    if name.startswith("sezm_so2_value"):
        if mode == "memory":
            return True
        lmax = kwargs.get("lmax", kwargs.get("L"))
        channels = kwargs.get("C", kwargs.get("channels", kwargs.get("hidden_channels")))
        if lmax is None or channels is None:
            return False
        return int(lmax) <= 3 and int(lmax) * int(channels) <= 384

    if name in {"grid_pair", "dpa4_grid_pair", "dpa4_grid_pair_backward"}:
        slots = kwargs.get("slots")
        return slots is not None and int(slots) in GRID_PAIR_ADMITTED_SLOTS

    if name in _L16_OPS:
        lmax = kwargs.get("lmax", kwargs.get("L"))
        return lmax is not None and 1 <= int(lmax) <= 6

    return True
