# SPDX-License-Identifier: LGPL-3.0-or-later
"""Zero-environment MUSA Triton defaults for ``deepmd.pt_expt``.

``install`` maps the MUSA device type onto ``PrivateUse1`` and registers its
Triton levels through ``deepmd.pt_expt.kernels.utils``; an explicit
``DP_TRITON_*`` variable still wins and a host without the registration
contract fails closed instead of raising ``ImportError``.  No Triton
environment variable is set and no NVIDIA tile-configuration table is reused.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any

LOGGER = logging.getLogger(__name__)
_HOST = "deepmd.pt_expt.kernels.utils"
_TRITON_DEVICE = "deepmd.pt_expt.kernels.triton.device"
_HOST_CONTRACT = ("register_dispatch_key", "register_default_triton_levels")
_DEVICE_CONTRACT = ("register_triton_order_cap",)
MUSA_ORDER_CAPS = {
    "sezm_triton::rotate_back": 2,
    "sezm_triton::rotate_to_local_block": 2,
    "sezm_triton::rotate_back_block": 2,
    "sezm_triton::rotate_back_block_so2": 2,
    "sezm_triton::flash_atten_aggregate": 2,
    "sezm_triton::so2_rotate_mix": 2,
}
# Wave A keeps Triton levels at (0, 0) until Wave B closes fp64 where/validation/bwd2 gates.
MUSA_INFER_LEVEL, MUSA_TRAIN_LEVEL = 0, 0
MUSA_NATIVE_INFER_LEVEL, MUSA_NATIVE_TRAIN_LEVEL = 1, 1
_INSTALLED: dict[str, Any] = {}


def _load_module(name: str, contract: tuple[str, ...]):
    """Import one host module or return a fail-closed ``(None, reason)``."""
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - host absent or partially initialised
        return None, f"{name} is unavailable: {type(exc).__name__}: {exc}"
    missing = [fn for fn in contract if not callable(getattr(module, fn, None))]
    if missing:
        return None, f"deepmd-kit lacks {' and '.join(missing)} in {name}"
    return module, ""


def _load_host():
    """Import host utils + triton device modules or return fail-closed reason."""
    host_mod, reason = _load_module(_HOST, _HOST_CONTRACT)
    if host_mod is None:
        return None, None, reason
    dev_mod, reason = _load_module(_TRITON_DEVICE, _DEVICE_CONTRACT)
    if dev_mod is None:
        return None, None, reason
    return host_mod, dev_mod, ""


def install(device_type: str, dispatch_key: str) -> dict[str, Any]:
    """Register the MUSA dispatch key and Triton levels once per process."""
    if _INSTALLED:
        return dict(_INSTALLED)
    receipt = dict(
        installed=False,
        reason=None,
        dispatch_key=dispatch_key,
        infer=None,
        train=None,
        native_installed=False,
    )
    host_mod, dev_mod, reason = _load_host()
    if host_mod is not None and dev_mod is not None:
        try:
            host_mod.register_dispatch_key(device_type, dispatch_key)
            host_mod.register_default_triton_levels(
                device_type, infer=MUSA_INFER_LEVEL, train=MUSA_TRAIN_LEVEL
            )
            dev_mod.register_triton_order_cap(device_type, MUSA_ORDER_CAPS)
            reg_native = getattr(host_mod, "register_default_native_levels", None)
            reg_policy = getattr(host_mod, "register_native_op_policy", None)
            if callable(reg_native):
                reg_native(
                    device_type,
                    infer=MUSA_NATIVE_INFER_LEVEL,
                    train=MUSA_NATIVE_TRAIN_LEVEL,
                )
            if callable(reg_policy):
                from .sezm import policy as sezm_policy

                reg_policy(device_type, sezm_policy.allow_op)
        except Exception as exc:  # noqa: BLE001 - never break the host import
            reason = f"host rejected the MUSA defaults: {type(exc).__name__}: {exc}"
        else:
            receipt.update(
                installed=True,
                infer=MUSA_INFER_LEVEL,
                train=MUSA_TRAIN_LEVEL,
                native_installed=callable(reg_native) and callable(reg_policy),
            )
    if not receipt["installed"]:
        receipt["reason"] = reason
        LOGGER.warning("deepmd-musa-ext: MUSA Triton runtime disabled: %s", reason)
    _INSTALLED.clear()
    _INSTALLED.update(receipt)
    return dict(receipt)
