# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit, rank-aware MUSA device access with no global backend substitution."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _torch() -> Any:
    """Load the backend only on an explicit device request."""
    import torch
    import torch_musa  # noqa: F401

    if torch._C._get_privateuse1_backend_name() != "musa":
        raise RuntimeError("PrivateUse1 is not bound to MUSA")
    if torch._C._dispatch_key_for_device("musa") != "PrivateUse1":
        raise RuntimeError("Unexpected MUSA dispatch key")
    return torch


def bind_device(local_rank: int | None = None) -> Any:
    """Select the rank's visible device. Never wrap or clamp an invalid rank."""
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if type(local_rank) is not int or local_rank < 0:
        raise ValueError("LOCAL_RANK must be a non-negative integer")
    torch = _torch()
    if not torch.musa.is_available() or local_rank >= torch.musa.device_count():
        raise RuntimeError(f"No visible MUSA device at LOCAL_RANK={local_rank}")
    torch.musa.set_device(local_rank)
    if torch.musa.current_device() != local_rank:
        raise RuntimeError(f"MUSA rank binding failed for device {local_rank}")
    return torch.device("musa", local_rank)


def memory_info(device: Any) -> tuple[int, int] | None:
    """Return (driver-free bytes, total bytes), or None if unsupported."""
    query = getattr(_torch().musa, "mem_get_info", None)
    if query is None:
        return None
    try:
        free, total = query(device)
    except NotImplementedError:
        return None
    if type(free) is not int or type(total) is not int or not 0 <= free <= total or not total:
        return None
    return free, total


def current_stream(device: Any) -> Any:
    return _torch().musa.current_stream(device)


def is_current_stream_capturing() -> bool | None:
    """Return the active stream capture state, or None when the runtime cannot tell."""
    query = getattr(_torch().musa, "is_current_stream_capturing", None)
    if query is None:
        return None
    try:
        return bool(query())
    except NotImplementedError:
        return None


def new_stream(device: Any) -> Any:
    return _torch().musa.Stream(device=device)


def new_event(*, enable_timing: bool = False) -> Any:
    return _torch().musa.Event(enable_timing=enable_timing)


class MusaDevice:
    """DeePMD pt_expt device provider, protocol v1."""

    resolve_device = staticmethod(bind_device)
    memory_info = staticmethod(memory_info)
    current_stream = staticmethod(current_stream)
    new_stream = staticmethod(new_stream)
    new_event = staticmethod(new_event)

    def get_workspace(self, device: Any, **limits: int | None) -> Any:
        """Return the device's common rank-local budget without importing it at discovery."""
        from .runtime.workspace import get_workspace

        return get_workspace(device, **limits)

    def stream(self, stream: Any) -> Any:
        """Enter an existing stream with the vendor's context manager."""
        return _torch().musa.stream(stream)
