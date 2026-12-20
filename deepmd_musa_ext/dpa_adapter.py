# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-agnostic DPA4/DPA4C step dispatch with a silent Nano fast path.

A single training-engine entry point serves the whole DPA4 and DPA4C family.
Every request is classified before any device state changes:

* ``nano``    -- the request matches the validated DPA4C-Nano layout, optimizer,
  batch mode and loss contract; it is handed to the Stage-2 multi-frame fused
  C++ core (``FastNanoEngine``) exactly as the ``v1.0.0-nano`` path did.
* ``general`` -- any other DPA4/DPA4C request (``Nano``/``Mini``/``Air``/``Plus``)
  is routed through the generalized MUSA backend when it is installed (Route-3
  generalized ``HybridMuon``/``V22+CSR`` plus the device-agnostic graph runner).
* ``refuse``  -- an unsupported model, or a general DPA request whose backend is
  absent, is a Fail-Closed refusal: ``supports`` returns ``False`` with a precise
  reason and no device state is mutated.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

API_VERSION = 1

NANO = "nano"
GENERAL = "general"
REFUSE = "refuse"

_GENERAL_BACKEND_MODULE = "deepmd_musa_replay.general"


@dataclass(frozen=True)
class Dispatch:
    """The classification of one request before any device work."""

    kind: str
    reason: str | None = None


def looks_like_dpa(request: Any) -> bool:
    """Return whether this request is a DPA4/DPA4C training step."""
    parameters = getattr(request, "parameters", None)
    if not isinstance(parameters, Mapping) or not parameters:
        return False
    if not any("descriptor." in name for name in parameters):
        return False
    inputs = getattr(request, "inputs", None)
    labels = getattr(request, "labels", None)
    if not isinstance(inputs, Mapping) or not isinstance(labels, Mapping):
        return False
    if not {"coord", "atype"}.issubset(inputs):
        return False
    optimizer = getattr(request, "optimizer_name", None)
    return isinstance(optimizer, str) and bool(optimizer.strip())


def resolve_general_backend() -> Any | None:
    """Return the installed generalized DPA backend, or ``None`` if absent.

    Route-3 owns the generalized kernels; this adapter only binds to them when
    they are present, so an unmerged or uninstalled backend degrades to a
    Fail-Closed refusal instead of a silently wrong result.
    """
    try:
        module = importlib.import_module(_GENERAL_BACKEND_MODULE)
    except ModuleNotFoundError:
        return None
    for attribute in ("factory", "create_backend", "backend"):
        candidate = getattr(module, attribute, None)
        if callable(candidate):
            return candidate()
        if candidate is not None:
            return candidate
    return module


class DPAAdapter:
    """Unified DPA4/DPA4C training engine with a silent Nano fast path."""

    api_version = API_VERSION

    def __init__(
        self,
        nano_factory: Any | None = None,
        general_backend: Any | None = None,
    ) -> None:
        self._nano_factory = nano_factory or _default_nano_factory
        self._nano: Any | None = None
        self._nano_error: str | None = None
        self._general = general_backend
        self._general_resolved = general_backend is not None
        self._active: str | None = None
        self._checked_request_id: int | None = None
        self.receipt: dict[str, Any] = {
            "engine": "musa_general",
            "api_version": API_VERSION,
            "steps": 0,
            "supports_checked": 0,
            "supports_refused": 0,
            "refusal_reasons": {},
            "dispatch": {NANO: 0, GENERAL: 0, REFUSE: 0},
            "nano_engine": None,
            "general_backend": None,
        }

    # -- lazy collaborators ------------------------------------------------
    def _nano_delegate(self) -> Any | None:
        if self._nano is not None:
            return self._nano
        if self._nano_error is not None:
            return None
        try:
            self._nano = self._nano_factory()
        except Exception as exc:  # noqa: BLE001 - missing build stays a refusal
            self._nano_error = f"{type(exc).__name__}: {exc}"
            self.receipt["nano_unavailable"] = self._nano_error
            return None
        return self._nano

    def _general_delegate(self) -> Any | None:
        if not self._general_resolved:
            self._general = resolve_general_backend()
            self._general_resolved = True
            self.receipt["general_backend"] = (
                type(self._general).__name__ if self._general is not None else None
            )
        return self._general

    # -- capability gate ---------------------------------------------------
    def _classify(self, request: Any) -> Dispatch:
        delegate = self._nano_delegate()
        if delegate is not None:
            self.receipt["nano_engine"] = delegate.receipt
            if delegate.supports(request):
                return Dispatch(NANO)
        if not looks_like_dpa(request):
            return Dispatch(REFUSE, "request is not a DPA4/DPA4C training step")
        backend = self._general_delegate()
        if backend is None:
            return Dispatch(
                REFUSE,
                "general DPA backend unavailable (Route-3 generalized ops not installed)",
            )
        supports = getattr(backend, "supports", None)
        if callable(supports) and not supports(request):
            return Dispatch(REFUSE, "general DPA backend refused the request")
        return Dispatch(GENERAL)

    def supports(self, request: Any) -> bool:
        self.receipt["supports_checked"] += 1
        try:
            dispatch = self._classify(request)
        except Exception as exc:  # noqa: BLE001 - fail closed, never raise
            dispatch = Dispatch(REFUSE, f"{type(exc).__name__}: {exc}")
        self.receipt["dispatch"][dispatch.kind] += 1
        if dispatch.kind == REFUSE:
            self.receipt["supports_refused"] += 1
            reasons = self.receipt["refusal_reasons"]
            if len(reasons) < 16:
                reasons[dispatch.reason] = reasons.get(dispatch.reason, 0) + 1
            self._active = None
            return False
        self._active = dispatch.kind
        self._checked_request_id = id(request)
        return True

    def train_step(self, request: Any):
        if self._active is None or id(request) != self._checked_request_id:
            dispatch = self._classify(request)
            if dispatch.kind == REFUSE:
                raise RuntimeError(f"DPAAdapter refused the request: {dispatch.reason}")
            self._active = dispatch.kind
            self._checked_request_id = id(request)
        if self._active == NANO:
            result = self._nano.train_step(request)
            self._refresh_fast_receipt()
            return result
        return self._general.train_step(request)

    _ADAPTER_KEYS = frozenset(
        {"engine", "api_version", "supports_checked", "supports_refused", "refusal_reasons"}
    )

    def _refresh_fast_receipt(self) -> None:
        """Mirror the fast-path receipt so the host sees the v1.0.0-nano counters."""
        fast = self._nano.receipt
        for key, value in fast.items():
            if key not in self._ADAPTER_KEYS:
                self.receipt[key] = value
        self.receipt["engine"] = "musa_general"
        self.receipt["fast_path"] = "dpa4c_nano_stage2_fused"
        self.receipt["nano_engine"] = fast

    def failure_reason(self) -> str | None:
        """Return the most recent refusal reason, or ``None``."""
        reasons = self.receipt["refusal_reasons"]
        return next(iter(reasons), None) if reasons else None


def _default_nano_factory() -> Any:
    from .nano.spi_engine import FastNanoEngine

    return FastNanoEngine()
