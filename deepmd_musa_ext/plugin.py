# SPDX-License-Identifier: LGPL-3.0-or-later
"""Zero-environment-variable ``deepmd.pt_expt.device_plugins`` auto-mount.

``mount()`` is the entry point registered under the
``deepmd.pt_expt.device_plugins`` group.  Importing this module has no runtime
side effects: torch, torch_musa and triton are only imported after ``mount()``
detects an installed MUSA runtime.

The bind is process-local, idempotent and performed once:

* select the MUSA device context for ``LOCAL_RANK`` (default ``0``);
* bind the shared ``deepmd::`` operator namespace to the ``PrivateUse1`` /
  MUSA dispatch key through ``torch.library`` and register Route-3 operators
  when they are installed;
* activate the hash-checked AOTI export adapters when their exact torch/Triton
  ABI is present;
* publish the selected device to ``deepmd.pt_expt.utils.env.DEVICE`` when the
  host fell back to CPU because CUDA is absent.

No environment variable is required.  ``DP_DEVICE_PROVIDER`` stays a
backward-compatible override: ``musa`` requires the MUSA runtime and fails
closed when it is missing, while ``off``/``cpu``/``cuda`` opts out of the
automatic bind.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from typing import Any

PROVIDER_ENV = "DP_DEVICE_PROVIDER"
_OPT_OUT = frozenset({"off", "cpu", "cuda", "none"})

_LOCK = threading.RLock()
_MOUNTED = False
_LIBRARIES: list[Any] = []
_receipt: dict[str, Any] = {}


def receipt() -> dict[str, Any]:
    """Return a copy of the last mount receipt."""
    with _LOCK:
        return dict(_receipt)


def reset_for_tests() -> None:
    """Forget the one-time bind; intended for isolated unit tests."""
    global _MOUNTED
    with _LOCK:
        _MOUNTED = False
        _LIBRARIES.clear()
        _receipt.clear()


def requested_provider() -> str:
    raw = os.environ.get(PROVIDER_ENV)
    if raw is None or not raw.strip():
        return "auto"
    return raw.strip().lower()


def _find_musa() -> bool:
    return importlib.util.find_spec("torch_musa") is not None


def _local_rank() -> int:
    raw = os.environ.get("LOCAL_RANK")
    if raw is None or raw == "":
        return 0
    try:
        rank = int(raw)
    except ValueError as exc:
        raise ValueError("LOCAL_RANK must be a non-negative integer") from exc
    if rank < 0:
        raise ValueError("LOCAL_RANK must be a non-negative integer")
    return rank


def _import_torch_musa() -> Any:
    import torch
    import torch_musa  # noqa: F401

    return torch


def _bind_operator_namespace(torch: Any, receipt: dict[str, Any]) -> None:
    """Attach the shared ``deepmd::`` operator namespace to MUSA dispatch.

    Route-3 kernels register their schemas as ``deepmd::*`` custom ops; holding
    a ``PrivateUse1`` implementation library for the namespace makes the PyTorch
    dispatcher route those calls to the MUSA kernels once registered.
    """
    library = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    _LIBRARIES.append(library)
    receipt["hooks"].append("torch.library:deepmd@PrivateUse1")


def _bind_route3_operators(receipt: dict[str, Any]) -> None:
    """Import Route-3 operator modules and register their ``deepmd::`` schemas.

    ``deepmd_musa_replay.dpa_ops`` registers its operators as an import side
    effect and intentionally exposes no hook, so the module only has to be
    imported after the ``PrivateUse1`` library exists.
    """
    names: list[str] = []
    for module_name in ("musa_ops", "deepmd_musa_replay", "deepmd_musa_replay.dpa_ops"):
        try:
            module = __import__(module_name, fromlist=["register_deepmd_ops"])
        except ModuleNotFoundError:
            continue
        names.append(module_name)
        register = getattr(module, "register_deepmd_ops", None)
        if callable(register):
            register()
            receipt["hooks"].append(f"{module_name}:register_deepmd_ops")
        elif module_name.endswith(".dpa_ops"):
            receipt["hooks"].append(f"{module_name}:register")
    receipt["route3_modules"] = names


def _bind_export_adapters(receipt: dict[str, Any]) -> None:
    """Load the hash-checked AOTI export adapters when they are discoverable."""
    from .export import aoti

    active: list[str] = []
    for name in aoti.HOOKS:
        if name in sys.modules:
            active.append(name)
            continue
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        try:
            aoti._load_adapter(name)
        except Exception as exc:  # noqa: BLE001 - export adapters are best-effort
            receipt.setdefault("export_adapter_errors", {})[name] = f"{type(exc).__name__}: {exc}"
            continue
        active.append(name)
    receipt["export_adapters"] = active


def _bind_general_muon(receipt: dict[str, Any]) -> None:
    """Route the host rectangular ``HybridMuon`` bucket to Route 3 when available."""
    from . import muon_hook

    try:
        live = muon_hook.install(receipt)
    except Exception as exc:  # noqa: BLE001 - the host keeps its eager path
        receipt["general_muon"] = False
        receipt["general_muon_error"] = f"{type(exc).__name__}: {exc}"
        return
    if not live:
        receipt["general_muon"] = False
        receipt["general_muon_reason"] = muon_hook.stats()["reason"]


def _bind_forward_graph(torch: Any, receipt: dict[str, Any]) -> None:
    """Declare the host forward as fail-closed against static-bucket capture.

    A capture needs the model forward to run on the capture stream.  The host's
    ``ModelWrapper.forward`` computes its force with ``torch.autograd.grad``:
    ``no_grad`` capture raises "does not require grad" and a grad-live capture
    fails the MUDNN ``FillOp`` inside the stream, so the graph stays idle and the
    receipt says why instead of naming a hook that can never replay.
    """
    try:
        import deepmd.pt_expt.train.wrapper  # noqa: F401 - the host forward module
    except Exception as exc:  # noqa: BLE001 - an unknown host keeps its eager forward
        receipt["musagraph"] = False
        receipt["musagraph_reason"] = f"{type(exc).__name__}: {exc}"
        return
    receipt["musagraph"] = False
    receipt["musagraph_reason"] = (
        "host forward force uses torch.autograd.grad; capture is refused "
        "(no_grad: no grad_fn; grad-live: MUDNN FillOp)"
    )


def _publish_host_device(torch: Any, local_rank: int, receipt: dict[str, Any]) -> None:
    """Make the auto-detected MUSA device the host default when it is still CPU."""
    if os.environ.get("DEVICE"):
        receipt["host_device"] = os.environ["DEVICE"]
        return
    try:
        from deepmd.pt_expt.utils import env as host_env
    except Exception:  # noqa: BLE001 - host absent or partially initialised
        receipt["host_device"] = f"musa:{local_rank}"
        return
    current = getattr(host_env, "DEVICE", None)
    if getattr(current, "type", None) == "cpu":
        host_env.DEVICE = torch.device(f"musa:{local_rank}")
    receipt["host_device"] = str(getattr(host_env, "DEVICE", f"musa:{local_rank}"))


def _bind_musa(receipt: dict[str, Any]) -> None:
    """Perform the one-time device/operator/export bind on a MUSA runtime."""
    local_rank = _local_rank()
    torch = _import_torch_musa()
    torch.musa.set_device(local_rank)
    if torch.musa.current_device() != local_rank:
        raise RuntimeError(f"MUSA rank binding failed for device {local_rank}")
    receipt["dispatch_key"] = torch._C._dispatch_key_for_device("musa")
    receipt["privateuse1"] = torch._C._get_privateuse1_backend_name()
    receipt["device"] = f"musa:{local_rank}"
    receipt["hooks"].append("device_context")
    _bind_operator_namespace(torch, receipt)
    _bind_route3_operators(receipt)
    _bind_export_adapters(receipt)
    _bind_general_muon(receipt)
    _bind_forward_graph(torch, receipt)
    _publish_host_device(torch, local_rank, receipt)


def mount() -> dict[str, Any]:
    """One-time zero-environment-variable device bind.

    Repeated calls return the first receipt without touching device state.
    An explicit ``DP_DEVICE_PROVIDER=musa`` request fails closed when the MUSA
    runtime is missing; the automatic default stays a clean no-op on hosts
    without ``torch_musa``.
    """
    global _MOUNTED
    with _LOCK:
        if _MOUNTED:
            return dict(_receipt)
        requested = requested_provider()
        result: dict[str, Any] = {
            "requested": requested,
            "backend": "none",
            "mounted": False,
            "hooks": [],
        }
        keep = True
        try:
            if requested in _OPT_OUT:
                result["reason"] = f"{PROVIDER_ENV}={requested} opts out of MUSA"
            elif not _find_musa():
                if requested == "musa":
                    keep = False
                    result["reason"] = "torch_musa is not installed"
                    raise RuntimeError(
                        f"{PROVIDER_ENV}=musa requested but torch_musa is not installed"
                    )
                result["reason"] = "torch_musa is not installed"
            else:
                _bind_musa(result)
                result["backend"] = "musa"
                result["mounted"] = True
        finally:
            _receipt.clear()
            _receipt.update(result)
            _MOUNTED = keep
        return dict(result)
