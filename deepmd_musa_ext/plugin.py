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
automatic bind.  The MUSA Triton runtime defaults are applied at mount through
:mod:`deepmd_musa_ext.triton_runtime`.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import warnings
from typing import Any

PROVIDER_ENV = "DP_DEVICE_PROVIDER"
_OPT_OUT = frozenset({"off", "cpu", "cuda", "none"})

_LOCK = threading.RLock()
_MOUNTED = False
_MOUNTING = False
_LIBRARIES: list[Any] = []
_receipt: dict[str, Any] = {}


def receipt() -> dict[str, Any]:
    """Return a copy of the last mount receipt."""
    with _LOCK:
        return dict(_receipt)


def reset_for_tests() -> None:
    """Forget the one-time bind; intended for isolated unit tests."""
    global _MOUNTED, _MOUNTING
    from . import triton_runtime

    with _LOCK:
        _MOUNTED = False
        _MOUNTING = False
        _LIBRARIES.clear()
        _receipt.clear()
        triton_runtime._INSTALLED.clear()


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


def _bind_operator_namespace(torch: Any, receipt: dict[str, Any]) -> Any:
    """Create the single ``PrivateUse1`` implementation library for ``deepmd::``.

    Route-3 kernels register their schemas as ``deepmd::*`` custom ops; holding
    a ``PrivateUse1`` implementation library for the namespace makes the PyTorch
    dispatcher route those calls to the MUSA kernels once registered.
    """
    library = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    _LIBRARIES.append(library)
    receipt["hooks"].append("torch.library:deepmd@PrivateUse1")
    return library


def _bind_route3_operators(receipt: dict[str, Any], library: Any) -> None:
    """Bind the Route-3 kernels once per operator name as ``PrivateUse1``."""
    names: list[str] = []
    table: dict[str, Any] = {}
    for module_name in ("musa_ops", "deepmd_musa_replay"):
        try:
            register = getattr(__import__(module_name), "register_deepmd_ops", None)
        except ModuleNotFoundError:
            continue
        names.append(module_name)
        for op_name, impl in (register(library) if callable(register) else {}).items():
            if callable(impl):
                table.setdefault(op_name, impl)
    receipt["route3_modules"] = names
    fitting = {"graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient"}
    receipt["graph_fitting_schemas_defined"] = False
    receipt["graph_fitting_registered"] = False
    fitting_ready = fitting <= table.keys()
    if fitting_ready:
        try:
            from deepmd.pt_expt.kernels import graph_fitting
            missing = any(_schema_missing(name) for name in fitting)
            receipt["graph_fitting_schemas_defined"] = not missing or bool(graph_fitting.ensure_schemas())
        except (ImportError, AttributeError) as exc:
            warnings.warn(f"graph fitting schema fallback unavailable; skipping registration: {exc}")
            for name in fitting:
                table.pop(name, None)
    if fitting_ready and not receipt["graph_fitting_schemas_defined"]:
        for name in fitting:
            table.pop(name, None)
    for op_name, impl in table.items() if library is not None else ():
        try:
            library.impl(op_name, impl, "PrivateUse1")
        except Exception as exc:  # noqa: BLE001 - one bad op must not abort the bind
            receipt.setdefault("route3_errors", {})[op_name] = f"{type(exc).__name__}: {exc}"
    receipt["route3_ops"] = sorted(set(table) - set(receipt.get("route3_errors", {})))


def _schema_missing(name: str) -> bool:
    import torch

    try:
        torch._C._dispatch_find_schema_or_throw(f"deepmd::{name}", "")
        return False
    except RuntimeError:
        return True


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


def _install_triton_runtime(receipt: dict[str, Any]) -> None:
    """Apply the zero-environment MUSA Triton runtime defaults."""
    from . import triton_runtime

    receipt["triton_runtime"] = triton_runtime.install("musa", receipt["dispatch_key"])


def _bind_sezm_operators(receipt: dict[str, Any], library: Any) -> None:
    """Bind Route-C native SEZM ops onto the single ``PrivateUse1`` library."""
    try:
        from . import sezm
    except ImportError as exc:
        receipt["sezm_ops"] = []
        receipt["sezm_error"] = f"{type(exc).__name__}: {exc}"
        return

    if not sezm.sezm_available():
        receipt["sezm_ops"] = []
        return
    try:
        registered = sezm.register_deepmd_ops(library)
    except Exception as exc:  # noqa: BLE001 - never abort mount on optional SEZM bind
        receipt["sezm_ops"] = []
        receipt["sezm_error"] = f"{type(exc).__name__}: {exc}"
        return
    receipt["sezm_ops"] = sorted(registered)


def _install_musa_compat(receipt: dict[str, Any]) -> None:
    """Install MUSA float64 geometry/where/argsort/sqrt compatibility patches if available."""
    try:
        import musa_compat
    except ImportError:
        return
    try:
        import deepmd.dpmodel.utils.region as _dp_region
    except ImportError:
        _dp_region = None
    try:
        import deepmd.dpmodel.utils.nlist as _dp_nlist
    except ImportError:
        _dp_nlist = None
    pre_region_norm = (
        getattr(_dp_region, "normalize_coord", None)
        if _dp_region is not None
        and not getattr(getattr(_dp_region, "normalize_coord", None), "_dpa_musa_geometry_patch", False)
        else None
    )
    pre_nlist_norm = (
        getattr(_dp_nlist, "normalize_coord", None)
        if _dp_nlist is not None
        and not getattr(getattr(_dp_nlist, "normalize_coord", None), "_dpa_musa_geometry_patch", False)
        else None
    )
    installed = []
    for name in (
        "install_geometry_matmul",
        "install_geometry_remainder",
        "install_fp64_argsort",
        "install_fp64_where",
        "install_fp64_sqrt",
    ):
        fn = getattr(musa_compat, name, None)
        if callable(fn):
            fn()
            installed.append(name)
    # musa_compat.install_geometry_remainder accesses coord.device directly,
    # while dp --pt-expt test passes numpy.ndarray coordinates into normalize_coord.
    def _wrap_normalize(owner: Any, attr: str, fallback: Any) -> None:
        original = getattr(owner, attr, None)
        if not callable(original) or getattr(original, "_deepmd_numpy_guard", False):
            return

        def normalize_coord(coord: Any, *args: Any, **kwargs: Any) -> Any:
            if not hasattr(getattr(coord, "device", None), "type"):
                if callable(fallback):
                    return fallback(coord, *args, **kwargs)
                if _dp_region is not None and args:
                    import array_api_compat

                    cell = args[0]
                    xp = array_api_compat.array_namespace(coord, cell)
                    icoord = _dp_region.phys2inter(coord, cell)
                    icoord = xp.remainder(
                        icoord, xp.ones((), dtype=icoord.dtype, device=array_api_compat.device(icoord))
                    )
                    return _dp_region.inter2phys(icoord, cell)
                return coord
            return original(coord, *args, **kwargs)

        normalize_coord._deepmd_numpy_guard = True
        if getattr(original, "_dpa_musa_geometry_patch", False):
            normalize_coord._dpa_musa_geometry_patch = True
        setattr(owner, attr, normalize_coord)
        installed.append(f"{getattr(owner, '__name__', type(owner).__name__)}.{attr}:numpy")

    _wrap_normalize(musa_compat, "normalize_coord", pre_region_norm)
    if _dp_region is not None:
        _wrap_normalize(_dp_region, "normalize_coord", pre_region_norm)
    if _dp_nlist is not None:
        _wrap_normalize(_dp_nlist, "normalize_coord", pre_nlist_norm or pre_region_norm)
    receipt["musa_compat"] = installed


def _bind_musa(receipt: dict[str, Any]) -> None:
    """Perform the one-time device/operator/export bind on a MUSA runtime."""
    local_rank = _local_rank()
    torch = _import_torch_musa()
    torch.musa.set_device(local_rank)
    if torch.musa.current_device() != local_rank:
        raise RuntimeError(f"MUSA rank binding failed for device {local_rank}")
    try:
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "musa") and hasattr(torch.backends.musa, "matmul"):
            torch.backends.musa.matmul.allow_tf32 = True
    except Exception:  # noqa: BLE001
        pass
    receipt["dispatch_key"] = torch._C._dispatch_key_for_device("musa")
    receipt["privateuse1"] = torch._C._get_privateuse1_backend_name()
    receipt["device"] = f"musa:{local_rank}"
    receipt["hooks"].append("device_context")
    library = _bind_operator_namespace(torch, receipt)
    _bind_route3_operators(receipt, library)
    _bind_sezm_operators(receipt, library)
    _publish_host_device(torch, local_rank, receipt)
    _install_musa_compat(receipt)
    _install_triton_runtime(receipt)
    if {"graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient"} <= set(receipt.get("route3_ops", ())):
        from deepmd.pt_expt.kernels import graph_fitting
        graph_fitting.ensure_registered()
        receipt["graph_fitting_registered"] = True
    _bind_export_adapters(receipt)


def mount() -> dict[str, Any]:
    """One-time zero-environment-variable device bind.

    Repeated calls return the first receipt without touching device state.
    An explicit ``DP_DEVICE_PROVIDER=musa`` request fails closed when the MUSA
    runtime is missing; the automatic default stays a clean no-op on hosts
    without ``torch_musa``.
    """
    global _MOUNTED, _MOUNTING
    with _LOCK:
        if _MOUNTED or _MOUNTING:
            return dict(_receipt)
        _MOUNTING = True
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
            _MOUNTING = False
            _receipt.clear()
            _receipt.update(result)
            _MOUNTED = keep
        return dict(result)
