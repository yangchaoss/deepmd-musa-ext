# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native MUSA SEZM shared-library loader, ABI declarations, and workspace pool."""
from __future__ import annotations

import ctypes
import os
from typing import Any

import torch

_DEFAULT_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_DIR = os.environ.get("DP_SEZM_LIB_DIR", _DEFAULT_LIB_DIR)
_SEZM_LIBS_AVAILABLE = False

_lib_rm: ctypes.CDLL | None = None
_lib_mix: ctypes.CDLL | None = None
_lib_comp: ctypes.CDLL | None = None
_lib_ss: ctypes.CDLL | None = None
_lib_fa: ctypes.CDLL | None = None
_lib_gp: ctypes.CDLL | None = None
_lib_zs: ctypes.CDLL | None = None
_lib_norm: ctypes.CDLL | None = None
_lib_bf16_cb: ctypes.CDLL | None = None
_NATIVE_BF16 = False

_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def use_native_bf16() -> bool:
    """Return True if native bf16 mixing (torch.mm + bf16 .mu) is enabled and ready."""
    return _NATIVE_BF16


def sezm_available() -> bool:
    """Return True if all native SEZM ``.so`` libraries loaded cleanly."""
    return _SEZM_LIBS_AVAILABLE


def _configure_libs() -> None:
    if not _SEZM_LIBS_AVAILABLE:
        return

    assert _lib_norm is not None
    _lib_norm.equiv_rmsnorm_fwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
    ]
    _lib_norm.equiv_rmsnorm_fwd_f32_launch.restype = ctypes.c_int
    _lib_norm.equiv_rmsnorm_bwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_norm.equiv_rmsnorm_bwd_f32_launch.restype = ctypes.c_int

    assert _lib_gp is not None
    _lib_gp.sezm_grid_pair_fwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64] * 5 + [ctypes.c_int] * 3 + [ctypes.c_uint64]
    _lib_gp.sezm_grid_pair_fwd.restype = ctypes.c_int
    _lib_gp.sezm_grid_pair_bwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64] * 7 + [ctypes.c_int] * 3 + [ctypes.c_uint64]
    _lib_gp.sezm_grid_pair_bwd.restype = ctypes.c_int

    assert _lib_zs is not None
    _lib_zs.sezm_zonal_scatter_fwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64] * 6 + [ctypes.c_int] * 3 + [ctypes.c_uint64]
    _lib_zs.sezm_zonal_scatter_fwd.restype = ctypes.c_int
    _lib_zs.sezm_zonal_scatter_bwd.argtypes = (
        [ctypes.c_int] + [ctypes.c_uint64] * 7 + [ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    )
    _lib_zs.sezm_zonal_scatter_bwd.restype = ctypes.c_int

    assert _lib_ss is not None
    _lib_ss.seg_softmax_fwd_f32_launch.argtypes = [ctypes.c_uint64] * 7 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_fwd_f32_launch.restype = ctypes.c_int
    _lib_ss.seg_softmax_bwd_f32_launch.argtypes = [ctypes.c_uint64] * 9 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_bwd_f32_launch.restype = ctypes.c_int
    _lib_ss.seg_softmax_2nd_f32_launch.argtypes = [ctypes.c_uint64] * 13 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_2nd_f32_launch.restype = ctypes.c_int

    assert _lib_fa is not None
    _lib_fa.flash_fwd_f32_launch.argtypes = (
        [ctypes.c_int] + [ctypes.c_uint64] * 7 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        + [ctypes.c_long] * 3 + [ctypes.c_uint64]
    )
    _lib_fa.flash_fwd_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_bwd_f32_launch.argtypes = (
        [ctypes.c_int] + [ctypes.c_uint64] * 9 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        + [ctypes.c_long] * 3 + [ctypes.c_uint64]
    )
    _lib_fa.flash_bwd_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_2nd_gather_f32_launch.argtypes = (
        [ctypes.c_int] + [ctypes.c_uint64] * 10 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        + [ctypes.c_long] * 3 + [ctypes.c_uint64]
    )
    _lib_fa.flash_2nd_gather_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_2nd_edge_f32_launch.argtypes = (
        [ctypes.c_int] + [ctypes.c_uint64] * 12 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        + [ctypes.c_long] * 3 + [ctypes.c_uint64]
    )
    _lib_fa.flash_2nd_edge_f32_launch.restype = ctypes.c_int

    assert _lib_rm is not None
    _lib_rm.rm_fwd_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_fwd_f32.restype = ctypes.c_int
    _lib_rm.rm_fwd_pair_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_fwd_pair_f32.restype = ctypes.c_int
    _lib_rm.rm_bwd_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_bwd_f32.restype = ctypes.c_int
    _lib_rm.rm_bwd2_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_bwd2_f32.restype = ctypes.c_int
    _lib_rm.rm_segment_sum_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_uint64,
    ]
    _lib_rm.rm_segment_sum_f32.restype = ctypes.c_int

    assert _lib_mix is not None
    _lib_mix.mixing_fwd_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_fwd_f32.restype = ctypes.c_int
    _lib_mix.mixing_bwd_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_bwd_f32.restype = ctypes.c_int
    _lib_mix.mixing_bwd_h_f32.argtypes = _lib_mix.mixing_bwd_f32.argtypes + [ctypes.c_uint64, ctypes.c_uint64]
    _lib_mix.mixing_bwd_h_f32.restype = ctypes.c_int
    _lib_mix.mixing_bwd2_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_bwd2_f32.restype = ctypes.c_int

    _lib_mix.mixing_fwd_bf16.argtypes = _lib_mix.mixing_fwd_f32.argtypes
    _lib_mix.mixing_fwd_bf16.restype = ctypes.c_int
    _lib_mix.mixing_bwd_h_bf16.argtypes = _lib_mix.mixing_bwd_h_f32.argtypes
    _lib_mix.mixing_bwd_h_bf16.restype = ctypes.c_int
    _lib_mix.mixing_bwd2_bf16.argtypes = _lib_mix.mixing_bwd2_f32.argtypes
    _lib_mix.mixing_bwd2_bf16.restype = ctypes.c_int
    _lib_mix.sezm_mixing_set_bmm_bf16_cb.argtypes = [ctypes.c_void_p]
    _lib_mix.sezm_mixing_set_wgrad_bf16_cb.argtypes = [ctypes.c_void_p]

    assert _lib_comp is not None
    _lib_comp.competition_fwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_uint8, ctypes.c_float, ctypes.c_uint64,
    ]
    _lib_comp.competition_fwd_f32_launch.restype = ctypes.c_int
    _lib_comp.competition_bwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    _lib_comp.competition_bwd_f32_launch.restype = ctypes.c_int
    _lib_comp.competition_bwd2_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    _lib_comp.competition_bwd2_f32_launch.restype = ctypes.c_int


def init_libs(lib_dir: str | None = None) -> bool:
    """Load and configure all SEZM ``.so`` libraries from ``DP_SEZM_LIB_DIR``."""
    global _LIB_DIR, _SEZM_LIBS_AVAILABLE, _NATIVE_BF16
    global _lib_rm, _lib_mix, _lib_comp, _lib_ss, _lib_fa, _lib_gp, _lib_zs, _lib_norm, _lib_bf16_cb

    _LIB_DIR = lib_dir or os.environ.get("DP_SEZM_LIB_DIR", _DEFAULT_LIB_DIR)
    try:
        _lib_rm = ctypes.CDLL(f"{_LIB_DIR}/libsezm_rotate_mix.so")
        _lib_mix = ctypes.CDLL(f"{_LIB_DIR}/libsezm_mixing.so")
        _lib_comp = ctypes.CDLL(f"{_LIB_DIR}/libsezm_competition.so")
        _lib_ss = ctypes.CDLL(f"{_LIB_DIR}/libsezm_segment_softmax.so")
        _lib_fa = ctypes.CDLL(f"{_LIB_DIR}/libsezm_flash_atten.so")
        _lib_gp = ctypes.CDLL(f"{_LIB_DIR}/libsezm_grid_pair.so")
        _lib_zs = ctypes.CDLL(f"{_LIB_DIR}/libsezm_zonal_scatter.so")
        _lib_norm = ctypes.CDLL(f"{_LIB_DIR}/libsezm_norm.so")
    except OSError:
        _lib_rm = _lib_mix = _lib_comp = _lib_ss = _lib_fa = _lib_gp = _lib_zs = _lib_norm = None
        _SEZM_LIBS_AVAILABLE = False
        return False

    _SEZM_LIBS_AVAILABLE = True
    _configure_libs()
    mode = os.environ.get("DP_MIXING_MODE", "native_bf16")
    _NATIVE_BF16 = False
    if mode == "native_bf16":
        cb_path = f"{_LIB_DIR}/libsezm_bf16_cb.so"
        if os.path.exists(cb_path):
            _lib_bf16_cb = ctypes.CDLL(cb_path)
            _lib_bf16_cb.get_bmm_native_bf16_cb.restype = ctypes.c_void_p
            _lib_bf16_cb.get_wgrad_native_bf16_cb.restype = ctypes.c_void_p
            bmm_fallback = _lib_bf16_cb.get_bmm_native_bf16_cb()
            wg_fallback = _lib_bf16_cb.get_wgrad_native_bf16_cb()
            _lib_mix.sezm_mixing_set_bmm_bf16_cb(bmm_fallback)
            _lib_mix.sezm_mixing_set_wgrad_bf16_cb(wg_fallback)
            try:
                from .triton_mixing import register_triton_bf16_bmm, register_triton_bf16_wgrad

                register_triton_bf16_bmm(_lib_mix, bmm_fallback)
                register_triton_bf16_wgrad(_lib_mix, wg_fallback)
            except Exception:  # noqa: BLE001
                pass
            _NATIVE_BF16 = True
    else:
        try:
            from .triton_mixing import register_triton_mixing

            register_triton_mixing(_lib_mix, mode=mode)
        except Exception:  # noqa: BLE001
            pass
    return True


def preallocate_workspace(
    bytes_needed: int = 32 << 20, device: torch.device | str | None = None
) -> tuple[int, int]:
    """Pre-allocate the per-device scratch buffer so MUSAGraph capture never lazily allocates."""
    if device is None:
        device = torch.device(f"musa:{torch.musa.current_device()}")
    elif isinstance(device, str):
        device = torch.device(device)
    ws = _WS_CACHE.get(device)
    if ws is None or ws.numel() < bytes_needed:
        ws = torch.empty(bytes_needed, device=device, dtype=torch.uint8)
        _WS_CACHE[device] = ws
    return ws.data_ptr(), ws.numel()


def get_ws(device: torch.device, bytes_needed: int = 32 << 20) -> tuple[int, int]:
    """Return ``(data_ptr, byte_size)`` for the device workspace buffer."""
    return preallocate_workspace(bytes_needed=bytes_needed, device=device)


def stream() -> int:
    """Return the active MUSA stream handle."""
    return torch.musa.current_stream().musa_stream


def ptr(t: torch.Tensor | None) -> int:
    """Return ``t.data_ptr()`` or ``0`` for ``None`` / empty tensors."""
    return 0 if (t is None or t.numel() == 0) else t.data_ptr()


def supports_float64() -> bool:
    """S5000 native SEZM kernels are float32-only."""
    return False


def libs() -> dict[str, Any]:
    """Return the loaded CDLL handles (raises RuntimeError if unavailable)."""
    if not _SEZM_LIBS_AVAILABLE:
        raise RuntimeError("Native SEZM libraries are not available")
    return {
        "rm": _lib_rm,
        "mix": _lib_mix,
        "comp": _lib_comp,
        "ss": _lib_ss,
        "fa": _lib_fa,
        "gp": _lib_gp,
        "zs": _lib_zs,
        "norm": _lib_norm,
    }


init_libs()
