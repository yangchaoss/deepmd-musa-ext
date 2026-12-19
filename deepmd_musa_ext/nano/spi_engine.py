# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-step ``deepmd.pt_expt`` training-engine SPI over the fused MUSA core.

``fast_nano`` accepts only validated DPA4C-Nano requests: the 17-parameter
Nano layout, ``HybridMuon``, ``batch_size="auto:1024"`` and a force/energy MSE
loss without intensive normalization.  Each accepted step extracts the live
weights into the R2-F multi-frame fused C++ forward+backward core
(``libdpa4c_train.so`` + ``dpa4c_train_kernels.mubin``) and returns the full
named gradient map; the host keeps ownership of clipping, the optimizer step
and checkpoints.  The R3-H C++ HybridMuon orthogonalizer is installed into the
host optimizer on the first accepted step so ``_batched_newton_schulz_orth``
(square) and the Gram orthogonalizer run through the R3-H kernels.

Every other request (a DPA4 parameter set, another optimizer, an out-of-range
batch shape or a non-MSE loss) is refused before any device state changes.
"""

from __future__ import annotations

import ctypes as _ct
import hashlib as _hashlib
import os as _os
from pathlib import Path as _Path
import sys as _sys
from typing import Any

API_VERSION = 1

FUSED_BUILD_ENV = "DP_MUSA_FUSED_BUILD"
HYBRIDMUON_BUILD_ENV = "DP_MUSA_HYBRIDMUON_BUILD"
DEBUG_ENV = "DP_MUSA_ENGINE_DEBUG"

# ---------------------------------------------------------------------------
# Flat 17-group layout (must match native/dpa4c_train_engine.cpp)
# ---------------------------------------------------------------------------
N_PARAMS = 28921
OFF_T = 0
T_STRIDE = 8
T_ROWS = 8
T_OFFSETS_GUARD = 64  # OFF_FREQS

T_SHAPE = (119, 8)
T_SUFFIX = "descriptor.type_embedding.adam_type_embedding"

# (short, live name suffix, shape, flat offset, flat size)
GROUPS = (
    ("freqs", "descriptor.radial_basis.adam_freqs", (1, 16), 64, 16),
    ("rad_w0", "descriptor.radial_embedding.layers.0.w", (16, 48), 80, 768),
    ("rad_w1", "descriptor.radial_embedding.layers.1.w", (24, 8), 848, 192),
    ("pf_w0", "descriptor.pair_film.network.layers.0.w", (16, 96), 1040, 1536),
    ("pf_w1", "descriptor.pair_film.network.layers.1.w", (48, 16), 2576, 768),
    ("al1", "descriptor.readout.channel_alignment.0.w", (4, 4), 3344, 16),
    ("al2", "descriptor.readout.channel_alignment.1.w", (4, 4), 3360, 16),
    ("pr2", "descriptor.readout.probe_projections.1.w", (4, 2), 3376, 8),
    ("fw0", "fitting_net.nets._module_networks.0.layers.0.w", (70, 96), 3384, 6720),
    ("fb0", "fitting_net.nets._module_networks.0.layers.0.b", (96,), 10104, 96),
    ("fw1", "fitting_net.nets._module_networks.0.layers.1.w", (96, 96), 10200, 9216),
    ("fb1", "fitting_net.nets._module_networks.0.layers.1.b", (96,), 19416, 96),
    ("fw2", "fitting_net.nets._module_networks.0.layers.2.w", (96, 96), 19512, 9216),
    ("fb2", "fitting_net.nets._module_networks.0.layers.2.b", (96,), 28728, 96),
    ("fw3", "fitting_net.nets._module_networks.0.layers.3.w", (96, 1), 28824, 96),
    ("fb3", "fitting_net.nets._module_networks.0.layers.3.b", (1,), 28920, 1),
)
GROUP_BY_SUFFIX = {suffix: (short, shape, off, size) for short, suffix, shape, off, size in GROUPS}

RCUT = 6.0
T_TYPE_COUNT = T_SHAPE[0]
N_DESC = 70

_MAX_FRAMES = 64
_MAX_ATOMS = 512
_MAX_K = 8

_I32P = _ct.POINTER(_ct.c_int32)
_F32P = _ct.POINTER(_ct.c_float)
_F64P = _ct.POINTER(_ct.c_double)
_VP = _ct.c_void_p

_CACHE_KEYS = (
    "row_ptr",
    "deg",
    "tloc",
    "div0",
    "inv_div0",
    "divp",
    "inv_divp",
    "f_target",
    "src",
    "dst",
    "pid",
    "r",
    "inv_r",
    "ux",
    "uy",
    "uz",
    "chi",
    "dchi",
)
_DTYPES = {
    "row_ptr": "i4",
    "deg": "i4",
    "tloc": "i4",
    "div0": "f4",
    "inv_div0": "f4",
    "divp": "f4",
    "inv_divp": "f4",
    "f_target": "f4",
    "src": "i4",
    "dst": "i4",
    "pid": "i4",
    "r": "f4",
    "inv_r": "f4",
    "ux": "f4",
    "uy": "f4",
    "uz": "f4",
    "chi": "f4",
    "dchi": "f4",
}


class _Unavailable(RuntimeError):
    """Raised when the private native builds are not present."""


def _build_dir(env_name: str, files: tuple[str, ...]) -> _Path:
    raw = _os.environ.get(env_name)
    if not raw:
        raise _Unavailable(f"{env_name} must point to the private native build")
    path = _Path(raw)
    missing = [name for name in files if not (path / name).is_file()]
    if missing:
        raise _Unavailable(f"{env_name} is missing {missing}")
    return path


def _i32(values) -> Any:
    import numpy as np

    return np.ascontiguousarray(values, dtype=np.int32)


def _f32(values) -> Any:
    import numpy as np

    return np.ascontiguousarray(values, dtype=np.float32)


class _FusedCore:
    """ctypes owner of one ``dpa4c_train`` engine instance."""

    def __init__(self, build_dir: _Path, mubin: str) -> None:
        lib = _ct.CDLL(str(build_dir / "libdpa4c_train.so"))
        lib.dpa4c_engine_create.restype = _VP
        lib.dpa4c_engine_create.argtypes = [_ct.c_char_p, _ct.c_int, _F32P, _F32P]
        lib.dpa4c_engine_upload_dataset.restype = _ct.c_int
        lib.dpa4c_engine_upload_dataset.argtypes = [
            _VP, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
            _I32P, _I32P, _I32P, _I32P, _F64P,
            _I32P, _I32P, _I32P, _F32P, _F32P, _F32P,
            _F32P, _F32P, _I32P, _I32P, _I32P, _F32P,
            _F32P, _F32P, _F32P, _F32P, _F32P, _F32P,
        ]
        for name in ("set_weights", "get_grads"):
            fn = getattr(lib, "dpa4c_engine_" + name)
            fn.argtypes = [_VP, _F32P]
            fn.restype = _ct.c_int
        lib.dpa4c_engine_accumulate_grads.argtypes = [
            _VP, _ct.c_int, _I32P, _ct.c_double, _ct.c_double, _ct.c_int,
        ]
        lib.dpa4c_engine_accumulate_grads.restype = _ct.c_int
        lib.dpa4c_engine_eval_frames.argtypes = [
            _VP, _ct.c_int, _ct.c_int, _I32P, _ct.c_double, _ct.c_double,
            _ct.c_int, _F64P,
        ]
        lib.dpa4c_engine_eval_frames.restype = _ct.c_int
        lib.dpa4c_engine_destroy.argtypes = [_VP]
        self._lib = lib
        self._mubin = str(build_dir / mubin).encode()
        self._handle = None

    @property
    def lib(self):
        return self._lib

    @property
    def handle(self):
        return self._handle

    def create(self, k: int, desc_mean: Any, desc_inv_std: Any) -> None:
        self.destroy()
        handle = self._lib.dpa4c_engine_create(
            self._mubin, int(k), _ptr_f32(desc_mean), _ptr_f32(desc_inv_std)
        )
        if not handle:
            raise _Unavailable("dpa4c_engine_create failed")
        self._handle = handle

    def destroy(self) -> None:
        if self._handle:
            self._lib.dpa4c_engine_destroy(self._handle)
            self._handle = None


def _ptr_i32(arr):
    return arr.ctypes.data_as(_I32P)


def _ptr_f32(arr):
    return arr.ctypes.data_as(_F32P)


def _ptr_f64(arr):
    return arr.ctypes.data_as(_F64P)


def _build_bundle(
    coord_row: Any,
    atype_row: Any,
    box_row: Any,
    energy: float,
    force_row: Any,
    nat: int,
    t_to_local: Any,
    k: int,
    out_bias_1d: Any,
) -> dict[str, Any]:
    """Build the per-frame dataset arrays for one live frame.

    Mirrors the frame body of ``native/bench_fused.build_batch`` so the fused
    core sees exactly the verified multi-frame CSR layout.
    """
    import numpy as np
    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph

    coord = np.ascontiguousarray(coord_row, dtype=np.float32)
    atype = np.ascontiguousarray(atype_row, dtype=np.int64)
    box = None if box_row is None else np.ascontiguousarray(box_row, dtype=np.float32)
    ng = build_neighbor_graph(coord[None], atype[None], box[None], RCUT)
    mask = np.asarray(ng.edge_mask)
    src = np.asarray(ng.edge_index[0])[mask].astype(np.int64)
    dst = np.asarray(ng.edge_index[1])[mask].astype(np.int64)
    ev = np.asarray(ng.edge_vec)[mask].astype(np.float32)

    if src.size:
        r = np.sqrt((ev * ev).sum(-1) + 1e-14).astype(np.float32)
        inv_r = (1.0 / r).astype(np.float32)
        u = ev * inv_r[:, None]
        u_env = np.clip((RCUT - r) / RCUT, 0.0, 1.0)
        x_env = 1.0 - u_env
        chi = ((u_env ** 4) * (1.0 + x_env * (4.0 + x_env * (
            10.0 + x_env * (20.0 + x_env * 35.0))))).astype(np.float32)
        dchi = (-(280.0 / RCUT) * (x_env ** 4) * (u_env ** 3)).astype(np.float32)
        order = np.argsort(dst, kind="stable")
        src, dst, r, inv_r, u, chi, dchi = (
            src[order], dst[order], r[order], inv_r[order], u[order],
            chi[order], dchi[order],
        )
    else:
        r = np.empty(0, np.float32)
        inv_r = np.empty(0, np.float32)
        u = np.empty((0, 3), np.float32)
        chi = np.empty(0, np.float32)
        dchi = np.empty(0, np.float32)

    tloc = t_to_local[atype.reshape(-1)].astype(np.int32)
    src_loc = (src % nat).astype(np.int32)
    dst_loc = (dst % nat).astype(np.int32)
    pid = (
        (tloc[dst] * k + tloc[src]).astype(np.int32)
        if src.size
        else np.empty(0, np.int32)
    )
    deg = np.bincount(dst_loc, minlength=nat).astype(np.int32)
    f_e = int(deg.sum())
    row_ptr = (np.cumsum(deg) - deg).astype(np.int32)

    c2 = chi.astype(np.float64) ** 2
    d0 = np.bincount(dst_loc, weights=c2, minlength=nat)
    dp = np.bincount(dst_loc, weights=c2 * c2, minlength=nat)
    div0 = np.sqrt(d0 + 0.25).astype(np.float32)
    divp = np.sqrt(dp + 0.25).astype(np.float32)

    return {
        "nat": int(nat),
        "f_E": f_e,
        "e_adj": float(energy) - float(out_bias_1d[atype].sum()),
        "row_ptr": row_ptr,
        "deg": deg,
        "tloc": tloc,
        "div0": div0,
        "inv_div0": (1.0 / div0).astype(np.float32),
        "divp": divp,
        "inv_divp": (1.0 / divp).astype(np.float32),
        "f_target": np.ascontiguousarray(force_row.reshape(-1, 3), dtype=np.float32),
        "src": src_loc,
        "dst": dst_loc,
        "pid": pid,
        "r": r,
        "inv_r": inv_r,
        "ux": np.ascontiguousarray(u[:, 0]),
        "uy": np.ascontiguousarray(u[:, 1]),
        "uz": np.ascontiguousarray(u[:, 2]),
        "chi": chi,
        "dchi": dchi,
    }


def _assemble(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    frame_atom_off: list[int] = []
    frame_n: list[int] = []
    frame_edge_off: list[int] = []
    frame_e: list[int] = []
    frame_e_adj: list[float] = []
    parts: dict[str, list[Any]] = {key: [] for key in _CACHE_KEYS}
    atom_off = 0
    edge_off = 0
    for bundle in bundles:
        frame_atom_off.append(atom_off)
        frame_n.append(bundle["nat"])
        frame_edge_off.append(edge_off)
        frame_e.append(bundle["f_E"])
        frame_e_adj.append(bundle["e_adj"])
        for key in _CACHE_KEYS:
            parts[key].append(bundle[key])
        atom_off += bundle["nat"]
        edge_off += bundle["f_E"]
    out: dict[str, Any] = {
        "num_frames": len(bundles),
        "total_atoms": atom_off,
        "total_edges": edge_off,
        "frame_atom_off": _i32(frame_atom_off),
        "frame_N": _i32(frame_n),
        "frame_edge_off": _i32(frame_edge_off),
        "frame_E": _i32(frame_e),
        "frame_e_adj": np.ascontiguousarray(frame_e_adj, dtype=np.float64),
    }
    for key in _CACHE_KEYS:
        dtype = _DTYPES[key]
        out[key] = np.ascontiguousarray(
            np.concatenate(parts[key]), dtype=np.int32 if dtype == "i4" else np.float32
        )
    return out


def _upload_args(ds: dict[str, Any]):
    return (
        _ptr_i32(ds["frame_atom_off"]),
        _ptr_i32(ds["frame_N"]),
        _ptr_i32(ds["frame_edge_off"]),
        _ptr_i32(ds["frame_E"]),
        _ptr_f64(ds["frame_e_adj"]),
        _ptr_i32(ds["row_ptr"]),
        _ptr_i32(ds["deg"]),
        _ptr_i32(ds["tloc"]),
        _ptr_f32(ds["div0"]),
        _ptr_f32(ds["inv_div0"]),
        _ptr_f32(ds["divp"]),
        _ptr_f32(ds["inv_divp"]),
        _ptr_f32(ds["f_target"].reshape(-1)),
        _ptr_i32(ds["src"]),
        _ptr_i32(ds["dst"]),
        _ptr_i32(ds["pid"]),
        _ptr_f32(ds["r"]),
        _ptr_f32(ds["inv_r"]),
        _ptr_f32(ds["ux"]),
        _ptr_f32(ds["uy"]),
        _ptr_f32(ds["uz"]),
        _ptr_f32(ds["chi"]),
        _ptr_f32(ds["dchi"]),
    )


def _scalar(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().item()
    return float(value)


class FastNanoEngine:
    """``deepmd.pt_expt`` training engine routing real steps to the fused core."""

    api_version = API_VERSION

    def __init__(self) -> None:
        fused_dir = _build_dir(
            FUSED_BUILD_ENV, ("libdpa4c_train.so", "dpa4c_train_kernels.mubin")
        )
        hybrid_dir = _build_dir(
            HYBRIDMUON_BUILD_ENV, ("hybridmuon_ns5.mubin", "libmusa_driver_bridge.so")
        )
        self._fused_dir = fused_dir
        self._hybrid_dir = hybrid_dir
        self._core: _FusedCore | None = None
        self._active: list[int] = []
        self._k = 0
        self._tloc_map = None
        self._bundle_cache: dict[bytes, dict[str, Any]] = {}
        self._orth = None
        # Static validation state: the parameter layout, loss configuration and
        # model buffers are identical across every step of one training run, so
        # their verdict is reused until the layout or the model object changes.
        self._static_cache: dict[Any, int] = {}
        self._type_count_cache: dict[int, int] = {}
        self._buffers_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._checked_request_id: int | None = None
        self.receipt: dict[str, Any] = {
            "engine": "fast_nano",
            "api_version": API_VERSION,
            "steps": 0,
            "frames": 0,
            "atoms": 0,
            "cache_misses": 0,
            "cache_hits": 0,
            "supports_checked": 0,
            "supports_refused": 0,
            "refusal_reasons": {},
            "engine_recreates": 0,
            "last_loss": None,
            "last_rmse_e": None,
            "last_rmse_f": None,
        }

    # -- capability gate ---------------------------------------------------
    def supports(self, request: Any) -> bool:
        self.receipt["supports_checked"] += 1
        try:
            self._check(request)
        except Exception as exc:  # noqa: BLE001 - fail closed, never raise
            reason = f"{type(exc).__name__}: {exc}"
            reasons = self.receipt["refusal_reasons"]
            if len(reasons) < 16:
                reasons[reason] = reasons.get(reason, 0) + 1
            if _os.environ.get(DEBUG_ENV):
                print(f"[fast_nano] refuse: {reason}", file=_sys.stderr, flush=True)
            self.receipt["supports_refused"] += 1
            return False
        # The caller hands the just-validated request object to ``train_step``,
        # so the identical verdict is reused instead of re-running the checks.
        self._checked_request_id = id(request)
        return True

    def _check(self, request: Any) -> None:
        """Validate one step request, reusing the static verdict when it repeats.

        The static structure (parameter layout, optimizer, batch mode, loss
        configuration and model buffers) is checked once per distinct
        signature; the live per-frame data is always checked.  A model or
        parameter-layout change gives a new signature and forces a full
        re-check, so the DPA4 fail-closed contract is untouched.
        """
        import torch

        ntypes = self._validated_static(request)

        inputs = request.inputs
        labels = request.labels
        for key in ("coord", "atype"):
            if key not in inputs:
                raise ValueError(f"input {key!r} is missing")
        coord = inputs["coord"]
        atype = inputs["atype"]
        box = inputs.get("box")
        if coord.ndim != 2 or atype.ndim != 2:
            raise ValueError("coord and atype must be 2-D frame batches")
        nframes, nat = int(atype.shape[0]), int(atype.shape[1])
        if not 1 <= nframes <= _MAX_FRAMES:
            raise ValueError(f"frame count {nframes} is out of range")
        if not 1 <= nat <= _MAX_ATOMS:
            raise ValueError(f"atom count {nat} is out of range")
        if int(coord.shape[0]) != nframes or int(coord.shape[1]) != nat * 3:
            raise ValueError(f"coord shape {tuple(coord.shape)} does not match {nframes}x{nat}")
        if atype.dtype != torch.int64:
            raise ValueError("atype must be int64")
        if box is None:
            raise ValueError("a periodic box is required")
        if box.ndim != 2 or int(box.shape[0]) != nframes or int(box.shape[1]) != 9:
            raise ValueError(f"box shape {tuple(box.shape)} is not ({nframes}, 9)")
        if int(atype.min()) < 0 or int(atype.max()) >= ntypes:
            raise ValueError("atom types exceed the per-type energy bias table")
        num_types = int(torch.unique(atype).numel())
        if not 1 <= num_types <= _MAX_K:
            raise ValueError(f"active type count {num_types} is out of range")
        if int(coord.shape[0]) > 0 and not bool(torch.isfinite(coord).all()):
            raise ValueError("non-finite coordinates")

        for key in ("energy", "force"):
            if key not in labels:
                raise ValueError(f"label {key!r} is missing")
        energy = labels["energy"]
        force = labels["force"]
        if int(energy.numel()) != nframes:
            raise ValueError("energy label does not match the frame count")
        if int(force.numel()) != nframes * nat * 3:
            raise ValueError("force label does not match the frame shape")
        natoms = labels.get("natoms")
        if natoms is None:
            raise ValueError("natoms label is missing")
        if int(natoms.shape[0]) != nframes:
            raise ValueError("natoms label does not match the frame count")
        rows = natoms.reshape(nframes, -1)[:, 0]
        if bool((rows != nat).any()):
            raise ValueError("padded frames are not supported")
        if _scalar(labels.get("find_energy", 1.0)) == 0.0:
            raise ValueError("energy term is disabled")
        if _scalar(labels.get("find_force", 1.0)) == 0.0:
            raise ValueError("force term is disabled")

    def _validated_static(self, request: Any) -> int:
        """Return the per-type energy bias count after static validation."""
        import torch

        wrapper = request.wrapper
        model = wrapper.model[request.task_key]
        loss = wrapper.loss[request.task_key]
        signature = (
            request.optimizer_name,
            request.batch_size,
            request.task_key,
            id(model),
            id(loss),
            tuple(
                (
                    name,
                    id(parameter),
                    tuple(parameter.shape),
                    parameter.dtype,
                    parameter.device.type,
                    bool(parameter.requires_grad),
                )
                for name, parameter in request.parameters.items()
            ),
        )
        cached = self._static_cache.get(signature)
        if cached is not None:
            return cached

        if request.optimizer_name != "HybridMuon":
            raise ValueError(f"optimizer {request.optimizer_name!r} is not HybridMuon")
        if request.batch_size != "auto:1024":
            raise ValueError(f"batch_size {request.batch_size!r} is not auto:1024")
        names = self._match_parameters(request.parameters)
        if len(names) != 17:
            raise ValueError(f"expected 17 Nano parameters, got {len(names)}")
        for name, parameter in request.parameters.items():
            if not parameter.requires_grad:
                raise ValueError(f"parameter {name!r} does not require grad")
            if parameter.dtype != torch.float32:
                raise ValueError(f"parameter {name!r} is not float32")
            if parameter.device.type != "musa":
                raise ValueError(f"parameter {name!r} is not on MUSA")
        ntypes = self._type_count(model)

        if not bool(getattr(loss, "has_e", True)) or not bool(getattr(loss, "has_f", True)):
            raise ValueError("loss must use both energy and force")
        if bool(getattr(loss, "use_huber", False)):
            raise ValueError("Huber loss is not supported")
        if str(getattr(loss, "loss_func", "mse")) != "mse":
            raise ValueError("only the MSE loss is supported")
        if bool(getattr(loss, "intensive_ener_virial", False)):
            raise ValueError("intensive energy normalization is not supported")
        for key in ("start_pref_e", "limit_pref_e", "start_pref_f", "limit_pref_f",
                    "starter_learning_rate"):
            if getattr(loss, key, None) is None:
                raise ValueError(f"loss attribute {key!r} is missing")
        if self._orth is not None and request.wrapper is None:
            raise ValueError("missing wrapper")

        if len(self._static_cache) >= 32:
            self._static_cache.clear()
        self._static_cache[signature] = ntypes
        return ntypes

    @staticmethod
    def _match_parameters(parameters: Any) -> dict[str, Any]:
        import torch

        matched: dict[str, Any] = {}
        for name, parameter in parameters.items():
            if name.endswith(T_SUFFIX):
                if tuple(parameter.shape) != T_SHAPE:
                    raise ValueError(f"type embedding shape {tuple(parameter.shape)}")
                key = "T"
            else:
                found = None
                for suffix, entry in GROUP_BY_SUFFIX.items():
                    if name.endswith(suffix):
                        found = entry
                        break
                if found is None:
                    raise ValueError(f"unexpected parameter {name!r}")
                short, shape, _off, _size = found
                if tuple(parameter.shape) != shape:
                    raise ValueError(
                        f"parameter {name!r} has shape {tuple(parameter.shape)}, expected {shape}"
                    )
                key = short
            if key in matched:
                raise ValueError(f"duplicate parameter {key!r}")
            if not torch.is_tensor(parameter):
                raise ValueError(f"parameter {key!r} is not a tensor")
            matched[key] = parameter
        return matched

    # -- HybridMuon C++ hook ----------------------------------------------
    def _install_hybrid_hook(self) -> None:
        if self._orth is not None:
            return
        from .native_hybridmuon_ns5 import NativeHybridMuonNS5Orthogonalizer

        orth = NativeHybridMuonNS5Orthogonalizer(self._hybrid_dir)
        import deepmd.pt.optimizer.hybrid_muon as hybrid_muon

        gram_cls = hybrid_muon._GramNewtonSchulzOrthogonalizer
        eager_impl = gram_cls._orthogonalize_impl
        eager_orth = gram_cls()
        orth.bind_native_fallback(lambda x: eager_impl(eager_orth, x))

        def _gram_hook(instance: Any, x: Any) -> Any:
            return orth(x)

        gram_cls._orthogonalize_impl = _gram_hook
        orth.install_folded_step()
        self._orth = orth
        self.receipt["hybrid"] = orth.receipt
        self.receipt["hybrid_hook"] = {
            "gram": "_GramNewtonSchulzOrthogonalizer._orthogonalize_impl",
            "square": "_batched_newton_schulz_orth",
            "build_dir": str(self._hybrid_dir),
        }

    # -- per-step objective ------------------------------------------------
    def _ensure_engine(self, active: list[int], mean: Any, inv_std: Any) -> None:
        import numpy as np

        if self._core is None:
            self._core = _FusedCore(self._fused_dir, "dpa4c_train_kernels.mubin")
        if self._active != active or self._core.handle is None:
            self._active = list(active)
            self._k = len(self._active)
            self._core.create(self._k, mean, inv_std)
            self._tloc_map = np.full(T_TYPE_COUNT, -1, dtype=np.int32)
            self._tloc_map[self._active] = np.arange(self._k, dtype=np.int32)
            self._bundle_cache.clear()
            self.receipt["engine_recreates"] += 1
            self.receipt["active_types"] = list(self._active)

    def _type_count(self, model: Any) -> int:
        count = self._type_count_cache.get(id(model))
        if count is None:
            for name, tensor in model.state_dict().items():
                if name.endswith("out_bias"):
                    count = int(tensor.numel())
                    break
            else:
                raise ValueError("energy bias table is missing")
            self._type_count_cache[id(model)] = count
        return count

    def _buffers(self, model: Any) -> tuple[Any, Any, Any]:
        cached = self._buffers_cache.get(id(model))
        if cached is not None:
            return cached
        import numpy as np

        found: dict[str, Any] = {}
        for name, tensor in model.state_dict().items():
            if name.endswith("descriptor.mean"):
                found["mean"] = tensor
            elif name.endswith("descriptor.stddev"):
                found["stddev"] = tensor
            elif name.endswith("out_bias"):
                found["out_bias"] = tensor
        for key in ("mean", "stddev", "out_bias"):
            if key not in found:
                raise ValueError(f"model buffer for {key!r} is missing")
        mean = found["mean"].detach().to("cpu").numpy().astype(np.float32).reshape(-1)
        stddev = found["stddev"].detach().to("cpu").numpy().astype(np.float64).reshape(-1)
        out_bias = (
            found["out_bias"].detach().to("cpu").numpy().astype(np.float64).reshape(-1)
        )
        if mean.size != N_DESC or stddev.size != N_DESC:
            raise ValueError("descriptor statistics do not have 70 channels")
        if not 1 <= out_bias.size <= T_TYPE_COUNT:
            raise ValueError("energy bias table has no per-type entries")
        result = (
            np.ascontiguousarray(mean, dtype=np.float32),
            np.ascontiguousarray(1.0 / stddev, dtype=np.float32),
            out_bias,
        )
        self._buffers_cache[id(model)] = result
        return result

    def _weights_flat(self, params: dict[str, Any], active: Any) -> Any:
        import numpy as np
        import torch

        device = params["T"].device
        index = torch.as_tensor(active, dtype=torch.long, device=device)
        pieces = [params["T"].index_select(0, index).reshape(-1)]
        for short, _suffix, _shape, _off, _size in GROUPS:
            pieces.append(params[short].reshape(-1))
        flat = torch.cat(pieces).detach().to("cpu", torch.float32).numpy()
        w = np.zeros(N_PARAMS, dtype=np.float32)
        k8 = self._k * T_STRIDE
        w[OFF_T:OFF_T + k8] = flat[:k8]
        w[T_OFFSETS_GUARD:] = flat[k8:]
        return w

    def train_step(self, request: Any):
        import numpy as np
        import torch

        from deepmd.pt_expt.engine_spi import TrainingEngineResult

        if id(request) != self._checked_request_id:
            self._check(request)
        self._install_hybrid_hook()

        params = self._match_parameters(request.parameters)
        mean, inv_std, out_bias = self._buffers(request.wrapper.model[request.task_key])
        loss = request.wrapper.loss[request.task_key]

        inputs = request.inputs
        labels = request.labels

        def host(tensor: Any, dtype: Any = None) -> Any:
            array = tensor.detach().to("cpu").contiguous().numpy()
            return array if dtype is None else array.astype(dtype, copy=False)

        coord = host(inputs["coord"], np.float32).reshape(int(inputs["atype"].shape[0]), -1)
        atype = host(inputs["atype"], np.int64)
        box = host(inputs["box"], np.float32)
        nframes = int(atype.shape[0])
        nat = int(atype.shape[1])
        energy = host(labels["energy"], np.float64).reshape(-1)
        force = host(labels["force"], np.float32).reshape(nframes, nat * 3)

        batch_types = sorted(int(v) for v in np.unique(atype))
        active = sorted(set(self._active) | set(batch_types))
        self._ensure_engine(active, mean, inv_std)
        tloc_map = self._tloc_map
        k = self._k

        bundles = []
        for frame in range(nframes):
            digest = _hashlib.blake2b(digest_size=16)
            digest.update(np.ascontiguousarray(coord[frame]).tobytes())
            digest.update(np.ascontiguousarray(atype[frame]).tobytes())
            digest.update(np.ascontiguousarray(box[frame]).tobytes())
            digest.update(np.float64(energy[frame]).tobytes())
            digest.update(np.ascontiguousarray(force[frame]).tobytes())
            key = digest.digest()
            bundle = self._bundle_cache.get(key)
            if bundle is None:
                bundle = _build_bundle(
                    coord[frame].reshape(nat, 3),
                    atype[frame],
                    box[frame],
                    float(energy[frame]),
                    force[frame],
                    nat,
                    tloc_map,
                    k,
                    out_bias,
                )
                self._bundle_cache[key] = bundle
                self.receipt["cache_misses"] += 1
            else:
                self.receipt["cache_hits"] += 1
            bundles.append(bundle)

        lr = float(request.learning_rate)
        ratio = lr / float(loss.starter_learning_rate)
        find_e = _scalar(labels.get("find_energy", 1.0))
        find_f = _scalar(labels.get("find_force", 1.0))
        pref_e = find_e * (
            float(loss.limit_pref_e)
            + (float(loss.start_pref_e) - float(loss.limit_pref_e)) * ratio
        )
        pref_f = find_f * (
            float(loss.limit_pref_f)
            + (float(loss.start_pref_f) - float(loss.limit_pref_f)) * ratio
        )

        ds = _assemble(bundles)
        core = self._core
        lib = core.lib
        handle = core.handle
        rc = lib.dpa4c_engine_upload_dataset(
            handle,
            0,
            ds["num_frames"],
            ds["total_atoms"],
            ds["total_edges"],
            *_upload_args(ds),
        )
        if rc != 0:
            raise RuntimeError(f"dpa4c_engine_upload_dataset failed ({rc})")

        w = self._weights_flat(params, active)
        if lib.dpa4c_engine_set_weights(handle, _ptr_f32(w)) != 0:
            raise RuntimeError("dpa4c_engine_set_weights failed")

        frame_ids = _i32(np.arange(nframes, dtype=np.int32))
        if lib.dpa4c_engine_accumulate_grads(
            handle, nframes, _ptr_i32(frame_ids), pref_e, pref_f, 1
        ) != 0:
            raise RuntimeError("dpa4c_engine_accumulate_grads failed")

        g_flat = np.zeros(N_PARAMS, dtype=np.float32)
        if lib.dpa4c_engine_get_grads(handle, _ptr_f32(g_flat)) != 0:
            raise RuntimeError("dpa4c_engine_get_grads failed")

        rmse = np.zeros(3, dtype=np.float64)
        if lib.dpa4c_engine_eval_frames(
            handle, 0, nframes, _ptr_i32(frame_ids), pref_e, pref_f, 1, _ptr_f64(rmse)
        ) != 0:
            raise RuntimeError("dpa4c_engine_eval_frames failed")

        device = params["T"].device
        k8 = k * T_STRIDE
        g_flat_gpu = torch.from_numpy(g_flat).to(device)
        index = torch.as_tensor(active, dtype=torch.long, device=device)
        grad_t = torch.zeros_like(params["T"])
        grad_t.index_copy_(
            0, index, g_flat_gpu[OFF_T:OFF_T + k8].reshape(k, T_STRIDE)
        )
        grads: dict[str, Any] = {"T": grad_t}
        for short, _suffix, shape, off, size in GROUPS:
            grads[short] = g_flat_gpu[off:off + size].reshape(shape).clone()

        param_grads: dict[str, Any] = {}
        for name in request.parameters:
            if name.endswith(T_SUFFIX):
                param_grads[name] = grad_t
            else:
                for suffix, entry in GROUP_BY_SUFFIX.items():
                    if name.endswith(suffix):
                        param_grads[name] = grads[entry[0]]
                        break

        loss_value = float(rmse[2])
        loss_tensor = torch.tensor(loss_value, dtype=torch.float32, device=device)
        metrics = {
            "rmse_e": float(rmse[0]),
            "rmse_f": float(rmse[1]),
            "rmse": float(np.sqrt(max(loss_value, 0.0))),
        }
        self.receipt["steps"] += 1
        self.receipt["frames"] += nframes
        self.receipt["atoms"] += int(ds["total_atoms"])
        self.receipt["last_loss"] = loss_value
        self.receipt["last_rmse_e"] = float(rmse[0])
        self.receipt["last_rmse_f"] = float(rmse[1])
        self.receipt["last_pref"] = [float(pref_e), float(pref_f)]
        return TrainingEngineResult(
            loss=loss_tensor, metrics=metrics, param_grads=param_grads
        )


def fast_nano_factory() -> FastNanoEngine:
    return FastNanoEngine()
