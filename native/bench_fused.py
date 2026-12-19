#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standalone throughput/accuracy harness for the fused MUSA C++ training core.

Loads ``libdpa4c_train.so`` + ``dpa4c_train_kernels.mubin`` built from this
directory, builds a flat multi-frame CSR batch directly from the A01 raw data,
uploads it once and times steady-state steps.  The engine accumulates the whole
batch's gradients and emits the standard flat 17-group parameter gradient.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np

# Flat parameter layout (must match dpa4c_train_kernels.mu / dpa4c_train_engine.cpp)
OFF_T = 0
OFF_FREQS = 64
OFF_RAD_W0 = 80
OFF_RAD_W1 = 848
OFF_PF_W0 = 1040
OFF_PF_W1 = 2576
OFF_AL1 = 3344
OFF_AL2 = 3360
OFF_PR2 = 3376
OFF_FW0 = 3384
OFF_FB0 = 10104
OFF_FW1 = 10200
OFF_FB1 = 19416
OFF_FW2 = 19512
OFF_FB2 = 28728
OFF_FW3 = 28824
OFF_FB3 = 28920
N_PARAMS = 28921

SLICES = (
    ("freqs", OFF_FREQS, 16),
    ("rad_w0", OFF_RAD_W0, 768),
    ("rad_w1", OFF_RAD_W1, 192),
    ("pf_w0", OFF_PF_W0, 1536),
    ("pf_w1", OFF_PF_W1, 768),
    ("al1", OFF_AL1, 16),
    ("al2", OFF_AL2, 16),
    ("pr2", OFF_PR2, 8),
    ("fw0", OFF_FW0, 6720),
    ("fb0", OFF_FB0, 96),
    ("fw1", OFF_FW1, 9216),
    ("fb1", OFF_FB1, 96),
    ("fw2", OFF_FW2, 9216),
    ("fb2", OFF_FB2, 96),
    ("fw3", OFF_FW3, 96),
    ("fb3", OFF_FB3, 1),
)

_P = "model.Default.atomic_model."
MODEL_KEYS = {
    "T": _P + "descriptor.type_embedding.adam_type_embedding",
    "freqs": _P + "descriptor.radial_basis.adam_freqs",
    "rad_w0": _P + "descriptor.radial_embedding.layers.0.w",
    "rad_w1": _P + "descriptor.radial_embedding.layers.1.w",
    "pf_w0": _P + "descriptor.pair_film.network.layers.0.w",
    "pf_w1": _P + "descriptor.pair_film.network.layers.1.w",
    "al1": _P + "descriptor.readout.channel_alignment.0.w",
    "al2": _P + "descriptor.readout.channel_alignment.1.w",
    "pr2": _P + "descriptor.readout.probe_projections.1.w",
    "fw0": _P + "fitting_net.nets._networks.0.layers.0.w",
    "fb0": _P + "fitting_net.nets._networks.0.layers.0.b",
    "fw1": _P + "fitting_net.nets._networks.0.layers.1.w",
    "fb1": _P + "fitting_net.nets._networks.0.layers.1.b",
    "fw2": _P + "fitting_net.nets._networks.0.layers.2.w",
    "fb2": _P + "fitting_net.nets._networks.0.layers.2.b",
    "fw3": _P + "fitting_net.nets._networks.0.layers.3.w",
    "fb3": _P + "fitting_net.nets._networks.0.layers.3.b",
    "mean": _P + "descriptor.mean",
    "stddev": _P + "descriptor.stddev",
    "out_bias": _P + "out_bias",
}

_I32P = ct.POINTER(ct.c_int32)
_F32P = ct.POINTER(ct.c_float)
_F64P = ct.POINTER(ct.c_double)
_VP = ct.c_void_p


def f32(arr):
    return np.ascontiguousarray(arr, dtype=np.float32)


def i32(arr):
    return np.ascontiguousarray(arr, dtype=np.int32)


def ptr_i32(arr):
    return arr.ctypes.data_as(_I32P)


def ptr_f32(arr):
    return arr.ctypes.data_as(_F32P)


def ptr_f64(arr):
    return arr.ctypes.data_as(_F64P)


def load_lib(build_dir: Path):
    lib = ct.CDLL(str(build_dir / "libdpa4c_train.so"))
    lib.dpa4c_engine_create.restype = _VP
    lib.dpa4c_engine_create.argtypes = [ct.c_char_p, ct.c_int, _F32P, _F32P]
    lib.dpa4c_engine_upload_dataset.restype = ct.c_int
    lib.dpa4c_engine_upload_dataset.argtypes = [_VP, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                                _I32P, _I32P, _I32P, _I32P, _F64P,
                                                _I32P, _I32P, _I32P, _F32P, _F32P, _F32P,
                                                _F32P, _F32P, _I32P, _I32P, _I32P, _F32P,
                                                _F32P, _F32P, _F32P, _F32P, _F32P, _F32P]
    lib.dpa4c_engine_set_weights.argtypes = [_VP, _F32P]
    lib.dpa4c_engine_set_weights.restype = ct.c_int
    lib.dpa4c_engine_get_weights.argtypes = [_VP, _F32P]
    lib.dpa4c_engine_get_weights.restype = ct.c_int
    lib.dpa4c_engine_get_grads.argtypes = [_VP, _F32P]
    lib.dpa4c_engine_get_grads.restype = ct.c_int
    lib.dpa4c_engine_run_steps.restype = ct.c_int
    lib.dpa4c_engine_run_steps.argtypes = [_VP, ct.c_int, ct.c_int, ct.c_int, _I32P, _F32P,
                                           _F64P, _F64P, ct.c_int, ct.c_float, ct.c_float,
                                           ct.c_float, _F32P]
    lib.dpa4c_engine_destroy.argtypes = [_VP]
    return lib


def read_system(root: Path, sys_name: str):
    sys_dir = root / sys_name
    set_dir = sorted(p for p in sys_dir.iterdir() if p.name.startswith("set."))[0]
    atype = np.loadtxt(sys_dir / "type.raw", dtype=np.int64)
    coord = np.load(set_dir / "coord.npy").astype(np.float64)
    energy = np.load(set_dir / "energy.npy").astype(np.float64).reshape(-1)
    force = np.load(set_dir / "force.npy").astype(np.float64).reshape(energy.size, -1, 3)
    box_path = set_dir / "box.npy"
    box = np.load(box_path).astype(np.float64).reshape(energy.size, 9) if box_path.exists() else None
    nat = atype.size
    coord = coord.reshape(energy.size, nat, 3)
    return {"atype": atype, "nat": nat, "coord": coord, "energy": energy, "force": force, "box": box}


def build_batch(systems, frame_selector, rcut: float, t_to_local, active_types, K, out_bias_1d):
    """Build the flat multi-frame dataset arrays consumed by the C++ engine."""
    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph

    frame_atom_off, frame_N, frame_edge_off, frame_E, frame_e_adj = [], [], [], [], []
    a_row_ptr, a_deg, a_tloc, a_div0, a_inv_div0, a_divp, a_inv_divp, a_f_target = (
        [] for _ in range(8)
    )
    e_src, e_dst, e_pid, e_r, e_inv_r = ([] for _ in range(5))
    e_ux, e_uy, e_uz, e_chi, e_dchi = ([] for _ in range(5))

    atom_off = 0
    edge_off = 0
    frames = []
    for system in systems:
        nat = system["nat"]
        for fid in frame_selector(system):
            coord = system["coord"][fid][None]
            atype = system["atype"][None]
            box = None if system["box"] is None else system["box"][fid][None]
            ng = build_neighbor_graph(coord, atype, box, rcut)
            mask = np.asarray(ng.edge_mask)
            src = np.asarray(ng.edge_index[0])[mask].astype(np.int64)
            dst = np.asarray(ng.edge_index[1])[mask].astype(np.int64)
            ev = np.asarray(ng.edge_vec)[mask].astype(np.float32)

            if src.size:
                r = np.sqrt((ev * ev).sum(-1) + 1e-14).astype(np.float32)
                inv_r = (1.0 / r).astype(np.float32)
                u = ev * inv_r[:, None]
                u_env = np.clip((rcut - r) / rcut, 0.0, 1.0)
                x_env = 1.0 - u_env
                chi = ((u_env ** 4) * (1.0 + x_env * (4.0 + x_env * (
                    10.0 + x_env * (20.0 + x_env * 35.0))))).astype(np.float32)
                dchi = (-(280.0 / rcut) * (x_env ** 4) * (u_env ** 3)).astype(np.float32)
                order = np.argsort(dst, kind="stable")
                src, dst, r, inv_r, u, chi, dchi = (
                    src[order], dst[order], r[order], inv_r[order], u[order], chi[order], dchi[order]
                )
            else:
                r = np.empty(0, np.float32); inv_r = np.empty(0, np.float32)
                u = np.empty((0, 3), np.float32); chi = np.empty(0, np.float32)
                dchi = np.empty(0, np.float32)

            tloc = t_to_local[atype.reshape(-1)].astype(np.int32)
            src_loc = (src % nat).astype(np.int32)
            dst_loc = (dst % nat).astype(np.int32)
            pid = (tloc[dst] * K + tloc[src]).astype(np.int32) if src.size else np.empty(0, np.int32)
            deg = np.bincount(dst_loc, minlength=nat).astype(np.int32)
            f_E = int(deg.sum())
            row_ptr = (np.cumsum(deg) - deg).astype(np.int32)

            c2 = chi.astype(np.float64) ** 2
            d0 = np.bincount(dst_loc, weights=c2, minlength=nat)
            dp = np.bincount(dst_loc, weights=c2 * c2, minlength=nat)
            div0 = np.sqrt(d0 + 0.25).astype(np.float32)
            divp = np.sqrt(dp + 0.25).astype(np.float32)

            frame_atom_off.append(atom_off)
            frame_N.append(nat)
            frame_edge_off.append(edge_off)
            frame_E.append(f_E)
            frame_e_adj.append(float(system["energy"][fid]) - float(out_bias_1d[system["atype"]].sum()))

            a_row_ptr.append(row_ptr); a_deg.append(deg); a_tloc.append(tloc)
            a_div0.append(div0); a_inv_div0.append((1.0 / div0).astype(np.float32))
            a_divp.append(divp); a_inv_divp.append((1.0 / divp).astype(np.float32))
            a_f_target.append(system["force"][fid].reshape(-1, 3).astype(np.float32))

            e_src.append(src_loc); e_dst.append(dst_loc); e_pid.append(pid)
            e_r.append(r); e_inv_r.append(inv_r)
            e_ux.append(np.ascontiguousarray(u[:, 0])); e_uy.append(np.ascontiguousarray(u[:, 1]))
            e_uz.append(np.ascontiguousarray(u[:, 2])); e_chi.append(chi); e_dchi.append(dchi)

            atom_off += nat
            edge_off += f_E
            frames.append((nat, f_E))

    cat = lambda lst, dt: np.ascontiguousarray(np.concatenate(lst), dtype=dt) if lst else np.zeros(0, dt)
    return {
        "num_frames": len(frames),
        "total_atoms": atom_off,
        "total_edges": edge_off,
        "frame_atom_off": i32(frame_atom_off), "frame_N": i32(frame_N),
        "frame_edge_off": i32(frame_edge_off), "frame_E": i32(frame_E),
        "frame_e_adj": np.ascontiguousarray(frame_e_adj, dtype=np.float64),
        "a_row_ptr": cat(a_row_ptr, np.int32), "a_deg": cat(a_deg, np.int32),
        "a_tloc": cat(a_tloc, np.int32), "a_div0": cat(a_div0, np.float32),
        "a_inv_div0": cat(a_inv_div0, np.float32), "a_divp": cat(a_divp, np.float32),
        "a_inv_divp": cat(a_inv_divp, np.float32),
        "a_f_target": np.ascontiguousarray(np.concatenate(a_f_target, axis=0), dtype=np.float32)
        if a_f_target else np.zeros((0, 3), np.float32),
        "e_src": cat(e_src, np.int32), "e_dst": cat(e_dst, np.int32), "e_pid": cat(e_pid, np.int32),
        "e_r": cat(e_r, np.float32), "e_inv_r": cat(e_inv_r, np.float32),
        "e_ux": cat(e_ux, np.float32), "e_uy": cat(e_uy, np.float32), "e_uz": cat(e_uz, np.float32),
        "e_chi": cat(e_chi, np.float32), "e_dchi": cat(e_dchi, np.float32),
    }


def build_batch_npz(path, frames, rcut, t_to_local, active_types, K, out_bias_1d):
    """Build the flat dataset arrays from a reference CSR NPZ, preserving the
    exact row/neighbor order and the ghost-first edge-vector arithmetic used by
    the PyTorch reference path."""
    with np.load(path, allow_pickle=False) as archive:
        atype_all = np.asarray(archive["atype"])
        coord_all = np.asarray(archive["coord"])
        cell_all = np.asarray(archive["cell"])
        energy_all = np.asarray(archive["energy"]).reshape(-1)
        force_all = np.asarray(archive["force"])
        row_ptr_all = np.asarray(archive["row_ptr"])
        edge_offsets = np.asarray(archive["edge_offsets"])
        col_idx_all = np.asarray(archive["col_idx"])
        shift_all = np.asarray(archive["shift"])

    frame_atom_off, frame_N, frame_edge_off, frame_E, frame_e_adj = [], [], [], [], []
    a_row_ptr, a_deg, a_tloc, a_div0, a_inv_div0, a_divp, a_inv_divp, a_f_target = (
        [] for _ in range(8)
    )
    e_src, e_dst, e_pid, e_r, e_inv_r = ([] for _ in range(5))
    e_ux, e_uy, e_uz, e_chi, e_dchi = ([] for _ in range(5))

    atom_off = 0
    edge_off = 0
    nat = atype_all.shape[1]
    for fid in frames:
        coord = coord_all[fid]
        box = cell_all[fid].reshape(3, 3)
        atype = atype_all[fid]
        begin, end = int(edge_offsets[fid]), int(edge_offsets[fid + 1])
        rp = row_ptr_all[fid]
        rows = np.repeat(np.arange(nat, dtype=np.int64), np.diff(rp))
        cols = col_idx_all[begin:end].astype(np.int64)
        sh = shift_all[begin:end]
        cf = coord.astype(np.float32)
        bf = box.astype(np.float32)
        img = sh.astype(np.float32) @ bf
        ev = (cf[cols] - cf[rows] + img).astype(np.float32)

        r = np.sqrt((ev * ev).sum(-1) + 1e-14).astype(np.float32)
        inv_r = (1.0 / r).astype(np.float32)
        u = ev * inv_r[:, None]
        u_env = np.clip((rcut - r) / rcut, 0.0, 1.0)
        x_env = 1.0 - u_env
        chi = ((u_env ** 4) * (1.0 + x_env * (4.0 + x_env * (
            10.0 + x_env * (20.0 + x_env * 35.0))))).astype(np.float32)
        dchi = (-(280.0 / rcut) * (x_env ** 4) * (u_env ** 3)).astype(np.float32)

        tloc = t_to_local[atype].astype(np.int32)
        src_loc = (cols % nat).astype(np.int32)
        dst_loc = (rows % nat).astype(np.int32)
        pid = (tloc[rows] * K + tloc[cols]).astype(np.int32)
        deg = np.bincount(dst_loc, minlength=nat).astype(np.int32)
        f_E = int(deg.sum())
        row_ptr = (np.cumsum(deg) - deg).astype(np.int32)

        c2 = chi.astype(np.float64) ** 2
        d0 = np.bincount(dst_loc, weights=c2, minlength=nat)
        dp = np.bincount(dst_loc, weights=c2 * c2, minlength=nat)
        div0 = np.sqrt(d0 + 0.25).astype(np.float32)
        divp = np.sqrt(dp + 0.25).astype(np.float32)

        frame_atom_off.append(atom_off)
        frame_N.append(nat)
        frame_edge_off.append(edge_off)
        frame_E.append(f_E)
        frame_e_adj.append(float(energy_all[fid]) - float(out_bias_1d[atype].sum()))

        a_row_ptr.append(row_ptr); a_deg.append(deg); a_tloc.append(tloc)
        a_div0.append(div0); a_inv_div0.append((1.0 / div0).astype(np.float32))
        a_divp.append(divp); a_inv_divp.append((1.0 / divp).astype(np.float32))
        a_f_target.append(force_all[fid].reshape(-1, 3).astype(np.float32))

        e_src.append(src_loc); e_dst.append(dst_loc); e_pid.append(pid)
        e_r.append(r); e_inv_r.append(inv_r)
        e_ux.append(np.ascontiguousarray(u[:, 0])); e_uy.append(np.ascontiguousarray(u[:, 1]))
        e_uz.append(np.ascontiguousarray(u[:, 2])); e_chi.append(chi); e_dchi.append(dchi)

        atom_off += nat
        edge_off += f_E

    cat = lambda lst, dt: np.ascontiguousarray(np.concatenate(lst), dtype=dt)
    return {
        "num_frames": len(frame_atom_off),
        "total_atoms": atom_off,
        "total_edges": edge_off,
        "frame_atom_off": i32(frame_atom_off), "frame_N": i32(frame_N),
        "frame_edge_off": i32(frame_edge_off), "frame_E": i32(frame_E),
        "frame_e_adj": np.ascontiguousarray(frame_e_adj, dtype=np.float64),
        "a_row_ptr": cat(a_row_ptr, np.int32), "a_deg": cat(a_deg, np.int32),
        "a_tloc": cat(a_tloc, np.int32), "a_div0": cat(a_div0, np.float32),
        "a_inv_div0": cat(a_inv_div0, np.float32), "a_divp": cat(a_divp, np.float32),
        "a_inv_divp": cat(a_inv_divp, np.float32),
        "a_f_target": np.ascontiguousarray(np.concatenate(a_f_target, axis=0), dtype=np.float32),
        "e_src": cat(e_src, np.int32), "e_dst": cat(e_dst, np.int32), "e_pid": cat(e_pid, np.int32),
        "e_r": cat(e_r, np.float32), "e_inv_r": cat(e_inv_r, np.float32),
        "e_ux": cat(e_ux, np.float32), "e_uy": cat(e_uy, np.float32), "e_uz": cat(e_uz, np.float32),
        "e_chi": cat(e_chi, np.float32), "e_dchi": cat(e_dchi, np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--bucket", choices=["108", "72", "both"], default="both")
    ap.add_argument("--frames", type=int, default=0, help="override frames per batch")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    import torch

    state = torch.load(args.model, map_location="cpu", weights_only=False)["model"]
    p_map = {k: state[path].detach().cpu().numpy() for k, path in MODEL_KEYS.items()}
    out_bias_1d = p_map["out_bias"][0, :, 0].astype(np.float64)
    desc_mean = f32(p_map["mean"].reshape(70))
    desc_inv_std = f32((1.0 / p_map["stddev"]).reshape(70))

    lib = load_lib(build_dir)
    data_root = Path(args.data_root)
    sys108 = read_system(data_root, "train/system_0000")
    sys72 = read_system(data_root, "train/system_0001")

    active_types = np.asarray(sorted(set(sys108["atype"]) | set(sys72["atype"])), dtype=np.int32)
    K = active_types.size
    t_to_local = np.full(p_map["T"].shape[0], -1, np.int32)
    t_to_local[active_types] = np.arange(K, dtype=np.int32)

    W = np.zeros(N_PARAMS, np.float32)
    W[OFF_T:OFF_T + K * 8] = p_map["T"][active_types].reshape(-1)
    for name, off, n in SLICES:
        W[off:off + n] = p_map[name].reshape(-1)

    buckets = {"108": (sys108, 10), "72": (sys72, 15)}
    if args.bucket == "both":
        order = ["108", "72"]
    else:
        order = [args.bucket]

    results = {}
    for key in order:
        system, nframes = buckets[key]
        if args.frames:
            nframes = args.frames
        batch = build_batch([system], lambda s: range(nframes), 6.0, t_to_local, active_types, K, out_bias_1d)
        eng = lib.dpa4c_engine_create(str(build_dir / "dpa4c_train_kernels.mubin").encode(), K,
                                      ptr_f32(desc_mean), ptr_f32(desc_inv_std))
        if not eng:
            raise RuntimeError("dpa4c_engine_create failed")
        rc = lib.dpa4c_engine_upload_dataset(
            eng, 0, batch["num_frames"], batch["total_atoms"], batch["total_edges"],
            ptr_i32(batch["frame_atom_off"]), ptr_i32(batch["frame_N"]),
            ptr_i32(batch["frame_edge_off"]), ptr_i32(batch["frame_E"]),
            ptr_f64(batch["frame_e_adj"]), ptr_i32(batch["a_row_ptr"]), ptr_i32(batch["a_deg"]),
            ptr_i32(batch["a_tloc"]), ptr_f32(batch["a_div0"]), ptr_f32(batch["a_inv_div0"]),
            ptr_f32(batch["a_divp"]), ptr_f32(batch["a_inv_divp"]), ptr_f32(batch["a_f_target"]),
            ptr_i32(batch["e_src"]), ptr_i32(batch["e_dst"]), ptr_i32(batch["e_pid"]),
            ptr_f32(batch["e_r"]), ptr_f32(batch["e_inv_r"]), ptr_f32(batch["e_ux"]),
            ptr_f32(batch["e_uy"]), ptr_f32(batch["e_uz"]), ptr_f32(batch["e_chi"]),
            ptr_f32(batch["e_dchi"]))
        if rc != 0:
            raise RuntimeError(f"upload_dataset rc={rc}")
        if lib.dpa4c_engine_set_weights(eng, ptr_f32(W)) != 0:
            raise RuntimeError("set_weights failed")

        nf = nframes
        # run_steps indexes frame_ids[s * batch_size + b]: one entry per (step, frame)
        fids_warm = i32(np.tile(np.arange(nf, dtype=np.int32), args.warmup))
        fids_meas = i32(np.tile(np.arange(nf, dtype=np.int32), args.steps))
        lrs_warm = f32(np.full(args.warmup, 1e-4, np.float32))
        lrs_meas = f32(np.full(args.steps, 1e-4, np.float32))
        pe_warm = np.ascontiguousarray(np.full(args.warmup, 1.0, np.float64))
        pf_warm = np.ascontiguousarray(np.full(args.warmup, 1.0, np.float64))
        pe_meas = np.ascontiguousarray(np.full(args.steps, 1.0, np.float64))
        pf_meas = np.ascontiguousarray(np.full(args.steps, 1.0, np.float64))
        metrics = f32(np.zeros(4, np.float32))

        # warmup (also covers one-time graph/workspace build)
        rc = lib.dpa4c_engine_run_steps(eng, 1, args.warmup, nf, ptr_i32(fids_warm),
                                        ptr_f32(lrs_warm), ptr_f64(pe_warm), ptr_f64(pf_warm),
                                        1, 0.9, 0.999, 1e-8, ptr_f32(metrics))
        if rc != 0:
            raise RuntimeError(f"warmup run_steps rc={rc}")
        t0 = time.perf_counter()
        rc = lib.dpa4c_engine_run_steps(eng, 1, args.steps, nf, ptr_i32(fids_meas),
                                        ptr_f32(lrs_meas), ptr_f64(pe_meas), ptr_f64(pf_meas),
                                        1, 0.9, 0.999, 1e-8, ptr_f32(metrics))
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"run_steps rc={rc}")

        atoms = batch["total_atoms"] * args.steps
        results[key] = {
            "frames": nf, "atoms_per_step": batch["total_atoms"],
            "edges_per_batch": batch["total_edges"],
            "steps": args.steps, "wall_s": dt, "ms_per_step": dt / args.steps * 1e3,
            "atoms_per_s": atoms / dt,
            "loss_metrics": [float(x) for x in metrics],
        }
        lib.dpa4c_engine_destroy(eng)
        print(json.dumps({key: results[key]}, indent=1), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    print("RESULTS", json.dumps(results))


if __name__ == "__main__":
    main()
