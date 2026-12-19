#!/usr/bin/env python3
"""Minimal single-step probe of the fused engine (frame 0 only)."""
from __future__ import annotations

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

import bench_fused as bf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--test-run-steps", action="store_true")
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    import torch
    state = torch.load(args.model, map_location="cpu", weights_only=False)["model"]
    p_map = {k: state[p].detach().cpu().numpy() for k, p in bf.MODEL_KEYS.items()}
    out_bias_1d = p_map["out_bias"][0, :, 0].astype(np.float64)
    desc_mean = bf.f32(p_map["mean"].reshape(70))
    desc_inv_std = bf.f32((1.0 / p_map["stddev"]).reshape(70))

    lib = bf.load_lib(build_dir)
    lib.dpa4c_engine_single_step_debug.restype = ct.c_int
    lib.dpa4c_engine_single_step_debug.argtypes = [
        bf._VP, ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_int, ct.c_int,
        ct.c_int, ct.c_float, ct.c_float, ct.c_float, ct.c_float,
        bf._F32P, bf._F32P,
    ]
    if hasattr(lib, "dpa4c_engine_get_dataset_stats"):
        lib.dpa4c_engine_get_dataset_stats.restype = ct.c_int
        lib.dpa4c_engine_get_dataset_stats.argtypes = [bf._VP, ct.c_int, bf._I32P]

    data_root = Path(args.data_root)
    system = bf.read_system(data_root, "train/system_0000")
    active_types = np.asarray(sorted(set(system["atype"])), dtype=np.int32)
    K = active_types.size
    t_to_local = np.full(p_map["T"].shape[0], -1, np.int32)
    t_to_local[active_types] = np.arange(K, dtype=np.int32)

    W = np.zeros(bf.N_PARAMS, np.float32)
    W[bf.OFF_T:bf.OFF_T + K * 8] = p_map["T"][active_types].reshape(-1)
    for name, off, n in bf.SLICES:
        W[off:off + n] = p_map[name].reshape(-1)

    batch = bf.build_batch([system], lambda s: range(args.frames), 6.0, t_to_local, active_types, K, out_bias_1d)
    print("frames", batch["num_frames"], "atoms", batch["total_atoms"], "edges", batch["total_edges"])
    print("frame_N", batch["frame_N"], "frame_E", batch["frame_E"])
    print("e_adj", batch["frame_e_adj"])

    eng = lib.dpa4c_engine_create(str(build_dir / "dpa4c_train_kernels.mubin").encode(), K,
                                  bf.ptr_f32(desc_mean), bf.ptr_f32(desc_inv_std))
    if not eng:
        raise SystemExit("create failed")
    rc = lib.dpa4c_engine_upload_dataset(
        eng, args.slot, batch["num_frames"], batch["total_atoms"], batch["total_edges"],
        bf.ptr_i32(batch["frame_atom_off"]), bf.ptr_i32(batch["frame_N"]),
        bf.ptr_i32(batch["frame_edge_off"]), bf.ptr_i32(batch["frame_E"]),
        bf.ptr_f64(batch["frame_e_adj"]), bf.ptr_i32(batch["a_row_ptr"]), bf.ptr_i32(batch["a_deg"]),
        bf.ptr_i32(batch["a_tloc"]), bf.ptr_f32(batch["a_div0"]), bf.ptr_f32(batch["a_inv_div0"]),
        bf.ptr_f32(batch["a_divp"]), bf.ptr_f32(batch["a_inv_divp"]), bf.ptr_f32(batch["a_f_target"]),
        bf.ptr_i32(batch["e_src"]), bf.ptr_i32(batch["e_dst"]), bf.ptr_i32(batch["e_pid"]),
        bf.ptr_f32(batch["e_r"]), bf.ptr_f32(batch["e_inv_r"]), bf.ptr_f32(batch["e_ux"]),
        bf.ptr_f32(batch["e_uy"]), bf.ptr_f32(batch["e_uz"]), bf.ptr_f32(batch["e_chi"]),
        bf.ptr_f32(batch["e_dchi"]))
    print("upload rc", rc)
    if hasattr(lib, "dpa4c_engine_get_dataset_stats"):
        st = bf.i32(np.zeros(8, np.int32))
        print("stats rc", lib.dpa4c_engine_get_dataset_stats(eng, args.slot, bf.ptr_i32(st)), st.tolist())
    print("set_weights rc", lib.dpa4c_engine_set_weights(eng, bf.ptr_f32(W)))

    nat = int(batch["frame_N"][0])
    F = bf.f32(np.zeros(nat * 3, np.float32))
    met = bf.f32(np.zeros(4, np.float32))
    rc = lib.dpa4c_engine_single_step_debug(eng, args.slot, 0, 1.0, 1.0, 1, 0, 1,
                                            1e-4, 0.9, 0.999, 1e-8, bf.ptr_f32(F), bf.ptr_f32(met))
    print("single_step rc", rc, "metrics", met.tolist())
    print("F sample", F[:6])
    G = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    print("get_grads rc", lib.dpa4c_engine_get_grads(eng, bf.ptr_f32(G)))
    print("grad absmax", float(np.abs(G).max()), "nonzero", int((G != 0).sum()))

    if args.test_run_steps:
        nf = args.frames
        fid = bf.i32(np.arange(nf, dtype=np.int32))
        lrs = bf.f32(np.full(2, 1e-4, np.float32))
        pe = np.ascontiguousarray(np.full(2, 1.0, np.float64))
        pf = np.ascontiguousarray(np.full(2, 1.0, np.float64))
        met2 = bf.f32(np.zeros(4, np.float32))
        rc = lib.dpa4c_engine_run_steps(eng, 1, 1, nf, bf.ptr_i32(fid), bf.ptr_f32(lrs),
                                        bf.ptr_f64(pe), bf.ptr_f64(pf), 1, 0.9, 0.999, 1e-8, bf.ptr_f32(met2))
        print("run_steps(bs=%d) rc" % nf, rc, "metrics", met2.tolist())


if __name__ == "__main__":
    main()
