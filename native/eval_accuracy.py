#!/usr/bin/env python3
"""Engine E/F accuracy: per-frame eval RMSE vs A01 labels."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np

import bench_fused as bf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    build_dir = Path(args.build_dir)
    import torch
    state = torch.load(args.model, map_location="cpu", weights_only=False)["model"]
    p_map = {k: state[p].detach().cpu().numpy() for k, p in bf.MODEL_KEYS.items()}
    out_bias_1d = p_map["out_bias"][0, :, 0].astype(np.float64)
    desc_mean = bf.f32(p_map["mean"].reshape(70))
    desc_inv_std = bf.f32((1.0 / p_map["stddev"]).reshape(70))
    lib = bf.load_lib(build_dir)
    lib.dpa4c_engine_eval_frames.restype = ct.c_int
    lib.dpa4c_engine_eval_frames.argtypes = [bf._VP, ct.c_int, ct.c_int, bf._I32P,
                                             ct.c_double, ct.c_double, ct.c_int, bf._F64P]
    data_root = Path(args.data_root)
    sys108 = bf.read_system(data_root, "train/system_0000")
    sys72 = bf.read_system(data_root, "train/system_0001")
    active_types = np.asarray(sorted(set(sys108["atype"]) | set(sys72["atype"])), dtype=np.int32)
    K = active_types.size
    t_to_local = np.full(p_map["T"].shape[0], -1, np.int32)
    t_to_local[active_types] = np.arange(K, dtype=np.int32)
    W = np.zeros(bf.N_PARAMS, np.float32)
    W[bf.OFF_T:bf.OFF_T + K * 8] = p_map["T"][active_types].reshape(-1)
    for name, off, n in bf.SLICES:
        W[off:off + n] = p_map[name].reshape(-1)

    result = {}
    for key, system, nf in (("108", sys108, 10), ("72", sys72, 15)):
        batch = bf.build_batch([system], lambda s: range(nf), 6.0, t_to_local, active_types, K, out_bias_1d)
        eng = lib.dpa4c_engine_create(str(build_dir / "dpa4c_train_kernels.mubin").encode(), K,
                                      bf.ptr_f32(desc_mean), bf.ptr_f32(desc_inv_std))
        rc = lib.dpa4c_engine_upload_dataset(
            eng, 0, batch["num_frames"], batch["total_atoms"], batch["total_edges"],
            bf.ptr_i32(batch["frame_atom_off"]), bf.ptr_i32(batch["frame_N"]),
            bf.ptr_i32(batch["frame_edge_off"]), bf.ptr_i32(batch["frame_E"]),
            bf.ptr_f64(batch["frame_e_adj"]), bf.ptr_i32(batch["a_row_ptr"]), bf.ptr_i32(batch["a_deg"]),
            bf.ptr_i32(batch["a_tloc"]), bf.ptr_f32(batch["a_div0"]), bf.ptr_f32(batch["a_inv_div0"]),
            bf.ptr_f32(batch["a_divp"]), bf.ptr_f32(batch["a_inv_divp"]), bf.ptr_f32(batch["a_f_target"]),
            bf.ptr_i32(batch["e_src"]), bf.ptr_i32(batch["e_dst"]), bf.ptr_i32(batch["e_pid"]),
            bf.ptr_f32(batch["e_r"]), bf.ptr_f32(batch["e_inv_r"]), bf.ptr_f32(batch["e_ux"]),
            bf.ptr_f32(batch["e_uy"]), bf.ptr_f32(batch["e_uz"]), bf.ptr_f32(batch["e_chi"]),
            bf.ptr_f32(batch["e_dchi"]))
        assert rc == 0, rc
        assert lib.dpa4c_engine_set_weights(eng, bf.ptr_f32(W)) == 0
        rmse = np.zeros(3, np.float64)
        fids = bf.i32(np.arange(nf, dtype=np.int32))
        assert lib.dpa4c_engine_eval_frames(eng, 0, nf, bf.ptr_i32(fids), 1.0, 100.0, 1, bf.ptr_f64(rmse)) == 0
        result[key] = {"e_rmse_ev_per_atom": float(rmse[0]), "f_rmse_ev_per_ang": float(rmse[1]),
                       "weighted_loss": float(rmse[2]), "edges": int(batch["total_edges"]),
                       "atoms": int(batch["total_atoms"])}
        lib.dpa4c_engine_destroy(eng)
    print(json.dumps(result, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
