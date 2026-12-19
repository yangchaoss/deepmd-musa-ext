#!/usr/bin/env python3
"""Probe the multi-frame gradient-accumulation + MUSAGraph reuse APIs."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np

import bench_fused as bf


def bind(lib):
    lib.dpa4c_engine_accumulate_grads.restype = ct.c_int
    lib.dpa4c_engine_accumulate_grads.argtypes = [
        bf._VP, ct.c_int, bf._I32P, ct.c_double, ct.c_double, ct.c_int]
    lib.dpa4c_engine_capture_grad_graph.restype = ct.c_int
    lib.dpa4c_engine_capture_grad_graph.argtypes = [
        bf._VP, ct.c_int, bf._I32P, ct.c_double, ct.c_double, ct.c_int, bf._I32P]
    lib.dpa4c_engine_replay_grad_graph.restype = ct.c_int
    lib.dpa4c_engine_replay_grad_graph.argtypes = [bf._VP]
    lib.dpa4c_engine_synchronize.restype = ct.c_int
    lib.dpa4c_engine_synchronize.argtypes = [bf._VP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--bucket", choices=["108", "72"], default="108")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--pref-e", type=float, default=1.0)
    ap.add_argument("--pref-f", type=float, default=1.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--npz", default=None,
                    help="reference CSR NPZ; use its exact edge order/edge_vec")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.bucket}-pe{args.pref_e:g}-pf{args.pref_f:g}"

    build_dir = Path(args.build_dir)
    import torch
    state = torch.load(args.model, map_location="cpu", weights_only=False)["model"]
    p_map = {k: state[p].detach().cpu().numpy() for k, p in bf.MODEL_KEYS.items()}
    out_bias_1d = p_map["out_bias"][0, :, 0].astype(np.float64)
    desc_mean = bf.f32(p_map["mean"].reshape(70))
    desc_inv_std = bf.f32((1.0 / p_map["stddev"]).reshape(70))

    lib = bf.load_lib(build_dir)
    bind(lib)
    data_root = Path(args.data_root)
    system = bf.read_system(data_root, "train/system_0000" if args.bucket == "108" else "train/system_0001")
    active_types = np.asarray(sorted(set(system["atype"])), dtype=np.int32)
    K = active_types.size
    t_to_local = np.full(p_map["T"].shape[0], -1, np.int32)
    t_to_local[active_types] = np.arange(K, dtype=np.int32)

    W = np.zeros(bf.N_PARAMS, np.float32)
    W[bf.OFF_T:bf.OFF_T + K * 8] = p_map["T"][active_types].reshape(-1)
    for name, off, n in bf.SLICES:
        W[off:off + n] = p_map[name].reshape(-1)

    if args.npz:
        batch = bf.build_batch_npz(args.npz, range(args.frames), 6.0,
                                   t_to_local, active_types, K, out_bias_1d)
    else:
        batch = bf.build_batch([system], lambda s: range(args.frames), 6.0,
                               t_to_local, active_types, K, out_bias_1d)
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

    nf = nframes = args.frames
    fids = bf.i32(np.arange(nf, dtype=np.int32))
    W0 = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    lib.dpa4c_engine_get_weights(eng, bf.ptr_f32(W0))

    rc = lib.dpa4c_engine_accumulate_grads(eng, nf, bf.ptr_i32(fids), args.pref_e, args.pref_f, 1)
    G = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    lib.dpa4c_engine_get_grads(eng, bf.ptr_f32(G))
    W1 = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    lib.dpa4c_engine_get_weights(eng, bf.ptr_f32(W1))
    result = {
        "bucket": args.bucket, "frames": nf, "accumulate_rc": rc,
        "grad_absmax": float(np.abs(G).max()),
        "grad_nonzero": int((G != 0).sum()),
        "weights_unchanged": bool(np.array_equal(W0, W1)),
        "t_absmax": float(np.abs(G[bf.OFF_T:bf.OFF_T + K * 8]).max()),
        "t_nonzero": int((G[bf.OFF_T:bf.OFF_T + K * 8] != 0).sum()),
    }

    # per-slice magnitudes
    slices = {}
    for name, off, n in bf.SLICES:
        g = G[off:off + n]
        slices[name] = {"absmax": float(np.abs(g).max()), "nonzero": int((g != 0).sum())}
    result["slices"] = slices

    # MUSAGraph capture (1) + replay (N), compare to direct accumulate
    cap = bf.i32(np.zeros(1, np.int32))
    capture_rc = lib.dpa4c_engine_capture_grad_graph(eng, nf, bf.ptr_i32(fids), args.pref_e, args.pref_f, 1, bf.ptr_i32(cap))
    result["capture_rc"] = capture_rc
    result["capture_count"] = int(cap[0])
    Gc = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    lib.dpa4c_engine_get_grads(eng, bf.ptr_f32(Gc))
    scale = max(float(np.abs(G).max()), 1e-12)
    result["capture_matches_direct"] = bool(np.allclose(Gc, G, rtol=0, atol=1e-5 * scale))
    result["capture_rel_max_diff"] = float(np.abs(Gc - G).max() / scale)

    replay_ok = 0
    t0 = time.perf_counter()
    for _ in range(args.replays):
        if lib.dpa4c_engine_replay_grad_graph(eng) == 0:
            replay_ok += 1
    lib.dpa4c_engine_synchronize(eng)
    dt = time.perf_counter() - t0
    Gr = bf.f32(np.zeros(bf.N_PARAMS, np.float32))
    lib.dpa4c_engine_get_grads(eng, bf.ptr_f32(Gr))
    result["replay_ok"] = f"{replay_ok}/{args.replays}"
    result["replay_ms_per_call"] = dt / args.replays * 1e3
    result["replay_atoms_per_s"] = batch["total_atoms"] * args.replays / dt
    result["replay_matches_capture"] = bool(np.allclose(Gr, Gc, rtol=0, atol=1e-5 * scale))
    result["replay_rel_max_diff"] = float(np.abs(Gr - Gc).max() / scale)

    np.savez(args.out or f"/dev/shm/R2-F/cppfused/grads-{tag}.npz",
             grads=G, weights=W, active_types=active_types, K=np.int32(K))
    lib.dpa4c_engine_destroy(eng)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
