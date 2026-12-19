#!/usr/bin/env python3
"""End-to-end steady-state step benchmark: MUSA C++ fused fwd+bwd (MUSAGraph
replay) + 17-group param.grad handoff + R3-H C++ HybridMuon step.

Pod-side script.  Reports per-step wall time and atoms/s for one A01
auto:1024 bucket.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import statistics
import time
from pathlib import Path

import numpy as np

import bench_fused as bf

SHORT = {
    "atomic_model.descriptor.radial_basis.adam_freqs": "freqs",
    "atomic_model.descriptor.radial_embedding.layers.0.w": "rad_w0",
    "atomic_model.descriptor.radial_embedding.layers.1.w": "rad_w1",
    "atomic_model.descriptor.pair_film.network.layers.0.w": "pf_w0",
    "atomic_model.descriptor.pair_film.network.layers.1.w": "pf_w1",
    "atomic_model.descriptor.readout.channel_alignment.0.w": "al1",
    "atomic_model.descriptor.readout.channel_alignment.1.w": "al2",
    "atomic_model.descriptor.readout.probe_projections.1.w": "pr2",
    "atomic_model.fitting_net.nets._module_networks.0.layers.0.w": "fw0",
    "atomic_model.fitting_net.nets._module_networks.0.layers.0.b": "fb0",
    "atomic_model.fitting_net.nets._module_networks.0.layers.1.w": "fw1",
    "atomic_model.fitting_net.nets._module_networks.0.layers.1.b": "fb1",
    "atomic_model.fitting_net.nets._module_networks.0.layers.2.w": "fw2",
    "atomic_model.fitting_net.nets._module_networks.0.layers.2.b": "fb2",
    "atomic_model.fitting_net.nets._module_networks.0.layers.3.w": "fw3",
    "atomic_model.fitting_net.nets._module_networks.0.layers.3.b": "fb3",
}


def short_name(full):
    if full == "T":
        return "T"
    for key, value in SHORT.items():
        if full.endswith(key):
            return value
    raise KeyError(full)


def bind(lib):
    lib.dpa4c_engine_capture_grad_graph.restype = ct.c_int
    lib.dpa4c_engine_capture_grad_graph.argtypes = [
        bf._VP, ct.c_int, bf._I32P, ct.c_double, ct.c_double, ct.c_int, bf._I32P]
    lib.dpa4c_engine_replay_grad_graph.restype = ct.c_int
    lib.dpa4c_engine_replay_grad_graph.argtypes = [bf._VP]
    lib.dpa4c_engine_get_grads_device.restype = ct.c_int
    lib.dpa4c_engine_get_grads_device.argtypes = [bf._VP, ct.c_void_p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--bucket", choices=["108", "72"], required=True)
    ap.add_argument("--adapter-config", default="/dev/shm/R2-F/cppfused/cfg-hybrid.json")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    import torch
    torch.musa.set_device("musa:0")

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

    nf = 10 if args.bucket == "108" else 15
    batch = bf.build_batch([system], lambda s: range(nf), 6.0,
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

    fids = bf.i32(np.arange(nf, dtype=np.int32))
    cap = bf.i32(np.zeros(1, np.int32))
    assert lib.dpa4c_engine_capture_grad_graph(eng, nf, bf.ptr_i32(fids), 1.0, 100.0, 1, bf.ptr_i32(cap)) == 0

    import deepmd_musa_ext.nano.deepmd_csr_adapter as mod
    adapter = mod.dpa4c_adapter_factory(device="musa:0", config_path=args.adapter_config)
    receipt = adapter.optimizer_receipt.get("step_orthogonalizer")
    assert receipt and receipt.startswith("external:"), receipt

    # Device-side 17-group handoff: engine slices are contiguous non-overlapping
    # ranges of the flat gradient; only T needs a scatter into the full 119x8.
    grad_buf = torch.empty(bf.N_PARAMS, dtype=torch.float32, device="musa")
    t_full = torch.zeros(119 * 8, dtype=torch.float32, device="musa")
    active_rows = torch.as_tensor(active_types, dtype=torch.long, device="musa")
    cols = torch.arange(8, dtype=torch.long, device="musa")
    t_dst = (active_rows[:, None] * 8 + cols[None, :]).reshape(-1)
    t_src = slice(bf.OFF_T, bf.OFF_T + K * 8)

    def param_grads():
        pieces = {}
        for full, param in adapter.parameter_map.items():
            short = short_name(full)
            if short == "T":
                t_full.zero_()
                t_full.index_copy_(0, t_dst, grad_buf[t_src])
                pieces["T"] = t_full.view(119, 8)
            else:
                for name, off, n in bf.SLICES:
                    if name == short:
                        pieces[short] = grad_buf[off:off + n].reshape(param.shape)
                        break
        return pieces

    def step_once():
        assert lib.dpa4c_engine_replay_grad_graph(eng) == 0
        assert lib.dpa4c_engine_get_grads_device(eng, ct.c_void_p(grad_buf.data_ptr())) == 0
        pieces = param_grads()
        for full, param in adapter.parameter_map.items():
            param.grad = pieces[short_name(full)]
        adapter.optimizer.step()
        torch.musa.synchronize()

    for _ in range(args.warmup):
        step_once()
    times = []
    for _ in range(args.steps):
        t0 = time.perf_counter()
        step_once()
        times.append(time.perf_counter() - t0)
    ms = statistics.median(times) * 1e3
    atoms = int(batch["total_atoms"])
    result = {
        "bucket": args.bucket,
        "frames": nf,
        "atoms": atoms,
        "edges": int(batch["total_edges"]),
        "steps": args.steps,
        "step_ms_median": ms,
        "step_ms_min": float(min(times)) * 1e3,
        "step_ms_p10": float(np.percentile(times, 10)) * 1e3,
        "atoms_per_s": atoms / (ms / 1e3),
        "target_atoms_per_s": 63055.0,
        "target_step_ms": 17.0,
        "ns5_receipt": receipt,
        "capture_count": int(cap[0]),
    }
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1), flush=True)
    lib.dpa4c_engine_destroy(eng)


if __name__ == "__main__":
    main()
