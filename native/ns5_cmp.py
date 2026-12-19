#!/usr/bin/env python3
"""One-step parameter-state dump for the NS5-vs-torch (or grads) comparison."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

ROOT = "/dev/shm/R2-F/cppfused"
SLICES = [
    ("T", 0, None, "T"),
    ("freqs", 64, 16, "atomic_model.descriptor.radial_basis.adam_freqs"),
    ("rad_w0", 80, 768, "atomic_model.descriptor.radial_embedding.layers.0.w"),
    ("rad_w1", 848, 192, "atomic_model.descriptor.radial_embedding.layers.1.w"),
    ("pf_w0", 1040, 1536, "atomic_model.descriptor.pair_film.network.layers.0.w"),
    ("pf_w1", 2576, 768, "atomic_model.descriptor.pair_film.network.layers.1.w"),
    ("al1", 3344, 16, "atomic_model.descriptor.readout.channel_alignment.0.w"),
    ("al2", 3360, 16, "atomic_model.descriptor.readout.channel_alignment.1.w"),
    ("pr2", 3376, 8, "atomic_model.descriptor.readout.probe_projections.1.w"),
    ("fw0", 3384, 6720, "atomic_model.fitting_net.nets._module_networks.0.layers.0.w"),
    ("fb0", 10104, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.0.b"),
    ("fw1", 10200, 9216, "atomic_model.fitting_net.nets._module_networks.0.layers.1.w"),
    ("fb1", 19416, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.1.b"),
    ("fw2", 19512, 9216, "atomic_model.fitting_net.nets._module_networks.0.layers.2.w"),
    ("fb2", 28728, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.2.b"),
    ("fw3", 28824, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.3.w"),
    ("fb3", 28920, 1, "atomic_model.fitting_net.nets._module_networks.0.layers.3.b"),
]


def _short(full):
    if full == "T":
        return "T"
    for row in SLICES:
        if full.endswith(row[3]):
            return row[0]
    raise KeyError(full)


def engine_grouped(tag, pref_f=100.0):
    ge = np.load(f"{ROOT}/grads-{tag}-e1-f0.npz")
    gf = np.load(f"{ROOT}/grads-{tag}-e0-f1.npz")
    G = ge["grads"].astype(np.float64) + pref_f * gf["grads"].astype(np.float64)
    at = ge["active_types"]
    out = {}
    for name, off, cnt, _ in SLICES:
        if name == "T":
            full = np.zeros(119 * 8)
            flat = G[off:off + len(at) * 8]
            full[at[:, None] * 8 + np.arange(8)[None, :]] = flat.reshape(len(at), 8)
            out["T"] = full.reshape(119, 8)
        else:
            out[name] = G[off:off + cnt]
    return out


def ref_grouped(tag):
    z = np.load(f"{ROOT}/ref-grads-{tag}.npz")
    return {name: z[sfx].reshape(-1).astype(np.float64) for name, _, _, sfx in SLICES}


def assign_grad(adapter, grouped):
    for name, param in adapter.parameter_map.items():
        g = grouped[_short(name)]
        param.grad = adapter.torch.as_tensor(g, dtype=param.dtype, device=param.device).reshape(param.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ns5", "torch"], required=True)
    ap.add_argument("--grads", choices=["ref", "eng"], required=True)
    ap.add_argument("--tag", default="108")
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.musa.set_device("musa:0")
    import deepmd_musa_ext.nano.deepmd_csr_adapter as mod
    cfg = f"{ROOT}/cfg-hybrid.json" if args.mode == "ns5" else \
        "/dev/shm/R2-F/wave6/adapter-config-a01-eager-csr.json"
    adapter = mod.dpa4c_adapter_factory(device="musa:0", config_path=cfg)
    if args.mode == "ns5":
        assert adapter.optimizer_receipt.get("step_orthogonalizer", "").startswith("external:")
    base = {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}
    opt = copy.deepcopy(adapter.optimizer.state_dict())
    adapter.model.load_state_dict(base, strict=True)
    adapter.optimizer.load_state_dict(opt)
    adapter.optimizer.zero_grad(set_to_none=True)
    grouped = ref_grouped(args.tag) if args.grads == "ref" else engine_grouped(args.tag)
    if args.perturb:
        for name in ("pf_w0", "pf_w1"):
            grouped[name] = grouped[name] * (1.0 + args.perturb)
    assign_grad(adapter, grouped)
    adapter.optimizer.step()
    torch.musa.synchronize()
    after = {k: v.detach().float().cpu().numpy() for k, v in adapter.model.state_dict().items()}
    np.savez(args.out, **after)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
