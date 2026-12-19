#!/usr/bin/env python3
"""Apply engine 17-group grads through the native HybridMuon (R3-H NS5) step.

Pod-side script.  Uses the wave6 adapter config so the HybridMuon optimizer is
constructed exactly as the reference path (native NS5 orthogonalizer bound).
Compares the weight update from engine gradients against the PyTorch reference
gradients for the same fixed A01 batch, and times the optimizer step.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

ROOT = "/dev/shm/R2-F/cppfused"
SLICES = [
    ("T", 0, None),
    ("freqs", 64, 16),
    ("rad_w0", 80, 768),
    ("rad_w1", 848, 192),
    ("pf_w0", 1040, 1536),
    ("pf_w1", 2576, 768),
    ("al1", 3344, 16),
    ("al2", 3360, 16),
    ("pr2", 3376, 8),
    ("fw0", 3384, 6720),
    ("fb0", 10104, 96),
    ("fw1", 10200, 9216),
    ("fb1", 19416, 96),
    ("fw2", 19512, 9216),
    ("fb2", 28728, 96),
    ("fw3", 28824, 96),
    ("fb3", 28920, 1),
]
SLICES_NAMES = [row[0] for row in SLICES]
SUFFIX = {
    "freqs": "adam_freqs", "rad_w0": "radial_embedding.layers.0.w",
    "rad_w1": "radial_embedding.layers.1.w", "pf_w0": "pair_film.network.layers.0.w",
    "pf_w1": "pair_film.network.layers.1.w", "al1": "channel_alignment.0.w",
    "al2": "channel_alignment.1.w", "pr2": "probe_projections.1.w",
    "fw0": "_module_networks.0.layers.0.w", "fb0": "_module_networks.0.layers.0.b",
    "fw1": "_module_networks.0.layers.1.w", "fb1": "_module_networks.0.layers.1.b",
    "fw2": "_module_networks.0.layers.2.w", "fb2": "_module_networks.0.layers.2.b",
    "fw3": "_module_networks.0.layers.3.w", "fb3": "_module_networks.0.layers.3.b",
}


def engine_grouped(tag, pref_f, src=""):
    ge = np.load(f"{ROOT}/grads-{tag}{src}-e1-f0.npz")
    gf = np.load(f"{ROOT}/grads-{tag}{src}-e0-f1.npz")
    G = ge["grads"].astype(np.float64) + pref_f * gf["grads"].astype(np.float64)
    at = ge["active_types"]
    out = {}
    for name, off, cnt in SLICES:
        if name == "T":
            full = np.zeros(119 * 8, np.float64)
            flat = G[off:off + len(at) * 8]
            full[at[:, None] * 8 + np.arange(8)[None, :]] = flat.reshape(len(at), 8)
            out["T"] = full.reshape(119, 8)
        else:
            out[name] = G[off:off + cnt]
    return out


def ref_grouped(tag, src=""):
    if not src:
        ref = np.load(f"{ROOT}/ref-grads-{tag}.npz")
        out = {}
        for name, _, _ in SLICES:
            if name == "T":
                out["T"] = ref["T"].astype(np.float64)
            else:
                sfx = SUFFIX[name]
                for k in ref.files:
                    if k.endswith(sfx):
                        out[name] = ref[k].reshape(-1).astype(np.float64)
                        break
        return out
    ge = np.load(f"{ROOT}/refnr-e-{tag}.npz")
    gf = np.load(f"{ROOT}/refnr-f-{tag}.npz")
    out = {}
    for name, _, _ in SLICES:
        if name == "T":
            out["T"] = ge["T"].astype(np.float64) + 100.0 * gf["T"].astype(np.float64)
        else:
            sfx = SUFFIX[name]
            value = None
            for k in ge.files:
                if k.endswith(sfx):
                    value = ge[k].reshape(-1).astype(np.float64)
                    break
            for k in gf.files:
                if k.endswith(sfx):
                    value = value + 100.0 * gf[k].reshape(-1).astype(np.float64)
                    break
            out[name] = value
    return out


def _short_name(full):
    if full == "T":
        return "T"
    for name, sfx in SUFFIX.items():
        if full.endswith(sfx):
            return name
    raise KeyError(full)


def assign_grad(adapter, grouped):
    torch = adapter.torch
    for name, param in adapter.parameter_map.items():
        g = grouped[_short_name(name)]
        param.grad = torch.as_tensor(g, dtype=param.dtype, device=param.device).reshape(param.shape)


def snapshot(adapter):
    return {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}


def restore(adapter, model_state, opt_state):
    adapter.model.load_state_dict(model_state, strict=True)
    adapter.optimizer.load_state_dict(opt_state)
    adapter.optimizer.zero_grad(set_to_none=True)


def grad_stats(eng, ref):
    diffs = []
    refs = []
    for name in SLICES_NAMES:
        r = ref[name]
        e = eng[name]
        diffs.append((r - e).ravel())
        refs.append(r.ravel())
    d = np.concatenate(diffs)
    r = np.concatenate(refs)
    return {
        "ref_rms": float(np.sqrt((r ** 2).mean())),
        "rms_difference": float(np.sqrt((d ** 2).mean())),
        "max_abs_difference": float(np.abs(d).max()),
        "rms_difference_rel": float(np.sqrt((d ** 2).mean()) / np.sqrt((r ** 2).mean())),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="",
                    help="grad source suffix: '' (reducer refs) or 'n' (exact-NPZ graph, nr refs)")
    args = ap.parse_args()
    src = args.src
    torch.musa.set_device("musa:0")
    import copy
    import deepmd_musa_ext.nano.deepmd_csr_adapter as mod
    adapter = mod.dpa4c_adapter_factory(
        device="musa:0", config_path="/dev/shm/R2-F/cppfused/cfg-hybrid.json")
    assert adapter.optimizer_receipt.get("step_orthogonalizer", "").startswith("external:"), adapter.optimizer_receipt
    base0 = snapshot(adapter)
    opt0 = copy.deepcopy(adapter.optimizer.state_dict())
    result = {}
    for tag, atoms in (("108", 1080), ("72", 1080)):
        eg = engine_grouped(tag, 100.0, src)
        rg = ref_grouped(tag, src)
        gs = grad_stats(eg, rg)
        restore(adapter, base0, opt0)
        assign_grad(adapter, rg)
        adapter.optimizer.step()
        torch.musa.synchronize()
        ref_after = snapshot(adapter)
        restore(adapter, base0, opt0)
        assign_grad(adapter, rg)
        adapter.optimizer.step()
        torch.musa.synchronize()
        ref_after2 = snapshot(adapter)
        self_consistency = max(float((ref_after2[k] - ref_after[k]).abs().max()) for k in base0)
        print(f"{tag} self_consistency_same_grad={self_consistency:.3e}", flush=True)
        restore(adapter, base0, opt0)
        assign_grad(adapter, eg)
        adapter.optimizer.step()
        torch.musa.synchronize()
        eng_after = snapshot(adapter)
        d_theta = max(float((eng_after[k] - ref_after[k]).abs().max()) for k in base0)
        update_ref = max(float((ref_after[k] - base0[k]).abs().max()) for k in base0)
        update_eng = max(float((eng_after[k] - base0[k]).abs().max()) for k in base0)
        per_param = {}
        for k in base0:
            try:
                short = _short_name(k)
            except KeyError:
                continue
            du = float((ref_after[k] - base0[k]).abs().max())
            de = float((eng_after[k] - base0[k]).abs().max())
            dt = float((eng_after[k] - ref_after[k]).abs().max())
            if du > 0 or dt > 0:
                per_param[short] = {"ref_upd": du, "eng_upd": de, "delta": dt,
                                    "delta_rel": dt / max(du, 1e-30)}
        for name, v in sorted(per_param.items(), key=lambda kv: -kv[1]["delta"])[:6]:
            print(f"  {tag} {name:8s} refu={v['ref_upd']:.3e} engu={v['eng_upd']:.3e} "
                  f"d={v['delta']:.3e} drel={v['delta_rel']:.3f}", flush=True)
        # restore state for timing
        restore(adapter, base0, opt0)
        assign_grad(adapter, eg)
        times = []
        for i in range(60):
            t0 = time.perf_counter()
            adapter.optimizer.step()
            torch.musa.synchronize()
            if i >= 10:
                times.append(time.perf_counter() - t0)
        ms = statistics.median(times) * 1e3
        result[tag] = {
            "delta_theta_max": d_theta,
            "update_ref_max": update_ref,
            "update_eng_max": update_eng,
            "update_rel_error": d_theta / max(update_ref, 1e-30),
            "grad_stats": gs,
            "optimizer_step_ms": ms,
            "optimizer_step_atoms_per_s": atoms / (ms / 1e3),
            "receipt": adapter.optimizer_receipt.get("step_orthogonalizer"),
        }
        print(tag, json.dumps(result[tag]), flush=True)
    print("RESULTS", json.dumps(result))
    out_path = f"{ROOT}/hybrid-step{('-'+src) if src else ''}.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
