#!/usr/bin/env python3
"""Elementwise engine-vs-reference gradient comparison (pod-side, pref separated)."""
import numpy as np

SLICES = {
    "T": (0, None, "T"),
    "freqs": (64, 16, "atomic_model.descriptor.radial_basis.adam_freqs"),
    "rad_w0": (80, 768, "atomic_model.descriptor.radial_embedding.layers.0.w"),
    "rad_w1": (848, 192, "atomic_model.descriptor.radial_embedding.layers.1.w"),
    "pf_w0": (1040, 1536, "atomic_model.descriptor.pair_film.network.layers.0.w"),
    "pf_w1": (2576, 768, "atomic_model.descriptor.pair_film.network.layers.1.w"),
    "al1": (3344, 16, "atomic_model.descriptor.readout.channel_alignment.0.w"),
    "al2": (3360, 16, "atomic_model.descriptor.readout.channel_alignment.1.w"),
    "pr2": (3376, 8, "atomic_model.descriptor.readout.probe_projections.1.w"),
    "fw0": (3384, 6720, "atomic_model.fitting_net.nets._module_networks.0.layers.0.w"),
    "fb0": (10104, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.0.b"),
    "fw1": (10200, 9216, "atomic_model.fitting_net.nets._module_networks.0.layers.1.w"),
    "fb1": (19416, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.1.b"),
    "fw2": (19512, 9216, "atomic_model.fitting_net.nets._module_networks.0.layers.2.w"),
    "fb2": (28728, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.2.b"),
    "fw3": (28824, 96, "atomic_model.fitting_net.nets._module_networks.0.layers.3.w"),
    "fb3": (28920, 1, "atomic_model.fitting_net.nets._module_networks.0.layers.3.b"),
}
ROOT = "/dev/shm/R2-F/cppfused"


def engine_group(tag, which):
    z = np.load(f"{ROOT}/grads-{tag}-e1-f0.npz" if which == "e" else f"{ROOT}/grads-{tag}-e0-f1.npz")
    G = z["grads"].astype(np.float64)
    at = z["active_types"]
    out = {}
    for name, (off, cnt, _) in SLICES.items():
        if name == "T":
            full = np.zeros(119 * 8)
            flat = G[off:off + len(at) * 8]
            full[at[:, None] * 8 + np.arange(8)[None, :]] = flat.reshape(len(at), 8)
            out["T"] = full
        else:
            out[name] = G[off:off + cnt]
    return out


def ref_group(tag, which):
    z = np.load(f"{ROOT}/ref-{which}-{tag}.npz")
    return {name: z[sfx].reshape(-1).astype(np.float64) for name, (_, _, sfx) in SLICES.items()}


for tag in ("108", "72"):
    for which in ("e", "f"):
        eng = engine_group(tag, which)
        ref = ref_group(tag, which)
        tot_e = np.concatenate([eng[k] for k in SLICES])
        tot_r = np.concatenate([ref[k] for k in SLICES])
        nz = tot_e != 0
        ratio = tot_r[nz] / tot_e[nz]
        diff = tot_r - tot_e
        print(f"=== bucket {tag} {which}: ref_rms={np.sqrt((tot_r**2).mean()):.4g} "
              f"maxabs_diff={np.abs(diff).max():.4g} rms_diff={np.sqrt((diff**2).mean()):.4g} "
              f"ratio_med={np.median(ratio):.8f} ratio_p1={np.percentile(ratio,1):.8f} "
              f"ratio_p99={np.percentile(ratio,99):.8f}")
        for name in SLICES:
            r, e = ref[name], eng[name]
            d = r - e
            print(f"  {name:8s} refabs={np.abs(r).max():10.4f} maxdiff={np.abs(d).max():.4g} "
                  f"rmsdiff={np.sqrt((d**2).mean()):.4g}")
