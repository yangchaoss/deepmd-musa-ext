#!/usr/bin/env python3
"""Worst relative elements of the engine vs reference PairFiLM gradients."""
import numpy as np

ROOT = "/dev/shm/R2-F/cppfused"
PF = {
    "pf_w0": (1040, 1536, "atomic_model.descriptor.pair_film.network.layers.0.w"),
    "pf_w1": (2576, 768, "atomic_model.descriptor.pair_film.network.layers.1.w"),
}


def main():
    for tag in ("108", "72"):
        for which in ("e", "f"):
            z = np.load(f"{ROOT}/grads-{tag}-e1-f0.npz" if which == "e" else f"{ROOT}/grads-{tag}-e0-f1.npz")
            G = z["grads"].astype(np.float64)
            ref = np.load(f"{ROOT}/ref-{which}-{tag}.npz")
            for name, (off, cnt, sfx) in PF.items():
                r = ref[sfx].reshape(-1).astype(np.float64)
                e = G[off:off + cnt]
                # worst relative difference, only where |r| is meaningful
                mask = np.abs(r) > 1e-6 * np.abs(r).max()
                rel = np.zeros_like(r)
                rel[mask] = np.abs((r - e)[mask]) / np.abs(r[mask])
                k = np.argsort(rel)[::-1][:4]
                print(f"{tag} {which} {name}: refmax={np.abs(r).max():.4g} engmax={np.abs(e).max():.4g} "
                      f"relmax={rel.max():.3e} at {k.tolist()} refvals={r[k].round(6).tolist()} "
                      f"engvals={e[k].round(6).tolist()}")


if __name__ == "__main__":
    main()
