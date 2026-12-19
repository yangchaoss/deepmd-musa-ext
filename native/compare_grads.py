#!/usr/bin/env python3
"""Compare engine 17-group grads against the PyTorch reference (pod-side)."""
import numpy as np

OFF_T = 0
SLICES = [
    ("T", OFF_T, None, "T"),
    ("freqs", 64, 16, "adam_freqs"),
    ("rad_w0", 80, 768, "radial_embedding.layers.0.w"),
    ("rad_w1", 848, 192, "radial_embedding.layers.1.w"),
    ("pf_w0", 1040, 1536, "pair_film.network.layers.0.w"),
    ("pf_w1", 2576, 768, "pair_film.network.layers.1.w"),
    ("al1", 3344, 16, "channel_alignment.0.w"),
    ("al2", 3360, 16, "channel_alignment.1.w"),
    ("pr2", 3376, 8, "probe_projections.1.w"),
    ("fw0", 3384, 6720, "_module_networks.0.layers.0.w"),
    ("fb0", 10104, 96, "_module_networks.0.layers.0.b"),
    ("fw1", 10200, 9216, "_module_networks.0.layers.1.w"),
    ("fb1", 19416, 96, "_module_networks.0.layers.1.b"),
    ("fw2", 19512, 9216, "_module_networks.0.layers.2.w"),
    ("fb2", 28728, 96, "_module_networks.0.layers.2.b"),
    ("fw3", 28824, 96, "_module_networks.0.layers.3.w"),
    ("fb3", 28920, 1, "_module_networks.0.layers.3.b"),
]


def main(root="/dev/shm/R2-F/cppfused"):
    out = {}
    for tag in ("108", "72"):
        ref = np.load(f"{root}/ref-grads-{tag}.npz")
        ge = np.load(f"{root}/grads-{tag}-e1-f0.npz")
        gf = np.load(f"{root}/grads-{tag}-e0-f1.npz")
        Ge, Gf = ge["grads"], gf["grads"]
        at = ge["active_types"]

        def rvec(name):
            if name == "T":
                return ref["T"][at].reshape(-1)
            for k in ref.files:
                if k.endswith(name):
                    return ref[k].reshape(-1)
            raise KeyError(name)

        rows = []
        allres, allref = [], []
        for name, off, cnt, suffix in SLICES:
            r = rvec(suffix)
            if name == "T":
                e = Ge[off:off + len(r)]
                f = Gf[off:off + len(r)]
            else:
                e = Ge[off:off + cnt]
                f = Gf[off:off + cnt]
            A = np.stack([e, f], 1)
            coef, *_ = np.linalg.lstsq(A, r, rcond=None)
            res = r - A @ coef
            rows.append((name, float(coef[0]), float(coef[1]),
                         float(np.abs(r).max()), float(np.sqrt((r ** 2).mean())),
                         float(np.abs(res).max()), float(np.sqrt((res ** 2).mean()))))
            allres.append(res)
            allref.append(r)
        allres = np.concatenate(allres)
        allref = np.concatenate(allref)
        out[tag] = {
            "pooled_max_abs_resid": float(np.abs(allres).max()),
            "pooled_rms_resid": float(np.sqrt((allres ** 2).mean())),
            "ref_rms": float(np.sqrt((allref ** 2).mean())),
            "rows": rows,
        }
        print(f"=== bucket {tag}: pooled max_abs_resid={out[tag]['pooled_max_abs_resid']:.3e} "
              f"rms_resid={out[tag]['pooled_rms_resid']:.3e} ref_rms={out[tag]['ref_rms']:.3e}")
        print(f"{'param':8s} {'a(e)':>8s} {'b(f)':>9s} {'refabsmax':>10s} {'refrms':>9s} {'maxres':>10s} {'rmsres':>10s}")
        for row in rows:
            print(f"{row[0]:8s} {row[1]:8.4f} {row[2]:9.4f} {row[3]:10.4f} {row[4]:9.4f} {row[5]:10.4f} {row[6]:10.4f}")
    return out


if __name__ == "__main__":
    main()
