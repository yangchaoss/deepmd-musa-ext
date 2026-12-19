#!/usr/bin/env python3
"""Single-step parameter-update error from a warmed HybridMuon state.

The optimizer momentum is matured with ``--warm`` reference-gradient steps,
then one further step is taken with the reference gradient and with the engine
gradient from the identical state; the difference is the update error.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch

import hybrid_step as hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", type=int, default=50)
    ap.add_argument("--tag", default="108")
    args = ap.parse_args()
    torch.musa.set_device("musa:0")
    import deepmd_musa_ext.nano.deepmd_csr_adapter as mod
    adapter = mod.dpa4c_adapter_factory(
        device="musa:0", config_path="/dev/shm/R2-F/cppfused/cfg-hybrid.json")
    assert adapter.optimizer_receipt.get("step_orthogonalizer", "").startswith("external:")
    eg = hs.engine_grouped(args.tag, 100.0)
    rg = hs.ref_grouped(args.tag)
    for _ in range(args.warm):
        hs.assign_grad(adapter, rg)
        adapter.optimizer.step()
        torch.musa.synchronize()
    base = hs.snapshot(adapter)
    opt = copy.deepcopy(adapter.optimizer.state_dict())

    def one(grouped):
        hs.restore(adapter, base, opt)
        hs.assign_grad(adapter, grouped)
        adapter.optimizer.step()
        torch.musa.synchronize()
        return hs.snapshot(adapter)

    ref_after = one(rg)
    eng_after = one(eg)
    out = {k: float((eng_after[k] - ref_after[k]).abs().max()) for k in base}
    per = {}
    for k, v in out.items():
        try:
            short = hs._short_name(k)
        except KeyError:
            continue
        upd = float((ref_after[k] - base[k]).abs().max())
        per[short] = {"delta": v, "ref_update": upd, "delta_rel": v / max(upd, 1e-30)}
    worst = sorted(per.items(), key=lambda kv: -kv[1]["delta"])[:5]
    result = {
        "tag": args.tag, "warm": args.warm,
        "delta_theta_max": max(out.values()),
        "update_ref_max": max(float((ref_after[k] - base[k]).abs().max()) for k in base),
        "top": {k: v for k, v in worst},
    }
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
