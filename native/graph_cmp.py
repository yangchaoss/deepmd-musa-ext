#!/usr/bin/env python3
"""Compare bench_fused's graph build against the reference NPZ CSR for frame 0."""
import numpy as np
from pathlib import Path


def main():
    p = Path("/dev/shm/R2-F/wave4-v34/inputs/A01-train-10x108.npz")
    z = np.load(p)
    coord = z["coord"]; cell = z["cell"]; atype = z["atype"]
    row_ptr = z["row_ptr"]; col_idx = z["col_idx"]; shift = z["shift"]
    offsets = z["edge_offsets"]
    fid = 0
    nat = atype.shape[1]
    c = coord[fid].astype(np.float64)
    box = cell[fid].astype(np.float64).reshape(3, 3)
    begin, end = int(offsets[fid]), int(offsets[fid + 1])
    cols = col_idx[begin:end]
    sh = shift[begin:end]
    rows = np.repeat(np.arange(nat), np.diff(np.asarray(row_ptr)[fid]))
    # adapter edge_vec, float32
    cf = coord[fid].astype(np.float32)
    bf = box.astype(np.float32)
    img = sh.astype(np.float32) @ bf
    npz_ev = cf[cols] - cf[rows] + img
    npz_edges = np.stack([rows, cols], 1)

    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph
    ng = build_neighbor_graph(c[None].astype(np.float32), atype[fid][None], box[None].astype(np.float32), 6.0)
    mask = np.asarray(ng.edge_mask)
    bs = np.asarray(ng.edge_index[0])[mask].astype(np.int64)
    bd = np.asarray(ng.edge_index[1])[mask].astype(np.int64)
    bev = np.asarray(ng.edge_vec)[mask].astype(np.float32)
    bench_edges = np.stack([bs % nat, bd % nat], 1)

    print("npz edges", len(npz_edges), "bench edges", len(bench_edges))
    s_npz = set(map(tuple, np.unique(npz_edges, axis=0).tolist()))
    s_bn = set(map(tuple, np.unique(bench_edges, axis=0).tolist()))
    print("unique npz", len(s_npz), "unique bench", len(s_bn), "sym diff", len(s_npz ^ s_bn))

    # per (src,dst) pair, max |edge_vec| difference
    d = {}
    for i, (a, b) in enumerate(npz_edges):
        d.setdefault((int(a), int(b)), []).append(npz_ev[i])
    worst = 0.0
    n_missing = 0
    for i, (a, b) in enumerate(bench_edges):
        key = (int(a), int(b))
        if key not in d:
            n_missing += 1
            continue
        ref = np.mean(np.array(d[key]), 0)
        worst = max(worst, float(np.abs(ref - bev[i]).max()))
    print("bench edges missing in npz", n_missing, "worst per-pair edge_vec diff", worst)


if __name__ == "__main__":
    main()
