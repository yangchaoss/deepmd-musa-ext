#!/usr/bin/env python3
"""Ordered edge-list comparison: NPZ CSR vs build_neighbor_graph for frame 0."""
import numpy as np
from pathlib import Path


def main():
    z = np.load("/dev/shm/R2-F/wave4-v34/inputs/A01-train-10x108.npz")
    coord = z["coord"]; cell = z["cell"]; atype = z["atype"]
    row_ptr = np.asarray(z["row_ptr"]); col_idx = z["col_idx"]; shift = z["shift"]
    offsets = np.asarray(z["edge_offsets"])
    fid = 0
    nat = atype.shape[1]
    begin, end = int(offsets[fid]), int(offsets[fid + 1])
    rows = np.repeat(np.arange(nat), np.diff(row_ptr[fid]))
    cols = col_idx[begin:end]
    cf = coord[fid].astype(np.float32); bf = cell[fid].astype(np.float32).reshape(3, 3)
    img = shift[begin:end].astype(np.float32) @ bf
    npz_ev = cf[cols] - cf[rows] + img

    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph
    ng = build_neighbor_graph(cf[None], atype[fid][None], bf[None], 6.0)
    mask = np.asarray(ng.edge_mask)
    bs = np.asarray(ng.edge_index[0])[mask].astype(np.int64)
    bd = np.asarray(ng.edge_index[1])[mask].astype(np.int64)
    bev = np.asarray(ng.edge_vec)[mask].astype(np.float32)
    bshift = np.asarray(ng.edge_shift)[mask] if hasattr(ng, "edge_shift") else None
    order = np.argsort(bd % nat, kind="stable")
    bs, bd, bev = bs[order], bd[order], bev[order]
    if bshift is not None:
        bshift = bshift[order]
    print("lens npz/bench", len(npz_ev), len(bev))
    same_center = np.array_equal(rows, bd % nat)
    print("center sequences equal:", same_center)
    same_cols = np.array_equal(cols, bs % nat)
    print("col(neighbor) sequences equal:", same_cols)
    if same_cols:
        d = np.abs(npz_ev - bev)
        print("edge_vec max abs diff", float(d.max()), "rms", float(np.sqrt((d ** 2).mean())))
    if bshift is not None:
        same_shift = np.array_equal(shift[begin:end].astype(np.int32), bshift.astype(np.int32))
        print("shift sequences equal:", same_shift, "n_diff", int((shift[begin:end].astype(np.int32) != bshift.astype(np.int32)).sum()))


if __name__ == "__main__":
    main()
