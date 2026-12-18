# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-resident batches with offline CSR and edge-only capacity padding."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np


def auto1024_batch_size(natoms: int, budget: int = 1024) -> int:
    """Match DeepMD's whole-frame auto batch rule for one fixed-size system."""
    if type(natoms) is not int or natoms <= 0 or type(budget) is not int or budget <= 0:
        raise ValueError("natoms and budget must be positive integers")
    return max(1, (budget + natoms - 1) // natoms)


@dataclass(frozen=True)
class CSRFrame:
    """One frame's valid directed edges, in local atom numbering."""

    row_ptr: Any
    col_idx: Any
    shift: Any


@dataclass(frozen=True)
class FrameBatch:
    """Device batch plus an edge-padded CSR view for a later fused core."""

    fields: Mapping[str, Any]
    frame_ids: Any
    n_node: Any
    row_ptr: Any
    col_idx: Any
    shift: Any
    edge_mask: Any
    edge_count: int
    edge_bucket: int

    @property
    def atom_count(self) -> int:
        return int(sum(int(value) for value in self.n_node.tolist()))


def csr_from_rows(
    rows: Sequence[Sequence[int]], shifts: Sequence[Sequence[Sequence[int]]] | None = None
) -> CSRFrame:
    """Build a compact CSR frame from offline neighbor rows."""
    row_ptr = [0]
    col_idx: list[int] = []
    shift_rows: list[Sequence[int]] = []
    for i, row in enumerate(rows):
        values = [int(value) for value in row]
        if any(value < 0 or value >= len(rows) or value == i for value in values):
            raise ValueError("CSR neighbors must be valid non-self local atoms")
        col_idx.extend(values)
        if shifts is None:
            shift_rows.extend([(0, 0, 0)] * len(values))
        else:
            if len(shifts[i]) != len(values):
                raise ValueError("one image shift is required per neighbor")
            shift_rows.extend(shifts[i])
        row_ptr.append(len(col_idx))
    return CSRFrame(
        np.asarray(row_ptr, dtype=np.int64),
        np.asarray(col_idx, dtype=np.int32),
        np.asarray(shift_rows, dtype=np.int32).reshape(-1, 3),
    )


def build_periodic_csr(coord: Any, cell: Any, rcut: float) -> CSRFrame:
    """Build a small-system periodic CSR on the host before device execution.

    This reference builder is intended for the Stage 2 prototype and small
    fixed-cell batches. Production neighbor providers can supply the same
    ``CSRFrame`` contract using their own offline builder.
    """
    xyz = np.asarray(coord, dtype=np.float64).reshape(-1, 3)
    box = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(box).all():
        raise ValueError("finite nonempty coordinates and cell required")
    if not np.isfinite(rcut) or rcut <= 0:
        raise ValueError("rcut must be finite and positive")
    if abs(np.linalg.det(box)) < 1e-12:
        raise ValueError("cell must be nonsingular")
    fractional = xyz @ np.linalg.inv(box)
    rows: list[list[int]] = []
    shifts: list[list[tuple[int, int, int]]] = []
    cutoff2 = float(rcut) ** 2
    neighbors = tuple(product((-1, 0, 1), repeat=3))
    for i in range(len(xyz)):
        delta = fractional - fractional[i]
        base = -np.rint(delta).astype(np.int32)
        best_shift = base.copy()
        best = (delta + best_shift) @ box
        best_norm = np.einsum("ij,ij->i", best, best)
        for offset in neighbors:
            candidate_shift = base + np.asarray(offset, dtype=np.int32)
            candidate = (delta + candidate_shift) @ box
            norm = np.einsum("ij,ij->i", candidate, candidate)
            take = norm < best_norm
            best_norm[take] = norm[take]
            best_shift[take] = candidate_shift[take]
        selected = np.flatnonzero((best_norm < cutoff2) & (np.arange(len(xyz)) != i))
        rows.append(selected.tolist())
        shifts.append([tuple(int(x) for x in best_shift[j]) for j in selected])
    return csr_from_rows(rows, shifts)


class FrameStore:
    """Keep per-frame tensors resident and assemble batches by device indices."""

    def __init__(
        self,
        fields: Mapping[str, Any],
        csr_frames: Sequence[CSRFrame],
        *,
        device: Any = None,
    ) -> None:
        if "atype" not in fields or not fields:
            raise ValueError("frame fields must include atype")
        self.device = device
        self._torch = None
        if device is not None:
            import torch

            self._torch = torch
        self.fields = {
            key: self._resident(value) for key, value in fields.items()
        }
        shape = tuple(self.fields["atype"].shape)
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
            raise ValueError("atype must have shape (nframes, natoms)")
        self.nframes, self.natoms = map(int, shape)
        if len(csr_frames) != self.nframes:
            raise ValueError("one prebuilt CSR is required per frame")
        self.csr_frames = tuple(
            self._resident_csr(frame) for frame in csr_frames
        )
        for key, value in self.fields.items():
            if int(value.shape[0]) != self.nframes:
                raise ValueError(f"field {key!r} has the wrong frame dimension")
        for frame in self.csr_frames:
            if len(frame.row_ptr) != self.natoms + 1:
                raise ValueError("CSR node count differs from atype")
            if int(frame.row_ptr[-1]) != len(frame.col_idx) or len(frame.shift) != len(frame.col_idx):
                raise ValueError("inconsistent CSR edge arrays")
            if len(frame.col_idx) and (
                int(frame.col_idx.min()) < 0 or int(frame.col_idx.max()) >= self.natoms
            ):
                raise ValueError("CSR column outside local atom range")

    def _resident(self, value: Any) -> Any:
        if self._torch is not None:
            return self._torch.as_tensor(value, device=self.device)
        return np.asarray(value)

    def _resident_csr(self, frame: CSRFrame) -> CSRFrame:
        return CSRFrame(
            self._resident(frame.row_ptr),
            self._resident(frame.col_idx),
            self._resident(frame.shift),
        )

    @staticmethod
    def _bucket(edge_count: int) -> int:
        alignment = 1024
        return 0 if edge_count == 0 else ((edge_count + alignment - 1) // alignment) * alignment

    def assemble(self, frame_ids: Sequence[int], *, edge_bucket: int | None = None) -> FrameBatch:
        ids = [int(value) for value in frame_ids]
        if not ids or any(value < 0 or value >= self.nframes for value in ids):
            raise ValueError("frame_ids must be nonempty valid indices")
        if self._torch is not None:
            torch = self._torch
            index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            fields = {key: value.index_select(0, index) for key, value in self.fields.items()}
            row_parts = []
            cols = []
            shifts = []
            edge_offset = 0
            for frame_index, source_id in enumerate(ids):
                frame = self.csr_frames[source_id]
                row_parts.append(frame.row_ptr[:-1] + edge_offset)
                cols.append(frame.col_idx + frame_index * self.natoms)
                shifts.append(frame.shift)
                edge_offset += len(frame.col_idx)
            row_ptr = torch.cat((*row_parts, torch.as_tensor([edge_offset], device=self.device)))
            col_idx = torch.cat(cols) if cols else torch.empty(0, dtype=torch.int32, device=self.device)
            shift = torch.cat(shifts) if shifts else torch.empty((0, 3), dtype=torch.int32, device=self.device)
            n_node = torch.full((len(ids),), self.natoms, dtype=torch.int32, device=self.device)
            ids_out = torch.as_tensor(ids, dtype=torch.int32, device=self.device)
            mask = lambda n: torch.ones(n, dtype=torch.bool, device=self.device)
            zeros_col = lambda n: torch.zeros(n, dtype=col_idx.dtype, device=self.device)
            zeros_shift = lambda n: torch.zeros((n, 3), dtype=shift.dtype, device=self.device)
        else:
            index = np.asarray(ids, dtype=np.int64)
            fields = {key: value[index] for key, value in self.fields.items()}
            row_parts = []
            cols = []
            shifts = []
            edge_offset = 0
            for frame_index, source_id in enumerate(ids):
                frame = self.csr_frames[source_id]
                row_parts.append(frame.row_ptr[:-1] + edge_offset)
                cols.append(frame.col_idx + frame_index * self.natoms)
                shifts.append(frame.shift)
                edge_offset += len(frame.col_idx)
            row_ptr = np.concatenate((*row_parts, np.asarray([edge_offset], dtype=np.int64)))
            col_idx = np.concatenate(cols) if cols else np.empty(0, dtype=np.int32)
            shift = np.concatenate(shifts) if shifts else np.empty((0, 3), dtype=np.int32)
            n_node = np.full((len(ids),), self.natoms, dtype=np.int32)
            ids_out = index.astype(np.int32)
            mask = lambda n: np.ones(n, dtype=np.bool_)
            zeros_col = lambda n: np.zeros(n, dtype=col_idx.dtype)
            zeros_shift = lambda n: np.zeros((n, 3), dtype=shift.dtype)

        edge_count = int(edge_offset)
        capacity = self._bucket(edge_count) if edge_bucket is None else int(edge_bucket)
        if capacity < edge_count or capacity < 0:
            raise ValueError("edge bucket cannot be smaller than the valid edge count")
        pad = capacity - edge_count
        if pad:
            col_idx = self._concat(col_idx, zeros_col(pad))
            shift = self._concat(shift, zeros_shift(pad))
        edge_mask = self._concat(mask(edge_count), self._false_mask(pad))
        return FrameBatch(
            fields, ids_out, n_node, row_ptr, col_idx, shift, edge_mask,
            edge_count, capacity,
        )

    def _concat(self, left: Any, right: Any) -> Any:
        return self._torch.cat((left, right)) if self._torch is not None else np.concatenate((left, right))

    def _false_mask(self, count: int) -> Any:
        if self._torch is not None:
            return self._torch.zeros(count, dtype=self._torch.bool, device=self.device)
        return np.zeros(count, dtype=np.bool_)
