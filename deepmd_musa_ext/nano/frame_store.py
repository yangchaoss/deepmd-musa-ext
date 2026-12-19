# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-resident batches with offline CSR and edge-only capacity padding."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from numbers import Integral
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
    source_order: Any = None
    source_row_ptr: Any = None


@dataclass(frozen=True)
class FrameBatch:
    """Device batch with concatenated CSR and an edge-only padded E axis."""

    fields: Mapping[str, Any]
    frame_ids: Any
    n_node: Any
    row_ptr: Any
    edge_src: Any
    edge_frame: Any
    col_idx: Any
    shift: Any
    edge_mask: Any
    edge_count: int
    edge_bucket: int
    destination_order: Any
    destination_row_ptr: Any
    source_order: Any
    source_row_ptr: Any
    total_nodes: int

    @property
    def atom_count(self) -> int:
        return self.total_nodes


def csr_from_rows(
    rows: Sequence[Sequence[int]], shifts: Sequence[Sequence[Sequence[int]]] | None = None
) -> CSRFrame:
    """Build a compact CSR frame from offline neighbor rows."""
    row_ptr = [0]
    col_idx: list[int] = []
    shift_rows: list[Sequence[int]] = []
    for i, row in enumerate(rows):
        values = [int(value) for value in row]
        if any(value < 0 or value >= len(rows) for value in values):
            raise ValueError("CSR neighbors must be valid local atoms")
        col_idx.extend(values)
        if shifts is None:
            if any(value == i for value in values):
                raise ValueError("zero-shift self edges are invalid")
            shift_rows.extend([(0, 0, 0)] * len(values))
        else:
            if len(shifts[i]) != len(values):
                raise ValueError("one image shift is required per neighbor")
            if any(
                value == i and tuple(map(int, image)) == (0, 0, 0)
                for value, image in zip(values, shifts[i])
            ):
                raise ValueError("zero-shift self edges are invalid")
            shift_rows.extend(shifts[i])
        row_ptr.append(len(col_idx))
    row_array = np.asarray(row_ptr, dtype=np.int64)
    col_array = np.asarray(col_idx, dtype=np.int32)
    source_order = np.argsort(col_array, kind="stable").astype(np.int64)
    source_row_ptr = np.searchsorted(
        col_array[source_order], np.arange(len(rows) + 1, dtype=np.int64), side="left"
    ).astype(np.int64)
    return CSRFrame(
        row_array,
        col_array,
        np.asarray(shift_rows, dtype=np.int32).reshape(-1, 3),
        source_order,
        source_row_ptr,
    )


def build_periodic_csr(coord: Any, cell: Any, rcut: float) -> CSRFrame:
    """Build a small-system periodic CSR including every image in the cutoff.

    This reference builder is intended for the Stage 2 prototype and small
    fixed-cell batches. Nonzero periodic images of the same atom are included
    when they are inside the cutoff; only the central atom is excluded.
    Production neighbor providers can supply the same ``CSRFrame`` contract
    using their own offline builder.
    """
    xyz = np.asarray(coord, dtype=np.float64).reshape(-1, 3)
    box = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(box).all():
        raise ValueError("finite nonempty coordinates and cell required")
    if not np.isfinite(rcut) or rcut <= 0:
        raise ValueError("rcut must be finite and positive")
    if abs(np.linalg.det(box)) < 1e-12:
        raise ValueError("cell must be nonsingular")
    inverse = np.linalg.inv(box)
    fractional = xyz @ inverse
    rows: list[list[int]] = []
    shifts: list[list[tuple[int, int, int]]] = []
    cutoff2 = float(rcut) ** 2
    offset_bounds = np.ceil(rcut * np.linalg.norm(inverse, axis=0) + 0.5).astype(int)
    offsets = tuple(
        product(*(range(-int(bound), int(bound) + 1) for bound in offset_bounds))
    )
    for i in range(len(xyz)):
        delta = fractional - fractional[i]
        base = -np.rint(delta).astype(np.int32)
        row_neighbors: list[int] = []
        row_shifts: list[tuple[int, int, int]] = []
        for offset in offsets:
            candidate_shift = base + np.asarray(offset, dtype=np.int32)
            candidate = (delta + candidate_shift) @ box
            norm = np.einsum("ij,ij->i", candidate, candidate)
            for j in np.flatnonzero(norm < cutoff2):
                image = tuple(int(x) for x in candidate_shift[j])
                if j == i and image == (0, 0, 0):
                    continue
                row_neighbors.append(int(j))
                row_shifts.append(image)
        rows.append(row_neighbors)
        shifts.append(row_shifts)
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
        checked_frames = []
        for frame in csr_frames:
            row_ptr = np.asarray(frame.row_ptr)
            col_idx = np.asarray(frame.col_idx)
            shift = np.asarray(frame.shift)
            if (
                row_ptr.ndim != 1
                or len(row_ptr) != self.natoms + 1
                or not np.issubdtype(row_ptr.dtype, np.integer)
                or not np.issubdtype(col_idx.dtype, np.integer)
                or not np.issubdtype(shift.dtype, np.integer)
                or row_ptr[0] != 0
                or np.any(row_ptr[1:] < row_ptr[:-1])
                or int(row_ptr[-1]) != len(col_idx)
                or shift.shape != (len(col_idx), 3)
            ):
                raise ValueError("invalid CSR row pointer or edge arrays")
            if len(col_idx) and (
                int(col_idx.min()) < 0 or int(col_idx.max()) >= self.natoms
            ):
                raise ValueError("CSR column outside local atom range")
            host_shift = self._host_array(frame.shift).reshape(-1, 3)
            for atom, (begin, end) in enumerate(zip(row_ptr[:-1], row_ptr[1:])):
                start, stop = int(begin), int(end)
                row_cols = col_idx[start:stop]
                row_shift = host_shift[start:stop]
                if np.any((row_cols == atom) & np.all(row_shift == 0, axis=1)):
                    raise ValueError("CSR must not contain zero-shift self edges")
            if frame.source_order is None or frame.source_row_ptr is None:
                host_cols = self._host_array(frame.col_idx)
                source_order = np.argsort(host_cols, kind="stable").astype(np.int64)
                source_row_ptr = np.searchsorted(
                    host_cols[source_order], np.arange(self.natoms + 1, dtype=np.int64),
                    side="left",
                ).astype(np.int64)
            else:
                host_cols = self._host_array(frame.col_idx)
                source_order = np.asarray(self._host_array(frame.source_order), dtype=np.int64)
                source_row_ptr = np.asarray(self._host_array(frame.source_row_ptr), dtype=np.int64)
                if (
                    source_order.shape != (len(col_idx),)
                    or source_row_ptr.shape != (self.natoms + 1,)
                    or sorted(source_order.tolist()) != list(range(len(col_idx)))
                    or np.any(host_cols[source_order][1:] < host_cols[source_order][:-1])
                    or not np.array_equal(
                        source_row_ptr,
                        np.searchsorted(
                            host_cols[source_order],
                            np.arange(self.natoms + 1, dtype=np.int64),
                            side="left",
                        ),
                    )
                ):
                    raise ValueError("invalid source CSR ordering")
            checked_frames.append(
                self._resident_csr(
                    CSRFrame(frame.row_ptr, frame.col_idx, frame.shift, source_order, source_row_ptr)
                )
            )
        self.csr_frames = tuple(checked_frames)
        for key, value in self.fields.items():
            if int(value.shape[0]) != self.nframes:
                raise ValueError(f"field {key!r} has the wrong frame dimension")

    def _resident(self, value: Any) -> Any:
        if self._torch is not None:
            return self._torch.as_tensor(value, device=self.device)
        return np.asarray(value)

    @staticmethod
    def _host_array(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def _resident_csr(self, frame: CSRFrame) -> CSRFrame:
        return CSRFrame(
            self._resident(frame.row_ptr),
            self._resident(frame.col_idx),
            self._resident(frame.shift),
            self._resident(frame.source_order),
            self._resident(frame.source_row_ptr),
        )

    @staticmethod
    def _bucket(edge_count: int) -> int:
        alignment = 1024
        return 0 if edge_count == 0 else ((edge_count + alignment - 1) // alignment) * alignment

    def assemble(self, frame_ids: Sequence[int], *, edge_bucket: int | None = None) -> FrameBatch:
        requested = tuple(frame_ids)
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in requested):
            raise ValueError("frame_ids must be integer indices")
        ids = [int(value) for value in requested]
        if not ids or any(value < 0 or value >= self.nframes for value in ids):
            raise ValueError("frame_ids must be nonempty valid indices")
        if self._torch is not None:
            torch = self._torch
            index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            fields = {key: value.index_select(0, index) for key, value in self.fields.items()}
            row_parts = []
            cols = []
            shifts = []
            edge_frames = []
            source_orders = []
            source_counts = []
            edge_offset = 0
            for frame_index, source_id in enumerate(ids):
                frame = self.csr_frames[source_id]
                row_parts.append(frame.row_ptr[:-1] + edge_offset)
                cols.append(frame.col_idx + frame_index * self.natoms)
                shifts.append(frame.shift)
                edge_frames.append(
                    torch.full(
                        (len(frame.col_idx),), frame_index,
                        dtype=torch.int64, device=self.device,
                    )
                )
                source_orders.append(frame.source_order + edge_offset)
                source_counts.append(frame.source_row_ptr[1:] - frame.source_row_ptr[:-1])
                edge_offset += len(frame.col_idx)
            row_ptr = torch.cat((*row_parts, torch.as_tensor([edge_offset], device=self.device)))
            src = torch.repeat_interleave(
                torch.arange(len(row_ptr) - 1, dtype=torch.int64, device=self.device),
                row_ptr[1:] - row_ptr[:-1],
            )
            edge_frame = (
                torch.cat(edge_frames)
                if edge_frames
                else torch.empty(0, dtype=torch.int64, device=self.device)
            )
            col_idx = torch.cat(cols) if cols else torch.empty(0, dtype=torch.int32, device=self.device)
            shift = torch.cat(shifts) if shifts else torch.empty((0, 3), dtype=torch.int32, device=self.device)
            n_node = torch.full((len(ids),), self.natoms, dtype=torch.int32, device=self.device)
            ids_out = torch.as_tensor(ids, dtype=torch.int32, device=self.device)
            source_order_valid = torch.cat(source_orders) if source_orders else torch.empty(0, dtype=torch.long, device=self.device)
            source_node_counts = torch.cat(source_counts) if source_counts else torch.zeros(0, dtype=torch.long, device=self.device)
            mask = lambda n: torch.ones(n, dtype=torch.bool, device=self.device)
            zeros_src = lambda n: torch.zeros(n, dtype=src.dtype, device=self.device)
            zeros_col = lambda n: torch.zeros(n, dtype=col_idx.dtype, device=self.device)
            zeros_shift = lambda n: torch.zeros((n, 3), dtype=shift.dtype, device=self.device)
        else:
            index = np.asarray(ids, dtype=np.int64)
            fields = {key: value[index] for key, value in self.fields.items()}
            row_parts = []
            cols = []
            shifts = []
            edge_frames = []
            source_orders = []
            source_counts = []
            edge_offset = 0
            for frame_index, source_id in enumerate(ids):
                frame = self.csr_frames[source_id]
                row_parts.append(frame.row_ptr[:-1] + edge_offset)
                cols.append(frame.col_idx + frame_index * self.natoms)
                shifts.append(frame.shift)
                edge_frames.append(
                    np.full(len(frame.col_idx), frame_index, dtype=np.int64)
                )
                source_orders.append(frame.source_order + edge_offset)
                source_counts.append(np.diff(frame.source_row_ptr))
                edge_offset += len(frame.col_idx)
            row_ptr = np.concatenate((*row_parts, np.asarray([edge_offset], dtype=np.int64)))
            src = np.repeat(np.arange(len(row_ptr) - 1, dtype=np.int64), np.diff(row_ptr))
            edge_frame = (
                np.concatenate(edge_frames)
                if edge_frames
                else np.empty(0, dtype=np.int64)
            )
            col_idx = np.concatenate(cols) if cols else np.empty(0, dtype=np.int32)
            shift = np.concatenate(shifts) if shifts else np.empty((0, 3), dtype=np.int32)
            n_node = np.full((len(ids),), self.natoms, dtype=np.int32)
            ids_out = index.astype(np.int32)
            source_order_valid = np.concatenate(source_orders) if source_orders else np.empty(0, dtype=np.int64)
            source_node_counts = np.concatenate(source_counts) if source_counts else np.zeros(0, dtype=np.int64)
            mask = lambda n: np.ones(n, dtype=np.bool_)
            zeros_src = lambda n: np.zeros(n, dtype=src.dtype)
            zeros_col = lambda n: np.zeros(n, dtype=col_idx.dtype)
            zeros_shift = lambda n: np.zeros((n, 3), dtype=shift.dtype)

        edge_count = int(edge_offset)
        if edge_bucket is not None and (
            isinstance(edge_bucket, bool) or not isinstance(edge_bucket, Integral)
        ):
            raise ValueError("edge bucket must be an integer")
        capacity = self._bucket(edge_count) if edge_bucket is None else int(edge_bucket)
        if capacity < edge_count or capacity < 0:
            raise ValueError("edge bucket cannot be smaller than the valid edge count")
        if capacity and capacity % 1024 and capacity != edge_count:
            raise ValueError(
                "padded edge bucket must be a multiple of 1024; exact edge capacity is allowed"
            )
        pad = capacity - edge_count
        if pad:
            src = self._concat(src, zeros_src(pad))
            edge_frame = self._concat(
                edge_frame,
                torch.zeros(pad, dtype=torch.int64, device=self.device)
                if self._torch is not None
                else np.zeros(pad, dtype=np.int64),
            )
            col_idx = self._concat(col_idx, zeros_col(pad))
            shift = self._concat(shift, zeros_shift(pad))
        edge_mask = self._concat(mask(edge_count), self._false_mask(pad))
        total_nodes = len(ids) * self.natoms
        if self._torch is not None:
            destination_order = torch.arange(
                capacity, dtype=torch.int64, device=self.device
            )
            destination_row_ptr = row_ptr.to(dtype=torch.int64)
            source_order = torch.cat(
                (
                    source_order_valid,
                    torch.arange(edge_count, capacity, dtype=torch.int64, device=self.device),
                )
            )
            source_row_ptr = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int64, device=self.device),
                    torch.cumsum(source_node_counts.to(dtype=torch.int64), dim=0),
                )
            )
        else:
            destination_order = np.arange(capacity, dtype=np.int64)
            destination_row_ptr = np.asarray(row_ptr, dtype=np.int64)
            source_order = np.concatenate(
                (source_order_valid, np.arange(edge_count, capacity, dtype=np.int64))
            )
            source_row_ptr = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(source_node_counts, dtype=np.int64))
            ).astype(np.int64)
        return FrameBatch(
            fields, ids_out, n_node, row_ptr, src, edge_frame, col_idx, shift, edge_mask,
            edge_count, capacity, destination_order, destination_row_ptr,
            source_order, source_row_ptr, total_nodes,
        )

    def _concat(self, left: Any, right: Any) -> Any:
        return self._torch.cat((left, right)) if self._torch is not None else np.concatenate((left, right))

    def _false_mask(self, count: int) -> Any:
        if self._torch is not None:
            return self._torch.zeros(count, dtype=self._torch.bool, device=self.device)
        return np.zeros(count, dtype=np.bool_)
