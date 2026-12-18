# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional deterministic CSR reductions for DeePMD's training force adjoint."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import importlib
from typing import Any, Callable, Iterator

from .csr_core import CSRGraphUnsupported


_CSR_FORCE_ACTIVE: ContextVar[bool] = ContextVar("deepmd_musa_csr_force_active", default=False)


@contextmanager
def csr_force_graph_scope() -> Iterator[None]:
    """Mark only a FrameStore CSR forward as requiring CSR force reductions."""
    token = _CSR_FORCE_ACTIVE.set(True)
    try:
        yield
    finally:
        _CSR_FORCE_ACTIVE.reset(token)


def import_reducer(spec: str) -> Callable[..., Any]:
    """Load an optional reducer by ``package.module:function`` without vendoring it."""
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("CSR force reducer must use importable.module:function syntax")
    reducer = getattr(importlib.import_module(module_name), attribute)
    if not callable(reducer):
        raise TypeError(f"CSR force reducer {spec!r} is not callable")
    return reducer


def _reduce_payload(
    reducer: Callable[..., Any],
    payload: Any,
    index: Any,
    order: Any,
    row_ptr: Any,
    edge_mask: Any,
    rows: int,
) -> Any:
    trailing = tuple(payload.shape[1:])
    # Keep the leading edge dimension symbolic for Dynamo/AOT fake tensors.
    # Converting shape[0] to int here freezes its example value and produces
    # invalid reshape guards when the compiled graph specializes another bucket.
    flat = payload.flatten(start_dim=1)
    reduced = reducer(flat, index, order, row_ptr, edge_mask)
    expected = (rows, flat.shape[1])
    if tuple(reduced.shape) != expected:
        raise CSRGraphUnsupported(
            f"CSR reducer returned shape {tuple(reduced.shape)}, expected {expected}"
        )
    return reduced.reshape((rows, *trailing)).to(dtype=payload.dtype)


def make_csr_edge_energy_deriv(
    original: Callable[..., Any],
    reducer: Callable[..., Any],
    *,
    probe_only: bool = False,
    contract_receipt: list[dict[str, Any]] | None = None,
) -> Callable[..., Any]:
    """Use prebuilt source/destination CSR for the create_graph force adjoint.

    DeePMD's native helper accepts CSR metadata but currently drops it when
    ``create_graph=True``. This wrapper substitutes only the edge-to-node
    force/atom-virial reductions; its energy derivative, frame virial helper,
    dtype, and returned tuple retain DeePMD semantics.
    """

    @wraps(original)
    def edge_energy_deriv(
        energy: Any,
        edge_vec: Any,
        edge_index: Any,
        edge_mask: Any,
        n_node: Any,
        destination_order: Any = None,
        destination_row_ptr: Any = None,
        source_order: Any = None,
        source_row_ptr: Any = None,
        node_capacity: int | None = None,
        *,
        do_atomic_virial: bool = False,
        create_graph: bool = False,
        force_precision: Any = None,
    ) -> Any:
        if not create_graph or not _CSR_FORCE_ACTIVE.get():
            return original(
                energy,
                edge_vec,
                edge_index,
                edge_mask,
                n_node,
                destination_order,
                destination_row_ptr,
                source_order,
                source_row_ptr,
                node_capacity,
                do_atomic_virial=do_atomic_virial,
                create_graph=create_graph,
                force_precision=force_precision,
            )

        metadata = (
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
        )
        if any(value is None for value in metadata):
            raise CSRGraphUnsupported(
                "CSR force reduction was requested but source/destination CSR metadata is incomplete"
            )
        csr_rows = int(destination_row_ptr.shape[0]) - 1
        source_rows = int(source_row_ptr.shape[0]) - 1
        contract = {
            "edge_count": str(edge_vec.shape[0]),
            "edge_vec_dtype": str(edge_vec.dtype),
            "destination_csr_rows": csr_rows,
            "source_csr_rows": source_rows,
            "node_capacity": None if node_capacity is None else int(node_capacity),
            "probe_only": probe_only,
        }
        if contract_receipt is not None and len(contract_receipt) < 64:
            if not contract_receipt or contract_receipt[-1] != contract:
                contract_receipt.append(contract)
        if edge_vec.ndim != 2 or edge_vec.shape[-1] != 3 or edge_index.shape != (2, edge_vec.shape[0]):
            raise CSRGraphUnsupported("CSR force reduction received an invalid edge layout")
        if node_capacity is None:
            raise CSRGraphUnsupported(
                "CSR force reduction requires the static node_capacity supplied by the graph lower"
            )
        if probe_only or csr_rows != int(node_capacity) or source_rows != int(node_capacity):
            contract["eligible"] = False
            contract["fallback"] = (
                "probe-only" if probe_only else "CSR row capacity mismatch"
            )
            # Some compiled DeePMD subgraphs operate on a local node slice,
            # while FrameStore metadata describes the full fused batch. In
            # that case the CSR view is not applicable; preserve DeePMD's
            # native scatter semantics for this call.
            return original(
                energy,
                edge_vec,
                edge_index,
                edge_mask,
                n_node,
                destination_order,
                destination_row_ptr,
                source_order,
                source_row_ptr,
                node_capacity,
                do_atomic_virial=do_atomic_virial,
                create_graph=create_graph,
                force_precision=force_precision,
            )
        contract["eligible"] = True

        import torch

        (edge_gradient,) = torch.autograd.grad(
            energy.sum() if energy.dim() else energy,
            edge_vec,
            create_graph=True,
            retain_graph=True,
        )
        rows = int(node_capacity)
        if rows < 0:
            raise CSRGraphUnsupported("node_capacity must be nonnegative")
        source = edge_index[0] % rows if rows else edge_index[0]
        destination = edge_index[1] % rows if rows else edge_index[1]
        mask = edge_mask.reshape(-1)
        masked_gradient = edge_gradient * mask[:, None].to(dtype=edge_gradient.dtype)

        force = _reduce_payload(
            reducer,
            masked_gradient,
            destination,
            destination_order,
            destination_row_ptr,
            mask,
            rows,
        ) - _reduce_payload(
            reducer,
            masked_gradient,
            source,
            source_order,
            source_row_ptr,
            mask,
            rows,
        )
        edge_virial = -(
            masked_gradient[:, :, None] * edge_vec[:, None, :]
        )
        atom_virial = _reduce_payload(
            reducer,
            edge_virial,
            source,
            source_order,
            source_row_ptr,
            mask,
            rows,
        )

        globals_ = original.__globals__
        frame_id_from_n_node = globals_.get("frame_id_from_n_node")
        segment_sum = globals_.get("segment_sum")
        if not callable(frame_id_from_n_node) or not callable(segment_sum):
            raise CSRGraphUnsupported(
                "installed DeePMD edge derivative lacks its native frame-virial helpers"
            )
        node_frame = frame_id_from_n_node(n_node, n_total=rows)
        virial = segment_sum(atom_virial, node_frame, n_node.shape[0])
        return force, atom_virial if do_atomic_virial else None, virial

    edge_energy_deriv.__deepmd_musa_csr_force__ = True
    edge_energy_deriv.__deepmd_musa_original__ = original
    return edge_energy_deriv
