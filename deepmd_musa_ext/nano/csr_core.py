# SPDX-License-Identifier: LGPL-3.0-or-later
"""CSR-aware model contract and a differentiable reference pair potential.

The pair potential is a CPU-testable reference for the full fused path. A DPA
model adapter can implement ``forward_csr_batch`` and consume the same batch
contract with its production descriptor and native loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping


class CSRGraphUnsupported(RuntimeError):
    """Raised only when a model explicitly cannot execute the supplied CSR."""


@dataclass(frozen=True)
class CSRExecution:
    output: Any
    path: str


def execute_frame_batch(
    model: Any,
    batch: Any,
    *,
    native_fallback: Callable[..., Any] | None = None,
) -> CSRExecution:
    """Run CSR only when the model explicitly implements it.

    An unsupported graph may use an explicit original-path callback. Other
    exceptions propagate so numerical and programming errors cannot be hidden
    by a silent fallback.
    """
    forward = getattr(model, "forward_csr_batch", None)
    if not callable(forward):
        reason = "model has no forward_csr_batch method"
    else:
        try:
            return CSRExecution(forward(batch), "csr")
        except CSRGraphUnsupported as exc:
            reason = str(exc) or "model rejected the CSR batch"
    if native_fallback is None:
        raise CSRGraphUnsupported(reason)
    return CSRExecution(
        native_fallback(batch.fields, n_node=batch.n_node), "native-fallback"
    )


def csr_pair_energy_force(
    batch: Any,
    stiffness: Any,
    *,
    coord_override: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a harmonic pair energy and its analytic force on a CSR batch.

    The force is the closed-form first derivative of the energy. Since the
    expression remains in PyTorch tensor operations, autograd differentiates
    that force for force-loss parameter gradients (the double-backward path).
    E padding is masked before either energy or force scatter and never enters
    ``n_node``.
    """
    import torch

    coords_value = (
        batch.fields["coord"] if coord_override is None else coord_override
    )
    coord = torch.as_tensor(coords_value)
    if coord.ndim == 2 and coord.shape[-1] == 3:
        original_shape = tuple(coord.shape)
        xyz = coord
    elif coord.ndim in (2, 3) and coord.numel() % 3 == 0:
        original_shape = tuple(coord.shape)
        xyz = coord.reshape(-1, 3)
    else:
        raise ValueError("coord must contain xyz triples")
    if not coord.is_floating_point():
        raise ValueError("coord must use a floating-point dtype")

    device = coord.device
    dtype = coord.dtype
    n_node = torch.as_tensor(batch.n_node, dtype=torch.long, device=device).reshape(-1)
    if not n_node.numel() or bool(torch.any(n_node <= 0)):
        raise ValueError("n_node must contain positive per-frame atom counts")
    if int(n_node.sum()) != xyz.shape[0]:
        raise ValueError("n_node does not match the coordinate atom count")

    raw_cell = batch.fields.get("cell")
    if raw_cell is None:
        raise ValueError("CSR pair execution requires cell")
    cell = torch.as_tensor(raw_cell, dtype=dtype, device=device)
    if cell.numel() == 9:
        cell = cell.reshape(1, 3, 3).expand(n_node.numel(), 3, 3)
    else:
        cell = cell.reshape(-1, 3, 3)
    if cell.shape[0] != n_node.numel():
        raise ValueError("cell frame count does not match n_node")

    row_ptr = torch.as_tensor(batch.row_ptr, dtype=torch.long, device=device)
    edge_src = torch.as_tensor(batch.edge_src, dtype=torch.long, device=device)
    col_idx = torch.as_tensor(batch.col_idx, dtype=torch.long, device=device)
    shift = torch.as_tensor(batch.shift, dtype=dtype, device=device).reshape(-1, 3)
    edge_mask = torch.as_tensor(batch.edge_mask, dtype=torch.bool, device=device).reshape(-1)
    capacity = int(batch.edge_bucket)
    edge_count = int(batch.edge_count)
    if (
        row_ptr.numel() != xyz.shape[0] + 1
        or int(row_ptr[0]) != 0
        or bool(torch.any(row_ptr[1:] < row_ptr[:-1]))
        or int(row_ptr[-1]) != edge_count
        or edge_count < 0
        or capacity < edge_count
        or any(x.numel() != capacity for x in (edge_src, col_idx, edge_mask))
        or shift.shape != (capacity, 3)
        or int(edge_mask.sum()) != edge_count
        or (edge_count and not bool(torch.all(edge_mask[:edge_count])))
        or (capacity > edge_count and bool(torch.any(edge_mask[edge_count:])))
    ):
        raise ValueError("inconsistent padded CSR batch")

    src_valid = torch.repeat_interleave(
        torch.arange(xyz.shape[0], dtype=torch.long, device=device),
        row_ptr[1:] - row_ptr[:-1],
    )
    if src_valid.numel() != edge_count or not torch.equal(edge_src[:edge_count], src_valid):
        raise ValueError("edge_src does not match CSR row_ptr")
    if edge_count and (
        bool(torch.any(col_idx[:edge_count] < 0))
        or bool(torch.any(col_idx[:edge_count] >= xyz.shape[0]))
    ):
        raise ValueError("CSR column outside the concatenated atom range")

    node_frame = torch.repeat_interleave(
        torch.arange(n_node.numel(), dtype=torch.long, device=device), n_node
    )
    safe_src = edge_src.clamp(min=0, max=max(xyz.shape[0] - 1, 0))
    edge_frame = node_frame[safe_src]
    edge_cell = cell.index_select(0, edge_frame)
    image = torch.bmm(shift.unsqueeze(1), edge_cell).squeeze(1)
    safe_dst = col_idx.clamp(min=0, max=max(xyz.shape[0] - 1, 0))
    delta = xyz[safe_dst] - xyz[safe_src] + image
    delta = torch.where(edge_mask[:, None], delta, torch.zeros_like(delta))

    k = torch.as_tensor(stiffness, dtype=dtype, device=device)
    if k.numel() != 1 or not bool(torch.isfinite(k)):
        raise ValueError("stiffness must be a finite scalar")
    # The 1/4 factor accounts for a directed, symmetric CSR representation.
    edge_energy = 0.25 * k * (delta * delta).sum(dim=1)
    energy = torch.zeros(n_node.numel(), dtype=dtype, device=device).index_add(
        0, edge_frame, edge_energy
    )

    edge_force = 0.5 * k * delta
    force = torch.zeros_like(xyz)
    force = force.index_add(0, safe_src, edge_force)
    force = force.index_add(0, safe_dst, -edge_force)
    return {"energy": energy, "force": force.reshape(original_shape)}


class CSRPairPotential:
    """Small differentiable reference model for tests and adapter smoke checks."""

    def __init__(self, stiffness: float = 1.0, *, device: Any = "cpu", dtype: Any = None):
        import torch

        self.torch = torch
        dtype = dtype or torch.float64
        self.stiffness = torch.nn.Parameter(
            torch.tensor(float(stiffness), dtype=dtype, device=device)
        )

    def parameters(self):
        return iter((self.stiffness,))

    def zero_grad(self, set_to_none: bool = True):
        if set_to_none:
            self.stiffness.grad = None
        elif self.stiffness.grad is not None:
            self.stiffness.grad.zero_()

    def to(self, device: Any):
        self.stiffness.data = self.stiffness.data.to(device)
        if self.stiffness.grad is not None:
            self.stiffness.grad = self.stiffness.grad.to(device)
        return self

    def forward_csr_batch(self, batch: Any) -> dict[str, Any]:
        return csr_pair_energy_force(batch, self.stiffness)


@dataclass(frozen=True)
class GradientHandoffReceipt:
    parameter_count: int
    tensor_count: int
    table_rows: int


def assign_param_gradients(
    params: Mapping[str, Any],
    gradients: Mapping[str, Any],
    *,
    element_table: str = "T",
    required_rows: int = 119,
) -> GradientHandoffReceipt:
    """Atomically stage full-shape tensors in ``param.grad`` for native optimizers.

    In particular, the A01 element table is handed off as all 119 rows. This
    function never compacts active rows or invokes an optimizer.
    """
    import torch

    if set(params) != set(gradients) or not params:
        raise ValueError("gradient keys must exactly match the parameter map")
    table = params.get(element_table)
    if table is None or table.ndim < 1 or int(table.shape[0]) != required_rows:
        raise ValueError(f"{element_table} must retain all {required_rows} rows")
    staged = {}
    for name, parameter in params.items():
        grad = gradients[name]
        if (
            not isinstance(parameter, torch.Tensor)
            or not isinstance(grad, torch.Tensor)
            or not parameter.requires_grad
            or grad.shape != parameter.shape
            or grad.dtype != parameter.dtype
            or grad.device != parameter.device
            or not bool(torch.isfinite(grad).all())
        ):
            raise ValueError(f"invalid full-shape gradient for parameter {name!r}")
        staged[name] = grad.detach()

    previous = {name: parameter.grad for name, parameter in params.items()}
    try:
        for name, parameter in params.items():
            parameter.grad = staged[name]
    except Exception:
        for name, parameter in params.items():
            parameter.grad = previous[name]
        raise
    return GradientHandoffReceipt(
        parameter_count=len(params),
        tensor_count=sum(int(parameter.numel()) for parameter in params.values()),
        table_rows=required_rows,
    )
