# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selective Inductor fusion for pure pointwise/reduction subgraphs on MUSA."""
from __future__ import annotations

import operator
import os
from typing import Any

import torch
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import OperatorSupport

_COMPUTE_OPS = frozenset({
    "aten.mul",
    "aten.add",
    "aten.sub",
    "aten.div",
    "aten.neg",
    "aten.where",
    "aten.sum",
    "aten.mean",
    "aten.lt",
    "aten.gt",
    "aten.ge",
    "aten.le",
    "aten.eq",
    "aten.logical_and",
    "aten.bitwise_and",
    "aten._to_copy",
    "aten.clone",
    "aten.cat",
    "aten.stack",
    "aten.zeros",
    "aten.zeros_like",
    "aten.ones_like",
    "aten.full",
    "aten.full_like",
    "aten.silu",
    "aten.tanh",
    "aten.sigmoid",
    "aten.cos",
    "aten.sin",
    "aten.sqrt",
    "aten.rsqrt",
    "aten.pow",
    "aten.exp",
    "aten.log",
    "aten.clamp",
    "aten.clamp_min",
    "aten.clamp_max",
    "aten.reciprocal",
    "aten.rsub",
    "aten.remainder",
    "aten.minimum",
    "aten.amax",
    "aten.sigmoid_backward",
    "aten.tanh_backward",
})


def _op_prefix(target: Any) -> str:
    s = str(target)
    if s.startswith("aten."):
        parts = s.split(".")
        return ".".join(parts[:2])
    return s


class PointwiseComputeSupport(OperatorSupport):
    """Match pure pointwise and reduction compute ops, excluding view/alias and fp64 ops."""

    def __init__(self, excluded_nodes: set[torch.fx.Node] | None = None) -> None:
        super().__init__()
        self._excluded = excluded_nodes or set()

    def is_node_supported(self, submodules: dict[str, torch.nn.Module], node: torch.fx.Node) -> bool:
        if node.op != "call_function" or node.target is operator.getitem:
            return False
        if node in self._excluded:
            return False
        return _op_prefix(node.target) in _COMPUTE_OPS


def _find_fp64_nodes(gm: torch.fx.GraphModule) -> set[torch.fx.Node]:
    """Identify float64-producing nodes statically so Inductor only fuses fp32/int/bool."""
    fp64: set[torch.fx.Node] = set()
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        dt = node.kwargs.get("dtype")
        if dt is torch.float64:
            fp64.add(node)
        elif dt is None and any(a in fp64 for a in node.all_input_nodes):
            fp64.add(node)
    return fp64


def _is_enabled(enabled: bool | None) -> bool:
    if enabled is not None:
        return bool(enabled)
    raw = os.environ.get("DP_SELECTIVE_INDUCTOR", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _default_compile_options() -> dict[str, Any]:
    try:
        from deepmd.pt_expt.train.training import build_inductor_compile_options

        return build_inductor_compile_options(inference=False)
    except Exception:
        return {}


def apply_selective_inductor_fusion(
    gm: Any,
    *,
    compile_options: dict[str, Any] | None = None,
    min_compute_nodes: int = 4,
    enabled: bool | None = None,
) -> tuple[Any, int]:
    """Fuse pure pointwise/reduction subgraphs in ``gm`` with Inductor.

    Call this **before** ``rewrite_fx_for_musa(gm)`` so ``aten.*`` nodes are
    still intact for partitioning; view/alias ops are excluded from partition
    boundaries to avoid AOTAutograd ``gen_alias_from_base`` metadata errors on
    ``PrivateUse1``. Non-``GraphModule`` callables (e.g. eager ``loss_fn``)
    are returned unchanged with ``0`` compiled subgraphs.
    """
    if not _is_enabled(enabled) or not isinstance(gm, torch.fx.GraphModule):
        return gm, 0

    fp64_nodes = _find_fp64_nodes(gm)
    partitioner = CapabilityBasedPartitioner(
        gm, PointwiseComputeSupport(fp64_nodes), allows_single_node_partition=False
    )
    partitions = partitioner.propose_partitions()
    kept = [
        p
        for p in partitions
        if sum(
            1
            for n in p.nodes
            if n.op == "call_function" and _op_prefix(n.target) in _COMPUTE_OPS
        )
        >= min_compute_nodes
    ]
    if not kept:
        return gm, 0

    fused_gm = partitioner.fuse_partitions(kept)
    opts = _default_compile_options() if compile_options is None else compile_options
    compiled_cnt = 0
    for name, submod in list(fused_gm.named_children()):
        if name.startswith("fused_"):
            setattr(
                fused_gm,
                name,
                torch.compile(submod, backend="inductor", dynamic=False, options=opts),
            )
            compiled_cnt += 1
    return fused_gm, compiled_cnt
