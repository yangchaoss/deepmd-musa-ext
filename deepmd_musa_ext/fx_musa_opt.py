# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rewrite make_fx GraphModule aten ops to MUSA-safe Triton implementations."""
from __future__ import annotations

import torch

from torch.utils._python_dispatch import TorchDispatchMode

from .triton_gemm import should_splitk_mm, triton_bmm, triton_mm, triton_splitk_mm
from .triton_pointwise import (
    _OP_ADD,
    _OP_DIV,
    _OP_MUL,
    _OP_SUB,
    _is_scalar,
    _launch_binop,
    _launch_scalar_binop,
    _should_use_triton,
    triton_add,
    triton_div,
    triton_mul,
    triton_sub,
)
from .triton_scatter import triton_index_put_acc, triton_scatter_reduce_two


def _try_scatter_add_via_index_add(tensor, dim, index, src):
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and tensor.ndim >= 2
        and index.ndim == tensor.ndim
        and index.shape == src.shape
        and all(index.stride(d) == 0 for d in range(1, index.ndim))
    ):
        idx_1d = index[(slice(None),) + (0,) * (index.ndim - 1)]
        return torch.ops.aten.index_add.default(tensor, 0, idx_1d, src)
    return None


def fast_scatter_add(tensor, dim, index, src):
    res = _try_scatter_add_via_index_add(tensor, dim, index, src)
    if res is not None:
        return res
    return torch.ops.aten.scatter_add.default(tensor, dim, index, src)


class MusaGraphSafeDispatch(TorchDispatchMode):
    """Intercept float64/scalar aten binops during warmup+capture (zero replay cost)."""

    _SCALAR_OPS = {
        torch.ops.aten.add.Scalar: _OP_ADD,
        torch.ops.aten.sub.Scalar: _OP_SUB,
        torch.ops.aten.mul.Scalar: _OP_MUL,
        torch.ops.aten.div.Scalar: _OP_DIV,
    }
    _TENSOR_OPS = {
        torch.ops.aten.add.Tensor: _OP_ADD,
        torch.ops.aten.sub.Tensor: _OP_SUB,
        torch.ops.aten.mul.Tensor: _OP_MUL,
        torch.ops.aten.div.Tensor: _OP_DIV,
    }

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if torch.is_grad_enabled():
            return func(*args, **kw)
        if func in self._SCALAR_OPS and not kw:
            t, s = args[0], args[1]
            if torch.is_tensor(t) and t.device.type == "musa" and t.dtype == torch.float64 and _is_scalar(s):
                return _launch_scalar_binop(t, float(s), self._SCALAR_OPS[func], False)
        elif func in self._TENSOR_OPS and not kw:
            a, b = args[0], args[1]
            op_id = self._TENSOR_OPS[func]
            if torch.is_tensor(a) and a.device.type == "musa" and a.dtype == torch.float64 and _is_scalar(b):
                return _launch_scalar_binop(a, float(b), op_id, False)
            if torch.is_tensor(b) and b.device.type == "musa" and b.dtype == torch.float64 and _is_scalar(a):
                return _launch_scalar_binop(b, float(a), op_id, True)
            if _should_use_triton(a, b) and (a.dtype == torch.float64 or b.dtype == torch.float64):
                return _launch_binop(a, b, op_id)
        elif func is torch.ops.aten.mm.default and not kw:
            a, b = args[0], args[1]
            if should_splitk_mm(a, b):
                return triton_splitk_mm(a, b)
        elif func is torch.ops.aten.bmm.default and not kw:
            a, b = args[0], args[1]
            if (
                a.device.type == "musa"
                and a.dtype == torch.float32
                and b.dtype == torch.float32
                and a.ndim == 3
                and b.ndim == 3
                and a.shape[0] == 1
                and a.shape[2] >= 4096
                and a.shape[1] <= 256
                and b.shape[2] <= 256
            ):
                return triton_splitk_mm(a[0], b[0]).unsqueeze(0)
        elif func is torch.ops.aten.scatter_add.default and not kw:
            res = _try_scatter_add_via_index_add(args[0], args[1], args[2], args[3])
            if res is not None:
                return res
        return func(*args, **kw)


def rewrite_fx_for_musa(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Replace MUSA-slow or graph-unsafe aten ops in ``gm`` with Triton ops."""
    replacements = {
        torch.ops.aten.add.Tensor: triton_add,
        torch.ops.aten.sub.Tensor: triton_sub,
        torch.ops.aten.mul.Tensor: triton_mul,
        torch.ops.aten.div.Tensor: triton_div,
        torch.ops.aten.bmm.default: triton_bmm,
        torch.ops.aten.mm.default: triton_mm,
        torch.ops.aten.index_put.default: triton_index_put_acc,
        torch.ops.aten.scatter_reduce.two: triton_scatter_reduce_two,
        torch.ops.aten.scatter_add.default: fast_scatter_add,
    }
    changed = False
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in replacements:
            node.target = replacements[node.target]
            changed = True
    if changed:
        gm.recompile()
    return gm
