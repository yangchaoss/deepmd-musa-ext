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
from .triton_scatter import sh_deg_sum_l3, triton_index_put_acc, triton_scatter_reduce_two


_SH_DEG_L3_IDX = [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]


def _sh_deg_sum_l3_add(tensor: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    return tensor + sh_deg_sum_l3(source)


def _eval_const_node(gm: torch.fx.GraphModule, node: torch.fx.Node, depth: int = 0) -> torch.Tensor | None:
    if depth > 8 or not isinstance(node, torch.fx.Node):
        return None
    if node.op == "get_attr":
        v = getattr(gm, str(node.target), None)
        return v if torch.is_tensor(v) else None
    if node.op == "call_function" and not node.kwargs:
        args = []
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                ev = _eval_const_node(gm, a, depth + 1)
                if ev is None:
                    return None
                args.append(ev)
            else:
                args.append(a)
        try:
            res = node.target(*args)
            return res if torch.is_tensor(res) else None
        except Exception:
            return None
    return None


def _is_sh_deg_l3_index_add(gm: torch.fx.GraphModule, node: torch.fx.Node) -> bool:
    if len(node.args) < 4 or node.kwargs:
        return False
    tensor_n, dim, idx_n, src_n = node.args[:4]
    if dim != 1 or not isinstance(idx_n, torch.fx.Node):
        return False
    t_val = tensor_n.meta.get("val") if isinstance(tensor_n, torch.fx.Node) else None
    s_val = src_n.meta.get("val") if isinstance(src_n, torch.fx.Node) else None
    if not (
        torch.is_tensor(t_val)
        and torch.is_tensor(s_val)
        and t_val.dtype == torch.float32
        and s_val.dtype == torch.float32
        and t_val.ndim == 3
        and s_val.ndim == 3
        and t_val.shape[1] == 3
        and s_val.shape[1] == 15
    ):
        return False
    idx_val = _eval_const_node(gm, idx_n)
    if not torch.is_tensor(idx_val) or tuple(idx_val.shape) != (15,):
        return False
    return idx_val.detach().cpu().tolist() == _SH_DEG_L3_IDX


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


def _try_stride0_bmm_via_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    if (
        a.device.type == "musa"
        and a.dtype == torch.float32
        and b.dtype == torch.float32
        and a.ndim == 3
        and b.ndim == 3
        and a.shape[0] > 1
        and b.stride(0) == 0
        and b.shape[2] > 1
        and a.is_contiguous()
    ):
        B, M, K = a.shape
        N = b.shape[2]
        return torch.mm(a.reshape(B * M, K), b[0]).reshape(B, M, N)
    return None


def _fast_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    res = _try_stride0_bmm_via_mm(a, b)
    if res is not None:
        return res
    return triton_bmm(a, b)


def _i64_1d_scatter_via_i32(tensor: torch.Tensor, index: torch.Tensor, src: torch.Tensor, alpha: int | float = 1) -> torch.Tensor:
    src_i32 = src.to(torch.int32)
    if alpha != 1:
        src_i32 = src_i32 * int(alpha)
    return tensor.to(torch.int32).index_add(0, index, src_i32).to(torch.int64)


def fast_scatter_add(tensor, dim, index, src):
    res = _try_scatter_add_via_index_add(tensor, dim, index, src)
    if res is not None:
        return res
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.int64
        and tensor.ndim == 1
        and index.ndim == 1
        and src.ndim == 1
        and src.shape[0] == index.shape[0]
        and src.numel() < (1 << 30)
    ):
        return _i64_1d_scatter_via_i32(tensor, index, src)
    return torch.ops.aten.scatter_add.default(tensor, dim, index, src)


def fast_index_add(tensor, dim, index, src, *, alpha=1):
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.int64
        and tensor.ndim == 1
        and index.ndim == 1
        and src.ndim == 1
        and src.shape[0] == index.shape[0]
        and src.numel() < (1 << 30)
    ):
        return _i64_1d_scatter_via_i32(tensor, index, src, alpha=alpha)
    if alpha == 1:
        return torch.ops.aten.index_add.default(tensor, dim, index, src)
    return torch.ops.aten.index_add.default(tensor, dim, index, src, alpha=alpha)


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
            res = _try_stride0_bmm_via_mm(a, b)
            if res is not None:
                return res
            if (
                a.device.type == "musa"
                and a.dtype == torch.float32
                and b.dtype == torch.float32
                and a.ndim == 3
                and b.ndim == 3
                and a.shape[0] == 1
                and a.shape[2] >= 1024
                and a.shape[1] <= 256
                and b.shape[2] <= 256
            ):
                return triton_splitk_mm(a[0], b[0]).unsqueeze(0)
        elif func is torch.ops.aten.scatter_add.default and not kw:
            return fast_scatter_add(args[0], args[1], args[2], args[3])
        elif func is torch.ops.aten.index_add.default:
            return fast_index_add(args[0], args[1], args[2], args[3], **kw)
        return func(*args, **kw)


def rewrite_fx_for_musa(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Replace MUSA-slow or graph-unsafe aten ops in ``gm`` with Triton ops."""
    replacements = {
        torch.ops.aten.add.Tensor: triton_add,
        torch.ops.aten.sub.Tensor: triton_sub,
        torch.ops.aten.mul.Tensor: triton_mul,
        torch.ops.aten.div.Tensor: triton_div,
        torch.ops.aten.add.Scalar: triton_add,
        torch.ops.aten.sub.Scalar: triton_sub,
        torch.ops.aten.mul.Scalar: triton_mul,
        torch.ops.aten.div.Scalar: triton_div,
        torch.ops.aten.bmm.default: _fast_bmm,
        torch.ops.aten.mm.default: triton_mm,
        torch.ops.aten.index_put.default: triton_index_put_acc,
        torch.ops.aten.scatter_reduce.two: triton_scatter_reduce_two,
        torch.ops.aten.scatter_add.default: fast_scatter_add,
        torch.ops.aten.index_add.default: fast_index_add,
    }
    changed = False
    _WEIGHT_GRAD_OUT_IDXS = {3, 4, 5, 6, 7, 8, 14}
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and ("so2_value_train_bwd" in str(node.target) or "sezm_so2_value_bwd" in str(node.target))
            and "bwd2" not in str(node.target)
            and len(node.args) >= 2
            and node.args[-1] is True
        ):
            live_w = any(
                getattr(u.target, "__name__", None) == "getitem"
                and len(u.args) >= 2
                and u.args[1] in _WEIGHT_GRAD_OUT_IDXS
                and len(u.users) > 0
                for u in node.users
            )
            if not live_w:
                new_args = list(node.args)
                new_args[-1] = False
                node.args = tuple(new_args)
                changed = True
                continue
        if node.op == "call_function" and node.target is torch.ops.aten.index_add.default:
            if _is_sh_deg_l3_index_add(gm, node):
                node.target = _sh_deg_sum_l3_add
                changed = True
                continue
        if node.op == "call_function" and node.target in replacements:
            node.target = replacements[node.target]
            changed = True
    if changed:
        gm.recompile()
    return gm
