# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton pointwise binary ops for MUSA float64 and broadcast float32."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_OP_ADD = 0
_OP_SUB = 1
_OP_MUL = 2
_OP_DIV = 3


@triton.jit
def _binop_1d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    OP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0)
    b = tl.load(b_ptr + offs, mask=mask, other=0)
    if OP == 0:
        res = a + b
    elif OP == 1:
        res = a - b
    elif OP == 2:
        res = a * b
    else:
        res = a / b
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _binop_scalar_kernel(
    a_ptr,
    scalar_val,
    out_ptr,
    n_elements,
    OP: tl.constexpr,
    SWAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0)
    if SWAP:
        lhs, rhs = scalar_val, a
    else:
        lhs, rhs = a, scalar_val
    if OP == 0:
        res = lhs + rhs
    elif OP == 1:
        res = lhs - rhs
    elif OP == 2:
        res = lhs * rhs
    else:
        res = lhs / rhs
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _binop_nd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    d0, d1, d2, d3,
    sa0, sa1, sa2, sa3,
    sb0, sb1, sb2, sb3,
    OP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    i3 = offs % d3
    tmp = offs // d3
    i2 = tmp % d2
    tmp = tmp // d2
    i1 = tmp % d1
    i0 = tmp // d1

    off_a = i0 * sa0 + i1 * sa1 + i2 * sa2 + i3 * sa3
    off_b = i0 * sb0 + i1 * sb1 + i2 * sb2 + i3 * sb3

    a = tl.load(a_ptr + off_a, mask=mask, other=0)
    b = tl.load(b_ptr + off_b, mask=mask, other=0)
    if OP == 0:
        res = a + b
    elif OP == 1:
        res = a - b
    elif OP == 2:
        res = a * b
    else:
        res = a / b
    tl.store(out_ptr + offs, res, mask=mask)


def _pad_to_4d(shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = len(shape)
    if n > 4:
        raise ValueError(f"ndim={n} > 4 not supported by 4D broadcast kernel")
    pad = 4 - n
    return (1,) * pad + shape, (0,) * pad + strides


def _launch_binop(a: torch.Tensor, b: torch.Tensor, op_id: int) -> torch.Tensor:
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    if a.dtype != out_dtype:
        a = a.to(out_dtype)
    if b.dtype != out_dtype:
        b = b.to(out_dtype)
    out_shape = torch.broadcast_shapes(a.shape, b.shape)
    n_elements = 1
    for s in out_shape:
        n_elements *= s
    out = torch.empty(out_shape, dtype=out_dtype, device=a.device)
    if n_elements == 0:
        return out

    BLOCK = 256
    grid = (triton.cdiv(n_elements, BLOCK),)

    if a.shape == b.shape and a.is_contiguous() and b.is_contiguous():
        _binop_1d_kernel[grid](a, b, out, n_elements, OP=op_id, BLOCK=BLOCK)
        return out

    if len(out_shape) <= 4:
        a_b = a.expand(out_shape)
        b_b = b.expand(out_shape)
        d, sa = _pad_to_4d(out_shape, a_b.stride())
        _, sb = _pad_to_4d(out_shape, b_b.stride())
        _binop_nd_kernel[grid](
            a_b, b_b, out, n_elements,
            d[0], d[1], d[2], d[3],
            sa[0], sa[1], sa[2], sa[3],
            sb[0], sb[1], sb[2], sb[3],
            OP=op_id, BLOCK=BLOCK,
        )
        return out

    # Fallback for >4D
    if op_id == _OP_ADD:
        return a + b
    if op_id == _OP_SUB:
        return a - b
    if op_id == _OP_MUL:
        return a * b
    return a / b


def _unbroadcast(grad: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    dims = list(range(ndim_diff))
    for i, s in enumerate(target_shape):
        if s == 1 and grad.shape[ndim_diff + i] != 1:
            dims.append(ndim_diff + i)
    if dims:
        grad = grad.sum(dim=dims, keepdim=True)
    return grad.reshape(target_shape)


class _TritonBinOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, op_id: int) -> torch.Tensor:
        ctx.op_id = op_id
        ctx.a_shape = a.shape
        ctx.b_shape = b.shape
        if op_id in (_OP_MUL, _OP_DIV):
            ctx.save_for_backward(a, b)
        return _launch_binop(a, b, op_id)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        op_id = ctx.op_id
        if op_id == _OP_ADD:
            ga = _unbroadcast(grad_out, ctx.a_shape) if ctx.needs_input_grad[0] else None
            gb = _unbroadcast(grad_out, ctx.b_shape) if ctx.needs_input_grad[1] else None
            return ga, gb, None
        if op_id == _OP_SUB:
            ga = _unbroadcast(grad_out, ctx.a_shape) if ctx.needs_input_grad[0] else None
            gb = _unbroadcast(-grad_out, ctx.b_shape) if ctx.needs_input_grad[1] else None
            return ga, gb, None
        a, b = ctx.saved_tensors
        if op_id == _OP_MUL:
            ga = _unbroadcast(_launch_binop(grad_out, b, _OP_MUL), ctx.a_shape) if ctx.needs_input_grad[0] else None
            gb = _unbroadcast(_launch_binop(grad_out, a, _OP_MUL), ctx.b_shape) if ctx.needs_input_grad[1] else None
            return ga, gb, None
        # _OP_DIV
        ga = _unbroadcast(_launch_binop(grad_out, b, _OP_DIV), ctx.a_shape) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            b2 = _launch_binop(b, b, _OP_MUL)
            num = _launch_binop(grad_out, a, _OP_MUL)
            gb = _unbroadcast(-_launch_binop(num, b2, _OP_DIV), ctx.b_shape)
        else:
            gb = None
        return ga, gb, None


def _launch_scalar_binop(t: torch.Tensor, s: float, op_id: int, swap: bool) -> torch.Tensor:
    t_c = t.contiguous()
    out = torch.empty_like(t_c)
    n_elements = t_c.numel()
    if n_elements > 0:
        BLOCK = 256
        _binop_scalar_kernel[(triton.cdiv(n_elements, BLOCK),)](
            t_c, float(s), out, n_elements, OP=op_id, SWAP=swap, BLOCK=BLOCK
        )
    return out


class _TritonScalarBinOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: torch.Tensor, s: float, op_id: int, swap: bool) -> torch.Tensor:
        ctx.s = float(s)
        ctx.op_id = op_id
        ctx.swap = swap
        if op_id == _OP_DIV:
            ctx.save_for_backward(t)
        return _launch_scalar_binop(t, float(s), op_id, swap)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        op_id, s, swap = ctx.op_id, ctx.s, ctx.swap
        if op_id == _OP_ADD:
            return grad_out, None, None, None
        if op_id == _OP_SUB:
            return (-grad_out if swap else grad_out), None, None, None
        if op_id == _OP_MUL:
            return _launch_scalar_binop(grad_out, s, _OP_MUL, False), None, None, None
        (t,) = ctx.saved_tensors
        if not swap:
            return _launch_scalar_binop(grad_out, s, _OP_DIV, False), None, None, None
        t2 = _launch_binop(t, t, _OP_MUL)
        num = _launch_scalar_binop(grad_out, -s, _OP_MUL, False)
        return _launch_binop(num, t2, _OP_DIV), None, None, None


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, float)) or (
        torch.is_tensor(x) and x.ndim == 0 and x.device.type == "cpu"
    )


def _should_use_triton(a: Any, b: Any) -> bool:
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return False
    if a.device.type != "musa" or b.device.type != "musa":
        return False
    if a.dtype == torch.float64 or b.dtype == torch.float64:
        return a.dtype in (torch.float32, torch.float64) and b.dtype in (torch.float32, torch.float64)
    return False


def _dispatch_binop(a: Any, b: Any, op_id: int, fallback: Any) -> Any:
    if torch.is_tensor(a) and a.device.type == "musa" and a.dtype in (torch.float32, torch.float64) and _is_scalar(b):
        return _TritonScalarBinOp.apply(a, float(b), op_id, False)
    if torch.is_tensor(b) and b.device.type == "musa" and b.dtype in (torch.float32, torch.float64) and _is_scalar(a):
        return _TritonScalarBinOp.apply(b, float(a), op_id, True)
    if _should_use_triton(a, b):
        return _TritonBinOp.apply(a, b, op_id)
    return fallback(a, b)


def triton_add(a: Any, b: Any) -> Any:
    return _dispatch_binop(a, b, _OP_ADD, torch.ops.aten.add.Tensor)


def triton_sub(a: Any, b: Any) -> Any:
    return _dispatch_binop(a, b, _OP_SUB, torch.ops.aten.sub.Tensor)


def triton_mul(a: Any, b: Any) -> Any:
    return _dispatch_binop(a, b, _OP_MUL, torch.ops.aten.mul.Tensor)


def triton_div(a: Any, b: Any) -> Any:
    return _dispatch_binop(a, b, _OP_DIV, torch.ops.aten.div.Tensor)
