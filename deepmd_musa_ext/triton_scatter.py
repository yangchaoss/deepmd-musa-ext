# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton scatter_amax_dim0 and index_put(accumulate=True) for MUSA."""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_amax_dim0_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // cols
    col = offs % cols
    dst_row = tl.load(idx_ptr + row, mask=mask, other=0)
    val = tl.load(src_ptr + offs, mask=mask, other=-float("inf"))
    tl.atomic_max(out_ptr + dst_row * cols + col, val, mask=mask)


@triton.jit
def _index_add_dim0_kernel(
    val_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // cols
    col = offs % cols
    dst_row = tl.load(idx_ptr + row, mask=mask, other=0)
    val = tl.load(val_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(out_ptr + dst_row * cols + col, val, mask=mask)


def scatter_amax_dim0(
    src: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
    include_self: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.full((dim_size, *src.shape[1:]), float("-inf"), dtype=src.dtype, device=src.device)
    elif not include_self:
        out.fill_(float("-inf"))
    src_c = src.contiguous()
    idx_c = index.reshape(-1).contiguous()
    cols = src_c.numel() // src_c.shape[0] if src_c.shape[0] > 0 else 1
    n_elements = src_c.numel()
    if n_elements > 0:
        BLOCK = 256
        _scatter_amax_dim0_kernel[(triton.cdiv(n_elements, BLOCK),)](
            src_c, idx_c, out, n_elements, cols, BLOCK=BLOCK
        )
    return out


def triton_index_put_acc(
    tensor: torch.Tensor,
    indices: tuple[torch.Tensor | None, ...] | list[torch.Tensor | None],
    values: torch.Tensor,
    accumulate: bool = False,
) -> torch.Tensor:
    if (
        accumulate
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and len(indices) == 1
        and indices[0] is not None
        and tensor.is_contiguous()
    ):
        out = tensor.clone()
        val_c = values.contiguous()
        idx_c = indices[0].reshape(-1).contiguous()
        cols = val_c.numel() // val_c.shape[0] if val_c.shape[0] > 0 else 1
        n_elements = val_c.numel()
        if n_elements > 0:
            BLOCK = 256
            _index_add_dim0_kernel[(triton.cdiv(n_elements, BLOCK),)](
                val_c, idx_c, out, n_elements, cols, BLOCK=BLOCK
            )
        return out
    return torch.ops.aten.index_put.default(tensor, indices, values, accumulate)


def triton_scatter_reduce_two(
    tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    reduce: str,
    include_self: bool = True,
) -> torch.Tensor:
    if (
        reduce == "amax"
        and dim == 0
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and index.ndim == 1
    ):
        out = tensor.clone()
        return scatter_amax_dim0(src, index, tensor.shape[0], include_self=include_self, out=out)
    return torch.ops.aten.scatter_reduce.two(tensor, dim, index, src, reduce, include_self=include_self)


@triton.jit
def _csr_seg_sum_f64_kernel(
    x_ptr,
    order_ptr,
    rp_ptr,
    out_ptr,
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for i in range(start, end):
        e = tl.load(order_ptr + i)
        val = tl.load(x_ptr + e * D + offs_d, mask=m_d, other=0.0)
        acc += val
    tl.store(out_ptr + n * D + offs_d, acc, mask=m_d)


@triton.jit
def _csr_seg_sum_f32_kernel(
    x_ptr,
    order_ptr,
    rp_ptr,
    out_ptr,
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for i in range(start, end):
        e = tl.load(order_ptr + i)
        val = tl.load(x_ptr + e * D + offs_d, mask=m_d, other=0.0)
        acc += val
    tl.store(out_ptr + n * D + offs_d, acc, mask=m_d)


def _csr_segment_sum_impl(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    out_shape = (n_nodes, *x.shape[1:])
    if n_nodes == 0 or x.shape[0] == 0:
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)
    x_c = x.contiguous()
    order_c = order.contiguous()
    rp_c = row_ptr.contiguous()
    D = x_c.numel() // x_c.shape[0]
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    BLOCK_D = max(16, triton.next_power_of_2(D))
    if x.dtype == torch.float64:
        _csr_seg_sum_f64_kernel[(n_nodes,)](
            x_c, order_c, rp_c, out, n_nodes, D, BLOCK_D=BLOCK_D
        )
    elif x.dtype == torch.float32:
        _csr_seg_sum_f32_kernel[(n_nodes,)](
            x_c, order_c, rp_c, out, n_nodes, D, BLOCK_D=BLOCK_D
        )
    else:
        raise TypeError(f"csr_segment_sum supports float32/float64, got {x.dtype}")
    return out


@torch.library.custom_op("deepmd_musa::csr_segment_sum", mutates_args=())
def _csr_segment_sum_op(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    return _csr_segment_sum_impl(x, order, row_ptr, n_nodes)


@_csr_segment_sum_op.register_fake
def _(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    return torch.empty((n_nodes, *x.shape[1:]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("deepmd_musa::csr_segment_sum_dst", mutates_args=())
def _csr_segment_sum_dst_op(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    dst: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    return _csr_segment_sum_impl(x, order, row_ptr, n_nodes)


@_csr_segment_sum_dst_op.register_fake
def _(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    dst: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    return torch.empty((n_nodes, *x.shape[1:]), dtype=x.dtype, device=x.device)


def _csr_seg_sum_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _, _, _, dst, _ = inputs
    ctx.save_for_backward(dst)


def _csr_seg_sum_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
    (dst,) = ctx.saved_tensors
    return grad_out.index_select(0, dst), None, None, None, None


_csr_segment_sum_dst_op.register_autograd(
    _csr_seg_sum_backward, setup_context=_csr_seg_sum_setup_context
)


def csr_segment_sum(
    x: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_nodes: int,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """CSR-segmented edge-to-node reduction without atomics (float32 / float64)."""
    if dst is not None:
        return _csr_segment_sum_dst_op(x, order, row_ptr, dst, int(n_nodes))
    return _csr_segment_sum_op(x, order, row_ptr, int(n_nodes))


@triton.jit
def _sh_deg_sum_l3_kernel(x_ptr, out_ptr, E, C: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    m = offs_e < E
    offs_c = tl.arange(0, C)
    base_in = offs_e[:, None] * (15 * C) + offs_c[None, :]
    base_out = offs_e[:, None] * (3 * C) + offs_c[None, :]
    s0 = (
        tl.load(x_ptr + base_in + 0 * C, mask=m[:, None], other=0.0)
        + tl.load(x_ptr + base_in + 1 * C, mask=m[:, None], other=0.0)
        + tl.load(x_ptr + base_in + 2 * C, mask=m[:, None], other=0.0)
    )
    tl.store(out_ptr + base_out + 0 * C, s0, mask=m[:, None])
    s1 = tl.zeros((BLOCK_E, C), dtype=tl.float32)
    for k in range(3, 8):
        s1 += tl.load(x_ptr + base_in + k * C, mask=m[:, None], other=0.0)
    tl.store(out_ptr + base_out + 1 * C, s1, mask=m[:, None])
    s2 = tl.zeros((BLOCK_E, C), dtype=tl.float32)
    for k in range(8, 15):
        s2 += tl.load(x_ptr + base_in + k * C, mask=m[:, None], other=0.0)
    tl.store(out_ptr + base_out + 2 * C, s2, mask=m[:, None])


def sh_deg_sum_l3(x: torch.Tensor) -> torch.Tensor:
    """Fused (E, 15, C) -> (E, 3, C) spherical-harmonic degree sum without atomics."""
    E, M, C = x.shape
    assert M == 15 and x.dtype == torch.float32
    x_c = x.contiguous()
    out = torch.empty((E, 3, C), dtype=torch.float32, device=x.device)
    if E > 0:
        _sh_deg_sum_l3_kernel[(triton.cdiv(E, 16),)](x_c, out, E, C=C, BLOCK_E=16)
    return out
