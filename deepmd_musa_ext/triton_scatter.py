# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton scatter_amax_dim0 and index_put(accumulate=True) for MUSA."""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


def musa_stream_capturing() -> bool:
    musa = getattr(torch, "musa", None)
    query = getattr(musa, "is_current_stream_capturing", None)
    return bool(query()) if query is not None else False


def _indices_in_bounds(index: torch.Tensor, size: int) -> bool:
    """Validate eagerly; captured kernels enforce the same bounds themselves."""
    if index.numel() == 0:
        return True
    if musa_stream_capturing():
        return True
    return bool(((index >= 0) & (index < size)).all().item())


@triton.jit
def _scatter_amax_dim0_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    cols,
    row_limit,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // cols
    col = offs % cols
    dst_row = tl.load(idx_ptr + row, mask=mask, other=0)
    mask = mask & (dst_row >= 0) & (dst_row < row_limit)
    val = tl.load(src_ptr + offs, mask=mask, other=-float("inf"))
    tl.atomic_max(out_ptr + dst_row * cols + col, val, mask=mask)


@triton.jit
def _index_add_dim0_kernel(
    val_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    cols,
    row_limit,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // cols
    col = offs % cols
    dst_row = tl.load(idx_ptr + row, mask=mask, other=0)
    mask = mask & (dst_row >= 0) & (dst_row < row_limit)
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
    if n_elements > 0 and dim_size > 0 and _indices_in_bounds(idx_c, dim_size):
        BLOCK = 256
        _scatter_amax_dim0_kernel[(triton.cdiv(n_elements, BLOCK),)](
            src_c, idx_c, out, n_elements, cols, dim_size, BLOCK=BLOCK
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
        if not _indices_in_bounds(indices[0], tensor.shape[0]):
            return torch.ops.aten.index_put.default(tensor, indices, values, accumulate)
        out = tensor.clone()
        val_c = values.contiguous()
        idx_c = indices[0].reshape(-1).contiguous()
        cols = val_c.numel() // val_c.shape[0] if val_c.shape[0] > 0 else 1
        n_elements = val_c.numel()
        if n_elements > 0:
            BLOCK = 256
            _index_add_dim0_kernel[(triton.cdiv(n_elements, BLOCK),)](
                val_c, idx_c, out, n_elements, cols, tensor.shape[0], BLOCK=BLOCK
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
        if not _indices_in_bounds(index, tensor.shape[0]):
            return torch.ops.aten.scatter_reduce.two(tensor, dim, index, src, reduce, include_self=include_self)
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
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for base in range(start, end, BLOCK_K):
        ko = base + offs_k
        mk = ko < end
        e = tl.load(order_ptr + ko, mask=mk, other=0)
        vals = tl.load(x_ptr + e[:, None] * D + offs_d[None, :], mask=mk[:, None] & m_d[None, :], other=0.0)
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + n * D + offs_d, acc, mask=m_d)


@triton.jit
def _csr_seg_sum_f32_kernel(
    x_ptr,
    order_ptr,
    rp_ptr,
    out_ptr,
    N,
    D,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for base in range(start, end, BLOCK_K):
        ko = base + offs_k
        mk = ko < end
        e = tl.load(order_ptr + ko, mask=mk, other=0)
        vals = tl.load(x_ptr + e[:, None] * D + offs_d[None, :], mask=mk[:, None] & m_d[None, :], other=0.0)
        acc += tl.sum(vals, axis=0)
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
        bk = 16 if D <= 32 else 4
        _csr_seg_sum_f64_kernel[(n_nodes,)](
            x_c, order_c, rp_c, out, n_nodes, D, BLOCK_K=bk, BLOCK_D=BLOCK_D, num_warps=4
        )
    elif x.dtype == torch.float32:
        bk = 32 if D <= 64 else 8
        _csr_seg_sum_f32_kernel[(n_nodes,)](
            x_c, order_c, rp_c, out, n_nodes, D, BLOCK_K=bk, BLOCK_D=BLOCK_D, num_warps=4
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


@triton.jit
def _csr_seg_sum_bwd_kernel(
    grad_out_ptr,
    order_ptr,
    rp_ptr,
    grad_x_ptr,
    n_nodes,
    n_edges,
    D,
    LOG2_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    m_e = offs_e < n_edges
    lo = tl.zeros((BLOCK_E,), dtype=tl.int32)
    hi = tl.full((BLOCK_E,), n_nodes, dtype=tl.int32)
    for _ in tl.static_range(LOG2_N):
        mid = (lo + hi) >> 1
        rp_mid = tl.load(rp_ptr + mid, mask=m_e, other=0)
        go_right = rp_mid <= offs_e
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    node = lo - 1
    m_valid = m_e & (node >= 0) & (node < n_nodes)
    e = tl.load(order_ptr + offs_e, mask=m_valid, other=0)
    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    g = tl.load(grad_out_ptr + node[:, None] * D + offs_d[None, :], mask=m_valid[:, None] & m_d[None, :], other=0.0)
    tl.store(grad_x_ptr + e[:, None] * D + offs_d[None, :], g, mask=m_valid[:, None] & m_d[None, :])


@torch.library.custom_op("deepmd_musa::csr_segment_sum_bwd", mutates_args=())
def _csr_segment_sum_bwd_op(
    grad_out: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_edges: int,
) -> torch.Tensor:
    out_shape = (n_edges, *grad_out.shape[1:])
    n_nodes = grad_out.shape[0]
    n_sorted = order.shape[0]
    if n_nodes == 0 or n_edges == 0 or n_sorted == 0:
        return torch.zeros(out_shape, dtype=grad_out.dtype, device=grad_out.device)
    go_c = grad_out.contiguous()
    order_c = order.contiguous()
    rp_c = row_ptr.contiguous()
    D = go_c.numel() // n_nodes
    grad_x = torch.zeros(out_shape, dtype=grad_out.dtype, device=grad_out.device)
    BLOCK_E = 64
    BLOCK_D = max(16, triton.next_power_of_2(D))
    log2_n = max(1, (n_nodes + 1).bit_length())
    _csr_seg_sum_bwd_kernel[(triton.cdiv(n_sorted, BLOCK_E),)](
        go_c, order_c, rp_c, grad_x, n_nodes, n_sorted, D,
        LOG2_N=log2_n, BLOCK_E=BLOCK_E, BLOCK_D=BLOCK_D, num_warps=4,
    )
    return grad_x


@_csr_segment_sum_bwd_op.register_fake
def _(
    grad_out: torch.Tensor,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    n_edges: int,
) -> torch.Tensor:
    return torch.empty((n_edges, *grad_out.shape[1:]), dtype=grad_out.dtype, device=grad_out.device)


def _csr_seg_sum_no_dst_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, order, row_ptr, _ = inputs
    ctx.save_for_backward(order, row_ptr)
    ctx.n_edges = x.shape[0]


def _csr_seg_sum_no_dst_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
    order, row_ptr = ctx.saved_tensors
    return _csr_segment_sum_bwd_op(grad_out, order, row_ptr, int(ctx.n_edges)), None, None, None


_csr_segment_sum_op.register_autograd(
    _csr_seg_sum_no_dst_backward, setup_context=_csr_seg_sum_no_dst_setup_context
)


def _csr_seg_sum_bwd_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    grad_out, order, row_ptr, _ = inputs
    ctx.save_for_backward(order, row_ptr)
    ctx.n_nodes = grad_out.shape[0]


def _csr_seg_sum_bwd_backward(ctx: Any, grad_grad_x: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
    order, row_ptr = ctx.saved_tensors
    return _csr_segment_sum_op(grad_grad_x, order, row_ptr, int(ctx.n_nodes)), None, None, None


_csr_segment_sum_bwd_op.register_autograd(
    _csr_seg_sum_bwd_backward, setup_context=_csr_seg_sum_bwd_setup_context
)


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


@triton.jit
def _sharded_idx_add_k(
    idx_ptr,
    src_ptr,
    scratch_ptr,
    E,
    M,
    D,
    SHARDS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    shard = pid % SHARDS
    e_offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    idx = tl.load(idx_ptr + e_offs, mask=e_mask, other=0)
    e_mask = e_mask & (idx >= 0) & (idx < M)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    val = tl.load(
        src_ptr + e_offs[:, None] * D + d_offs[None, :],
        mask=e_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    idx_hi = tl.where(e_mask, idx, -1)
    idx_lo = tl.where(e_mask, idx, M)
    mx = tl.max(idx_hi, axis=0)
    mn = tl.min(idx_lo, axis=0)
    if mx == mn and mx >= 0 and mx < M:
        acc = tl.sum(val, axis=0)
        tl.atomic_add(scratch_ptr + shard * (M * D) + mx * D + d_offs, acc, mask=d_mask)
    else:
        dst_offs = shard * (M * D) + idx[:, None] * D + d_offs[None, :]
        tl.atomic_add(scratch_ptr + dst_offs, val, mask=e_mask[:, None] & d_mask[None, :])


@triton.jit
def _reduce_shards_k(
    scratch_ptr,
    base_ptr,
    out_ptr,
    M,
    D,
    SHARDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, BLOCK_D)
    mask = (m_offs[:, None] < M) & (d_offs[None, :] < D)
    acc = tl.load(base_ptr + m_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0)
    for s in tl.static_range(SHARDS):
        acc += tl.load(
            scratch_ptr + s * (M * D) + m_offs[:, None] * D + d_offs[None, :],
            mask=mask,
            other=0.0,
        )
    tl.store(out_ptr + m_offs[:, None] * D + d_offs[None, :], acc, mask=mask)


def sharded_index_add(
    base: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    shards: int = 64,
) -> torch.Tensor:
    """Sharded atomic index_add along dim=0 to avoid high-contention atomics on small M."""
    assert dim == 0 and base.dtype == torch.float32 and source.dtype == torch.float32
    base_c = base.contiguous()
    src_c = source.contiguous()
    idx_c = index.contiguous()
    M = base_c.shape[0]
    D = base_c.numel() // M
    E = idx_c.shape[0]
    if E == 0:
        return base_c.clone()
    out = torch.empty_like(base_c)
    scratch = torch.zeros((shards, M, D), device=base_c.device, dtype=torch.float32)
    block_d = max(1, triton.next_power_of_2(D))
    _sharded_idx_add_k[(triton.cdiv(E, 256),)](
        idx_c, src_c, scratch, E, M, D, SHARDS=shards, BLOCK_E=256, BLOCK_D=block_d, num_warps=4
    )
    _reduce_shards_k[(triton.cdiv(M, 8),)](
        scratch, base_c, out, M, D, SHARDS=shards, BLOCK_M=8, BLOCK_D=block_d, num_warps=4
    )
    return out


@triton.jit
def _small_me_ia_1d_k(
    out_ptr,
    idx_ptr,
    src_ptr,
    M: tl.constexpr,
    E,
    E_PAD: tl.constexpr,
    D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    cmask = cols < D
    e_offs = tl.arange(0, E_PAD)
    emask = e_offs < E
    idx = tl.load(idx_ptr + e_offs, mask=emask, other=-1)
    idx = tl.where(emask, idx, -1)
    src_vals = tl.load(
        src_ptr + e_offs[:, None] * D + cols[None, :],
        mask=emask[:, None] & cmask[None, :],
        other=0.0,
    )
    for m in tl.static_range(M):
        base = tl.load(out_ptr + m * D + cols, mask=cmask, other=0.0)
        acc = base + tl.sum(tl.where(idx[:, None] == m, src_vals, 0.0), axis=0)
        tl.store(out_ptr + m * D + cols, acc, mask=cmask)


@triton.jit
def _small_me_ia_strided2d_k(
    out_ptr,
    idx_ptr,
    src_ptr,
    M: tl.constexpr,
    E,
    E_PAD: tl.constexpr,
    H,
    W,
    src_s0,
    src_s1,
    src_s2,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W
    e_offs = tl.arange(0, E_PAD)
    emask = e_offs < E
    idx = tl.load(idx_ptr + e_offs, mask=emask, other=-1)
    idx = tl.where(emask, idx, -1)
    src_vals = tl.load(
        src_ptr + e_offs[:, None] * src_s0 + pid_h * src_s1 + w_offs[None, :] * src_s2,
        mask=emask[:, None] & w_mask[None, :],
        other=0.0,
    )
    out_row_off = pid_h * W + w_offs
    for m in tl.static_range(M):
        base = tl.load(out_ptr + m * (H * W) + out_row_off, mask=w_mask, other=0.0)
        acc = base + tl.sum(tl.where(idx[:, None] == m, src_vals, 0.0), axis=0)
        tl.store(out_ptr + m * (H * W) + out_row_off, acc, mask=w_mask)


def small_me_index_add(
    base: torch.Tensor,
    index: torch.Tensor,
    source: torch.Tensor,
) -> torch.Tensor:
    """Zero-atomic register-accumulated index_add along dim=0 for small M<=16, E<=64."""
    out = base.contiguous().clone()
    M = out.shape[0]
    E = index.shape[0]
    if E == 0 or out.numel() == 0:
        return out
    idx_c = index.contiguous().view(E)
    E_PAD = max(1, triton.next_power_of_2(E))
    if not source.is_contiguous():
        dims = [d for d in range(1, source.ndim) if source.shape[d] > 1]
        if len(dims) == 2:
            H, W = source.shape[dims[0]], source.shape[dims[1]]
            s0, s1, s2 = source.stride(0), source.stride(dims[0]), source.stride(dims[1])
            BLOCK_W = 64 if W <= 64 else (128 if W <= 128 else 256)
            _small_me_ia_strided2d_k[(H, triton.cdiv(W, BLOCK_W))](
                out, idx_c, source, M=M, E=E, E_PAD=E_PAD, H=H, W=W,
                src_s0=s0, src_s1=s1, src_s2=s2, BLOCK_W=BLOCK_W,
            )
            return out
        src_c = source.contiguous()
    else:
        src_c = source
    D = out.numel() // M
    BLOCK_D = 256 if E_PAD * 512 > 16384 else 512
    _small_me_ia_1d_k[(triton.cdiv(D, BLOCK_D),)](
        out, idx_c, src_c, M=M, E=E, E_PAD=E_PAD, D=D, BLOCK_D=BLOCK_D
    )
    return out


@triton.jit
def _gather_1d_k(x_ptr, idx_ptr, out_ptr, E, N, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    m = offs < E
    idx = tl.load(idx_ptr + offs, mask=m, other=0)
    idx = tl.where(idx < 0, idx + N, idx)
    val = tl.load(x_ptr + idx, mask=m, other=0.0)
    tl.store(out_ptr + offs, val, mask=m)


@triton.jit
def _gather_small_d_k(x_ptr, idx_ptr, out_ptr, E, N, D: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    idx = tl.load(idx_ptr + re, mask=me, other=0)
    idx = tl.where(idx < 0, idx + N, idx)
    for d in tl.static_range(D):
        val = tl.load(x_ptr + idx * D + d, mask=me, other=0.0)
        tl.store(out_ptr + re * D + d, val, mask=me)


@triton.jit
def _gather_2d_k(x_ptr, idx_ptr, out_ptr, E, N, D: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    rd = tl.arange(0, BLOCK_D)
    me = re < E
    md = rd < D
    idx = tl.load(idx_ptr + re, mask=me, other=0)
    idx = tl.where(idx < 0, idx + N, idx)
    val = tl.load(x_ptr + idx[:, None] * D + rd[None, :], mask=me[:, None] & md[None, :], other=0.0)
    tl.store(out_ptr + re[:, None] * D + rd[None, :], val, mask=me[:, None] & md[None, :])


def triton_index_select(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """Fast Triton dim=0 gather for contiguous x with trailing D <= 32 and E >= 16384."""
    N = x.shape[0]
    E = index.shape[0]
    D = x.numel() // N
    idx_c = index if index.is_contiguous() else index.contiguous()
    out = torch.empty((E, *x.shape[1:]), device=x.device, dtype=x.dtype)
    if E == 0 or D == 0:
        return out
    if D == 1:
        _gather_1d_k[(triton.cdiv(E, 256),)](x, idx_c, out, E, N, BLOCK_E=256)
    elif D == 3:
        _gather_small_d_k[(triton.cdiv(E, 256),)](x, idx_c, out, E, N, D=D, BLOCK_E=256)
    else:
        bd = triton.next_power_of_2(D)
        bm = 32 if bd >= 32 else 64
        _gather_2d_k[(triton.cdiv(E, bm),)](x, idx_c, out, E, N, D=D, BLOCK_E=bm, BLOCK_D=bd)
    return out


@triton.jit
def _sorted_ia_k(
    out_ptr,
    sorted_idx_ptr,
    order_ptr,
    src_ptr,
    E,
    M,
    D: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    rd = tl.arange(0, BLOCK_D)
    me = re < E
    md = rd < D
    s_idx = tl.load(sorted_idx_ptr + re, mask=me, other=0)
    s_idx = tl.where(s_idx < 0, s_idx + M, s_idx)
    ord_e = tl.load(order_ptr + re, mask=me, other=0)
    val = tl.load(src_ptr + ord_e[:, None] * D + rd[None, :], mask=me[:, None] & md[None, :], other=0.0)
    i_min = tl.min(s_idx, axis=0)
    i_max = tl.max(s_idx, axis=0)
    if i_min == i_max and pid * BLOCK_E + BLOCK_E <= E:
        tl.atomic_add(out_ptr + i_min * D + rd, tl.sum(val, axis=0), mask=md)
    else:
        tl.atomic_add(out_ptr + s_idx[:, None] * D + rd[None, :], val, mask=me[:, None] & md[None, :])


def sorted_zeros_index_add(
    sorted_idx: torch.Tensor,
    order: torch.Tensor,
    src: torch.Tensor,
    M: int,
    out_shape: tuple[int, ...],
) -> torch.Tensor:
    """Zero-initialized index_add along dim=0 using pre-sorted (sorted_idx, order) with CTA run-reduction."""
    out = torch.zeros(out_shape, device=src.device, dtype=src.dtype)
    E = sorted_idx.shape[0]
    if E == 0 or M == 0:
        return out
    D = out.numel() // M
    if D == 0:
        return out
    src_c = src if src.is_contiguous() else src.contiguous()
    bd = triton.next_power_of_2(D)
    _sorted_ia_k[(triton.cdiv(E, 256),)](
        out, sorted_idx, order, src_c, E, M, D=D, BLOCK_E=256, BLOCK_D=bd
    )
    return out
