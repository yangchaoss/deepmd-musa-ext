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
