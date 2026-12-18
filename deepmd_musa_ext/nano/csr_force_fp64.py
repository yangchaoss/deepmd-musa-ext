# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic FP64-accumulate CSR reduction for force double backward."""

from __future__ import annotations

from typing import Any

import torch


def _validate_static(data, dst, order, ptr, mask) -> tuple[int, int, int]:
    if data.ndim != 2 or data.dtype != torch.float32:
        raise ValueError("CSR force payload must be a rank-2 FP32 tensor")
    edges, channels = data.shape
    rows = ptr.shape[0] - 1 if ptr.ndim == 1 else -1
    if (
        rows < 0
        or dst.shape != (edges,)
        or order.shape != (edges,)
        or mask.shape != (edges,)
        or ptr.dtype != torch.int64
        or dst.dtype not in (torch.int32, torch.int64)
        or order.dtype not in (torch.int32, torch.int64)
        or mask.dtype != torch.bool
        or any(value.device != data.device for value in (dst, order, ptr, mask))
    ):
        raise ValueError("invalid CSR force reduction metadata")
    return edges, channels, rows


def _reduce_cpu(data, order, ptr, mask):
    rows = ptr.numel() - 1
    output = torch.zeros((rows, data.shape[1]), dtype=torch.float64)
    data64 = data.to(torch.float64)
    for row in range(rows):
        start, stop = int(ptr[row]), int(ptr[row + 1])
        edge = order[start:stop].to(torch.int64)
        edge = edge[mask.index_select(0, edge)]
        if edge.numel():
            output[row] = data64.index_select(0, edge).sum(dim=0)
    return output.to(dtype=data.dtype)


def _reduce_musa(data, order, ptr, mask, rows: int, channels: int):
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows_fp64(
        payload,
        edge_order,
        row_ptr,
        edge_mask,
        output,
        payload_row_stride,
        payload_channel_stride,
        order_stride,
        ptr_stride,
        mask_stride,
        channels,
        edges,
        BLOCK: tl.constexpr,
        CHANNELS: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
        start = tl.load(row_ptr + row * ptr_stride)
        stop = tl.load(row_ptr + (row + 1) * ptr_stride)
        acc = tl.full((CHANNELS,), 0.0, tl.float64)
        for base in range(start, stop, BLOCK):
            pos = base + tl.arange(0, BLOCK)
            active = (pos < stop) & (pos < edges)
            edge = tl.load(edge_order + pos * order_stride, mask=active, other=0).to(tl.int64)
            valid = active & (edge >= 0) & (edge < edges)
            enabled = tl.load(edge_mask + edge * mask_stride, mask=valid, other=0)
            value = tl.load(
                payload + edge[:, None] * payload_row_stride + col[None, :] * payload_channel_stride,
                mask=valid[:, None] & enabled[:, None] & (col[None, :] < channels),
                other=0.0,
            ).to(tl.float64)
            acc += tl.sum(value, axis=0)
        tl.store(output + row * channels + col, acc, mask=col < channels)

    output = torch.empty((rows, channels), dtype=data.dtype, device=data.device)
    if rows and channels:
        reduce_rows_fp64[(rows, triton.cdiv(channels, 32))](
            data,
            order,
            ptr,
            mask,
            output,
            data.stride(0),
            data.stride(1),
            order.stride(0),
            ptr.stride(0),
            mask.stride(0),
            channels,
            data.shape[0],
            128,
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output


@torch.library.custom_op("deepmd_musa_ext::segment_reduce_csr_fp64", mutates_args=())
def segment_reduce_csr_fp64(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Sum ordered FP32 edge payloads in FP64, with no atomic output updates."""
    edges, channels, rows = _validate_static(data, dst, order, ptr, mask)
    if data.device.type == "cpu":
        return _reduce_cpu(data, order, ptr, mask)
    if data.device.type == "musa":
        return _reduce_musa(data, order, ptr, mask, rows, channels)
    raise RuntimeError("CSR force reduction supports CPU reference and MUSA")


@segment_reduce_csr_fp64.register_fake
def _fake_reduce(data, dst, order, ptr, mask):
    return data.new_empty((ptr.shape[0] - 1, data.shape[1]))


def _gather_backward(ctx: Any, grad_output: torch.Tensor):
    dst, order, ptr, mask = ctx.saved_tensors
    rows = grad_output.index_select(0, dst.to(torch.int64))
    return torch.where(mask[:, None], rows, torch.zeros_like(rows)), None, None, None, None


def _setup_reduce(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _, dst, order, ptr, mask = inputs
    ctx.save_for_backward(dst, order, ptr, mask)


segment_reduce_csr_fp64.register_autograd(_gather_backward, setup_context=_setup_reduce)
