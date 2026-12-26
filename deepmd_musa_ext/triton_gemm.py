# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton BMM (N==1 / skinny-K) and Split-K GEMM kernels for MUSA."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_n1_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    B, M, K,
    sa_b, sa_m, sa_k,
    sb_b, sb_k,
    so_b, so_m,
    BLOCK_K: tl.constexpr,
):
    bm = tl.program_id(0)
    b = bm // M
    m = bm % M
    if b >= B:
        return
    acc = 0.0
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        mask = ks < K
        a = tl.load(a_ptr + b * sa_b + m * sa_m + ks * sa_k, mask=mask, other=0.0)
        b_val = tl.load(b_ptr + b * sb_b + ks * sb_k, mask=mask, other=0.0)
        acc += tl.sum(a * b_val, axis=0)
    tl.store(out_ptr + b * so_b + m * so_m, acc)


@triton.jit
def _splitk_mm_s1_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    M, N, K,
    sa_m, sa_k,
    sb_k, sb_n,
    sp_sk, sp_m, sp_n,
    SPLIT_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    sk = tl.program_id(1)
    tiles_n = tl.cdiv(N, BN)
    tm = pid_mn // tiles_n
    tn = pid_mn % tiles_n

    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)

    k_per = tl.cdiv(K, SPLIT_K)
    k_start = sk * k_per
    k_end = tl.minimum(k_start + k_per, K)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        rk = k0 + tl.arange(0, BK)
        a_mask = (rm[:, None] < M) & (rk[None, :] < k_end)
        b_mask = (rk[:, None] < k_end) & (rn[None, :] < N)
        a = tl.load(a_ptr + rm[:, None] * sa_m + rk[None, :] * sa_k, mask=a_mask, other=0.0)
        b = tl.load(b_ptr + rk[:, None] * sb_k + rn[None, :] * sb_n, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc, allow_tf32=ALLOW_TF32)

    out_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(part_ptr + sk * sp_sk + rm[:, None] * sp_m + rn[None, :] * sp_n, acc, mask=out_mask)


@triton.jit
def _splitk_mm_s2_kernel(
    part_ptr,
    out_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + sk * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


def triton_splitk_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Split-K Triton matmul for skinny-K (M <= 256, N <= 256, K >= 4096) on MUSA."""
    M, K = a.shape
    _, N = b.shape
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=a.dtype, device=a.device)
    SPLIT_K = 64
    BM = 16 if M <= 16 else 32
    BN = 16 if N <= 16 else 32
    BK = 32
    allow_tf32 = torch.get_float32_matmul_precision() != "highest"
    musa_matmul = getattr(getattr(torch.backends, "musa", None), "matmul", None)
    if musa_matmul is not None and hasattr(musa_matmul, "allow_tf32"):
        allow_tf32 = allow_tf32 and bool(musa_matmul.allow_tf32)
    part = torch.empty((SPLIT_K, M, N), dtype=torch.float32, device=a.device)
    out = torch.empty((M, N), dtype=torch.float32, device=a.device)
    grid1 = (triton.cdiv(M, BM) * triton.cdiv(N, BN), SPLIT_K)
    _splitk_mm_s1_kernel[grid1](
        a, b, part,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        M * N, N, 1,
        SPLIT_K=SPLIT_K, ALLOW_TF32=allow_tf32, BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=3,
    )
    MN = M * N
    _splitk_mm_s2_kernel[(triton.cdiv(MN, 256),)](
        part, out, MN, SPLIT_K=SPLIT_K, BLOCK=256
    )
    return out


class _TritonMm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        return triton_splitk_mm(a, b)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        ga = torch.ops.aten.mm.default(grad_out, b.t()) if ctx.needs_input_grad[0] else None
        gb = torch.ops.aten.mm.default(a.t(), grad_out) if ctx.needs_input_grad[1] else None
        return ga, gb


class _TritonBmmN1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        B, M, K = a.shape
        out = torch.empty((B, M, 1), dtype=a.dtype, device=a.device)
        if B == 0 or M == 0:
            return out
        BLOCK_K = 64 if K <= 64 else 128
        _bmm_n1_kernel[(B * M,)](
            a, b, out, B, M, K,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_K=BLOCK_K,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        ga = torch.ops.aten.bmm.default(grad_out, b.transpose(-1, -2)) if ctx.needs_input_grad[0] else None
        gb = torch.ops.aten.bmm.default(a.transpose(-1, -2), grad_out) if ctx.needs_input_grad[1] else None
        return ga, gb


def should_splitk_mm(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not (
        a.device.type == "musa"
        and a.dtype == torch.float32
        and b.dtype == torch.float32
        and a.ndim == 2
        and b.ndim == 2
    ):
        return False
    m, k = a.shape
    n = b.shape[1]
    if k >= 4096 and m <= 256 and n == 1:
        return True
    return False


def triton_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim == 2 and b.ndim == 2 and a.shape[1] == 1 and b.shape[0] == 1 and a.shape[0] > 0 and b.shape[1] > 0:
        return a * b
    if should_splitk_mm(a, b):
        return _TritonMm.apply(a, b)
    return torch.ops.aten.mm.default(a, b)


def triton_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if (
        a.device.type == "musa"
        and a.dtype == torch.float32
        and b.dtype == torch.float32
        and a.ndim == 3
        and b.ndim == 3
    ):
        if a.shape[0] == 1 and a.shape[2] >= 1024 and a.shape[1] <= 256 and b.shape[2] <= 256:
            return _TritonMm.apply(a[0], b[0]).unsqueeze(0)
        if b.shape[2] == 1 and a.shape[2] >= 1024:
            return _TritonBmmN1.apply(a, b)
    return torch.ops.aten.bmm.default(a, b)
