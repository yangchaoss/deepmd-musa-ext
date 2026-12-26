# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused Triton SwiGLU (fwd + bwd1 + bwd2) for MUSA training graphs."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_fwd_kernel(x_ptr, out_ptr, M, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    base = row * (2 * C) + offs
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    s = tl.sigmoid(a)
    tl.store(out_ptr + row * C + offs, a * s * b, mask=mask)


@triton.jit
def _swiglu_bwd1_kernel(go_ptr, x_ptr, dx_ptr, M, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    go = tl.load(go_ptr + row * C + offs, mask=mask, other=0.0)
    base = row * (2 * C) + offs
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    s = tl.sigmoid(a)
    silu = a * s
    dsilu = s * (1.0 + a * (1.0 - s))
    tl.store(dx_ptr + base, go * b * dsilu, mask=mask)
    tl.store(dx_ptr + base + C, go * silu, mask=mask)


@triton.jit
def _swiglu_bwd2_kernel(
    hx_ptr,
    go_ptr,
    x_ptr,
    dgo_ptr,
    dx_ptr,
    M,
    C,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    go = tl.load(go_ptr + row * C + offs, mask=mask, other=0.0)
    base = row * (2 * C) + offs
    ha = tl.load(hx_ptr + base, mask=mask, other=0.0)
    hb = tl.load(hx_ptr + base + C, mask=mask, other=0.0)
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    s = tl.sigmoid(a)
    om_s = 1.0 - s
    silu = a * s
    dsilu = s * (1.0 + a * om_s)
    d2silu = s * om_s * (2.0 + a * (1.0 - 2.0 * s))
    dgo = ha * (b * dsilu) + hb * silu
    d2a = go * (ha * b * d2silu + hb * dsilu)
    d2b = go * (ha * dsilu)
    tl.store(dgo_ptr + row * C + offs, dgo, mask=mask)
    tl.store(dx_ptr + base, d2a, mask=mask)
    tl.store(dx_ptr + base + C, d2b, mask=mask)


@torch.library.custom_op("deepmd_musa::swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    out = torch.empty((*x_c.shape[:-1], C), device=x_c.device, dtype=x_c.dtype)
    if M > 0 and C > 0:
        _swiglu_fwd_kernel[(M,)](x_c, out, M, C, BLOCK=triton.next_power_of_2(C))
    return out


@_swiglu_fwd_op.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    C = x.shape[-1] // 2
    return torch.empty((*x.shape[:-1], C), device=x.device, dtype=x.dtype)


@torch.library.custom_op("deepmd_musa::swiglu_bwd1", mutates_args=())
def _swiglu_bwd1_op(go: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    go_c = go.contiguous()
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    dx = torch.empty_like(x_c)
    if M > 0 and C > 0:
        _swiglu_bwd1_kernel[(M,)](go_c, x_c, dx, M, C, BLOCK=triton.next_power_of_2(C))
    return dx


@_swiglu_bwd1_op.register_fake
def _(go: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("deepmd_musa::swiglu_bwd2", mutates_args=())
def _swiglu_bwd2_op(
    hx: torch.Tensor, go: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    hx_c = hx.contiguous()
    go_c = go.contiguous()
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    dgo = torch.empty_like(go_c)
    dx = torch.empty_like(x_c)
    if M > 0 and C > 0:
        _swiglu_bwd2_kernel[(M,)](
            hx_c, go_c, x_c, dgo, dx, M, C, BLOCK=triton.next_power_of_2(C)
        )
    return dgo, dx


@_swiglu_bwd2_op.register_fake
def _(
    hx: torch.Tensor, go: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(go), torch.empty_like(x)


def _swiglu_bwd1_setup(ctx, inputs, output):
    go, x = inputs
    ctx.save_for_backward(go, x)


def _swiglu_bwd1_backward(ctx, hx):
    go, x = ctx.saved_tensors
    return _swiglu_bwd2_op(hx, go, x)


_swiglu_bwd1_op.register_autograd(_swiglu_bwd1_backward, setup_context=_swiglu_bwd1_setup)


def _swiglu_fwd_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _swiglu_fwd_backward(ctx, go):
    (x,) = ctx.saved_tensors
    return _swiglu_bwd1_op(go, x)


_swiglu_fwd_op.register_autograd(_swiglu_fwd_backward, setup_context=_swiglu_fwd_setup)


def triton_swiglu(x: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU ``silu(x[..., :C]) * x[..., C:]`` supporting 1st and 2nd order AD."""
    return _swiglu_fwd_op(x)


@triton.jit
def _pair_mul_fwd_kernel(x_ptr, out_ptr, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    base = offs_m[:, None] * (2 * C) + offs_c[None, :]
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    tl.store(out_ptr + offs_m[:, None] * C + offs_c[None, :], a * b, mask=mask)


@triton.jit
def _pair_mul_bwd1_kernel(go_ptr, x_ptr, dx_ptr, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    go = tl.load(go_ptr + offs_m[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
    base = offs_m[:, None] * (2 * C) + offs_c[None, :]
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    tl.store(dx_ptr + base, go * b, mask=mask)
    tl.store(dx_ptr + base + C, go * a, mask=mask)


@triton.jit
def _pair_mul_bwd2_kernel(
    hx_ptr, go_ptr, x_ptr, dgo_ptr, dx_ptr, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    go_base = offs_m[:, None] * C + offs_c[None, :]
    go = tl.load(go_ptr + go_base, mask=mask, other=0.0)
    base = offs_m[:, None] * (2 * C) + offs_c[None, :]
    ha = tl.load(hx_ptr + base, mask=mask, other=0.0)
    hb = tl.load(hx_ptr + base + C, mask=mask, other=0.0)
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + C, mask=mask, other=0.0)
    tl.store(dgo_ptr + go_base, ha * b + hb * a, mask=mask)
    tl.store(dx_ptr + base, go * hb, mask=mask)
    tl.store(dx_ptr + base + C, go * ha, mask=mask)


@torch.library.custom_op("deepmd_musa::pair_mul_fwd", mutates_args=())
def _pair_mul_fwd_op(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    out = torch.empty((*x_c.shape[:-1], C), device=x_c.device, dtype=x_c.dtype)
    if M > 0 and C > 0:
        _pair_mul_fwd_kernel[(triton.cdiv(M, 16),)](
            x_c, out, M, C, BLOCK_M=16, BLOCK_C=triton.next_power_of_2(C)
        )
    return out


@_pair_mul_fwd_op.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    C = x.shape[-1] // 2
    return torch.empty((*x.shape[:-1], C), device=x.device, dtype=x.dtype)


@torch.library.custom_op("deepmd_musa::pair_mul_bwd1", mutates_args=())
def _pair_mul_bwd1_op(go: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    go_c = go.contiguous()
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    dx = torch.empty_like(x_c)
    if M > 0 and C > 0:
        _pair_mul_bwd1_kernel[(triton.cdiv(M, 16),)](
            go_c, x_c, dx, M, C, BLOCK_M=16, BLOCK_C=triton.next_power_of_2(C)
        )
    return dx


@_pair_mul_bwd1_op.register_fake
def _(go: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("deepmd_musa::pair_mul_bwd2", mutates_args=())
def _pair_mul_bwd2_op(
    hx: torch.Tensor, go: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    hx_c = hx.contiguous()
    go_c = go.contiguous()
    x_c = x.contiguous()
    C = x_c.shape[-1] // 2
    M = x_c.numel() // (2 * C)
    dgo = torch.empty_like(go_c)
    dx = torch.empty_like(x_c)
    if M > 0 and C > 0:
        _pair_mul_bwd2_kernel[(triton.cdiv(M, 16),)](
            hx_c, go_c, x_c, dgo, dx, M, C, BLOCK_M=16, BLOCK_C=triton.next_power_of_2(C)
        )
    return dgo, dx


@_pair_mul_bwd2_op.register_fake
def _(
    hx: torch.Tensor, go: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(go), torch.empty_like(x)


def _pair_mul_bwd1_setup(ctx, inputs, output):
    go, x = inputs
    ctx.save_for_backward(go, x)


def _pair_mul_bwd1_backward(ctx, hx):
    go, x = ctx.saved_tensors
    return _pair_mul_bwd2_op(hx, go, x)


_pair_mul_bwd1_op.register_autograd(
    _pair_mul_bwd1_backward, setup_context=_pair_mul_bwd1_setup
)


def _pair_mul_fwd_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _pair_mul_fwd_backward(ctx, go):
    (x,) = ctx.saved_tensors
    return _pair_mul_bwd1_op(go, x)


_pair_mul_fwd_op.register_autograd(
    _pair_mul_fwd_backward, setup_context=_pair_mul_fwd_setup
)


def triton_pair_mul(x: torch.Tensor) -> torch.Tensor:
    """Fused pair product ``x[..., :C] * x[..., C:]`` supporting 1st and 2nd order AD."""
    return _pair_mul_fwd_op(x)
