"""Fused parallel (N,) Triton SO3GridNet._apply_scalar_path (fwd + bwd1 + bwd2)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sp_fwd_kernel(
    coeff_ptr,
    gate_ptr,
    out_s_ptr,
    dst_ptr,
    N,
    D: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    FZI: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rn = pid_n * BN + tl.arange(0, BN)
    rc = tl.arange(0, BC)
    mask = (rn[:, None] < N) & (rc[None, :] < C)
    g = tl.load(gate_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    out_s = tl.load(out_s_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    DK: tl.constexpr = D * K
    for dk in range(DK):
        off = rn[:, None] * (DK * C) + dk * C + rc[None, :]
        x = tl.load(coeff_ptr + off, mask=mask, other=0.0)
        y = x * g
        y = tl.where(dk == FZI, y + out_s, y)
        tl.store(dst_ptr + off, y, mask=mask)


@triton.jit
def _sp_bwd1_kernel(
    go_ptr,
    coeff_ptr,
    gate_ptr,
    dx_ptr,
    dg_ptr,
    ds_ptr,
    N,
    D: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    FZI: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rn = pid_n * BN + tl.arange(0, BN)
    rc = tl.arange(0, BC)
    mask = (rn[:, None] < N) & (rc[None, :] < C)
    g = tl.load(gate_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    dg_acc = tl.zeros((BN, BC), dtype=tl.float32)
    DK: tl.constexpr = D * K
    for dk in range(DK):
        off = rn[:, None] * (DK * C) + dk * C + rc[None, :]
        go = tl.load(go_ptr + off, mask=mask, other=0.0)
        x = tl.load(coeff_ptr + off, mask=mask, other=0.0)
        tl.store(dx_ptr + off, go * g, mask=mask)
        dg_acc += go * x
    tl.store(
        ds_ptr + rn[:, None] * C + rc[None, :],
        tl.load(go_ptr + rn[:, None] * (DK * C) + FZI * C + rc[None, :], mask=mask, other=0.0),
        mask=mask,
    )
    tl.store(dg_ptr + rn[:, None] * C + rc[None, :], dg_acc, mask=mask)


@triton.jit
def _sp_bwd2_kernel(
    go_ptr,
    coeff_ptr,
    gate_ptr,
    ux_ptr,
    ug_ptr,
    us_ptr,
    dgo_ptr,
    dx2_ptr,
    dg2_ptr,
    N,
    D: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    FZI: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rn = pid_n * BN + tl.arange(0, BN)
    rc = tl.arange(0, BC)
    mask = (rn[:, None] < N) & (rc[None, :] < C)
    g = tl.load(gate_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    ug = tl.load(ug_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    us = tl.load(us_ptr + rn[:, None] * C + rc[None, :], mask=mask, other=0.0)
    dg2_acc = tl.zeros((BN, BC), dtype=tl.float32)
    DK: tl.constexpr = D * K
    for dk in range(DK):
        off = rn[:, None] * (DK * C) + dk * C + rc[None, :]
        go = tl.load(go_ptr + off, mask=mask, other=0.0)
        x = tl.load(coeff_ptr + off, mask=mask, other=0.0)
        ux = tl.load(ux_ptr + off, mask=mask, other=0.0)
        dgo = ux * g + ug * x
        dgo = tl.where(dk == FZI, dgo + us, dgo)
        tl.store(dgo_ptr + off, dgo, mask=mask)
        tl.store(dx2_ptr + off, go * ug, mask=mask)
        dg2_acc += go * ux
    tl.store(dg2_ptr + rn[:, None] * C + rc[None, :], dg2_acc, mask=mask)


@torch.library.custom_op("deepmd_musa::scalar_path_fwd", mutates_args=())
def _scalar_path_fwd_op(
    coeff: torch.Tensor,
    gate: torch.Tensor,
    out_s: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> torch.Tensor:
    N, D, _, _ = coeff.shape
    dst = torch.empty_like(coeff, memory_format=torch.contiguous_format)
    bn = 4
    bc = triton.next_power_of_2(channels)
    if N > 0:
        _sp_fwd_kernel[(triton.cdiv(N, bn),)](
            coeff.contiguous(),
            gate.contiguous(),
            out_s.contiguous(),
            dst,
            N,
            D=D,
            K=k_frames,
            C=channels,
            FZI=fzi,
            BN=bn,
            BC=bc,
            num_warps=4,
        )
    return dst


@_scalar_path_fwd_op.register_fake
def _scalar_path_fwd_fake(
    coeff: torch.Tensor,
    gate: torch.Tensor,
    out_s: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> torch.Tensor:
    return torch.empty_like(coeff)


@torch.library.custom_op("deepmd_musa::scalar_path_bwd1", mutates_args=())
def _scalar_path_bwd1_op(
    go: torch.Tensor,
    coeff: torch.Tensor,
    gate: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D, _, _ = coeff.shape
    bn = 4
    bc = triton.next_power_of_2(channels)
    dx = torch.empty_like(coeff, memory_format=torch.contiguous_format)
    dg = torch.empty_like(gate, memory_format=torch.contiguous_format)
    ds = torch.empty_like(gate, memory_format=torch.contiguous_format)
    if N > 0:
        _sp_bwd1_kernel[(triton.cdiv(N, bn),)](
            go.contiguous(),
            coeff.contiguous(),
            gate.contiguous(),
            dx,
            dg,
            ds,
            N,
            D=D,
            K=k_frames,
            C=channels,
            FZI=fzi,
            BN=bn,
            BC=bc,
            num_warps=4,
        )
    return dx, dg, ds


@_scalar_path_bwd1_op.register_fake
def _scalar_path_bwd1_fake(
    go: torch.Tensor,
    coeff: torch.Tensor,
    gate: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(coeff), torch.empty_like(gate), torch.empty_like(gate)


@torch.library.custom_op("deepmd_musa::scalar_path_bwd2", mutates_args=())
def _scalar_path_bwd2_op(
    go: torch.Tensor,
    coeff: torch.Tensor,
    gate: torch.Tensor,
    ux: torch.Tensor,
    ug: torch.Tensor,
    us: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D, _, _ = coeff.shape
    bn = 4
    bc = triton.next_power_of_2(channels)
    dgo = torch.empty_like(go, memory_format=torch.contiguous_format)
    dx2 = torch.empty_like(coeff, memory_format=torch.contiguous_format)
    dg2 = torch.empty_like(gate, memory_format=torch.contiguous_format)
    if N > 0:
        _sp_bwd2_kernel[(triton.cdiv(N, bn),)](
            go.contiguous(),
            coeff.contiguous(),
            gate.contiguous(),
            ux.contiguous(),
            ug.contiguous(),
            us.contiguous(),
            dgo,
            dx2,
            dg2,
            N,
            D=D,
            K=k_frames,
            C=channels,
            FZI=fzi,
            BN=bn,
            BC=bc,
            num_warps=4,
        )
    return dgo, dx2, dg2


@_scalar_path_bwd2_op.register_fake
def _scalar_path_bwd2_fake(
    go: torch.Tensor,
    coeff: torch.Tensor,
    gate: torch.Tensor,
    ux: torch.Tensor,
    ug: torch.Tensor,
    us: torch.Tensor,
    k_frames: int,
    channels: int,
    fzi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(go), torch.empty_like(coeff), torch.empty_like(gate)


def _sp_bwd1_setup(ctx, inputs, output):
    go, coeff, gate, k_frames, channels, fzi = inputs
    ctx.save_for_backward(go, coeff, gate)
    ctx.meta = (k_frames, channels, fzi)


def _sp_bwd1_backward(ctx, ux, ug, us):
    go, coeff, gate = ctx.saved_tensors
    k_frames, channels, fzi = ctx.meta
    if ux is None:
        ux = torch.zeros_like(coeff)
    if ug is None:
        ug = torch.zeros_like(gate)
    if us is None:
        us = torch.zeros_like(gate)
    dgo, dx2, dg2 = _scalar_path_bwd2_op(go, coeff, gate, ux, ug, us, k_frames, channels, fzi)
    return dgo, dx2, dg2, None, None, None


_scalar_path_bwd1_op.register_autograd(_sp_bwd1_backward, setup_context=_sp_bwd1_setup)


def _sp_fwd_setup(ctx, inputs, output):
    coeff, gate, out_s, k_frames, channels, fzi = inputs
    ctx.save_for_backward(coeff, gate)
    ctx.meta = (k_frames, channels, fzi)


def _sp_fwd_backward(ctx, go):
    coeff, gate = ctx.saved_tensors
    k_frames, channels, fzi = ctx.meta
    if go is None:
        return None, None, None, None, None, None
    dx, dg, ds = _scalar_path_bwd1_op(go, coeff, gate, k_frames, channels, fzi)
    return dx, dg, ds, None, None, None


_scalar_path_fwd_op.register_autograd(_sp_fwd_backward, setup_context=_sp_fwd_setup)


def fused_scalar_path(
    coeff: torch.Tensor,
    scalar_gate: torch.Tensor,
    scalar_out: torch.Tensor,
    n_frames: int,
    channels: int,
    fzi: int,
) -> torch.Tensor:
    return _scalar_path_fwd_op(coeff, scalar_gate, scalar_out, int(n_frames), int(channels), int(fzi))
