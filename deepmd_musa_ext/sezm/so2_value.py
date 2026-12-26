# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``deepmd::sezm_so2_value_{fwd,bwd,bwd2}``."""
from __future__ import annotations

import torch

from . import _abi


def _fp32_contiguous(tensor):
    """Prepare autocast-affected floating inputs for FP32 kernels."""
    if tensor is None:
        return None
    if tensor.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"Expected float32/bfloat16, got {tensor.dtype}")
    return tensor.to(torch.float32).contiguous()


def _has_state(*tensors):
    return all(t is not None and t.numel() > 0 for t in tensors)


def _bf16_policy_enabled() -> bool:
    """Honor PyTorch's FP32 and autocast policy before using native BF16."""
    if not _abi.use_native_bf16():
        return False
    try:
        if torch.get_float32_matmul_precision() == "highest":
            return False
    except (AttributeError, RuntimeError):
        pass
    try:
        return bool(torch.is_autocast_enabled("musa"))
    except (TypeError, RuntimeError):
        try:
            return bool(torch.is_autocast_enabled())
        except (AttributeError, RuntimeError):
            return False

try:
    import triton
    import triton.language as tl
    from . import triton_rm
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    triton_rm = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fused_comp_weight_grad_kernel(
        u_ptr,
        gl_ptr,
        acc_ptr,
        gbias_ptr,
        n_edge,
        n_focus,
        cf,
        row_w,
        stride_uf,
        norm_eps,
        HAS_NORM: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        f = tl.program_id(1)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        offs_c = tl.arange(0, BLOCK_C)
        mask_e = offs_e < n_edge
        mask_c = offs_c < cf
        mask_ec = mask_e[:, None] & mask_c[None, :]
        gl = tl.load(gl_ptr + offs_e * n_focus + f, mask=mask_e, other=0.0).to(tl.float32)
        u = tl.load(
            u_ptr + f * stride_uf + offs_e[:, None] * row_w + offs_c[None, :],
            mask=mask_ec,
            other=0.0,
        )
        if HAS_NORM:
            mean_sq = tl.sum(u * u, axis=1) * (1.0 / cf)
            r = tl.rsqrt(mean_sq + norm_eps)
            u = u * r[:, None]
        tile_acc = tl.sum(u * gl[:, None], axis=0)
        tl.atomic_add(acc_ptr + f * cf + offs_c, tile_acc, mask=mask_c)
        if HAS_BIAS:
            tl.atomic_add(gbias_ptr + f, tl.sum(gl))

    @triton.jit
    def _rm_bwd_o0_r1_noatom_kernel(
        gu_ptr,
        x_ptr,
        src_ptr,
        wig_ptr,
        kc_ptr,
        cb_ptr,
        gxe_ptr,
        gwig_ptr,
        gkc_ptr,
        pcb_ptr,
        n_edge,
        x_sn,
        x_sd,
        cf,
        c_wide,
        row_w,
        nw,
        kc_stride,
        L: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, BLOCK_C)
        mc = c < c_wide
        mec = me[:, None] & mc[None, :]
        s = tl.load(src_ptr + e, mask=me, other=0)
        f = c // cf
        cm = c % cf
        gu = tl.load(
            gu_ptr + f[None, :] * n_edge * row_w + e[:, None] * row_w + cm[None, :],
            mask=mec,
            other=0.0,
        )
        cbv = tl.load(cb_ptr + c, mask=mc, other=0.0)
        gucb = gu * cbv[None, :]
        NS0: tl.constexpr = L + 1
        DIM: tl.constexpr = NS0 * NS0
        acc_cb = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        for l in tl.static_range(0, L + 1):
            k_idx = l * NS0
            kv = tl.load(kc_ptr + e * kc_stride + k_idx, mask=me, other=0.0)
            g_xl = gucb * kv[:, None]
            xl = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
            base = l * l
            for j in tl.static_range(0, 2 * l + 1):
                r = base + j
                xv = tl.load(x_ptr + s[:, None] * x_sn + r * x_sd + c[None, :], mask=mec, other=0.0)
                wv = tl.load(wig_ptr + e * nw + r, mask=me, other=0.0)
                xl += wv[:, None] * xv
                gw_val = tl.sum(g_xl * xv, axis=1)
                cur_gw = tl.load(gwig_ptr + e * nw + r, mask=me, other=0.0)
                tl.store(gwig_ptr + e * nw + r, cur_gw + gw_val, mask=me)
                gxe_off = e[:, None] * DIM * c_wide + r * c_wide + c[None, :]
                cur_gxe = tl.load(gxe_ptr + gxe_off, mask=mec, other=0.0)
                tl.store(gxe_ptr + gxe_off, cur_gxe + g_xl * wv[:, None], mask=mec)
            acc_cb += kv[:, None] * xl
            gk_val = tl.sum(gucb * xl, axis=1)
            cur_gk = tl.load(gkc_ptr + e * kc_stride + k_idx, mask=me, other=0.0)
            tl.store(gkc_ptr + e * kc_stride + k_idx, cur_gk + gk_val, mask=me)
        tl.store(pcb_ptr + e[:, None] * c_wide + c[None, :], gu * acc_cb, mask=mec)


    @triton.jit
    def _segsum_node_kernel(
        r_ptr,
        o_ptr,
        rp_ptr,
        out_ptr,
        feat: tl.constexpr,
        BD: tl.constexpr,
        BK: tl.constexpr,
    ):
        n = tl.program_id(0)
        pid_d = tl.program_id(1)
        start = tl.load(rp_ptr + n)
        end = tl.load(rp_ptr + n + 1)
        d = pid_d * BD + tl.arange(0, BD)
        md = d < feat
        acc = tl.zeros((BD,), dtype=tl.float32)
        for k in range(start, end, BK):
            idx = k + tl.arange(0, BK)
            mk = idx < end
            e = tl.load(o_ptr + idx, mask=mk, other=0)
            v = tl.load(r_ptr + e[:, None] * feat + d[None, :], mask=mk[:, None] & md[None, :], other=0.0)
            acc += tl.sum(v, axis=0)
        tl.store(out_ptr + n * feat + d, acc, mask=md)


def _segment_sum(r, so_c, srp_c, out, n_node: int, feat: int, h, stream: int) -> None:
    if _HAS_TRITON and n_node > 0 and feat > 0:
        bd = 256 if feat > 768 else 64
        bk = 8 if feat > 768 else 32
        _segsum_node_kernel[(n_node, triton.cdiv(feat, bd))](
            r, so_c, srp_c, out,
            feat=feat, BD=bd, BK=bk, num_warps=4,
        )
        return
    rc = h["rm"].rm_segment_sum_f32(
        r.data_ptr(), so_c.data_ptr(), srp_c.data_ptr(), out.data_ptr(),
        n_node, feat, stream,
    )
    assert rc == 0, f"rm_segment_sum_f32 rc={rc}"

SCHEMAS: dict[str, str] = {
    "sezm_so2_value_fwd": (
        "sezm_so2_value_fwd(Tensor x, Tensor src, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, int lmax, int n_focus, int rank, "
        "bool apply_alpha, float softmax_tau, float label_smoothing, float norm_eps) "
        "-> (Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_fwd_opts": (
        "sezm_so2_value_fwd_opts(Tensor x, Tensor src, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, int lmax, int n_focus, int rank, "
        "bool apply_alpha, float softmax_tau, float label_smoothing, float norm_eps, "
        "bool return_gl_cache=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_bwd": (
        "sezm_so2_value_bwd(Tensor grad_x_local, Tensor x, Tensor src, "
        "Tensor src_order, Tensor src_rowptr, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
        "Tensor u_final, Tensor alpha, Tensor? h_z, Tensor? h_uf, Tensor? h_alpha, "
        "int lmax, int n_focus, int rank, bool apply_alpha, "
        "float softmax_tau, float label_smoothing, float norm_eps, "
        "bool keep_state, bool with_weights) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_bwd_opts": (
        "sezm_so2_value_bwd_opts(Tensor grad_x_local, Tensor x, Tensor src, "
        "Tensor src_order, Tensor src_rowptr, Tensor runs, Tensor kc, "
        "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
        "Tensor u_final, Tensor alpha, Tensor? h_z, Tensor? h_uf, Tensor? h_alpha, "
        "int lmax, int n_focus, int rank, bool apply_alpha, "
        "float softmax_tau, float label_smoothing, float norm_eps, "
        "bool keep_state, bool with_weights, "
        "bool compute_runs=True, bool compute_cb=True, "
        "Tensor? cache_gl_in=None, Tensor? cache_gsplit_in=None, "
        "Tensor? cache_upstream_in=None, bool return_gl_cache=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_bwd2": (
        "sezm_so2_value_bwd2(Tensor h_gx, Tensor? h_gruns, Tensor? h_gkc, "
        "Tensor grad_x_local, Tensor x, Tensor src, Tensor src_order, Tensor src_rowptr, "
        "Tensor runs, Tensor kc, Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
        "Tensor u_final, Tensor alpha, Tensor? kept_grad_u0, Tensor? kept_upstream, "
        "Tensor? kept_grad_z, Tensor? kept_gate_logit, Tensor? kept_grad_alpha_mix, "
        "int lmax, int n_focus, int rank, bool apply_alpha, "
        "float softmax_tau, float label_smoothing, float norm_eps) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_bwd2_opts": (
        "sezm_so2_value_bwd2_opts(Tensor h_gx, Tensor? h_gruns, Tensor? h_gkc, "
        "Tensor grad_x_local, Tensor x, Tensor src, Tensor src_order, Tensor src_rowptr, "
        "Tensor runs, Tensor kc, Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
        "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
        "Tensor u_final, Tensor alpha, Tensor? kept_grad_u0, Tensor? kept_upstream, "
        "Tensor? kept_grad_z, Tensor? kept_gate_logit, Tensor? kept_grad_alpha_mix, "
        "int lmax, int n_focus, int rank, bool apply_alpha, "
        "float softmax_tau, float label_smoothing, float norm_eps, bool compute_runs=True) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "sezm_so2_value_supports_float64": "sezm_so2_value_supports_float64() -> bool",
}


def sezm_so2_value_fwd(
    x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
    w0_all, w1_all, gw_all,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
):
    return _sezm_so2_value_fwd_impl(
        x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
        w0_all, w1_all, gw_all,
        lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    )[:4]


def sezm_so2_value_fwd_opts(
    x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
    w0_all, w1_all, gw_all,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    return_gl_cache=False,
):
    with torch.no_grad():
        return _sezm_so2_value_fwd_impl(
            x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
            w0_all, w1_all, gw_all,
            lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
            return_gl_cache=return_gl_cache,
        )


def _sezm_so2_value_fwd_impl(
    x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
    w0_all, w1_all, gw_all,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    return_gl_cache=False,
):
    assert x.dtype in (torch.float32, torch.bfloat16), f"Expected float32/bfloat16, got {x.dtype}"
    h = _abi.libs()
    dev = x.device
    stream = _abi.stream()
    ws_ptr, ws_bytes = _abi.get_ws(dev)

    x_f32 = x if x.dtype == torch.float32 else x.float()
    x_c = x_f32 if (x_f32.stride(2) == 1) else x_f32.contiguous()
    src_c = src.contiguous()
    runs_c = _fp32_contiguous(runs)
    kc_c = _fp32_contiguous(kc)
    cb_c = _fp32_contiguous(cb)
    w0_c = _fp32_contiguous(w0_all)
    w1_c = _fp32_contiguous(w1_all)
    gw_c = _fp32_contiguous(gw_all)

    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    lg = lmax * cf
    n_gated = gw_c.size(0)

    use_triton_rm_fwd_bf16 = (
        (not apply_alpha) and _bf16_policy_enabled() and _HAS_TRITON
        and lmax in (2, 3) and rank == 1 and n_focus == 1 and cf in (32, 64)
        and x_c.dtype == torch.float32 and runs_c.dtype == torch.float32
        and kc_c.dtype == torch.float32 and cb_c.dtype == torch.float32
    )
    if use_triton_rm_fwd_bf16:
        if cf in (32, 64) and n_gated > 0 and n_edge > 0:
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            u_final_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            u0_fin = u_final_b.view(-1)[:n_edge * m0].view(n_edge, m0)
            u1_fin = u_final_b.view(-1)[n_edge * m0:].view(n_edge, m1)
            triton_rm.rm_fwd_r1_bf16(x_c, src_c, runs_c, kc_c, cb_c, u0_fin, lmax, cf, u1_bf16=u1_fin)
            u0_b = u_final_b
        else:
            u0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            triton_rm.rm_fwd_r1_bf16(x_c, src_c, runs_c, kc_c, cb_c, u0_b, lmax, cf)
        alpha = torch.ones((n_edge, n_focus), device=dev, dtype=torch.float32)
    else:
        u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        rc = h["rm"].rm_fwd_f32(
            lmax, rank,
            x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _abi.ptr(cb_c), u0.data_ptr(),
            n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0, f"rm_fwd_f32 rc={rc}"

        if apply_alpha:
            alpha = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
            w_fc_c = _fp32_contiguous(w_fc)
            bias_c = _fp32_contiguous(fc_bias)
            ns_c = _fp32_contiguous(norm_scale)
            rc = h["comp"].competition_fwd_f32_launch(
                u0.data_ptr(), w_fc_c.data_ptr(), _abi.ptr(bias_c), _abi.ptr(ns_c), alpha.data_ptr(),
                n_edge, n_focus, cf, row_w,
                1.0 / softmax_tau, label_smoothing, 1 if bias_c is not None else 0, norm_eps, stream,
            )
            assert rc == 0, f"competition_fwd rc={rc}"
        else:
            alpha = torch.ones((n_edge, n_focus), device=dev, dtype=torch.float32)

    if _bf16_policy_enabled():
        bf16 = torch.bfloat16
        if not use_triton_rm_fwd_bf16:
            u0_b = u0.to(bf16)
        w0_b = w0_c.to(bf16)
        w1_b = w1_c.to(bf16)
        gw_b = gw_c.to(bf16)
        if _HAS_TRITON and lmax in (2, 3) and n_focus == 1 and cf in (32, 64) and not apply_alpha and n_gated > 0 and n_edge > 0:
            from . import triton_mixing_split as _tms
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            if not use_triton_rm_fwd_bf16:
                u_final_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
                u0_fin = u_final_b.view(-1)[:n_edge * m0].view(n_edge, m0)
                u1_fin = u_final_b.view(-1)[n_edge * m0:].view(n_edge, m1)
                _tms.split_bf16(u0_b, u0_fin, u1_fin, lmax, cf)
            gf_b = u0_fin[:, :cf].contiguous()
            z_all_b = torch.empty((n_gated, n_focus, n_edge, row_w), device=dev, dtype=bf16)
            z0 = z_all_b.view(-1)[:n_gated * n_edge * m0].view(n_gated, n_edge, m0)
            z1 = z_all_b.view(-1)[n_gated * n_edge * m0:].view(n_gated, n_edge, m1)
            x_out = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
            gl_cache = torch.empty((n_gated, n_edge, lg), device=dev, dtype=bf16) if return_gl_cache else None
            _tms.mixing_fwd_bf16_split(
                u0_fin, u1_fin,
                w0_b.view(n_gated + 1, m0, m0), w1_b.view(n_gated + 1, m1, m1),
                gw_b.view(n_gated, cf, lg), gf_b,
                x_out.view(n_edge, row_w), z0, z1, lmax, cf, n_gated,
                gl_out=gl_cache,
            )
            return x_out, z_all_b, u_final_b, alpha, (gl_cache if gl_cache is not None else torch.empty((0,), device=dev, dtype=torch.float32))
        x_out_b = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=bf16)
        z_all_b = torch.empty((n_gated, n_focus, n_edge, row_w), device=dev, dtype=bf16)
        u_final_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
        u_ping_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16) if n_gated > 1 else u_final_b
        u_pong_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16) if n_gated > 2 else u_final_b
        gl_buf_b = torch.empty((n_focus, n_edge, lg), device=dev, dtype=bf16) if n_gated > 0 else u_final_b
        act_buf_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
        rc = h["mix"].mixing_fwd_bf16(
            u0_b.data_ptr(), alpha.data_ptr(), w0_b.data_ptr(), w1_b.data_ptr(), gw_b.data_ptr(),
            x_out_b.data_ptr(), z_all_b.data_ptr(), u_final_b.data_ptr(),
            u_ping_b.data_ptr(), u_pong_b.data_ptr(), gl_buf_b.data_ptr(), act_buf_b.data_ptr(),
            ws_ptr, ws_bytes,
            n_gated, n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream,
        )
        assert rc == 0, f"mixing_fwd_bf16 rc={rc}"
        return x_out_b.to(torch.float32), z_all_b, u_final_b, alpha, torch.empty((0,), device=dev, dtype=torch.float32)

    x_out = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
    z_all = torch.empty((n_gated, n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    u_final = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    u_ping = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32) if n_gated > 1 else u_final
    u_pong = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32) if n_gated > 2 else u_final
    gl_buf = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32) if n_gated > 0 else u_final
    act_buf = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)

    rc = h["mix"].mixing_fwd_f32(
        u0.data_ptr(), alpha.data_ptr(), w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(),
        x_out.data_ptr(), z_all.data_ptr(), u_final.data_ptr(),
        u_ping.data_ptr(), u_pong.data_ptr(), gl_buf.data_ptr(), act_buf.data_ptr(),
        ws_ptr, ws_bytes,
        n_gated, n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream,
    )
    assert rc == 0, f"mixing_fwd_f32 rc={rc}"
    return x_out, z_all, u_final, alpha, torch.empty((0,), device=dev, dtype=torch.float32)


def sezm_so2_value_bwd(
    grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
    x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    keep_state, with_weights,
):
    return _sezm_so2_value_bwd_impl(
        grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
        w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
        x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
        lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
        keep_state, with_weights,
    )[:15]


def sezm_so2_value_bwd_opts(
    grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
    x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    keep_state, with_weights,
    compute_runs=True, compute_cb=True,
    cache_gl_in=None, cache_gsplit_in=None, cache_upstream_in=None,
    return_gl_cache=False,
):
    with torch.no_grad():
        return _sezm_so2_value_bwd_impl(
            grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
            w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
            x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
            lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
            keep_state, with_weights,
            compute_runs=compute_runs, compute_cb=compute_cb,
            cache_gl_in=cache_gl_in, cache_gsplit_in=cache_gsplit_in,
            cache_upstream_in=cache_upstream_in, return_gl_cache=return_gl_cache,
        )


def _sezm_so2_value_bwd_impl(
    grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
    x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    keep_state, with_weights,
    compute_runs=True, compute_cb=True,
    cache_gl_in=None, cache_gsplit_in=None, cache_upstream_in=None,
    return_gl_cache=False,
):
    assert x.dtype in (torch.float32, torch.bfloat16), f"Expected float32/bfloat16, got {x.dtype}"
    h = _abi.libs()
    dev = x.device
    stream = _abi.stream()
    ws_ptr, ws_bytes = _abi.get_ws(dev)

    x_f32 = x if x.dtype == torch.float32 else x.float()
    x_c = x_f32 if (x_f32.stride(2) == 1) else x_f32.contiguous()
    src_c = src.contiguous()
    so_c = src_order.contiguous()
    srp_c = src_rowptr.contiguous()
    runs_c = _fp32_contiguous(runs)
    kc_c = _fp32_contiguous(kc)
    cb_c = _fp32_contiguous(cb)
    w0_c = _fp32_contiguous(w0_all)
    w1_c = _fp32_contiguous(w1_all)
    gw_c = _fp32_contiguous(gw_all)
    gxl_c = _fp32_contiguous(grad_x_local)
    xl_c = _fp32_contiguous(x_local)
    z_c = _fp32_contiguous(z_all)
    uf_c = _fp32_contiguous(u_final)
    alpha_c = _fp32_contiguous(alpha)

    n_node = x_c.size(0)
    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    lg = lmax * cf
    n_gated = gw_c.size(0)
    dim = (lmax + 1) * (lmax + 1)
    has_norm = apply_alpha and (norm_scale is not None)

    use_split_mix_bwd = (
        _bf16_policy_enabled() and _HAS_TRITON and lmax in (2, 3) and n_focus == 1
        and cf in (32, 64) and not apply_alpha and n_gated > 0 and n_edge > 0
    )
    use_triton_rm_fwd_bf16 = (
        (not apply_alpha) and _bf16_policy_enabled() and _HAS_TRITON
        and lmax in (2, 3) and rank == 1 and n_focus == 1 and cf in (32, 64)
        and x_c.dtype == torch.float32 and runs_c.dtype == torch.float32
        and kc_c.dtype == torch.float32 and cb_c.dtype == torch.float32
    )
    if use_triton_rm_fwd_bf16:
        if use_split_mix_bwd:
            u0_b = None
        elif cf in (32, 64) and n_gated > 0 and n_edge > 0:
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            u0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            u0_s = u0_b.view(-1)[:n_edge * m0].view(n_edge, m0)
            u1_s = u0_b.view(-1)[n_edge * m0:].view(n_edge, m1)
            triton_rm.rm_fwd_r1_bf16(x_c, src_c, runs_c, kc_c, cb_c, u0_s, lmax, cf, u1_bf16=u1_s)
        else:
            u0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            triton_rm.rm_fwd_r1_bf16(x_c, src_c, runs_c, kc_c, cb_c, u0_b, lmax, cf)
    else:
        u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        rc = h["rm"].rm_fwd_f32(
            lmax, rank,
            x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _abi.ptr(cb_c), u0.data_ptr(),
            n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0, f"bwd rm_fwd_f32 rc={rc}"

    grad_alpha = torch.empty((n_edge if apply_alpha else 0, n_focus), device=dev, dtype=torch.float32)
    hz_c = _fp32_contiguous(h_z) if h_z is not None else None
    huf_c = _fp32_contiguous(h_uf) if h_uf is not None else None
    if _bf16_policy_enabled():
        bf16 = torch.bfloat16
        use_split_mix = (
            _HAS_TRITON and lmax in (2, 3) and n_focus == 1 and cf in (32, 64)
            and not apply_alpha and n_gated > 0 and n_edge > 0
        )
        z_b = z_c if z_c.dtype == bf16 else z_c.to(bf16)
        uf_b = uf_c if uf_c.dtype == bf16 else uf_c.to(bf16)
        w0_b, w1_b, gw_b = w0_c.to(bf16), w1_c.to(bf16), gw_c.to(bf16)
        if not use_triton_rm_fwd_bf16:
            u0_b = u0.to(bf16)
        grad_u0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
        grad_w0_b = torch.empty(w0_c.shape, device=dev, dtype=bf16) if with_weights else torch.empty((0,), device=dev, dtype=bf16)
        grad_w1_b = torch.empty(w1_c.shape, device=dev, dtype=bf16) if with_weights else torch.empty((0,), device=dev, dtype=bf16)
        grad_gw_b = torch.empty(gw_c.shape, device=dev, dtype=bf16) if with_weights else torch.empty((0,), device=dev, dtype=bf16)
        upstream_all = torch.empty((n_gated if keep_state else 0, n_focus, n_edge, row_w), device=dev, dtype=bf16)
        grad_z_all = torch.empty((n_gated if keep_state else min(n_gated, 1), n_focus, n_edge, row_w), device=dev, dtype=bf16)
        kept_gl = torch.empty((n_gated if keep_state else 0, n_focus, n_edge, lg), device=dev, dtype=bf16)
        if use_split_mix:
            from . import triton_mixing_split as _tms
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            z0 = z_b.view(-1)[:n_gated * n_edge * m0].view(n_gated, n_edge, m0)
            z1 = z_b.view(-1)[n_gated * n_edge * m0:].view(n_gated, n_edge, m1)
            uf0 = uf_b.view(-1)[:n_edge * m0].view(n_edge, m0)
            uf1 = uf_b.view(-1)[n_edge * m0:].view(n_edge, m1)
            gu0_s = grad_u0_b.view(-1)[:n_edge * m0].view(n_edge, m0)
            gu1_s = grad_u0_b.view(-1)[n_edge * m0:].view(n_edge, m1)
            up0 = upstream_all.view(-1)[:(n_gated if keep_state else 0) * n_edge * m0].view(n_gated if keep_state else 0, n_edge, m0)
            up1 = upstream_all.view(-1)[(n_gated if keep_state else 0) * n_edge * m0:].view(n_gated if keep_state else 0, n_edge, m1)
            gz_n = n_gated if keep_state else min(n_gated, 1)
            gz0 = grad_z_all.view(-1)[:gz_n * n_edge * m0].view(gz_n, n_edge, m0)
            gz1 = grad_z_all.view(-1)[gz_n * n_edge * m0:].view(gz_n, n_edge, m1)
            gxl_b = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=bf16) if keep_state else gxl_c
            gl_out_buf = kept_gl.view(n_gated, n_edge, lg) if keep_state else (torch.empty((n_gated, n_edge, lg), device=dev, dtype=bf16) if return_gl_cache else None)
            g_top0_in = None
            g_top1_in = None
            if cache_upstream_in is not None and cache_upstream_in.numel() == n_gated * n_edge * row_w:
                cu_b = cache_upstream_in if cache_upstream_in.dtype == bf16 else cache_upstream_in.to(bf16)
                g_top0_in = cu_b.view(-1)[:n_gated * n_edge * m0].view(n_gated, n_edge, m0)[n_gated - 1]
                g_top1_in = cu_b.view(-1)[n_gated * n_edge * m0:].view(n_gated, n_edge, m1)[n_gated - 1]
            gl_in_arg = (cache_gl_in if cache_gl_in.dtype == bf16 else cache_gl_in.to(bf16)).view(n_gated, n_edge, lg) if (cache_gl_in is not None and cache_gl_in.numel() == n_gated * n_edge * lg) else None
            g_spl_in_arg = (cache_gsplit_in if cache_gsplit_in.dtype == bf16 else cache_gsplit_in.to(bf16)) if (cache_gsplit_in is not None and cache_gsplit_in.numel() == n_edge * row_w) else None
            _tms.mixing_bwd_h_bf16_split(
                gxl_c.view(n_edge, row_w), uf0, uf1,
                w0_b.view(n_gated + 1, m0, m0), w1_b.view(n_gated + 1, m1, m1),
                None, gw_b.view(n_gated, cf, lg), z0, z1,
                gu0_s, gu1_s, None,
                grad_w0_b.view(n_gated + 1, m0, m0) if with_weights else grad_w0_b,
                grad_w1_b.view(n_gated + 1, m1, m1) if with_weights else grad_w1_b,
                grad_gw_b.view(n_gated, cf, lg) if with_weights else grad_gw_b,
                up0, up1, gz0, gz1, None,
                lmax, cf, n_gated, with_weights, keep_state,
                g_split_out=gxl_b if keep_state else None,
                gl_in=gl_in_arg, gl_out=gl_out_buf, g_split_in=g_spl_in_arg,
                g_top0_in=g_top0_in, g_top1_in=g_top1_in,
            )
        else:
            gxl_b = gxl_c.to(bf16)
            xl_b = xl_c.to(bf16) if apply_alpha else gxl_b
            g_focus_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
            u_pong_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16) if n_gated > 1 else g_focus_b
            gl_scr_b = torch.empty((n_focus, n_edge, lg), device=dev, dtype=bf16) if (not keep_state and n_gated > 0) else g_focus_b
            glog_scr_b = torch.empty((n_focus, n_edge, lg), device=dev, dtype=bf16) if (keep_state and n_gated > 0) else g_focus_b
            hz_b = (hz_c if hz_c.dtype == bf16 else hz_c.to(bf16)) if hz_c is not None else None
            huf_b = (huf_c if huf_c.dtype == bf16 else huf_c.to(bf16)) if huf_c is not None else None
            rc = h["mix"].mixing_bwd_h_bf16(
                gxl_b.data_ptr(), xl_b.data_ptr(), z_b.data_ptr(), uf_b.data_ptr(), alpha_c.data_ptr(),
                w0_b.data_ptr(), w1_b.data_ptr(), gw_b.data_ptr(), u0_b.data_ptr(),
                grad_u0_b.data_ptr(), grad_alpha.data_ptr(),
                _abi.ptr(grad_w0_b), _abi.ptr(grad_w1_b), _abi.ptr(grad_gw_b),
                _abi.ptr(upstream_all), _abi.ptr(grad_z_all), _abi.ptr(kept_gl),
                g_focus_b.data_ptr(), u_pong_b.data_ptr(), gl_scr_b.data_ptr(), glog_scr_b.data_ptr(),
                ws_ptr, ws_bytes,
                n_gated, n_focus, n_edge, lmax, cf,
                1 if apply_alpha else 0, 1 if with_weights else 0, 1 if keep_state else 0, stream,
                _abi.ptr(hz_b), _abi.ptr(huf_b),
            )
            assert rc == 0, f"mixing_bwd_h_bf16 rc={rc}"
        use_triton_rm_bwd = (
            _HAS_TRITON and lmax in (2, 3) and rank == 1 and n_focus == 1 and cf in (32, 64)
            and x_c.dtype == torch.float32 and runs_c.dtype == torch.float32
            and kc_c.dtype == torch.float32 and cb_c.dtype == torch.float32
        )
        grad_u0 = (
            grad_u0_b if (keep_state and not apply_alpha and use_triton_rm_bwd)
            else (grad_u0_b.to(torch.float32) if (keep_state or not use_triton_rm_bwd) else None)
        )
        grad_w0 = grad_w0_b.to(torch.float32) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
        grad_w1 = grad_w1_b.to(torch.float32) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
        grad_gw = grad_gw_b.to(torch.float32) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        use_triton_rm_bwd = False
        grad_u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        grad_w0 = torch.empty_like(w0_c) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
        grad_w1 = torch.empty_like(w1_c) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
        grad_gw = torch.empty_like(gw_c) if with_weights else torch.empty((0,), device=dev, dtype=torch.float32)
        upstream_all = torch.empty((n_gated if keep_state else 0, n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        grad_z_all = torch.empty((n_gated if keep_state else min(n_gated, 1), n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        kept_gl = torch.empty((n_gated if keep_state else 0, n_focus, n_edge, lg), device=dev, dtype=torch.float32)

        g_focus = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        u_pong = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32) if n_gated > 1 else g_focus
        gl_scr = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32) if (not keep_state and n_gated > 0) else g_focus
        glog_scr = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32) if (keep_state and n_gated > 0) else g_focus

        gxl_f32 = gxl_c if gxl_c.dtype == torch.float32 else gxl_c.float().contiguous()
        xl_f32 = xl_c if xl_c.dtype == torch.float32 else xl_c.float().contiguous()
        rc = h["mix"].mixing_bwd_h_f32(
            gxl_f32.data_ptr(), xl_f32.data_ptr(), z_c.data_ptr(), uf_c.data_ptr(), alpha_c.data_ptr(),
            w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(), u0.data_ptr(),
            grad_u0.data_ptr(), grad_alpha.data_ptr(),
            _abi.ptr(grad_w0), _abi.ptr(grad_w1), _abi.ptr(grad_gw),
            _abi.ptr(upstream_all), _abi.ptr(grad_z_all), _abi.ptr(kept_gl),
            g_focus.data_ptr(), u_pong.data_ptr(), gl_scr.data_ptr(), glog_scr.data_ptr(),
            ws_ptr, ws_bytes,
            n_gated, n_focus, n_edge, lmax, cf,
            1 if apply_alpha else 0, 1 if with_weights else 0, 1 if keep_state else 0, stream,
            _abi.ptr(hz_c), _abi.ptr(huf_c),
        )
        assert rc == 0, f"mixing_bwd_f32 rc={rc}"

    grad_w_fc = torch.zeros_like(w_fc) if (with_weights and w_fc is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    grad_bias = torch.zeros_like(fc_bias) if (with_weights and fc_bias is not None) else torch.empty((0,), device=dev, dtype=torch.float32)
    grad_scale = torch.empty((0,), device=dev, dtype=torch.float32)
    if apply_alpha:
        w_fc_c = _fp32_contiguous(w_fc)
        ns_c = _fp32_contiguous(norm_scale) if has_norm else None
        ha_c = _fp32_contiguous(h_alpha) if h_alpha is not None else None
        grad_logit = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float64) if with_weights else None
        rc = h["comp"].competition_bwd_f32_launch(
            grad_u0.data_ptr(), u0.data_ptr(), w_fc_c.data_ptr(), _abi.ptr(ns_c),
            alpha_c.data_ptr(), grad_alpha.data_ptr(), _abi.ptr(ha_c), _abi.ptr(grad_logit),
            n_edge, n_focus, cf, row_w,
            1.0 / softmax_tau, label_smoothing, norm_eps, stream,
        )
        assert rc == 0, f"competition_bwd rc={rc}"
        if with_weights:
            if _HAS_TRITON:
                acc = torch.zeros((n_focus, cf), device=dev, dtype=torch.float32)
                has_bias = fc_bias is not None
                gbias_f32 = (
                    torch.zeros((n_focus,), device=dev, dtype=torch.float32)
                    if has_bias
                    else acc
                )
                BLOCK_E = 128
                BLOCK_C = max(16, triton.next_power_of_2(cf))
                grid = (triton.cdiv(n_edge, BLOCK_E), n_focus)
                _fused_comp_weight_grad_kernel[grid](
                    u0,
                    grad_logit,
                    acc,
                    gbias_f32,
                    n_edge,
                    n_focus,
                    cf,
                    row_w,
                    u0.stride(0),
                    norm_eps,
                    HAS_NORM=has_norm,
                    HAS_BIAS=has_bias,
                    BLOCK_E=BLOCK_E,
                    BLOCK_C=BLOCK_C,
                    num_warps=4,
                )
                if has_norm:
                    grad_w_fc = (acc * ns_c).t().contiguous()
                    grad_scale = (acc * w_fc_c.t()).contiguous()
                else:
                    grad_w_fc = acc.t().contiguous()
                if has_bias:
                    grad_bias = (
                        gbias_f32
                        if fc_bias.dtype == torch.float32
                        else gbias_f32.to(fc_bias.dtype)
                    )
            else:
                gl32 = grad_logit.to(torch.float32)
                gate_row = u0[:, :, :cf]
                if has_norm:
                    r = torch.rsqrt(gate_row.square().mean(dim=-1, keepdim=True) + norm_eps)
                    gn = gate_row * r
                    acc = torch.bmm(gl32.t().unsqueeze(1), gn).squeeze(1)
                    grad_w_fc = (acc * ns_c).t().contiguous()
                    grad_scale = (acc * w_fc_c.t()).contiguous()
                else:
                    acc = torch.bmm(gl32.t().unsqueeze(1), gate_row).squeeze(1)
                    grad_w_fc = acc.t().contiguous()
                if fc_bias is not None:
                    grad_bias = gl32.sum(dim=0).to(fc_bias.dtype).contiguous()

    gxe = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
    grad_runs = torch.empty_like(runs_c)
    grad_kc = torch.empty_like(kc_c)
    pcb = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
    if use_triton_rm_bwd:
        if _bf16_policy_enabled() and use_split_mix:
            triton_rm.rm_bwd_r1(
                gu0_s, x_c, src_c, runs_c, kc_c, cb_c,
                gxe, grad_runs, grad_kc, pcb, lmax, cf, gu1=gu1_s, compute_gw=compute_runs,
            )
        else:
            triton_rm.rm_bwd_r1(
                grad_u0_b, x_c, src_c, runs_c, kc_c, cb_c,
                gxe, grad_runs, grad_kc, pcb, lmax, cf, compute_gw=compute_runs,
            )
    else:
        rc = h["rm"].rm_bwd_f32(
            lmax, rank,
            _fp32_contiguous(grad_u0).data_ptr(), x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _abi.ptr(cb_c),
            gxe.data_ptr(), grad_runs.data_ptr(), grad_kc.data_ptr(), _abi.ptr(pcb),
            n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0, f"rm_bwd_f32 rc={rc}"
    grad_x = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
    _segment_sum(gxe, so_c, srp_c, grad_x, n_node, dim * c_wide, h, stream)
    if rank > 0 and compute_cb:
        if _HAS_TRITON and rank == 1 and c_wide in (32, 64) and n_edge > 0:
            grad_cb = triton_rm.sum_e_cw(pcb, cb_c.shape, c_wide)
        else:
            grad_cb = pcb.sum(dim=0).reshape(cb_c.shape)
    else:
        grad_cb = torch.empty((0,), device=dev, dtype=torch.float32)

    kept_grad_u0 = grad_u0 if keep_state else torch.empty((0,), device=dev, dtype=torch.float32)
    if _bf16_policy_enabled() and keep_state and not apply_alpha:
        kept_grad_alpha_mix = gxl_b
    else:
        kept_grad_alpha_mix = grad_alpha if (keep_state and apply_alpha) else torch.empty((0,), device=dev, dtype=torch.float32)
    if not keep_state:
        upstream_all = torch.empty((0,), device=dev, dtype=torch.float32)
        kept_gl = torch.empty((0,), device=dev, dtype=torch.float32)
    if x.dtype != grad_x.dtype:
        grad_x = grad_x.to(x.dtype)
    grad_runs = grad_runs.to(runs.dtype) if grad_runs.numel() else grad_runs
    grad_kc = grad_kc.to(kc.dtype) if grad_kc.numel() else grad_kc
    grad_cb = grad_cb.to(cb.dtype) if grad_cb.numel() else grad_cb
    grad_w_fc = grad_w_fc.to(w_fc.dtype) if w_fc is not None and grad_w_fc.numel() else grad_w_fc
    grad_bias = grad_bias.to(fc_bias.dtype) if fc_bias is not None and grad_bias.numel() else grad_bias
    grad_scale = grad_scale.to(norm_scale.dtype) if has_norm and grad_scale.numel() else grad_scale
    grad_w0 = grad_w0.to(w0_all.dtype) if grad_w0.numel() else grad_w0
    grad_w1 = grad_w1.to(w1_all.dtype) if grad_w1.numel() else grad_w1
    grad_gw = grad_gw.to(gw_all.dtype) if grad_gw.numel() else grad_gw
    gl_cache_out = (kept_gl.view(n_gated, n_edge, lg) if keep_state else gl_out_buf) if (_bf16_policy_enabled() and use_split_mix and return_gl_cache) else torch.empty((0,), device=dev, dtype=torch.float32)
    return (
        grad_x, grad_runs, grad_kc, grad_cb,
        grad_w_fc, grad_bias,
        grad_w0, grad_w1, grad_gw,
        kept_grad_u0, upstream_all, grad_z_all if keep_state else torch.empty((0,), device=dev, dtype=torch.float32),
        kept_gl, kept_grad_alpha_mix, grad_scale, gl_cache_out,
    )


def sezm_so2_value_bwd2(
    h_gx, h_gruns, h_gkc, grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all, x_local, z_all, u_final, alpha,
    kept_grad_u0, kept_upstream, kept_grad_z, kept_gate_logit, kept_grad_alpha_mix,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    compute_runs=True,
):
    assert x.dtype in (torch.float32, torch.bfloat16), f"Expected float32/bfloat16, got {x.dtype}"
    h = _abi.libs()
    dev = x.device
    stream = _abi.stream()
    ws_ptr, ws_bytes = _abi.get_ws(dev)

    x_f32 = x if x.dtype == torch.float32 else x.float()
    hgx_f32 = h_gx if h_gx.dtype == torch.float32 else h_gx.float()
    x_c = x_f32 if (x_f32.stride(2) == 1) else x_f32.contiguous()
    hgx_c = hgx_f32 if (hgx_f32.stride(2) == 1) else hgx_f32.contiguous()
    src_c = src.contiguous()
    so_c = src_order.contiguous()
    srp_c = src_rowptr.contiguous()
    runs_c = _fp32_contiguous(runs)
    kc_c = _fp32_contiguous(kc)
    cb_c = _fp32_contiguous(cb)
    hgr_c = _fp32_contiguous(h_gruns)
    hgk_c = _fp32_contiguous(h_gkc)
    w0_c = _fp32_contiguous(w0_all)
    w1_c = _fp32_contiguous(w1_all)
    gw_c = _fp32_contiguous(gw_all)
    gxl_c = _fp32_contiguous(grad_x_local)
    xl_c = _fp32_contiguous(x_local)
    z_c = _fp32_contiguous(z_all)
    uf_c = _fp32_contiguous(u_final)
    alpha_c = _fp32_contiguous(alpha)

    n_node = x_c.size(0)
    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    dim = (lmax + 1) * (lmax + 1)
    has_norm = apply_alpha and (norm_scale is not None)
    kept = _has_state(kept_grad_u0, kept_upstream, kept_grad_z, kept_gate_logit)

    use_triton_rm_fwd_h_bf16 = (
        kept and (not apply_alpha) and _bf16_policy_enabled() and _HAS_TRITON
        and lmax in (2, 3) and rank == 1 and n_focus == 1 and cf in (32, 64)
        and x_c.dtype == torch.float32 and hgx_c.dtype == torch.float32
        and runs_c.dtype == torch.float32 and kc_c.dtype == torch.float32 and cb_c.dtype == torch.float32
        and (hgr_c is None or hgr_c.dtype == torch.float32)
        and (hgk_c is None or hgk_c.dtype == torch.float32)
    )
    if use_triton_rm_fwd_h_bf16:
        u0 = None
        h_gu0 = None
        if cf in (32, 64) and gw_c.size(0) > 0 and n_edge > 0:
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            hgu0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            hu0_s = hgu0_b.view(-1)[:n_edge * m0].view(n_edge, m0)
            hu1_s = hgu0_b.view(-1)[n_edge * m0:].view(n_edge, m1)
            triton_rm.rm_fwd_h_r1_bf16(x_c, hgx_c, src_c, runs_c, hgr_c, kc_c, hgk_c, cb_c, hu0_s, lmax, cf, hu1_bf16=hu1_s)
        else:
            hgu0_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.bfloat16)
            triton_rm.rm_fwd_h_r1_bf16(x_c, hgx_c, src_c, runs_c, hgr_c, kc_c, hgk_c, cb_c, hgu0_b, lmax, cf)
    else:
        u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        h_gu0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        rc = h["rm"].rm_fwd_pair_f32(
            lmax, rank,
            x_c.data_ptr(), hgx_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), _abi.ptr(hgr_c),
            kc_c.data_ptr(), _abi.ptr(hgk_c), _abi.ptr(cb_c), u0.data_ptr(), h_gu0.data_ptr(),
            n_edge, x_c.stride(0), x_c.stride(1), hgx_c.stride(0), hgx_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0, f"rm_fwd_pair_f32 rc={rc}"

    if not kept:
        bwd_res = sezm_so2_value_bwd(
            gxl_c, x_c, src_c, so_c, srp_c, runs_c, kc_c, cb_c,
            w_fc, fc_bias, norm_scale, w0_c, w1_c, gw_c,
            xl_c, z_c, uf_c, alpha_c, None, None, None,
            lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
            True, False,
        )
        kept_upstream = bwd_res[10]
        kept_grad_z = bwd_res[11]
        kept_gate_logit = bwd_res[12]
        grad_u0_use = bwd_res[9]
        if not _has_state(kept_grad_alpha_mix):
            kept_grad_alpha_mix = bwd_res[13]
    else:
        kept_upstream = kept_upstream.contiguous()
        kept_grad_z = kept_grad_z.contiguous()
        kept_gate_logit = kept_gate_logit.contiguous()
        grad_u0_use = kept_grad_u0.contiguous()

    gwfc2 = torch.zeros_like(w_fc) if w_fc is not None else torch.empty((0,), device=dev, dtype=torch.float32)
    gbias2 = torch.zeros_like(fc_bias) if fc_bias is not None else torch.empty((0,), device=dev, dtype=torch.float32)
    gscale2 = torch.empty((0,), device=dev, dtype=torch.float32)
    ggxl_scale = None
    galpha_head = None
    gu0_full = None
    if apply_alpha:
        ga_mix_c = (
            _fp32_contiguous(kept_grad_alpha_mix)
            if _has_state(kept_grad_alpha_mix)
            else ((gxl_c * xl_c).sum(dim=-1, dtype=torch.float32) / alpha_c).contiguous()
        )
        w_fc_c = _fp32_contiguous(w_fc)
        ns_c = _fp32_contiguous(norm_scale) if has_norm else None
        gwfc2 = torch.zeros_like(w_fc_c)
        if has_norm:
            gscale2 = torch.zeros_like(ns_c)
            gu0_full = torch.zeros((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        if fc_bias is not None:
            gbias2 = torch.zeros_like(fc_bias)
        ggxl_scale = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        galpha_head = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        rc = h["comp"].competition_bwd2_f32_launch(
            u0.data_ptr(), h_gu0.data_ptr(), w_fc_c.data_ptr(), _abi.ptr(ns_c),
            alpha_c.data_ptr(), ga_mix_c.data_ptr(),
            ggxl_scale.data_ptr(), galpha_head.data_ptr(),
            gwfc2.data_ptr(), _abi.ptr(gscale2) if has_norm else 0,
            _abi.ptr(gu0_full), _fp32_contiguous(grad_u0_use).data_ptr() if not kept else 0,
            n_edge, n_focus, cf, row_w, 1.0 / softmax_tau, label_smoothing, norm_eps, stream,
        )
        assert rc == 0, f"competition_bwd2_f32_launch rc={rc}"

    galpha2 = (
        torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        if apply_alpha
        else torch.empty((0, alpha_c.shape[1]), device=dev, dtype=torch.float32)
    )
    lg = lmax * cf
    if _bf16_policy_enabled():
        bf16 = torch.bfloat16
        use_split_mix = (
            _HAS_TRITON and lmax in (2, 3) and n_focus == 1 and cf in (32, 64)
            and not apply_alpha and gw_c.size(0) > 0 and n_edge > 0
        )
        z_b = z_c if z_c.dtype == bf16 else z_c.to(bf16)
        w0_b, w1_b, gw_b = w0_c.to(bf16), w1_c.to(bf16), gw_c.to(bf16)
        if not use_triton_rm_fwd_h_bf16:
            hgu0_b = h_gu0.to(bf16)
        up_b = kept_upstream if kept_upstream.dtype == bf16 else kept_upstream.to(bf16)
        gz_b = kept_grad_z if kept_grad_z.dtype == bf16 else kept_grad_z.to(bf16)
        gl_b = kept_gate_logit if kept_gate_logit.dtype == bf16 else kept_gate_logit.to(bf16)
        gz2_b = torch.empty(z_c.shape, device=dev, dtype=bf16)
        gw02_b = torch.empty(w0_c.shape, device=dev, dtype=bf16)
        gw12_b = torch.empty(w1_c.shape, device=dev, dtype=bf16)
        ggw2_b = torch.empty(gw_c.shape, device=dev, dtype=bf16)
        if use_split_mix:
            from . import triton_mixing_split as _tms
            n_g = gw_c.size(0)
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            if not use_triton_rm_fwd_h_bf16:
                hu0_s = torch.empty((n_edge, m0), device=dev, dtype=bf16)
                hu1_s = torch.empty((n_edge, m1), device=dev, dtype=bf16)
                _tms.split_bf16(hgu0_b, hu0_s, hu1_s, lmax, cf)
            z0 = z_b.view(-1)[:n_g * n_edge * m0].view(n_g, n_edge, m0)
            z1 = z_b.view(-1)[n_g * n_edge * m0:].view(n_g, n_edge, m1)
            up0 = up_b.view(-1)[:n_g * n_edge * m0].view(n_g, n_edge, m0)
            up1 = up_b.view(-1)[n_g * n_edge * m0:].view(n_g, n_edge, m1)
            gz0 = gz_b.view(-1)[:n_g * n_edge * m0].view(n_g, n_edge, m0)
            gz1 = gz_b.view(-1)[n_g * n_edge * m0:].view(n_g, n_edge, m1)
            gz2_0 = gz2_b.view(-1)[:n_g * n_edge * m0].view(n_g, n_edge, m0)
            gz2_1 = gz2_b.view(-1)[n_g * n_edge * m0:].view(n_g, n_edge, m1)
            ggo = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
            g_split_in = (
                kept_grad_alpha_mix
                if (kept and kept_grad_alpha_mix is not None and kept_grad_alpha_mix.dtype == bf16 and kept_grad_alpha_mix.shape == gxl_c.shape)
                else None
            )
            _tms.mixing_bwd2_bf16_split(
                hu0_s, hu1_s, gxl_c.view(n_edge, row_w),
                w0_b.view(n_g + 1, m0, m0), w1_b.view(n_g + 1, m1, m1), gw_b.view(n_g, cf, lg),
                z0, z1, gl_b.view(n_g, n_edge, lg), up0, up1, gz0, gz1,
                ggo.view(n_edge, row_w), gz2_0, gz2_1,
                gw02_b.view(n_g + 1, m0, m0), gw12_b.view(n_g + 1, m1, m1), ggw2_b.view(n_g, cf, lg),
                lmax, cf, n_g,
                g_split_in=g_split_in,
            )
            gz2 = gz2_b if z_c.dtype == bf16 else gz2_b.to(z_c.dtype)
            gw02 = gw02_b.to(torch.float32)
            gw12 = gw12_b.to(torch.float32)
            ggw2 = ggw2_b.to(torch.float32)
            gxl2 = torch.empty((0,), device=dev, dtype=torch.float32)
        else:
            if (
                kept and not apply_alpha and kept_grad_alpha_mix is not None
                and kept_grad_alpha_mix.dtype == bf16 and kept_grad_alpha_mix.shape == gxl_c.shape
            ):
                gxl_b = kept_grad_alpha_mix.contiguous()
            else:
                gxl_b = gxl_c.to(bf16)
            xl_b = xl_c.to(bf16) if apply_alpha else gxl_b
            ggxl_b = ggxl_scale.to(bf16) if ggxl_scale is not None else None
            ggo_b = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=bf16)
            gxl2_b = torch.empty(xl_c.shape, device=dev, dtype=bf16) if apply_alpha else torch.empty((0,), device=dev, dtype=bf16)
            hgz_b = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=bf16)
            hq_eff_b = torch.empty((n_focus, n_edge, lg), device=dev, dtype=bf16)
            dq_b = torch.empty((n_focus, n_edge, lg), device=dev, dtype=bf16)
            rc = h["mix"].mixing_bwd2_bf16(
                gxl_b.data_ptr(), xl_b.data_ptr(), z_b.data_ptr(), alpha_c.data_ptr(),
                w0_b.data_ptr(), w1_b.data_ptr(), gw_b.data_ptr(),
                hgu0_b.data_ptr(), _abi.ptr(up_b), _abi.ptr(gz_b), _abi.ptr(gl_b),
                _abi.ptr(ggxl_b),
                ggo_b.data_ptr(), gz2_b.data_ptr(), galpha2.data_ptr(),
                gw02_b.data_ptr(), gw12_b.data_ptr(), ggw2_b.data_ptr(), _abi.ptr(gxl2_b),
                hgz_b.data_ptr(), hq_eff_b.data_ptr(), dq_b.data_ptr(),
                ws_ptr, ws_bytes,
                gw_c.size(0), n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream,
            )
            assert rc == 0, f"mixing_bwd2_bf16 rc={rc}"
            ggo = ggo_b.to(torch.float32)
            gz2 = gz2_b if z_c.dtype == bf16 else gz2_b.to(z_c.dtype)
            gw02 = gw02_b.to(torch.float32)
            gw12 = gw12_b.to(torch.float32)
            ggw2 = ggw2_b.to(torch.float32)
            gxl2 = gxl2_b.to(torch.float32) if apply_alpha else torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        ggo = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
        gz2 = torch.empty_like(z_c)
        gw02 = torch.empty_like(w0_c)
        gw12 = torch.empty_like(w1_c)
        ggw2 = torch.empty_like(gw_c)
        gxl2 = torch.empty_like(xl_c) if apply_alpha else torch.empty((0,), device=dev, dtype=torch.float32)

        hgz = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        hq_eff = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32)
        dq = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32)

        gxl_f32 = gxl_c if gxl_c.dtype == torch.float32 else gxl_c.float().contiguous()
        xl_f32 = xl_c if xl_c.dtype == torch.float32 else xl_c.float().contiguous()
        rc = h["mix"].mixing_bwd2_f32(
            gxl_f32.data_ptr(), xl_f32.data_ptr(), z_c.data_ptr(), alpha_c.data_ptr(),
            w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(),
            h_gu0.data_ptr(), _abi.ptr(kept_upstream), _abi.ptr(kept_grad_z), _abi.ptr(kept_gate_logit),
            _abi.ptr(ggxl_scale),
            ggo.data_ptr(), gz2.data_ptr(), galpha2.data_ptr(),
            gw02.data_ptr(), gw12.data_ptr(), ggw2.data_ptr(), _abi.ptr(gxl2),
            hgz.data_ptr(), hq_eff.data_ptr(), dq.data_ptr(),
            ws_ptr, ws_bytes,
            gw_c.size(0), n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream,
        )
        assert rc == 0, f"mixing_bwd2_f32 rc={rc}"

    if apply_alpha:
        galpha2.add_(galpha_head)

    gxe2 = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
    use_triton_rm_bwd2 = (
        _HAS_TRITON and lmax in (2, 3) and rank == 1 and n_focus == 1 and cf in (32, 64) and n_edge > 0
        and grad_u0_use.dtype in (torch.float32, torch.bfloat16) and x_c.dtype == torch.float32 and hgx_c.dtype == torch.float32
        and runs_c.dtype == torch.float32 and kc_c.dtype == torch.float32 and cb_c.dtype == torch.float32
        and (hgr_c is None or hgr_c.dtype == torch.float32)
        and (hgk_c is None or hgk_c.dtype == torch.float32)
    )
    need_runs2 = compute_runs or (not use_triton_rm_bwd2) or (gu0_full is not None and gu0_full.numel() > 0)
    gruns2 = torch.empty_like(runs_c) if need_runs2 else torch.empty((0,), device=dev, dtype=torch.float32)
    gkc2 = torch.empty_like(kc_c)
    pcb2 = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
    if use_triton_rm_bwd2:
        if _bf16_policy_enabled() and use_split_mix:
            m0 = (lmax + 1) * cf
            m1 = 2 * lmax * cf
            gu0_u_s = grad_u0_use.view(-1)[:n_edge * m0].view(n_edge, m0)
            gu1_u_s = grad_u0_use.view(-1)[n_edge * m0:].view(n_edge, m1)
            triton_rm.rm_bwd2_r1(
                gu0_u_s, x_c, hgx_c, src_c, runs_c, hgr_c, kc_c, hgk_c, cb_c,
                gxe2, gruns2, gkc2, pcb2, lmax=lmax, cf=cf, gu1=gu1_u_s, compute_gw=need_runs2,
            )
        else:
            triton_rm.rm_bwd2_r1(
                grad_u0_use, x_c, hgx_c, src_c, runs_c, hgr_c, kc_c, hgk_c, cb_c,
                gxe2, gruns2, gkc2, pcb2, lmax=lmax, cf=cf, compute_gw=need_runs2,
            )
    else:
        rc = h["rm"].rm_bwd2_f32(
            lmax, rank,
            _fp32_contiguous(grad_u0_use).data_ptr(), x_c.data_ptr(), hgx_c.data_ptr(), src_c.data_ptr(),
            runs_c.data_ptr(), _abi.ptr(hgr_c), kc_c.data_ptr(), _abi.ptr(hgk_c), _abi.ptr(cb_c),
            gxe2.data_ptr(), gruns2.data_ptr(), gkc2.data_ptr(), _abi.ptr(pcb2),
            n_edge, x_c.stride(0), x_c.stride(1), hgx_c.stride(0), hgx_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0, f"rm_bwd2_f32 rc={rc}"
    pcb_h = None
    use_o0_triton = (
        gu0_full is not None
        and gu0_full.numel() > 0
        and _HAS_TRITON
        and rank == 1
    )
    if use_o0_triton:
        pcb_h = torch.empty((n_edge, c_wide), device=dev, dtype=torch.float32)
        BLOCK_E = 16
        BLOCK_C = max(16, triton.next_power_of_2(c_wide))
        _rm_bwd_o0_r1_noatom_kernel[(triton.cdiv(n_edge, BLOCK_E),)](
            gu0_full,
            x_c,
            src_c,
            runs_c,
            kc_c,
            cb_c,
            gxe2,
            gruns2,
            gkc2,
            pcb_h,
            n_edge,
            x_c.stride(0),
            x_c.stride(1),
            cf,
            c_wide,
            row_w,
            runs_c.size(1),
            kc_c.size(1),
            L=lmax,
            BLOCK_E=BLOCK_E,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
    gx2 = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
    _segment_sum(gxe2, so_c, srp_c, gx2, n_node, dim * c_wide, h, stream)
    if rank > 0:
        if _HAS_TRITON and rank == 1 and c_wide in (32, 64) and n_edge > 0:
            gcb2 = triton_rm.sum_e_cw(pcb2, cb_c.shape, c_wide)
        else:
            gcb2 = pcb2.sum(dim=0).reshape(cb_c.shape)
    else:
        gcb2 = torch.empty((0,), device=dev, dtype=torch.float32)
    if pcb_h is not None:
        gcb2.add_(pcb_h.sum(dim=0).reshape(cb_c.shape))

    if gu0_full is not None and gu0_full.numel() > 0 and not use_o0_triton:
        gxe_h = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
        gr_h = torch.empty_like(runs_c)
        gk_h = torch.empty_like(kc_c)
        pcb_h = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
        rc = h["rm"].rm_bwd_f32(
            lmax, rank,
            gu0_full.data_ptr(), x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _abi.ptr(cb_c),
            gxe_h.data_ptr(), gr_h.data_ptr(), gk_h.data_ptr(), _abi.ptr(pcb_h),
            n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream,
        )
        assert rc == 0
        gx_h = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
        _segment_sum(gxe_h, so_c, srp_c, gx_h, n_node, dim * c_wide, h, stream)
        gx2.add_(gx_h)
        gruns2.add_(gr_h)
        gkc2.add_(gk_h)
        if rank > 0:
            gcb2.add_(pcb_h.sum(dim=0))

    if x.dtype != gx2.dtype:
        gx2 = gx2.to(x.dtype)
    gruns2 = gruns2.to(runs.dtype) if gruns2.numel() else gruns2
    if kc.dtype != gkc2.dtype:
        gkc2 = gkc2.to(kc.dtype)
    gcb2 = gcb2.to(cb.dtype) if gcb2.numel() else gcb2
    gxl2 = gxl2.to(x_local.dtype) if gxl2.numel() else gxl2
    galpha2 = galpha2.to(alpha.dtype) if galpha2.numel() else galpha2
    gz2 = gz2.to(z_all.dtype) if gz2.numel() else gz2
    gwfc2 = gwfc2.to(w_fc.dtype) if w_fc is not None and gwfc2.numel() else gwfc2
    gbias2 = gbias2.to(fc_bias.dtype) if fc_bias is not None and gbias2.numel() else gbias2
    gscale2 = gscale2.to(norm_scale.dtype) if has_norm and gscale2.numel() else gscale2
    gw02 = gw02.to(w0_all.dtype) if gw02.numel() else gw02
    gw12 = gw12.to(w1_all.dtype) if gw12.numel() else gw12
    ggw2 = ggw2.to(gw_all.dtype) if ggw2.numel() else ggw2
    if grad_x_local.dtype != ggo.dtype:
        ggo = ggo.to(grad_x_local.dtype)
    guf2 = torch.empty((0,), device=dev, dtype=torch.float32)
    return (
        ggo, gx2, gruns2, gkc2, gcb2,
        gwfc2, gbias2, gscale2,
        gw02, gw12, ggw2, gxl2, galpha2, gz2, guf2,
    )


IMPLS = {
    "sezm_so2_value_fwd": sezm_so2_value_fwd,
    "sezm_so2_value_fwd_opts": sezm_so2_value_fwd_opts,
    "sezm_so2_value_bwd": sezm_so2_value_bwd,
    "sezm_so2_value_bwd_opts": sezm_so2_value_bwd_opts,
    "sezm_so2_value_bwd2": sezm_so2_value_bwd2,
    "sezm_so2_value_bwd2_opts": sezm_so2_value_bwd2,
}
