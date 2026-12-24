import ctypes
import os
import torch

_LIB_DIR = os.environ.get("DP_SEZM_LIB_DIR", os.path.dirname(os.path.abspath(__file__)))
_SEZM_LIBS_AVAILABLE = False
_lib_rm = _lib_mix = _lib_comp = _lib_ss = _lib_fa = _lib_gp = _lib_zs = _lib_norm = None


def sezm_available() -> bool:
    return _SEZM_LIBS_AVAILABLE


def _init_libs():
    global _SEZM_LIBS_AVAILABLE, _lib_rm, _lib_mix, _lib_comp, _lib_ss, _lib_fa, _lib_gp, _lib_zs, _lib_norm
    try:
        _lib_rm = ctypes.CDLL(f"{_LIB_DIR}/libsezm_rotate_mix.so")
        _lib_mix = ctypes.CDLL(f"{_LIB_DIR}/libsezm_mixing.so")
        _lib_comp = ctypes.CDLL(f"{_LIB_DIR}/libsezm_competition.so")
        _lib_ss = ctypes.CDLL(f"{_LIB_DIR}/libsezm_segment_softmax.so")
        _lib_fa = ctypes.CDLL(f"{_LIB_DIR}/libsezm_flash_atten.so")
        _lib_gp = ctypes.CDLL(f"{_LIB_DIR}/libsezm_grid_pair.so")
        _lib_zs = ctypes.CDLL(f"{_LIB_DIR}/libsezm_zonal_scatter.so")
        _lib_norm = ctypes.CDLL(f"{_LIB_DIR}/libsezm_norm.so")
    except OSError:
        _SEZM_LIBS_AVAILABLE = False
        return
    _SEZM_LIBS_AVAILABLE = True
def _configure_libs():
    if not _SEZM_LIBS_AVAILABLE:
        return
        _lib_norm.equiv_rmsnorm_fwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
    ]
    _lib_norm.equiv_rmsnorm_fwd_f32_launch.restype = ctypes.c_int
    _lib_norm.equiv_rmsnorm_bwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_norm.equiv_rmsnorm_bwd_f32_launch.restype = ctypes.c_int

    _lib_gp.sezm_grid_pair_fwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*5 + [ctypes.c_int]*3 + [ctypes.c_uint64]
    _lib_gp.sezm_grid_pair_fwd.restype = ctypes.c_int
    _lib_gp.sezm_grid_pair_bwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*7 + [ctypes.c_int]*3 + [ctypes.c_uint64]
    _lib_gp.sezm_grid_pair_bwd.restype = ctypes.c_int

    _lib_zs.sezm_zonal_scatter_fwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*6 + [ctypes.c_int]*3 + [ctypes.c_uint64]
    _lib_zs.sezm_zonal_scatter_fwd.restype = ctypes.c_int
    _lib_zs.sezm_zonal_scatter_bwd.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*7 + [ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    _lib_zs.sezm_zonal_scatter_bwd.restype = ctypes.c_int

    _lib_ss.seg_softmax_fwd_f32_launch.argtypes = [ctypes.c_uint64]*7 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_fwd_f32_launch.restype = ctypes.c_int
    _lib_ss.seg_softmax_bwd_f32_launch.argtypes = [ctypes.c_uint64]*9 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_bwd_f32_launch.restype = ctypes.c_int
    _lib_ss.seg_softmax_2nd_f32_launch.argtypes = [ctypes.c_uint64]*13 + [ctypes.c_long, ctypes.c_int, ctypes.c_uint64]
    _lib_ss.seg_softmax_2nd_f32_launch.restype = ctypes.c_int

    _lib_fa.flash_fwd_f32_launch.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*7 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_long]*3 + [ctypes.c_uint64]
    _lib_fa.flash_fwd_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_bwd_f32_launch.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*9 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_long]*3 + [ctypes.c_uint64]
    _lib_fa.flash_bwd_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_2nd_gather_f32_launch.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*10 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_long]*3 + [ctypes.c_uint64]
    _lib_fa.flash_2nd_gather_f32_launch.restype = ctypes.c_int
    _lib_fa.flash_2nd_edge_f32_launch.argtypes = [ctypes.c_int] + [ctypes.c_uint64]*12 + [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_long]*3 + [ctypes.c_uint64]
    _lib_fa.flash_2nd_edge_f32_launch.restype = ctypes.c_int

    # Rotate-mix signatures (general lmax, rank)
    _lib_rm.rm_fwd_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_fwd_f32.restype = ctypes.c_int

    _lib_rm.rm_fwd_pair_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_fwd_pair_f32.restype = ctypes.c_int

    _lib_rm.rm_bwd_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_bwd_f32.restype = ctypes.c_int

    _lib_rm.rm_bwd2_f32.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_long,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    _lib_rm.rm_bwd2_f32.restype = ctypes.c_int

    _lib_rm.rm_segment_sum_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_long, ctypes.c_uint64,
    ]
    _lib_rm.rm_segment_sum_f32.restype = ctypes.c_int

    # Mixing full-loop signatures
    _lib_mix.mixing_fwd_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_fwd_f32.restype = ctypes.c_int

    _lib_mix.mixing_bwd_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_bwd_f32.restype = ctypes.c_int
    _lib_mix.mixing_bwd_h_f32.argtypes = _lib_mix.mixing_bwd_f32.argtypes + [ctypes.c_uint64, ctypes.c_uint64]
    _lib_mix.mixing_bwd_h_f32.restype = ctypes.c_int

    _lib_mix.mixing_bwd2_f32.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint64,
    ]
    _lib_mix.mixing_bwd2_f32.restype = ctypes.c_int

    # Competition signatures
    _lib_comp.competition_fwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_uint8, ctypes.c_float, ctypes.c_uint64,
    ]
    _lib_comp.competition_fwd_f32_launch.restype = ctypes.c_int

    _lib_comp.competition_bwd_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    _lib_comp.competition_bwd_f32_launch.restype = ctypes.c_int

    _lib_comp.competition_bwd2_f32_launch.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    _lib_comp.competition_bwd2_f32_launch.restype = ctypes.c_int


_init_libs()
_configure_libs()

_WS_CACHE = {}

def _get_ws(device, bytes_needed=32 << 20):
    ws = _WS_CACHE.get(device)
    if ws is None or ws.numel() < bytes_needed:
        ws = torch.empty(bytes_needed, device=device, dtype=torch.uint8)
        _WS_CACHE[device] = ws
    return ws.data_ptr(), ws.numel()

def _stream():
    return torch.musa.current_stream().musa_stream

def _ptr(t):
    return 0 if (t is None or t.numel() == 0) else t.data_ptr()

def _supports_float64():
    return False

def _sezm_so2_value_fwd(
    x, src, runs, kc, cb, w_fc, fc_bias, norm_scale,
    w0_all, w1_all, gw_all,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps
):
    assert x.dtype == torch.float32, f"Expected float32, got {x.dtype}"
    dev = x.device
    stream = _stream()
    ws_ptr, ws_bytes = _get_ws(dev)

    x_c = x if (x.stride(2) == 1) else x.contiguous()
    src_c = src.contiguous()
    runs_c = runs.contiguous()
    kc_c = kc.contiguous()
    cb_c = cb.contiguous()
    w0_c = w0_all.contiguous()
    w1_c = w1_all.contiguous()
    gw_c = gw_all.contiguous()

    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    lg = lmax * cf
    n_gated = gw_c.size(0)

    u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    rc = _lib_rm.rm_fwd_f32(
        lmax, rank,
        x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _ptr(cb_c), u0.data_ptr(),
        n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream
    )
    assert rc == 0, f"rm_fwd_f32 rc={rc}"

    if apply_alpha:
        alpha = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        w_fc_c = w_fc.contiguous()
        bias_c = fc_bias.contiguous() if fc_bias is not None else None
        ns_c = norm_scale.contiguous() if norm_scale is not None else None
        rc = _lib_comp.competition_fwd_f32_launch(
            u0.data_ptr(), w_fc_c.data_ptr(), _ptr(bias_c), _ptr(ns_c), alpha.data_ptr(),
            n_edge, n_focus, cf, row_w,
            1.0 / softmax_tau, label_smoothing, 1 if bias_c is not None else 0, norm_eps, stream
        )
        assert rc == 0, f"competition_fwd rc={rc}"
    else:
        alpha = torch.ones((n_edge, n_focus), device=dev, dtype=torch.float32)

    x_out = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
    z_all = torch.empty((n_gated, n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    u_final = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    u_ping = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32) if n_gated > 1 else u_final
    u_pong = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32) if n_gated > 2 else u_final
    gl_buf = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32) if n_gated > 0 else u_final
    act_buf = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)

    rc = _lib_mix.mixing_fwd_f32(
        u0.data_ptr(), alpha.data_ptr(), w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(),
        x_out.data_ptr(), z_all.data_ptr(), u_final.data_ptr(),
        u_ping.data_ptr(), u_pong.data_ptr(), gl_buf.data_ptr(), act_buf.data_ptr(),
        ws_ptr, ws_bytes,
        n_gated, n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream
    )
    assert rc == 0, f"mixing_fwd_f32 rc={rc}"
    return x_out, z_all, u_final, alpha

def _sezm_so2_value_bwd(
    grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
    x_local, z_all, u_final, alpha, h_z, h_uf, h_alpha,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
    keep_state, with_weights
):
    assert x.dtype == torch.float32
    dev = x.device
    stream = _stream()
    ws_ptr, ws_bytes = _get_ws(dev)

    x_c = x if (x.stride(2) == 1) else x.contiguous()
    src_c = src.contiguous()
    so_c = src_order.contiguous()
    srp_c = src_rowptr.contiguous()
    runs_c = runs.contiguous()
    kc_c = kc.contiguous()
    cb_c = cb.contiguous()
    w0_c = w0_all.contiguous()
    w1_c = w1_all.contiguous()
    gw_c = gw_all.contiguous()
    gxl_c = grad_x_local.contiguous()
    xl_c = x_local.contiguous()
    z_c = z_all.contiguous()
    uf_c = u_final.contiguous()
    alpha_c = alpha.contiguous()

    n_node = x_c.size(0)
    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    lg = lmax * cf
    n_gated = gw_c.size(0)
    dim = (lmax + 1) * (lmax + 1)
    has_norm = apply_alpha and (norm_scale is not None)

    u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    rc = _lib_rm.rm_fwd_f32(
        lmax, rank,
        x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _ptr(cb_c), u0.data_ptr(),
        n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream
    )
    assert rc == 0, f"bwd rm_fwd_f32 rc={rc}"

    grad_u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    grad_alpha = torch.empty((n_edge if apply_alpha else 0, n_focus), device=dev, dtype=torch.float32)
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

    hz_c = h_z.contiguous() if h_z is not None else None
    huf_c = h_uf.contiguous() if h_uf is not None else None
    rc = _lib_mix.mixing_bwd_h_f32(
        gxl_c.data_ptr(), xl_c.data_ptr(), z_c.data_ptr(), uf_c.data_ptr(), alpha_c.data_ptr(),
        w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(), u0.data_ptr(),
        grad_u0.data_ptr(), grad_alpha.data_ptr(),
        _ptr(grad_w0), _ptr(grad_w1), _ptr(grad_gw),
        _ptr(upstream_all), _ptr(grad_z_all), _ptr(kept_gl),
        g_focus.data_ptr(), u_pong.data_ptr(), gl_scr.data_ptr(), glog_scr.data_ptr(),
        ws_ptr, ws_bytes,
        n_gated, n_focus, n_edge, lmax, cf,
        1 if apply_alpha else 0, 1 if with_weights else 0, 1 if keep_state else 0, stream,
        _ptr(hz_c), _ptr(huf_c)
    )
    assert rc == 0, f"mixing_bwd_f32 rc={rc}"

    grad_w_fc = torch.empty((0,), device=dev, dtype=torch.float32)
    grad_bias = torch.empty((0,), device=dev, dtype=torch.float32)
    grad_scale = torch.empty((0,), device=dev, dtype=torch.float32)
    if apply_alpha:
        w_fc_c = w_fc.contiguous()
        ns_c = norm_scale.contiguous() if has_norm else None
        ha_c = h_alpha.contiguous() if h_alpha is not None else None
        grad_logit = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float64) if with_weights else None
        rc = _lib_comp.competition_bwd_f32_launch(
            grad_u0.data_ptr(), u0.data_ptr(), w_fc_c.data_ptr(), _ptr(ns_c),
            alpha_c.data_ptr(), grad_alpha.data_ptr(), _ptr(ha_c), _ptr(grad_logit),
            n_edge, n_focus, cf, row_w,
            1.0 / softmax_tau, label_smoothing, norm_eps, stream
        )
        assert rc == 0, f"competition_bwd rc={rc}"
        if with_weights:
            gl32 = grad_logit.to(torch.float32)
            gate_row = u0[:, :, :cf].permute(1, 0, 2)  # (E, F, Cf)
            if has_norm:
                r = torch.rsqrt(gate_row.square().mean(dim=-1, keepdim=True) + norm_eps)
                gn = gate_row * r
                grad_w_fc = torch.einsum("ef,efi,fi->if", gl32, gn, ns_c).contiguous()
                grad_scale = torch.einsum("ef,efi,if->fi", gl32, gn, w_fc_c).contiguous()
            else:
                grad_w_fc = torch.einsum("ef,efi->if", gl32, gate_row).contiguous()
            if fc_bias is not None:
                grad_bias = gl32.sum(dim=0).to(fc_bias.dtype).contiguous()

    gxe = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
    grad_runs = torch.empty_like(runs_c)
    grad_kc = torch.empty_like(kc_c)
    pcb = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
    rc = _lib_rm.rm_bwd_f32(
        lmax, rank,
        grad_u0.data_ptr(), x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _ptr(cb_c),
        gxe.data_ptr(), grad_runs.data_ptr(), grad_kc.data_ptr(), _ptr(pcb),
        n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream
    )
    assert rc == 0, f"rm_bwd_f32 rc={rc}"
    grad_x = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
    rc = _lib_rm.rm_segment_sum_f32(
        gxe.data_ptr(), so_c.data_ptr(), srp_c.data_ptr(), grad_x.data_ptr(),
        n_node, dim * c_wide, stream
    )
    assert rc == 0, f"rm_segment_sum_f32 rc={rc}"
    grad_cb = pcb.sum(dim=0) if rank > 0 else torch.empty_like(cb_c)

    kept_grad_u0 = grad_u0 if keep_state else torch.empty((0,), device=dev, dtype=torch.float32)
    kept_grad_alpha_mix = grad_alpha if (keep_state and apply_alpha) else torch.empty((0, n_focus), device=dev, dtype=torch.float32)
    return (
        grad_x, grad_runs, grad_kc, grad_cb,
        grad_w_fc, grad_bias,
        grad_w0, grad_w1, grad_gw,
        kept_grad_u0, upstream_all, grad_z_all if keep_state else torch.empty((0,), device=dev, dtype=torch.float32),
        kept_gl, kept_grad_alpha_mix, grad_scale
    )

def _sezm_so2_value_bwd2(
    h_gx, h_gruns, h_gkc, grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all, x_local, z_all, u_final, alpha,
    kept_grad_u0, kept_upstream, kept_grad_z, kept_gate_logit, kept_grad_alpha_mix,
    lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps
):
    assert x.dtype == torch.float32
    dev = x.device
    stream = _stream()
    ws_ptr, ws_bytes = _get_ws(dev)

    x_c = x if (x.stride(2) == 1) else x.contiguous()
    hgx_c = h_gx if (h_gx.stride(2) == 1) else h_gx.contiguous()
    src_c = src.contiguous()
    so_c = src_order.contiguous()
    srp_c = src_rowptr.contiguous()
    runs_c = runs.contiguous()
    kc_c = kc.contiguous()
    cb_c = cb.contiguous()
    hgr_c = h_gruns.contiguous() if h_gruns is not None else None
    hgk_c = h_gkc.contiguous() if h_gkc is not None else None
    w0_c = w0_all.contiguous()
    w1_c = w1_all.contiguous()
    gw_c = gw_all.contiguous()
    gxl_c = grad_x_local.contiguous()
    xl_c = x_local.contiguous()
    z_c = z_all.contiguous()
    uf_c = u_final.contiguous()
    alpha_c = alpha.contiguous()

    n_node = x_c.size(0)
    n_edge = src_c.size(0)
    c_wide = x_c.size(2)
    cf = c_wide // n_focus
    row_w = (3 * lmax + 1) * cf
    lg = lmax * cf
    n_gated = gw_c.size(0)
    dim = (lmax + 1) * (lmax + 1)
    has_norm = apply_alpha and (norm_scale is not None)
    kept = (kept_grad_u0 is not None and kept_upstream is not None and
            kept_grad_z is not None and kept_gate_logit is not None)

    u0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    h_gu0 = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    rc = _lib_rm.rm_fwd_pair_f32(
        lmax, rank,
        x_c.data_ptr(), hgx_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), _ptr(hgr_c),
        kc_c.data_ptr(), _ptr(hgk_c), _ptr(cb_c), u0.data_ptr(), h_gu0.data_ptr(),
        n_edge, x_c.stride(0), x_c.stride(1), hgx_c.stride(0), hgx_c.stride(1), cf, c_wide, stream
    )
    assert rc == 0, f"rm_fwd_pair_f32 rc={rc}"

    if not kept:
        # Fallback: replay bwd with keep_state=True, with_weights=False
        bwd_res = _sezm_so2_value_bwd(
            gxl_c, x_c, src_c, so_c, srp_c, runs_c, kc_c, cb_c,
            w_fc, fc_bias, norm_scale, w0_c, w1_c, gw_c,
            xl_c, z_c, uf_c, alpha_c, None, None, None,
            lmax, n_focus, rank, apply_alpha, softmax_tau, label_smoothing, norm_eps,
            True, False
        )
        kept_upstream = bwd_res[10]
        kept_grad_z = bwd_res[11]
        kept_gate_logit = bwd_res[12]
        grad_u0_use = bwd_res[9]
        if kept_grad_alpha_mix is None:
            kept_grad_alpha_mix = bwd_res[13]
    else:
        kept_upstream = kept_upstream.contiguous()
        kept_grad_z = kept_grad_z.contiguous()
        kept_gate_logit = kept_gate_logit.contiguous()
        grad_u0_use = kept_grad_u0.contiguous()

    gwfc2 = torch.empty((0,), device=dev, dtype=torch.float32)
    gbias2 = torch.empty((0,), device=dev, dtype=torch.float32)
    gscale2 = torch.empty((0,), device=dev, dtype=torch.float32)
    ggxl_scale = None
    galpha_head = None
    gu0_full = None
    ls = label_smoothing
    inv_tau = 1.0 / softmax_tau
    if apply_alpha:
        ga_mix_c = kept_grad_alpha_mix.contiguous() if kept_grad_alpha_mix is not None else ((gxl_c * xl_c).sum(dim=-1, dtype=torch.float32) / alpha_c).contiguous()
        w_fc_c = w_fc.contiguous()
        ns_c = norm_scale.contiguous() if has_norm else None
        gwfc2 = torch.zeros_like(w_fc_c)
        if has_norm:
            gscale2 = torch.zeros_like(ns_c)
            gu0_full = torch.zeros((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
        if fc_bias is not None:
            gbias2 = torch.zeros_like(fc_bias)
        ggxl_scale = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        galpha_head = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
        rc = _lib_comp.competition_bwd2_f32_launch(
            u0.data_ptr(), h_gu0.data_ptr(), w_fc_c.data_ptr(), _ptr(ns_c),
            alpha_c.data_ptr(), ga_mix_c.data_ptr(),
            ggxl_scale.data_ptr(), galpha_head.data_ptr(),
            gwfc2.data_ptr(), _ptr(gscale2) if has_norm else 0,
            _ptr(gu0_full), grad_u0_use.data_ptr() if not kept else 0,
            n_edge, n_focus, cf, row_w, inv_tau, ls, norm_eps, stream
        )
        assert rc == 0, f"competition_bwd2_f32_launch rc={rc}"

    ggo = torch.empty((n_edge, n_focus, row_w), device=dev, dtype=torch.float32)
    gz2 = torch.empty_like(z_c)
    galpha2 = torch.empty((n_edge, n_focus), device=dev, dtype=torch.float32)
    gw02 = torch.empty_like(w0_c)
    gw12 = torch.empty_like(w1_c)
    ggw2 = torch.empty_like(gw_c)
    gxl2 = torch.empty_like(gxl_c) if apply_alpha else torch.empty((0,), device=dev, dtype=torch.float32)

    hgz = torch.empty((n_focus, n_edge, row_w), device=dev, dtype=torch.float32)
    hq_eff = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32)
    dq = torch.empty((n_focus, n_edge, lg), device=dev, dtype=torch.float32)

    rc = _lib_mix.mixing_bwd2_f32(
        gxl_c.data_ptr(), xl_c.data_ptr(), z_c.data_ptr(), alpha_c.data_ptr(),
        w0_c.data_ptr(), w1_c.data_ptr(), gw_c.data_ptr(),
        h_gu0.data_ptr(), _ptr(kept_upstream), _ptr(kept_grad_z), _ptr(kept_gate_logit),
        _ptr(ggxl_scale),
        ggo.data_ptr(), gz2.data_ptr(), galpha2.data_ptr(),
        gw02.data_ptr(), gw12.data_ptr(), ggw2.data_ptr(), _ptr(gxl2),
        hgz.data_ptr(), hq_eff.data_ptr(), dq.data_ptr(),
        ws_ptr, ws_bytes,
        n_gated, n_focus, n_edge, lmax, cf, 1 if apply_alpha else 0, stream
    )
    assert rc == 0, f"mixing_bwd2_f32 rc={rc}"

    if apply_alpha:
        galpha2.add_(galpha_head)

    gxe2 = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
    gruns2 = torch.empty_like(runs_c)
    gkc2 = torch.empty_like(kc_c)
    pcb2 = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
    rc = _lib_rm.rm_bwd2_f32(
        lmax, rank,
        grad_u0_use.data_ptr(), x_c.data_ptr(), hgx_c.data_ptr(), src_c.data_ptr(),
        runs_c.data_ptr(), _ptr(hgr_c), kc_c.data_ptr(), _ptr(hgk_c), _ptr(cb_c),
        gxe2.data_ptr(), gruns2.data_ptr(), gkc2.data_ptr(), _ptr(pcb2),
        n_edge, x_c.stride(0), x_c.stride(1), hgx_c.stride(0), hgx_c.stride(1), cf, c_wide, stream
    )
    assert rc == 0, f"rm_bwd2_f32 rc={rc}"
    gx2 = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
    rc = _lib_rm.rm_segment_sum_f32(
        gxe2.data_ptr(), so_c.data_ptr(), srp_c.data_ptr(), gx2.data_ptr(),
        n_node, dim * c_wide, stream
    )
    assert rc == 0, f"bwd2 rm_segment_sum_f32 rc={rc}"
    gcb2 = pcb2.sum(dim=0) if rank > 0 else torch.empty((0,), device=dev, dtype=torch.float32)

    if gu0_full is not None and gu0_full.numel() > 0:
        gxe_h = torch.empty((n_edge, dim, c_wide), device=dev, dtype=torch.float32)
        gr_h = torch.empty_like(runs_c)
        gk_h = torch.empty_like(kc_c)
        pcb_h = torch.empty((n_edge, rank, c_wide), device=dev, dtype=torch.float32) if rank > 0 else None
        rc = _lib_rm.rm_bwd_f32(
            lmax, rank,
            gu0_full.data_ptr(), x_c.data_ptr(), src_c.data_ptr(), runs_c.data_ptr(), kc_c.data_ptr(), _ptr(cb_c),
            gxe_h.data_ptr(), gr_h.data_ptr(), gk_h.data_ptr(), _ptr(pcb_h),
            n_edge, x_c.stride(0), x_c.stride(1), cf, c_wide, stream
        )
        assert rc == 0
        gx_h = torch.empty((n_node, dim, c_wide), device=dev, dtype=torch.float32)
        rc = _lib_rm.rm_segment_sum_f32(gxe_h.data_ptr(), so_c.data_ptr(), srp_c.data_ptr(), gx_h.data_ptr(), n_node, dim * c_wide, stream)
        assert rc == 0
        gx2.add_(gx_h)
        gruns2.add_(gr_h)
        gkc2.add_(gk_h)
        if rank > 0:
            gcb2.add_(pcb_h.sum(dim=0))

    guf2 = torch.empty((0,), device=dev, dtype=torch.float32)
    return (
        ggo, gx2, gruns2, gkc2, gcb2,
        gwfc2, gbias2, gscale2,
        gw02, gw12, ggw2, gxl2, galpha2, gz2, guf2
    )

_LIBS = []

_GRID_PAIR_SUPPORTED_SLOTS = frozenset({9, 12, 27, 48, 75, 108, 147})


def _dpa4_grid_pair_fwd(left, right, to_grid, from_grid):
    l_c = left.contiguous()
    r_c = right.contiguous()
    t_c = to_grid.contiguous()
    f_c = from_grid.contiguous()
    n, p, c = l_c.shape
    g = t_c.shape[0]
    out = torch.empty_like(l_c)
    rc = _lib_gp.sezm_grid_pair_fwd(
        p, l_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), f_c.data_ptr(), out.data_ptr(),
        n, c, g, _stream()
    )
    assert rc == 0, f"sezm_grid_pair_fwd rc={rc}"
    return out


def _dpa4_grid_pair_bwd(grad_out, left, right, to_grid, from_grid):
    go_c = grad_out.contiguous()
    l_c = left.contiguous()
    r_c = right.contiguous()
    t_c = to_grid.contiguous()
    f_c = from_grid.contiguous()
    n, p, c = l_c.shape
    g = t_c.shape[0]
    gl = torch.empty_like(l_c)
    gr = torch.empty_like(r_c)
    rc = _lib_gp.sezm_grid_pair_bwd(
        p, go_c.data_ptr(), l_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), f_c.data_ptr(),
        gl.data_ptr(), gr.data_ptr(), n, c, g, _stream()
    )
    assert rc == 0, f"sezm_grid_pair_bwd rc={rc}"
    return gl, gr


def _dpa4_zonal_scatter_fwd(zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
    z_c = zonal.contiguous()
    r_c = radial.contiguous()
    o_c = dst_order.contiguous()
    rp_c = dst_rowptr.contiguous()
    ns_c = node_scale.reshape(-1).contiguous()
    r_dim = z_c.shape[1]
    lmax = int(round((r_dim + 1) ** 0.5)) - 1
    n_slot = r_c.shape[1]
    c = r_c.shape[2]
    n = int(node_count)
    out = torch.empty((n, r_dim + 1, c), device=z_c.device, dtype=torch.float32)
    rc = _lib_zs.sezm_zonal_scatter_fwd(
        lmax, z_c.data_ptr(), r_c.data_ptr(), o_c.data_ptr(), rp_c.data_ptr(), ns_c.data_ptr(),
        out.data_ptr(), n, c, n_slot, _stream()
    )
    assert rc == 0, f"sezm_zonal_scatter_fwd rc={rc}"
    return out


def _dpa4_zonal_scatter_bwd(grad_out, zonal, radial, dst, node_scale):
    go_c = grad_out.contiguous()
    z_c = zonal.contiguous()
    r_c = radial.contiguous()
    d_c = dst.contiguous()
    ns_c = node_scale.reshape(-1).contiguous()
    e, r_dim = z_c.shape
    lmax = int(round((r_dim + 1) ** 0.5)) - 1
    n_slot = r_c.shape[1]
    c = r_c.shape[2]
    gz = torch.empty_like(z_c)
    gr = torch.zeros_like(r_c)
    rc = _lib_zs.sezm_zonal_scatter_bwd(
        lmax, go_c.data_ptr(), z_c.data_ptr(), r_c.data_ptr(), d_c.data_ptr(), ns_c.data_ptr(),
        gz.data_ptr(), gr.data_ptr(), e, c, n_slot, _stream()
    )
    assert rc == 0, f"sezm_zonal_scatter_bwd rc={rc}"
    return gz, gr


def register_musa_sezm():
    if not _SEZM_LIBS_AVAILABLE:
        return False
    ops = getattr(torch.ops, "deepmd", None)
    if ops is None or not hasattr(ops, "sezm_so2_value_fwd"):
        lib_def = torch.library.Library("deepmd", "FRAGMENT" if ops is not None else "DEF")
        lib_def.define(
            "sezm_so2_value_fwd(Tensor x, Tensor src, Tensor runs, Tensor kc, "
            "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
            "Tensor w0_all, Tensor w1_all, Tensor gw_all, int lmax, int n_focus, int rank, "
            "bool apply_alpha, float softmax_tau, float label_smoothing, float norm_eps) "
            "-> (Tensor, Tensor, Tensor, Tensor)"
        )
        lib_def.define(
            "sezm_so2_value_bwd(Tensor grad_x_local, Tensor x, Tensor src, "
            "Tensor src_order, Tensor src_rowptr, Tensor runs, Tensor kc, "
            "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
            "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
            "Tensor u_final, Tensor alpha, Tensor? h_z, Tensor? h_uf, Tensor? h_alpha, "
            "int lmax, int n_focus, int rank, bool apply_alpha, "
            "float softmax_tau, float label_smoothing, float norm_eps, "
            "bool keep_state, bool with_weights) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        )
        lib_def.define(
            "sezm_so2_value_bwd2(Tensor h_gx, Tensor? h_gruns, Tensor? h_gkc, "
            "Tensor grad_x_local, Tensor x, Tensor src, Tensor src_order, Tensor src_rowptr, "
            "Tensor runs, Tensor kc, Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
            "Tensor w0_all, Tensor w1_all, Tensor gw_all, Tensor x_local, Tensor z_all, "
            "Tensor u_final, Tensor alpha, Tensor? kept_grad_u0, Tensor? kept_upstream, "
            "Tensor? kept_grad_z, Tensor? kept_gate_logit, Tensor? kept_grad_alpha_mix, "
            "int lmax, int n_focus, int rank, bool apply_alpha, "
            "float softmax_tau, float label_smoothing, float norm_eps) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        )
        lib_def.define("sezm_so2_value_supports_float64() -> bool")
        _LIBS.append(lib_def)

    if ops is None or not hasattr(ops, "dpa4_grid_pair"):
        lib_gp_def = torch.library.Library("deepmd", "FRAGMENT")
        lib_gp_def.define(
            "dpa4_grid_pair(Tensor left, Tensor right, Tensor to_grid, Tensor from_grid) -> Tensor"
        )
        lib_gp_def.define(
            "dpa4_grid_pair_backward(Tensor grad_out, Tensor left, Tensor right, Tensor to_grid, Tensor from_grid) -> (Tensor, Tensor)"
        )
        _LIBS.append(lib_gp_def)

    if ops is None or not hasattr(ops, "dpa4_zonal_scatter"):
        lib_zs_def = torch.library.Library("deepmd", "FRAGMENT")
        lib_zs_def.define(
            "dpa4_zonal_scatter(Tensor zonal, Tensor radial, Tensor dst, Tensor dst_order, Tensor dst_rowptr, Tensor node_scale, SymInt node_count) -> Tensor"
        )
        lib_zs_def.define(
            "dpa4_zonal_scatter_backward(Tensor grad_out, Tensor zonal, Tensor radial, Tensor dst, Tensor node_scale) -> (Tensor, Tensor)"
        )
        _LIBS.append(lib_zs_def)

    lib_impl = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    lib_impl.impl("sezm_so2_value_fwd", _sezm_so2_value_fwd)
    lib_impl.impl("sezm_so2_value_bwd", _sezm_so2_value_bwd)
    lib_impl.impl("sezm_so2_value_bwd2", _sezm_so2_value_bwd2)
    lib_impl.impl("dpa4_grid_pair", _dpa4_grid_pair_fwd)
    lib_impl.impl("dpa4_grid_pair_backward", _dpa4_grid_pair_bwd)
    lib_impl.impl("dpa4_zonal_scatter", _dpa4_zonal_scatter_fwd)
    lib_impl.impl("dpa4_zonal_scatter_backward", _dpa4_zonal_scatter_bwd)
    _LIBS.append(lib_impl)

    lib_comp = torch.library.Library("deepmd", "IMPL", "CompositeExplicitAutograd")
    lib_comp.impl("sezm_so2_value_supports_float64", _supports_float64)
    _LIBS.append(lib_comp)


class _SegSoftmaxBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, galpha, alpha, alpha_null, env, order, row_ptr, N, C):
        ga_c = galpha.contiguous()
        glogit = torch.empty_like(ga_c)
        genv = torch.empty_like(env)
        gnull = torch.empty((N, C), device=ga_c.device, dtype=torch.float32)
        rc = _lib_ss.seg_softmax_bwd_f32_launch(
            alpha.data_ptr(), alpha_null.data_ptr(), ga_c.data_ptr(), env.data_ptr(),
            order.data_ptr(), row_ptr.data_ptr(),
            glogit.data_ptr(), genv.data_ptr(), gnull.data_ptr(), N, C, _stream()
        )
        assert rc == 0, f"seg_softmax_bwd rc={rc}"
        ctx.save_for_backward(alpha, alpha_null, ga_c, env, order, row_ptr)
        ctx.N = N
        ctx.C = C
        return glogit, genv, gnull.sum(dim=0)

    @staticmethod
    def backward(ctx, h_glogit, h_genv, h_gnull):
        alpha, alpha_null, ga_c, env, order, row_ptr = ctx.saved_tensors
        N, C = ctx.N, ctx.C
        hl = h_glogit.contiguous() if h_glogit is not None else torch.zeros_like(alpha)
        he = h_genv.contiguous() if h_genv is not None else torch.zeros_like(env)
        hn = h_gnull.contiguous() if h_gnull is not None else torch.zeros((C,), device=alpha.device, dtype=torch.float32)
        dgalpha = torch.empty_like(alpha)
        dlogit = torch.empty_like(alpha)
        denv = torch.empty_like(env)
        dnull = torch.empty((N, C), device=alpha.device, dtype=torch.float32)
        rc = _lib_ss.seg_softmax_2nd_f32_launch(
            alpha.data_ptr(), alpha_null.data_ptr(), ga_c.data_ptr(),
            hl.data_ptr(), he.data_ptr(), hn.data_ptr(), env.data_ptr(),
            order.data_ptr(), row_ptr.data_ptr(),
            dgalpha.data_ptr(), dlogit.data_ptr(), denv.data_ptr(), dnull.data_ptr(), N, C, _stream()
        )
        assert rc == 0, f"seg_softmax_2nd rc={rc}"
        return dgalpha, dlogit, None, denv, None, None, None, None


class _SegSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, env, null_logit, order, row_ptr, dst):
        lg_c = logits.contiguous()
        ev_c = env.contiguous()
        nl_c = null_logit.contiguous()
        o_c = order.contiguous()
        rp_c = row_ptr.contiguous()
        N = rp_c.numel() - 1
        C = lg_c.size(1)
        alpha = torch.empty_like(lg_c)
        alpha_null = torch.empty((N, C), device=lg_c.device, dtype=torch.float32)
        rc = _lib_ss.seg_softmax_fwd_f32_launch(
            lg_c.data_ptr(), ev_c.data_ptr(), nl_c.data_ptr(), o_c.data_ptr(), rp_c.data_ptr(),
            alpha.data_ptr(), alpha_null.data_ptr(), N, C, _stream()
        )
        assert rc == 0, f"seg_softmax_fwd rc={rc}"
        ctx.save_for_backward(alpha, alpha_null, ev_c, o_c, rp_c)
        ctx.N = N
        ctx.C = C
        return alpha

    @staticmethod
    def backward(ctx, grad_alpha):
        alpha, alpha_null, ev_c, o_c, rp_c = ctx.saved_tensors
        glogit, genv, gnull = _SegSoftmaxBwdFn.apply(
            grad_alpha, alpha, alpha_null, ev_c, o_c, rp_c, ctx.N, ctx.C
        )
        return glogit, genv, gnull, None, None, None


def musa_segment_softmax(logits, edge_env, null_logit, order, row_ptr, dst):
    return _SegSoftmaxFn.apply(logits, edge_env, null_logit, order, row_ptr, dst)


class _FlashAttenBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gp, x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
        gp_c = gp.contiguous()
        E, F, Dm, Cf = x_local.shape
        gxl = torch.empty_like(x_local)
        gruns = torch.empty_like(runs)
        galpha = torch.empty_like(alpha)
        rc = _lib_fa.flash_bwd_f32_launch(
            lmax, gp_c.data_ptr(), x_local.data_ptr(), runs.data_ptr(), rescale.data_ptr(), alpha.data_ptr(),
            dst.data_ptr(), gxl.data_ptr(), gruns.data_ptr(), galpha.data_ptr(),
            E, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), _stream()
        )
        assert rc == 0, f"flash_bwd rc={rc}"
        ctx.save_for_backward(gp_c, x_local, runs, rescale, alpha, order, row_ptr, dst)
        ctx.lmax = lmax
        ctx.n_head = n_head
        return gxl, gruns, galpha

    @staticmethod
    def backward(ctx, h_gxl, h_gruns, h_galpha):
        gp_c, xl, runs, resc, alpha, order, row_ptr, dst = ctx.saved_tensors
        lmax, H = ctx.lmax, ctx.n_head
        E, F, Dm, Cf = xl.shape
        N = row_ptr.numel() - 1
        DIM = (lmax + 1) * (lmax + 1)
        hx = h_gxl if h_gxl is not None else torch.zeros_like(xl)
        hr = h_gruns.contiguous() if h_gruns is not None else torch.zeros_like(runs)
        ha = h_galpha.contiguous() if h_galpha is not None else torch.zeros_like(alpha)
        d_gp = torch.empty((N, DIM, F * Cf), device=xl.device, dtype=torch.float32)
        rc = _lib_fa.flash_2nd_gather_f32_launch(
            lmax, xl.data_ptr(), hx.data_ptr(), runs.data_ptr(), hr.data_ptr(), resc.data_ptr(),
            alpha.data_ptr(), ha.data_ptr(), order.data_ptr(), row_ptr.data_ptr(), d_gp.data_ptr(),
            N, F, Cf, H, xl.stride(0), xl.stride(1), xl.stride(2), _stream()
        )
        assert rc == 0, f"flash_2nd_gather rc={rc}"
        dx = torch.empty_like(xl)
        dr = torch.empty_like(runs)
        da = torch.empty_like(alpha)
        rc = _lib_fa.flash_2nd_edge_f32_launch(
            lmax, gp_c.data_ptr(), xl.data_ptr(), hx.data_ptr(), runs.data_ptr(), hr.data_ptr(), resc.data_ptr(),
            alpha.data_ptr(), ha.data_ptr(), dst.data_ptr(), dx.data_ptr(), dr.data_ptr(), da.data_ptr(),
            E, F, Cf, H, xl.stride(0), xl.stride(1), xl.stride(2), _stream()
        )
        assert rc == 0, f"flash_2nd_edge rc={rc}"
        return d_gp, dx, dr, None, da, None, None, None, None, None


class _FlashAttenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
        assert runs.dim() == 2, f"Expected packed runs (E, NW), got {runs.shape}"
        runs_c = runs.contiguous()
        resc_c = rescale.to(torch.float32).contiguous()
        alpha_c = alpha.to(torch.float32).contiguous()
        o_c = order.contiguous()
        rp_c = row_ptr.contiguous()
        dst_c = dst.contiguous()
        E, F, Dm, Cf = x_local.shape
        N = rp_c.numel() - 1
        DIM = (lmax + 1) * (lmax + 1)
        out = torch.empty((N, DIM, F * Cf), device=x_local.device, dtype=torch.float32)
        rc = _lib_fa.flash_fwd_f32_launch(
            lmax, x_local.data_ptr(), runs_c.data_ptr(), resc_c.data_ptr(), alpha_c.data_ptr(),
            o_c.data_ptr(), rp_c.data_ptr(), out.data_ptr(),
            N, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), _stream()
        )
        assert rc == 0, f"flash_fwd rc={rc}"
        ctx.save_for_backward(x_local, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c)
        ctx.lmax = lmax
        ctx.n_head = n_head
        return out

    @staticmethod
    def backward(ctx, grad_out):
        xl, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c = ctx.saved_tensors
        gxl, gruns, galpha = _FlashAttenBwdFn.apply(
            grad_out, xl, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c, ctx.lmax, ctx.n_head
        )
        return gxl, gruns, None, galpha, None, None, None, None, None


def musa_flash_atten_aggregate(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head):
    if wigner_dt.dim() == 3:
        m0 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l] for l in range(lmax + 1)], dim=1)
        mm1 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l - 1] for l in range(1, lmax + 1)], dim=1)
        mp1 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l + 1] for l in range(1, lmax + 1)], dim=1)
        wigner_dt = torch.cat([m0, mm1, mp1], dim=1)
    return _FlashAttenFn.apply(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head)


class _GridPairBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out, left, right, to_grid, from_grid):
        go_c = grad_out.contiguous()
        g_left, g_right = torch.ops.deepmd.dpa4_grid_pair_backward(
            go_c, left, right, to_grid, from_grid
        )
        ctx.save_for_backward(go_c, left, right, to_grid, from_grid)
        return g_left, g_right

    @staticmethod
    def backward(ctx, h_gl, h_gr):
        go_c, left, right, to_grid, from_grid = ctx.saved_tensors
        t1 = (
            torch.ops.deepmd.dpa4_grid_pair(h_gl, right, to_grid, from_grid)
            if h_gl is not None
            else None
        )
        t2 = (
            torch.ops.deepmd.dpa4_grid_pair(left, h_gr, to_grid, from_grid)
            if h_gr is not None
            else None
        )
        if t1 is not None and t2 is not None:
            g2_go = t1 + t2
        elif t1 is not None:
            g2_go = t1
        elif t2 is not None:
            g2_go = t2
        else:
            g2_go = torch.zeros_like(go_c)
        g2_l = (
            torch.ops.deepmd.dpa4_grid_pair_backward(go_c, left, h_gr, to_grid, from_grid)[0]
            if h_gr is not None
            else torch.zeros_like(left)
        )
        g2_r = (
            torch.ops.deepmd.dpa4_grid_pair_backward(go_c, h_gl, right, to_grid, from_grid)[1]
            if h_gl is not None
            else torch.zeros_like(right)
        )
        return g2_go, g2_l, g2_r, None, None


class _GridPairFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, to_grid, from_grid):
        out = torch.ops.deepmd.dpa4_grid_pair(left, right, to_grid, from_grid)
        ctx.save_for_backward(left, right, to_grid, from_grid)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        left, right, to_grid, from_grid = ctx.saved_tensors
        g_left, g_right = _GridPairBwdFn.apply(grad_out, left, right, to_grid, from_grid)
        return g_left, g_right, None, None


def musa_grid_pair(left, right, to_grid, from_grid):
    return _GridPairFn.apply(left, right, to_grid, from_grid)


def musa_grid_pair_train(left, right, to_grid, from_grid, n_frames):
    n_batch, coeff_dim, n_focus, nf_cw = left.shape
    if n_focus != 1:
        raise RuntimeError(f"Expected n_focus == 1 for musa_grid_pair_train, got {left.shape}")
    c_wide = nf_cw // n_frames
    flat_p = coeff_dim * n_frames
    out = _GridPairFn.apply(
        left.reshape(n_batch, flat_p, c_wide),
        right.reshape(n_batch, flat_p, c_wide),
        to_grid,
        from_grid,
    )
    return out.reshape(n_batch, coeff_dim, 1, nf_cw)


class _ZonalScatterBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out, node_count):
        go_c = grad_out.contiguous()
        g_zonal, g_radial = torch.ops.deepmd.dpa4_zonal_scatter_backward(
            go_c, zonal, radial, dst, node_scale
        )
        g_scale = ((go_c * out).sum(dim=(1, 2)) / node_scale.reshape(-1)).reshape_as(node_scale)
        ctx.save_for_backward(go_c, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out)
        ctx.node_count = node_count
        return g_zonal, g_radial, g_scale

    @staticmethod
    def backward(ctx, h_gz, h_gr, h_gs):
        go_c, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out = ctx.saved_tensors
        node_count = ctx.node_count
        ns_1d = node_scale.reshape(-1)
        t1 = (
            torch.ops.deepmd.dpa4_zonal_scatter(
                h_gz, radial, dst, dst_order, dst_rowptr, ns_1d, node_count
            )
            if h_gz is not None
            else None
        )
        t2 = (
            torch.ops.deepmd.dpa4_zonal_scatter(
                zonal, h_gr, dst, dst_order, dst_rowptr, ns_1d, node_count
            )
            if h_gr is not None
            else None
        )
        if t1 is not None and t2 is not None:
            t12 = t1 + t2
        elif t1 is not None:
            t12 = t1
        else:
            t12 = t2

        g2_go = t12.clone() if t12 is not None else torch.zeros_like(go_c)
        if h_gs is not None:
            g2_go.add_((out / ns_1d[:, None, None]) * h_gs.reshape(-1)[:, None, None])

        g2_ns = (
            ((go_c * t12).sum(dim=(1, 2)) / ns_1d).reshape_as(node_scale)
            if t12 is not None
            else torch.zeros_like(node_scale)
        )
        g2_z = (
            torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, zonal, h_gr, dst, ns_1d
            )[0]
            if h_gr is not None
            else torch.zeros_like(zonal)
        )
        g2_r = (
            torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, h_gz, radial, dst, ns_1d
            )[1]
            if h_gz is not None
            else torch.zeros_like(radial)
        )
        if h_gs is not None:
            gz_s, gr_s = torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, zonal, radial, dst, h_gs.reshape(-1)
            )
            g2_z = g2_z + gz_s
            g2_r = g2_r + gr_s
        return g2_go, g2_z, g2_r, None, None, None, g2_ns, None, None


class _ZonalScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
        out = torch.ops.deepmd.dpa4_zonal_scatter(
            zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count
        )
        ctx.save_for_backward(zonal, radial, dst, dst_order, dst_rowptr, node_scale, out)
        ctx.node_count = node_count
        return out

    @staticmethod
    def backward(ctx, grad_out):
        zonal, radial, dst, dst_order, dst_rowptr, node_scale, out = ctx.saved_tensors
        g_zonal, g_radial, g_scale = _ZonalScatterBwdFn.apply(
            grad_out, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out, ctx.node_count
        )
        return g_zonal, g_radial, None, None, None, g_scale, None


def musa_zonal_scatter(zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
    return _ZonalScatterFn.apply(
        zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count
    )


class _EquivRMSNormBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, scale, inv_rms, mean0, balance_weight, expand_index, lmax):
        N, _, F, C = x.shape
        dx = torch.empty_like(x)
        dscale = torch.empty_like(scale)
        dbias = torch.empty((F, C), device=x.device, dtype=torch.float32)
        stream = torch.musa.current_stream().musa_stream
        rc = _lib_norm.equiv_rmsnorm_bwd_f32_launch(
            dy.data_ptr(), x.data_ptr(), scale.data_ptr(),
            inv_rms.data_ptr(), mean0.data_ptr(),
            dx.data_ptr(), dscale.data_ptr(), dbias.data_ptr(),
            N, F, C, int(lmax), stream,
        )
        if rc != 0:
            raise RuntimeError(f"equiv_rmsnorm_bwd_f32_launch failed: {rc}")
        ctx.save_for_backward(dy, x, scale, inv_rms, mean0, balance_weight, expand_index)
        ctx.lmax = int(lmax)
        return dx, dscale, dbias

    @staticmethod
    def backward(ctx, h_dx, h_dscale, h_dbias):
        if h_dx is None and h_dscale is None and h_dbias is None:
            return None, None, None, None, None, None, None, None
        dy, x, scale, inv_rms, mean0, balance_weight, expand_index = ctx.saved_tensors
        xc = x.clone()
        xc[:, :1] -= mean0[:, None, :, None]
        r = inv_rms[:, None, :, None]
        r2 = r * r
        r3 = r2 * r
        r5 = r3 * r2
        w = balance_weight[None, :, None, None]

        p_h = None
        a = None
        if h_dx is not None:
            p_h = h_dx.clone()
            p_h[:, :1] -= p_h[:, :1].mean(dim=-1, keepdim=True)
            a = (p_h * xc * w).sum(dim=(1, 3), keepdim=True)

        S = torch.index_select(scale, 0, expand_index).unsqueeze(0)
        if p_h is not None:
            g_dy = r * S * (p_h - r2 * a * xc)
        else:
            g_dy = torch.zeros_like(dy)
        if h_dscale is not None:
            H_s = torch.index_select(h_dscale, 0, expand_index).unsqueeze(0)
            g_dy = g_dy + r * H_s * xc
        else:
            H_s = None
        if h_dbias is not None:
            g_dy[:, 0] = g_dy[:, 0] + h_dbias.unsqueeze(0)

        if p_h is not None:
            g_s_exp = r * dy * (p_h - r2 * a * xc)
            g_scale = torch.zeros_like(scale)
            g_scale.index_add_(0, expand_index, g_s_exp.sum(dim=0))
        else:
            g_scale = None

        if p_h is None and H_s is None:
            g_x = None
        else:
            p_v = None
            c_dot = None
            if H_s is not None:
                v = dy * H_s
                p_v = v.clone()
                p_v[:, :1] -= p_v[:, :1].mean(dim=-1, keepdim=True)
                c_dot = (v * xc).sum(dim=(1, 3), keepdim=True)
            if p_h is not None:
                u = dy * S
                p_u = u.clone()
                p_u[:, :1] -= p_u[:, :1].mean(dim=-1, keepdim=True)
                dot = (u * xc).sum(dim=(1, 3), keepdim=True)
                b_dot = (u * p_h).sum(dim=(1, 3), keepdim=True)
                if p_v is not None:
                    g_x = (
                        r * p_v
                        - r3 * a * p_u
                        - r3 * dot * w * p_h
                        + (-r3 * (b_dot + c_dot) + 3.0 * r5 * dot * a) * w * xc
                    )
                else:
                    g_x = (
                        -r3 * a * p_u
                        - r3 * dot * w * p_h
                        + (-r3 * b_dot + 3.0 * r5 * dot * a) * w * xc
                    )
            else:
                g_x = r * p_v - r3 * c_dot * w * xc

        return g_dy, g_x, g_scale, None, None, None, None, None


class _EquivRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bias, balance_weight, expand_index, lmax, eps):
        N, _, F, C = x.shape
        y = torch.empty_like(x)
        inv_rms = torch.empty((N, F), device=x.device, dtype=torch.float32)
        mean0 = torch.empty((N, F), device=x.device, dtype=torch.float32)
        stream = torch.musa.current_stream().musa_stream
        rc = _lib_norm.equiv_rmsnorm_fwd_f32_launch(
            x.data_ptr(), scale.data_ptr(), bias.data_ptr(),
            y.data_ptr(), inv_rms.data_ptr(), mean0.data_ptr(),
            N, F, C, int(lmax), float(eps), stream,
        )
        if rc != 0:
            raise RuntimeError(f"equiv_rmsnorm_fwd_f32_launch failed: {rc}")
        ctx.save_for_backward(x, scale, inv_rms, mean0, balance_weight, expand_index)
        ctx.lmax = int(lmax)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, scale, inv_rms, mean0, balance_weight, expand_index = ctx.saved_tensors
        dx, dscale, dbias = _EquivRMSNormBwdFn.apply(
            dy.contiguous(), x, scale, inv_rms, mean0, balance_weight, expand_index, ctx.lmax
        )
        return dx, dscale, dbias, None, None, None, None


def musa_equiv_rmsnorm(x, scale, bias, balance_weight, expand_index, lmax, eps):
    return _EquivRMSNormFn.apply(x, scale, bias, balance_weight, expand_index, lmax, eps)


def patch_dpa4_model(model):
    """Bind MUSA native flash_atten + segment_softmax + grid_pair + zonal_scatter + norm."""
    if not _SEZM_LIBS_AVAILABLE:
        return False
    from deepmd.pt_expt.descriptor.dpa4 import DescrptDPA4
    try:
        from deepmd.pt.model.descriptor.sezm_nn.so2 import cached_edge_csr as _sezm_cached_edge_csr
    except ImportError:
        _sezm_cached_edge_csr = None
    try:
        from deepmd.pt_expt.descriptor.dpa4_nn.edge_cache import cached_edge_csr as _dpa4_cached_edge_csr
    except ImportError:
        _dpa4_cached_edge_csr = None
    cached_edge_csr = _dpa4_cached_edge_csr or _sezm_cached_edge_csr
    # Bypass is_cuda & active_triton_level checks for MUSA segment_softmax via wrapper
    for m in model.modules():
        cls_name = type(m).__name__
        if isinstance(m, DescrptDPA4):
            for blk in m.blocks:
                sc = blk.so2_conv
                if getattr(sc, "_flash_atten_layout_ok", False):
                    sc._flash_atten_fn = musa_flash_atten_aggregate
                    sc._flash_atten_trains = True
                if getattr(sc, "compute_dtype", getattr(sc, "dtype", None)) is torch.float32 and sc.attn_n_focus * sc.n_atten_head <= 16:
                    # Override attention_weights to use musa_segment_softmax directly
                    def _make_aw(conv):
                        def _aw(attn_logits, edge_cache, dst, n_nodes, compute_dtype):
                            order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)
                            null_logit = torch.log(
                                torch.nn.functional.softplus(conv.adamw_attn_z_bias_raw.to(dtype=torch.float32))
                                + float(conv.eps)
                            ).reshape(-1)
                            n_ch = conv.attn_n_focus * conv.n_atten_head
                            n_edge = edge_cache.n_edge
                            alpha = musa_segment_softmax(
                                attn_logits.reshape(n_edge, n_ch).to(dtype=torch.float32),
                                edge_cache.edge_env.reshape(n_edge).to(dtype=torch.float32),
                                null_logit, order, row_ptr, dst
                            )
                            return alpha.to(dtype=attn_logits.dtype).reshape(n_edge, conv.attn_n_focus, conv.n_atten_head)
                        return _aw
                    sc.attention_weights = _make_aw(sc)
            m._packed_wigner_train = bool(m.blocks) and all(
                getattr(b.so2_conv, "_cuda_value_train", None) is not None
                and b.so2_conv._flash_atten_fn is not None
                and b.so2_conv._flash_atten_trains
                for b in m.blocks
            )
        elif cls_name in ("BaseGridNet", "S2GridNet") and hasattr(m, "projector") and hasattr(m.projector, "to_grid_mat"):
            to_gm = m.projector.to_grid_mat
            slots = int(to_gm.shape[1])
            is_f32 = (getattr(to_gm, "dtype", None) is torch.float32) or (str(getattr(to_gm, "dtype", "")) == "float32")
            if (
                is_f32
                and slots <= 12
                and slots in _GRID_PAIR_SUPPORTED_SLOTS
                and m.n_focus == 1
                and m.channels % 32 == 0
            ):
                m._grid_pair_fn = musa_grid_pair
                m._grid_pair_train_fn = musa_grid_pair_train
        elif cls_name == "GeometricInitialEmbedding" and hasattr(m, "forward_fused_scatter"):
            is_f32 = getattr(m, "dtype", None) in (None, torch.float32, "float32")
            if 1 <= m.lmax <= 6 and is_f32:
                m._cuda_scatter = True
                m._can_fuse_scatter = lambda zc: (
                    zc.device.type == "musa" and zc.dtype is torch.float32
                )
                def _make_fs():
                    def _fs(n_nodes, edge_cache, radial_feat, zonal_coupling):
                        order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)
                        return musa_zonal_scatter(
                            zonal_coupling.contiguous(),
                            radial_feat.contiguous(),
                            edge_cache.dst,
                            order,
                            row_ptr,
                            edge_cache.inv_sqrt_deg.reshape(-1),
                            n_nodes,
                        )
                    return _fs
                m.forward_fused_scatter = _make_fs()
        elif cls_name == "EquivariantRMSNorm" and hasattr(m, "adam_scale") and hasattr(m, "bias"):
            if (
                isinstance(m.adam_scale, torch.Tensor)
                and m.adam_scale.dtype is torch.float32
                and m.adam_scale.device.type == "musa"
            ):
                norm_cls = type(m)
                def _make_norm_fwd(mod, cls):
                    bw_t = torch.as_tensor(mod.balance_weight, device=mod.adam_scale.device, dtype=torch.float32)
                    ei_t = torch.as_tensor(mod.expand_index, device=mod.adam_scale.device, dtype=torch.int64)
                    def _norm_fwd(x):
                        if x.device.type != "musa" or x.shape[0] == 0:
                            return cls.forward(mod, x)
                        in_dtype = x.dtype
                        out = musa_equiv_rmsnorm(
                            x.to(dtype=torch.float32).contiguous(),
                            mod.adam_scale.contiguous(),
                            mod.bias.contiguous(),
                            bw_t,
                            ei_t,
                            mod.lmax,
                            mod.eps,
                        )
                        return out.to(dtype=in_dtype)
                    return _norm_fwd
                m.forward = _make_norm_fwd(m, norm_cls)
