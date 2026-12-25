#include <musa.h>
#include "sezm_mubin_load.h"
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

std::once_flag g_mod_once;
MUmodule g_mod = nullptr;
std::mutex g_fn_mu;
std::unordered_map<std::string, MUfunction> g_fns;

std::once_flag g_blas_once;
mublasHandle_t g_blas = nullptr;

void init_mod() {
    if (sezm_load_mubin(&g_mod, "sezm_mixing.mubin", (void*)&init_mod) != MUSA_SUCCESS) {
        g_mod = nullptr;
    }
}

MUfunction get_fn(const char* name) {
    std::call_once(g_mod_once, init_mod);
    if (!g_mod) return nullptr;
    std::lock_guard<std::mutex> lock(g_fn_mu);
    auto it = g_fns.find(name);
    if (it != g_fns.end()) return it->second;
    MUfunction f = nullptr;
    if (muModuleGetFunction(&f, g_mod, name) != MUSA_SUCCESS) return nullptr;
    g_fns.emplace(name, f);
    return f;
}

void init_blas() {
    if (mublasCreate(&g_blas) != MUBLAS_STATUS_SUCCESS) g_blas = nullptr;
}

using bmm_cb_t = int (*)(
    uintptr_t, uintptr_t, uintptr_t, uintptr_t,
    int, long, long, long,
    long, long, long, long,
    long, long, long, long,
    int, int, uintptr_t, size_t, uintptr_t);
using wgrad_cb_t = int (*)(
    uintptr_t, uintptr_t, uintptr_t,
    int, long, long, long,
    long, long, long,
    long, long, long,
    int, uintptr_t, size_t, uintptr_t);
bmm_cb_t g_bmm_cb = nullptr;
wgrad_cb_t g_wgrad_cb = nullptr;
bmm_cb_t g_bmm_bf16_cb = nullptr;
wgrad_cb_t g_wgrad_bf16_cb = nullptr;

}  // namespace

extern "C" void sezm_mixing_set_bmm_cb(bmm_cb_t cb) { g_bmm_cb = cb; }
extern "C" void sezm_mixing_set_wgrad_cb(wgrad_cb_t cb) { g_wgrad_cb = cb; }
extern "C" void sezm_mixing_set_bmm_bf16_cb(bmm_cb_t cb) { g_bmm_bf16_cb = cb; }
extern "C" void sezm_mixing_set_wgrad_bf16_cb(wgrad_cb_t cb) { g_wgrad_bf16_cb = cb; }

extern "C" int lt_block_bmm_f32(
    uintptr_t A, uintptr_t B, uintptr_t C, uintptr_t D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd,
    int trans_b, int add, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    (void)workspace; (void)ws_bytes;
    if (g_bmm_cb) {
        int cb_rc = g_bmm_cb(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd, trans_b, add, workspace, ws_bytes, stream);
        if (cb_rc != -999) return cb_rc;
    }
    if (M >= 1024 && N <= 2048 && K <= 2048) {
        if ((N & 31) == 0 && (K & 15) == 0 &&
            (lda & 3) == 0 && (ldb & 3) == 0 && (sa & 3) == 0 && (sb & 3) == 0 &&
            (((A | B) & 15) == 0)) {
            const bool use64 = (N >= 128 && (N & 63) == 0);
            const char* kname = use64
                ? (trans_b ? (add ? "bmm_64x64_t1" : "bmm_64x64_t0") : (add ? "bmm_64x64_n1" : "bmm_64x64_n0"))
                : (trans_b ? (add ? "bmm_64x32_t1" : "bmm_64x32_t0") : (add ? "bmm_64x32_n1" : "bmm_64x32_n0"));
            MUfunction bmm_fn = get_fn(kname);
            if (bmm_fn) {
                unsigned tiles_m = (unsigned)((M + 63) / 64);
                unsigned tiles_n = use64 ? (unsigned)(N >> 6) : (unsigned)(N >> 5);
                void* args[] = {&A, &B, &C, &D, &batch, &M, &N, &K, &lda, &ldb, &ldc, &ldd, &sa, &sb, &sc, &sd};
                return (int)muLaunchKernel(bmm_fn, tiles_m * tiles_n, (unsigned)batch, 1, 256, 1, 1, 0,
                    reinterpret_cast<MUstream>(stream), args, nullptr);
            }
        }
        MUfunction bmm_fn = get_fn("bmm_fused_add_f32");
        if (bmm_fn) {
            unsigned tiles_m = (unsigned)((M + 63) / 64);
            unsigned tiles_n = (unsigned)((N + 31) / 32);
            void* args[] = {&A, &B, &C, &D, &batch, &M, &N, &K, &lda, &ldb, &ldc, &ldd, &sa, &sb, &sc, &sd, &trans_b, &add};
            return (int)muLaunchKernel(bmm_fn, tiles_m * tiles_n, (unsigned)batch, 1, 256, 1, 1, 0,
                reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    std::call_once(g_blas_once, init_blas);
    if (!g_blas) return -10;
    mublasSetStream(g_blas, reinterpret_cast<musaStream_t>(stream));
    const float one = 1.0f;
    mublasOperation_t tb_col = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    const size_t tmp_bytes = (size_t)batch * (size_t)M * (size_t)N * sizeof(float);
    if (add && workspace != 0 && ws_bytes >= tmp_bytes) {
        const float zero = 0.0f;
        mublasStatus_t st = mublasSgemmStridedBatched(
            g_blas, tb_col, MUBLAS_OP_N,
            (int)N, (int)M, (int)K,
            &one,
            reinterpret_cast<const float*>(B), (int)ldb, (long long)sb,
            reinterpret_cast<const float*>(A), (int)lda, (long long)sa,
            &zero,
            reinterpret_cast<float*>(workspace), (int)N, (long long)(M * N),
            batch);
        if (st != MUBLAS_STATUS_SUCCESS) return -(100 + (int)st);
        const bool vec4_ok = ((N & 3) == 0) && ((ldc & 3) == 0) && ((ldd & 3) == 0) &&
                             ((sc & 3) == 0) && ((sd & 3) == 0) &&
                             (((C | workspace | D) & 15) == 0);
        if (vec4_ok) {
            MUfunction add_fn = get_fn("mix_add_2d_vec4_f32");
            if (!add_fn) return -1;
            long N4 = N >> 2;
            long ldc4 = ldc >> 2;
            long ldw4 = N4;
            long ldd4 = ldd >> 2;
            long sc4 = sc >> 2;
            long sw4 = (M * N) >> 2;
            long sd4 = sd >> 2;
            void* args[] = {&C, &workspace, &D, &batch, &M, &N4, &ldc4, &ldw4, &ldd4, &sc4, &sw4, &sd4};
            unsigned gx = (unsigned)((M + 7) / 8);
            unsigned gy = (unsigned)batch * (unsigned)((N4 + 31) / 32);
            return (int)muLaunchKernel(add_fn, gx, gy, 1, 32, 8, 1, 0,
                reinterpret_cast<MUstream>(stream), args, nullptr);
        }
        MUfunction add_fn = get_fn("mix_add_2d_f32");
        if (!add_fn) return -1;
        const long total = (long)batch * M * N;
        long ldw = N;
        long sw = M * N;
        void* args[] = {&C, &workspace, &D, &batch, &M, &N, &ldc, &ldw, &ldd, &sc, &sw, &sd};
        unsigned grid = (unsigned)((total + 255) / 256);
        return (int)muLaunchKernel(add_fn, grid, 1, 1, 256, 1, 1, 0,
            reinterpret_cast<MUstream>(stream), args, nullptr);
    }
    if (add && C != D) {
        MUfunction copy = get_fn("mix_copy_2d_f32");
        if (!copy) return -1;
        const long total = (long)batch * M * N;
        void* args[] = {&C, &D, &batch, &M, &N, &ldc, &ldd, &sc, &sd};
        unsigned grid = (unsigned)((total + 255) / 256);
        MUresult copy_rc = muLaunchKernel(copy, grid, 1, 1, 256, 1, 1, 0,
            reinterpret_cast<MUstream>(stream), args, nullptr);
        if (copy_rc != MUSA_SUCCESS) return (int)copy_rc;
    }
    const float beta = add ? 1.0f : 0.0f;
    mublasStatus_t st = mublasSgemmStridedBatched(
        g_blas, tb_col, MUBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &one,
        reinterpret_cast<const float*>(B), (int)ldb, (long long)sb,
        reinterpret_cast<const float*>(A), (int)lda, (long long)sa,
        &beta,
        reinterpret_cast<float*>(D), (int)ldd, (long long)sd,
        batch);
    return (st == MUBLAS_STATUS_SUCCESS) ? 0 : -(100 + (int)st);
}

extern "C" int lt_weight_grad_f32(
    uintptr_t A, uintptr_t B, uintptr_t C,
    int batch, long m, long n, long K,
    long lda, long ldb, long ldc,
    long sa, long sb, long sc,
    int accumulate, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    if (g_wgrad_cb) {
        int cb_rc = g_wgrad_cb(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, accumulate, workspace, ws_bytes, stream);
        if (cb_rc != -999) return cb_rc;
    }
    if (batch >= 1 && K >= 4096 && workspace != 0 && m <= 2048 && n <= 2048 &&
        (m & 3) == 0 && (n & 3) == 0 && (lda & 3) == 0 && (ldb & 3) == 0 &&
        (sa & 3) == 0 && (sb & 3) == 0 && (((A | B) & 15) == 0)) {
        const bool use32 = (m <= 64 && n <= 64 && (m & 31) == 0 && (n & 31) == 0);
        size_t slice_bytes = (size_t)batch * (size_t)m * (size_t)n * sizeof(float);
        int sk = (int)(ws_bytes / slice_bytes);
        if (sk > 56) sk = 56;
        if (sk >= 1) {
            MUfunction f1 = get_fn(use32 ? "gemm_tn_splitk_vec4_s1_f32" : "wgrad_64x64_reg_s1");
            MUfunction f2 = get_fn("gemm_tn_splitk_s2_f32");
            if (f1 && f2) {
                unsigned tiles_m = use32 ? (unsigned)(m >> 5) : (unsigned)((m + 63) >> 6);
                unsigned tiles_n = use32 ? (unsigned)(n >> 5) : (unsigned)((n + 63) >> 6);
                unsigned grid1_x = tiles_m * tiles_n;
                unsigned grid1_y = (unsigned)(batch * sk);
                void* a1[] = {&A, &B, &workspace, &batch, &m, &n, &K, &lda, &ldb, &sa, &sb, &sk};
                MUresult r1 = muLaunchKernel(f1, grid1_x, grid1_y, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), a1, nullptr);
                if (r1 != MUSA_SUCCESS) return (int)r1;
                long total = (long)batch * m * n;
                unsigned grid2 = (unsigned)((total + 255) / 256);
                void* a2[] = {&workspace, &C, &batch, &m, &n, &ldc, &sc, &sk, &accumulate};
                return (int)muLaunchKernel(f2, grid2, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), a2, nullptr);
            }
        }
    }
    if (batch >= 1 && K >= 4096 && workspace != 0 && m <= 128 && n <= 128) {
        int sk = 64;
        while (sk > 1 && (size_t)batch * (size_t)sk * (size_t)m * (size_t)n * sizeof(float) > ws_bytes) {
            sk >>= 1;
        }
        MUfunction f1 = get_fn("gemm_tn_splitk_s1_f32");
        MUfunction f2 = get_fn("gemm_tn_splitk_s2_f32");
        if (f1 && f2 && sk >= 2) {
            unsigned tiles_m = (unsigned)((m + 15) / 16);
            unsigned tiles_n = (unsigned)((n + 15) / 16);
            unsigned grid1_x = tiles_m * tiles_n;
            unsigned grid1_y = (unsigned)(batch * sk);
            void* a1[] = {&A, &B, &workspace, &batch, &m, &n, &K, &lda, &ldb, &sa, &sb, &sk};
            MUresult r1 = muLaunchKernel(f1, grid1_x, grid1_y, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), a1, nullptr);
            if (r1 != MUSA_SUCCESS) return (int)r1;
            long total = (long)batch * m * n;
            unsigned grid2 = (unsigned)((total + 255) / 256);
            void* a2[] = {&workspace, &C, &batch, &m, &n, &ldc, &sc, &sk, &accumulate};
            return (int)muLaunchKernel(f2, grid2, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), a2, nullptr);
        }
    }
    (void)workspace; (void)ws_bytes;
    std::call_once(g_blas_once, init_blas);
    if (!g_blas) return -10;
    mublasSetStream(g_blas, reinterpret_cast<musaStream_t>(stream));
    const float one = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    mublasStatus_t st = mublasSgemmStridedBatched(
        g_blas, MUBLAS_OP_N, MUBLAS_OP_T,
        (int)n, (int)m, (int)K,
        &one,
        reinterpret_cast<const float*>(B), (int)ldb, (long long)sb,
        reinterpret_cast<const float*>(A), (int)lda, (long long)sa,
        &beta,
        reinterpret_cast<float*>(C), (int)ldc, (long long)sc,
        batch);
    return (st == MUBLAS_STATUS_SUCCESS) ? 0 : -(100 + (int)st);
}

extern "C" int mix_gate_fwd_f32(
    uintptr_t u, uintptr_t z, uintptr_t gate_logit, uintptr_t u_next,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn("mixing_gate_fwd_fe_f32");
        if (ff) {
            void* args[] = {&u, &z, &gate_logit, &u_next, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_gate_fwd_f32");
    if (!f) return -1;
    void* args[] = {&u, &z, &gate_logit, &u_next, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    unsigned grid = (unsigned)((fe_total + 7) / 8);
    return (int)muLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mix_final_f32(
    uintptr_t u, uintptr_t z, uintptr_t alpha, uintptr_t out,
    long total, long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    if (n_focus == 1 && !apply_alpha && (total & 3) == 0) {
        MUfunction f4 = get_fn("mixing_final_f1_noalpha_f32");
        if (f4) {
            long total4 = total >> 2;
            void* args4[] = {&u, &z, &out, &total4};
            unsigned grid4 = (unsigned)((total4 + 255) / 256);
            return (int)muLaunchKernel(f4, grid4, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args4, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_final_f32");
    if (!f) return -1;
    void* args[] = {&u, &z, &alpha, &out, &total, &n_edge, &n_focus, &row_w, &apply_alpha};
    unsigned grid = (unsigned)(n_edge * n_focus);
    unsigned bdim = ((row_w & 3) == 0 && (row_w >> 2) <= 64) ? 64u : 256u;
    return (int)muLaunchKernel(f, grid, 1, 1, bdim, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mix_gate_bwd_f32(
    int preserve_gate_logit,
    uintptr_t g, uintptr_t z, uintptr_t gate_logit, uintptr_t u_next,
    uintptr_t grad_u_up, uintptr_t grad_z_up, uintptr_t gz, uintptr_t glogit, uintptr_t u_prev,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn(preserve_gate_logit ? "mixing_gate_bwd_fe_f32_p1" : "mixing_gate_bwd_fe_f32_p0");
        if (ff) {
            void* args[] = {&g, &z, &gate_logit, &u_next, &grad_u_up, &grad_z_up, &gz, &glogit, &u_prev, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn(preserve_gate_logit ? "mixing_gate_bwd_f32_p1" : "mixing_gate_bwd_f32_p0");
    if (!f) return -1;
    void* args[] = {&g, &z, &gate_logit, &u_next, &grad_u_up, &grad_z_up, &gz, &glogit, &u_prev, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    unsigned grid = (unsigned)((fe_total + 7) / 8);
    return (int)muLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mix_2nd_gate_f32(
    uintptr_t hz, uintptr_t hq_eff, uintptr_t g, uintptr_t z, uintptr_t gate_logit,
    uintptr_t grad_gz_up, uintptr_t head, uintptr_t dz, uintptr_t dq,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn("mixing_2nd_gate_fe_f32");
        if (ff) {
            void* args[] = {&hz, &hq_eff, &g, &z, &gate_logit, &grad_gz_up, &head, &dz, &dq, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_2nd_gate_f32");
    if (!f) return -1;
    void* args[] = {&hz, &hq_eff, &g, &z, &gate_logit, &grad_gz_up, &head, &dz, &dq, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    unsigned grid = (unsigned)((fe_total + 7) / 8);
    return (int)muLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mix_2nd_final_f32(
    uintptr_t h, uintptr_t final_buf, uintptr_t grad_out, uintptr_t x_local,
    uintptr_t alpha, uintptr_t gg_scale, uintptr_t grad_grad_out,
    uintptr_t grad_x_local_out, uintptr_t grad_alpha_in,
    long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    MUfunction f = get_fn("mixing_2nd_final_f32");
    if (!f) return -1;
    void* args[] = {&h, &final_buf, &grad_out, &x_local, &alpha, &gg_scale, &grad_grad_out, &grad_x_local_out, &grad_alpha_in, &n_edge, &n_focus, &row_w, &apply_alpha};
    const bool fast4 = ((row_w & 3) == 0 && (row_w >> 2) <= 64);
    unsigned grid = fast4 ? (unsigned)((n_edge * n_focus + 3) / 4) : (unsigned)(n_edge * n_focus);
    return (int)muLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mix_entry_bwd_f32(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t alpha,
    uintptr_t g_focus, uintptr_t grad_alpha,
    long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    MUfunction f = get_fn("mixing_entry_bwd_f32");
    if (!f) return -1;
    void* args[] = {&grad_out, &x_local, &alpha, &g_focus, &grad_alpha, &n_edge, &n_focus, &row_w, &apply_alpha};
    unsigned grid = (unsigned)(n_edge * n_focus);
    unsigned bdim = ((row_w & 3) == 0 && (row_w >> 2) <= 64) ? 64u : 256u;
    return (int)muLaunchKernel(f, grid, 1, 1, bdim, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mixing_fwd_f32(
    uintptr_t u0, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all,
    uintptr_t x_local, uintptr_t z_all, uintptr_t u_final,
    uintptr_t u_ping, uintptr_t u_pong, uintptr_t gate_logit, uintptr_t act_scratch,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uintptr_t stream) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t z_layer_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(float);
    const size_t w0_layer_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(float);
    const size_t w1_layer_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(float);
    const size_t gw_layer_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(float);

    uintptr_t u_cur = u0;
    uintptr_t u_nxt = (G == 1) ? u_final : u_ping;
    for (int g = 0; g < G; ++g) {
        uintptr_t zg = z_all + (size_t)g * z_layer_bytes;
        uintptr_t w0g = w0_all + (size_t)g * w0_layer_bytes;
        uintptr_t w1g = w1_all + (size_t)g * w1_layer_bytes;
        uintptr_t gwg = gw_all + (size_t)g * gw_layer_bytes;
        if (g == G - 1) u_nxt = u_final;
        int rc = lt_block_bmm_f32(
            u_cur, w0g, 0, zg,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            u_cur + (size_t)m0 * sizeof(float), w1g, 0, zg + (size_t)m0 * sizeof(float),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            zg, gwg, 0, gate_logit,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = mix_gate_fwd_f32(u_cur, zg, gate_logit, u_nxt, total_gate, L, cf, stream);
        if (rc) return rc;
        u_cur = u_nxt;
        u_nxt = (u_cur == u_ping) ? u_pong : u_ping;
    }
    if (G == 0) {
        musaMemcpyAsync(reinterpret_cast<void*>(u_final), reinterpret_cast<const void*>(u0),
                        z_layer_bytes, musaMemcpyDeviceToDevice, reinterpret_cast<musaStream_t>(stream));
        u_cur = u_final;
    }
    uintptr_t w0_last = w0_all + (size_t)G * w0_layer_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_layer_bytes;
    int rc = lt_block_bmm_f32(
        u_cur, w0_last, 0, act_scratch,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_f32(
        u_cur + (size_t)m0 * sizeof(float), w1_last, 0, act_scratch + (size_t)m0 * sizeof(float),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    return mix_final_f32(u_cur, act_scratch, alpha, x_local, (long)F * E * row_w, E, F, (int)row_w, apply_alpha, stream);
}

extern "C" int mixing_bwd_h_f32(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t z_all, uintptr_t u_final, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all, uintptr_t u0,
    uintptr_t g_cur_out, uintptr_t grad_alpha,
    uintptr_t grad_w0, uintptr_t grad_w1, uintptr_t grad_gw,
    uintptr_t upstream_all, uintptr_t grad_z_all, uintptr_t kept_gl_all,
    uintptr_t g_focus, uintptr_t u_pong, uintptr_t gl_scratch, uintptr_t glogit_scratch,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uint8_t with_weights, uint8_t keep_state,
    uintptr_t stream, uintptr_t h_z, uintptr_t h_uf) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t act_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(float);
    const size_t gl_bytes = (size_t)F * (size_t)E * (size_t)lg * sizeof(float);
    const size_t w0_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(float);
    const size_t w1_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(float);
    const size_t gw_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(float);

    int rc = mix_entry_bwd_f32(grad_out, x_local, alpha, g_focus, grad_alpha, E, F, (int)row_w, apply_alpha, stream);
    if (rc) return rc;

    uintptr_t g_cur = (keep_state && G > 0) ? (upstream_all + (size_t)(G - 1) * act_bytes) : g_cur_out;
    uintptr_t w0_last = w0_all + (size_t)G * w0_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_bytes;
    rc = lt_block_bmm_f32(
        g_focus, w0_last, g_focus, g_cur,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        1, 1, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_f32(
        g_focus + (size_t)m0 * sizeof(float), w1_last,
        g_focus + (size_t)m0 * sizeof(float), g_cur + (size_t)m0 * sizeof(float),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        1, 1, workspace, ws_bytes, stream);
    if (rc) return rc;

    if (with_weights) {
        rc = lt_weight_grad_f32(
            u_final, g_focus, grad_w0 + (size_t)G * w0_bytes,
            F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_f32(
            u_final + (size_t)m0 * sizeof(float), g_focus + (size_t)m0 * sizeof(float), grad_w1 + (size_t)G * w1_bytes,
            F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
    }

    uintptr_t u_ping = g_focus;
    uintptr_t u_next = u_final;
    for (int layer = G - 1; layer >= 0; --layer) {
        uintptr_t z = z_all + (size_t)layer * act_bytes;
        uintptr_t gw_l = gw_all + (size_t)layer * gw_bytes;
        uintptr_t gl = keep_state ? (kept_gl_all + (size_t)layer * gl_bytes) : gl_scratch;
        rc = lt_block_bmm_f32(
            z, gw_l, 0, gl,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;

        uintptr_t gz = grad_z_all + (keep_state ? (size_t)layer * act_bytes : 0);
        uintptr_t glogit = keep_state ? glogit_scratch : gl;
        const bool exact_bottom = (layer == 0 && u0 != 0);
        uintptr_t u_prev = exact_bottom ? 0 : (((G - 1 - layer) % 2 == 0) ? u_ping : u_pong);
        uintptr_t gu_up = (h_uf != 0 && layer == G - 1) ? h_uf : 0;
        uintptr_t gz_up = (h_z != 0) ? (h_z + (size_t)layer * act_bytes) : 0;
        rc = mix_gate_bwd_f32(
            keep_state ? 1 : 0, g_cur, z, gl, u_next,
            gu_up, gz_up, gz, keep_state ? glogit : 0, u_prev,
            total_gate, L, cf, stream);
        if (rc) return rc;

        rc = lt_block_bmm_f32(
            glogit, gw_l, gz, gz,
            F, E, cf, lg, lg, lg, row_w, row_w,
            E * lg, cf * lg, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;

        uintptr_t u_in = exact_bottom ? u0 : u_prev;
        if (with_weights) {
            rc = lt_weight_grad_f32(
                u_in, gz, grad_w0 + (size_t)layer * w0_bytes,
                F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
            rc = lt_weight_grad_f32(
                u_in + (size_t)m0 * sizeof(float), gz + (size_t)m0 * sizeof(float), grad_w1 + (size_t)layer * w1_bytes,
                F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
            rc = lt_weight_grad_f32(
                z, glogit, grad_gw + (size_t)layer * gw_bytes,
                F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
        }

        uintptr_t g_next = (layer == 0) ? g_cur_out : (keep_state ? (upstream_all + (size_t)(layer - 1) * act_bytes) : g_cur_out);
        uintptr_t w0_l = w0_all + (size_t)layer * w0_bytes;
        uintptr_t w1_l = w1_all + (size_t)layer * w1_bytes;
        rc = lt_block_bmm_f32(
            gz, w0_l, g_cur, g_next,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            gz + (size_t)m0 * sizeof(float), w1_l,
            g_cur + (size_t)m0 * sizeof(float), g_next + (size_t)m0 * sizeof(float),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        g_cur = g_next;
        u_next = u_in;
    }
    return 0;
}

extern "C" int mixing_bwd_f32(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t z_all, uintptr_t u_final, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all, uintptr_t u0,
    uintptr_t g_cur_out, uintptr_t grad_alpha,
    uintptr_t grad_w0, uintptr_t grad_w1, uintptr_t grad_gw,
    uintptr_t upstream_all, uintptr_t grad_z_all, uintptr_t kept_gl_all,
    uintptr_t g_focus, uintptr_t u_pong, uintptr_t gl_scratch, uintptr_t glogit_scratch,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uint8_t with_weights, uint8_t keep_state,
    uintptr_t stream) {
    return mixing_bwd_h_f32(
        grad_out, x_local, z_all, u_final, alpha, w0_all, w1_all, gw_all, u0,
        g_cur_out, grad_alpha, grad_w0, grad_w1, grad_gw,
        upstream_all, grad_z_all, kept_gl_all, g_focus, u_pong, gl_scratch, glogit_scratch,
        workspace, ws_bytes, G, F, E, L, cf, apply_alpha, with_weights, keep_state, stream, 0, 0);
}

extern "C" int mixing_bwd2_f32(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t z_all, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all,
    uintptr_t h_u0_inout, uintptr_t upstream_all, uintptr_t grad_z_all, uintptr_t gate_logit_all,
    uintptr_t gg_scale,
    uintptr_t grad_grad_out, uintptr_t grad_z_out, uintptr_t grad_alpha_in,
    uintptr_t grad_w0_out, uintptr_t grad_w1_out, uintptr_t grad_gw_out, uintptr_t grad_x_local_out,
    uintptr_t hgz, uintptr_t hq_eff, uintptr_t dq,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uintptr_t stream) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t act_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(float);
    const size_t gl_bytes = (size_t)F * (size_t)E * (size_t)lg * sizeof(float);
    const size_t w0_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(float);
    const size_t w1_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(float);
    const size_t gw_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(float);

    for (int layer = 0; layer < G; ++layer) {
        uintptr_t z = z_all + (size_t)layer * act_bytes;
        uintptr_t gz = grad_z_all + (size_t)layer * act_bytes;
        uintptr_t gl = gate_logit_all + (size_t)layer * gl_bytes;
        uintptr_t up = upstream_all + (size_t)layer * act_bytes;
        uintptr_t w0_l = w0_all + (size_t)layer * w0_bytes;
        uintptr_t w1_l = w1_all + (size_t)layer * w1_bytes;
        uintptr_t gw_l = gw_all + (size_t)layer * gw_bytes;
        uintptr_t gz_out_l = grad_z_out + (size_t)layer * act_bytes;

        int rc = lt_block_bmm_f32(
            h_u0_inout, w0_l, 0, hgz,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            h_u0_inout + (size_t)m0 * sizeof(float), w1_l, 0, hgz + (size_t)m0 * sizeof(float),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            hgz, gw_l, 0, hq_eff,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_f32(
            h_u0_inout, gz, grad_w0_out + (size_t)layer * w0_bytes,
            F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_f32(
            h_u0_inout + (size_t)m0 * sizeof(float), gz + (size_t)m0 * sizeof(float), grad_w1_out + (size_t)layer * w1_bytes,
            F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = mix_2nd_gate_f32(hgz, hq_eff, up, z, gl, 0, h_u0_inout, gz_out_l, dq, total_gate, L, cf, stream);
        if (rc) return rc;
        rc = lt_block_bmm_f32(
            dq, gw_l, gz_out_l, gz_out_l,
            F, E, cf, lg, lg, lg, row_w, row_w,
            E * lg, cf * lg, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_f32(
            z, dq, grad_gw_out + (size_t)layer * gw_bytes,
            F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_f32(
            hgz, hq_eff, grad_gw_out + (size_t)layer * gw_bytes,
            F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
    }

    uintptr_t w0_last = w0_all + (size_t)G * w0_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_bytes;
    int rc = lt_block_bmm_f32(
        h_u0_inout, w0_last, 0, hgz,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_f32(
        h_u0_inout + (size_t)m0 * sizeof(float), w1_last, 0, hgz + (size_t)m0 * sizeof(float),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = mix_2nd_final_f32(
        h_u0_inout, hgz, grad_out, x_local, alpha, gg_scale,
        grad_grad_out, grad_x_local_out, grad_alpha_in,
        E, F, (int)row_w, apply_alpha, stream);
    if (rc) return rc;
    rc = lt_weight_grad_f32(
        h_u0_inout, hgz, grad_w0_out + (size_t)G * w0_bytes,
        F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    return lt_weight_grad_f32(
        h_u0_inout + (size_t)m0 * sizeof(float), hgz + (size_t)m0 * sizeof(float), grad_w1_out + (size_t)G * w1_bytes,
        F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
}

static int lt_block_bmm_bf16(
    uintptr_t A, uintptr_t B, uintptr_t C, uintptr_t D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd,
    int trans_b, int add, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    if (!g_bmm_bf16_cb) return -200;
    return g_bmm_bf16_cb(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd, trans_b, add, workspace, ws_bytes, stream);
}

static int lt_weight_grad_bf16(
    uintptr_t A, uintptr_t B, uintptr_t C,
    int batch, long m, long n, long K,
    long lda, long ldb, long ldc,
    long sa, long sb, long sc,
    int accumulate, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    if (!g_wgrad_bf16_cb) return -201;
    return g_wgrad_bf16_cb(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, accumulate, workspace, ws_bytes, stream);
}

static int mix_gate_fwd_bf16(
    uintptr_t u, uintptr_t z, uintptr_t gate_logit, uintptr_t u_next,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn("mixing_gate_fwd_fe_bf16");
        if (ff) {
            void* args[] = {&u, &z, &gate_logit, &u_next, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_gate_fwd_bf16");
    if (!f) return -1;
    void* args[] = {&u, &z, &gate_logit, &u_next, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    return (int)muLaunchKernel(f, (unsigned)((fe_total + 7) / 8), 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

static int mix_final_bf16(
    uintptr_t u, uintptr_t z, uintptr_t alpha, uintptr_t out,
    long total, long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    if (n_focus == 1 && !apply_alpha && (total & 7) == 0) {
        MUfunction f8 = get_fn("mixing_final_f1_noalpha_bf16");
        if (f8) {
            long total8 = total >> 3;
            void* args8[] = {&u, &z, &out, &total8};
            unsigned grid8 = (unsigned)((total8 + 255) / 256);
            return (int)muLaunchKernel(f8, grid8, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args8, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_final_bf16");
    if (!f) return -1;
    void* args[] = {&u, &z, &alpha, &out, &total, &n_edge, &n_focus, &row_w, &apply_alpha};
    unsigned grid_x = ((row_w & 7) == 0 && (row_w >> 3) <= 64)
        ? (unsigned)((n_edge * n_focus + 3) / 4)
        : (unsigned)(n_edge * n_focus);
    return (int)muLaunchKernel(f, grid_x, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

static int mix_gate_bwd_bf16(
    int preserve_gate_logit,
    uintptr_t g, uintptr_t z, uintptr_t gate_logit, uintptr_t u_next,
    uintptr_t grad_u_up, uintptr_t grad_z_up, uintptr_t gz, uintptr_t glogit, uintptr_t u_prev,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn(preserve_gate_logit ? "mixing_gate_bwd_fe_bf16_p1" : "mixing_gate_bwd_fe_bf16_p0");
        if (ff) {
            void* args[] = {&g, &z, &gate_logit, &u_next, &grad_u_up, &grad_z_up, &gz, &glogit, &u_prev, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn(preserve_gate_logit ? "mixing_gate_bwd_bf16_p1" : "mixing_gate_bwd_bf16_p0");
    if (!f) return -1;
    void* args[] = {&g, &z, &gate_logit, &u_next, &grad_u_up, &grad_z_up, &gz, &glogit, &u_prev, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    return (int)muLaunchKernel(f, (unsigned)((fe_total + 7) / 8), 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

static int mix_2nd_gate_bf16(
    uintptr_t hz, uintptr_t hq_eff, uintptr_t g, uintptr_t z, uintptr_t gate_logit,
    uintptr_t grad_gz_up, uintptr_t head, uintptr_t dz, uintptr_t dq,
    long total, int lmax, int cf, uintptr_t stream) {
    int blk = (lmax + 1) * cf;
    if (blk <= 256 && (total % blk) == 0) {
        MUfunction ff = get_fn("mixing_2nd_gate_fe_bf16");
        if (ff) {
            void* args[] = {&hz, &hq_eff, &g, &z, &gate_logit, &grad_gz_up, &head, &dz, &dq, &lmax, &cf};
            unsigned grid = (unsigned)(total / blk);
            return (int)muLaunchKernel(ff, grid, 1, 1, (unsigned)blk, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    MUfunction f = get_fn("mixing_2nd_gate_bf16");
    if (!f) return -1;
    void* args[] = {&hz, &hq_eff, &g, &z, &gate_logit, &grad_gz_up, &head, &dz, &dq, &total, &lmax, &cf};
    long fe_total = total / ((long)(lmax + 1) * cf);
    return (int)muLaunchKernel(f, (unsigned)((fe_total + 7) / 8), 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

static int mix_2nd_final_bf16(
    uintptr_t h, uintptr_t final_buf, uintptr_t grad_out, uintptr_t x_local,
    uintptr_t alpha, uintptr_t gg_scale, uintptr_t grad_grad_out,
    uintptr_t grad_x_local_out, uintptr_t grad_alpha_in,
    long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    MUfunction f = get_fn("mixing_2nd_final_bf16");
    if (!f) return -1;
    void* args[] = {&h, &final_buf, &grad_out, &x_local, &alpha, &gg_scale, &grad_grad_out, &grad_x_local_out, &grad_alpha_in, &n_edge, &n_focus, &row_w, &apply_alpha};
    unsigned grid_x = ((row_w & 7) == 0 && (row_w >> 3) <= 64)
        ? (unsigned)((n_edge * n_focus + 3) / 4)
        : (unsigned)(n_edge * n_focus);
    return (int)muLaunchKernel(f, grid_x, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

static int mix_entry_bwd_bf16(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t alpha,
    uintptr_t g_focus, uintptr_t grad_alpha,
    long n_edge, int n_focus, int row_w, uint8_t apply_alpha, uintptr_t stream) {
    MUfunction f = get_fn("mixing_entry_bwd_bf16");
    if (!f) return -1;
    void* args[] = {&grad_out, &x_local, &alpha, &g_focus, &grad_alpha, &n_edge, &n_focus, &row_w, &apply_alpha};
    unsigned grid_x = ((row_w & 7) == 0 && (row_w >> 3) <= 64)
        ? (unsigned)((n_edge * n_focus + 3) / 4)
        : (unsigned)(n_edge * n_focus);
    return (int)muLaunchKernel(f, grid_x, 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int mixing_fwd_bf16(
    uintptr_t u0, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all,
    uintptr_t x_local, uintptr_t z_all, uintptr_t u_final,
    uintptr_t u_ping, uintptr_t u_pong, uintptr_t gate_logit, uintptr_t act_scratch,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uintptr_t stream) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t z_layer_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(uint16_t);
    const size_t w0_layer_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(uint16_t);
    const size_t w1_layer_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(uint16_t);
    const size_t gw_layer_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(uint16_t);

    uintptr_t u_cur = u0;
    uintptr_t u_nxt = (G == 1) ? u_final : u_ping;
    for (int g = 0; g < G; ++g) {
        uintptr_t zg = z_all + (size_t)g * z_layer_bytes;
        uintptr_t w0g = w0_all + (size_t)g * w0_layer_bytes;
        uintptr_t w1g = w1_all + (size_t)g * w1_layer_bytes;
        uintptr_t gwg = gw_all + (size_t)g * gw_layer_bytes;
        if (g == G - 1) u_nxt = u_final;
        int rc = lt_block_bmm_bf16(
            u_cur, w0g, 0, zg,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            u_cur + (size_t)m0 * sizeof(uint16_t), w1g, 0, zg + (size_t)m0 * sizeof(uint16_t),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            zg, gwg, 0, gate_logit,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = mix_gate_fwd_bf16(u_cur, zg, gate_logit, u_nxt, total_gate, L, cf, stream);
        if (rc) return rc;
        u_cur = u_nxt;
        u_nxt = (u_cur == u_ping) ? u_pong : u_ping;
    }
    if (G == 0) {
        musaMemcpyAsync(reinterpret_cast<void*>(u_final), reinterpret_cast<const void*>(u0),
                        z_layer_bytes, musaMemcpyDeviceToDevice, reinterpret_cast<musaStream_t>(stream));
        u_cur = u_final;
    }
    uintptr_t w0_last = w0_all + (size_t)G * w0_layer_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_layer_bytes;
    int rc = lt_block_bmm_bf16(
        u_cur, w0_last, 0, act_scratch,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_bf16(
        u_cur + (size_t)m0 * sizeof(uint16_t), w1_last, 0, act_scratch + (size_t)m0 * sizeof(uint16_t),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    return mix_final_bf16(u_cur, act_scratch, alpha, x_local, (long)F * E * row_w, E, F, (int)row_w, apply_alpha, stream);
}

extern "C" int mixing_bwd_h_bf16(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t z_all, uintptr_t u_final, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all, uintptr_t u0,
    uintptr_t g_cur_out, uintptr_t grad_alpha,
    uintptr_t grad_w0, uintptr_t grad_w1, uintptr_t grad_gw,
    uintptr_t upstream_all, uintptr_t grad_z_all, uintptr_t kept_gl_all,
    uintptr_t g_focus, uintptr_t u_pong, uintptr_t gl_scratch, uintptr_t glogit_scratch,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uint8_t with_weights, uint8_t keep_state,
    uintptr_t stream, uintptr_t h_z, uintptr_t h_uf) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t act_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(uint16_t);
    const size_t gl_bytes = (size_t)F * (size_t)E * (size_t)lg * sizeof(uint16_t);
    const size_t w0_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(uint16_t);
    const size_t w1_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(uint16_t);
    const size_t gw_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(uint16_t);

    int rc = mix_entry_bwd_bf16(grad_out, x_local, alpha, g_focus, grad_alpha, E, F, (int)row_w, apply_alpha, stream);
    if (rc) return rc;

    uintptr_t g_cur = (keep_state && G > 0) ? (upstream_all + (size_t)(G - 1) * act_bytes) : g_cur_out;
    uintptr_t w0_last = w0_all + (size_t)G * w0_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_bytes;
    rc = lt_block_bmm_bf16(
        g_focus, w0_last, g_focus, g_cur,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        1, 1, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_bf16(
        g_focus + (size_t)m0 * sizeof(uint16_t), w1_last,
        g_focus + (size_t)m0 * sizeof(uint16_t), g_cur + (size_t)m0 * sizeof(uint16_t),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        1, 1, workspace, ws_bytes, stream);
    if (rc) return rc;

    if (with_weights) {
        rc = lt_weight_grad_bf16(
            u_final, g_focus, grad_w0 + (size_t)G * w0_bytes,
            F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_bf16(
            u_final + (size_t)m0 * sizeof(uint16_t), g_focus + (size_t)m0 * sizeof(uint16_t), grad_w1 + (size_t)G * w1_bytes,
            F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
    }

    uintptr_t u_ping = g_focus;
    uintptr_t u_next = u_final;
    for (int layer = G - 1; layer >= 0; --layer) {
        uintptr_t z = z_all + (size_t)layer * act_bytes;
        uintptr_t gw_l = gw_all + (size_t)layer * gw_bytes;
        uintptr_t gl = keep_state ? (kept_gl_all + (size_t)layer * gl_bytes) : gl_scratch;
        rc = lt_block_bmm_bf16(
            z, gw_l, 0, gl,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;

        uintptr_t gz = grad_z_all + (keep_state ? (size_t)layer * act_bytes : 0);
        uintptr_t glogit = keep_state ? glogit_scratch : gl;
        const bool exact_bottom = (layer == 0 && u0 != 0);
        uintptr_t u_prev = exact_bottom ? 0 : (((G - 1 - layer) % 2 == 0) ? u_ping : u_pong);
        uintptr_t gu_up = (h_uf != 0 && layer == G - 1) ? h_uf : 0;
        uintptr_t gz_up = (h_z != 0) ? (h_z + (size_t)layer * act_bytes) : 0;
        rc = mix_gate_bwd_bf16(
            keep_state ? 1 : 0, g_cur, z, gl, u_next,
            gu_up, gz_up, gz, keep_state ? glogit : 0, u_prev,
            total_gate, L, cf, stream);
        if (rc) return rc;

        rc = lt_block_bmm_bf16(
            glogit, gw_l, gz, gz,
            F, E, cf, lg, lg, lg, row_w, row_w,
            E * lg, cf * lg, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;

        uintptr_t u_in = exact_bottom ? u0 : u_prev;
        if (with_weights) {
            rc = lt_weight_grad_bf16(
                u_in, gz, grad_w0 + (size_t)layer * w0_bytes,
                F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
            rc = lt_weight_grad_bf16(
                u_in + (size_t)m0 * sizeof(uint16_t), gz + (size_t)m0 * sizeof(uint16_t), grad_w1 + (size_t)layer * w1_bytes,
                F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
            rc = lt_weight_grad_bf16(
                z, glogit, grad_gw + (size_t)layer * gw_bytes,
                F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 0, workspace, ws_bytes, stream);
            if (rc) return rc;
        }

        uintptr_t g_next = (layer == 0) ? g_cur_out : (keep_state ? (upstream_all + (size_t)(layer - 1) * act_bytes) : g_cur_out);
        uintptr_t w0_l = w0_all + (size_t)layer * w0_bytes;
        uintptr_t w1_l = w1_all + (size_t)layer * w1_bytes;
        rc = lt_block_bmm_bf16(
            gz, w0_l, g_cur, g_next,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            gz + (size_t)m0 * sizeof(uint16_t), w1_l,
            g_cur + (size_t)m0 * sizeof(uint16_t), g_next + (size_t)m0 * sizeof(uint16_t),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        g_cur = g_next;
        u_next = u_in;
    }
    return 0;
}

extern "C" int mixing_bwd2_bf16(
    uintptr_t grad_out, uintptr_t x_local, uintptr_t z_all, uintptr_t alpha,
    uintptr_t w0_all, uintptr_t w1_all, uintptr_t gw_all,
    uintptr_t h_u0_inout, uintptr_t upstream_all, uintptr_t grad_z_all, uintptr_t gate_logit_all,
    uintptr_t gg_scale,
    uintptr_t grad_grad_out, uintptr_t grad_z_out, uintptr_t grad_alpha_in,
    uintptr_t grad_w0_out, uintptr_t grad_w1_out, uintptr_t grad_gw_out, uintptr_t grad_x_local_out,
    uintptr_t hgz, uintptr_t hq_eff, uintptr_t dq,
    uintptr_t workspace, size_t ws_bytes,
    int G, int F, long E, int L, int cf, uint8_t apply_alpha, uintptr_t stream) {
    const long m0 = (long)(L + 1) * cf;
    const long m1 = (long)(2 * L) * cf;
    const long row_w = m0 + m1;
    const long lg = (long)L * cf;
    const long total_gate = (long)F * E * (L + 1) * cf;
    const size_t act_bytes = (size_t)F * (size_t)E * (size_t)row_w * sizeof(uint16_t);
    const size_t gl_bytes = (size_t)F * (size_t)E * (size_t)lg * sizeof(uint16_t);
    const size_t w0_bytes = (size_t)F * (size_t)m0 * (size_t)m0 * sizeof(uint16_t);
    const size_t w1_bytes = (size_t)F * (size_t)m1 * (size_t)m1 * sizeof(uint16_t);
    const size_t gw_bytes = (size_t)F * (size_t)cf * (size_t)lg * sizeof(uint16_t);

    for (int layer = 0; layer < G; ++layer) {
        uintptr_t z = z_all + (size_t)layer * act_bytes;
        uintptr_t gz = grad_z_all + (size_t)layer * act_bytes;
        uintptr_t gl = gate_logit_all + (size_t)layer * gl_bytes;
        uintptr_t up = upstream_all + (size_t)layer * act_bytes;
        uintptr_t w0_l = w0_all + (size_t)layer * w0_bytes;
        uintptr_t w1_l = w1_all + (size_t)layer * w1_bytes;
        uintptr_t gw_l = gw_all + (size_t)layer * gw_bytes;
        uintptr_t gz_out_l = grad_z_out + (size_t)layer * act_bytes;

        int rc = lt_block_bmm_bf16(
            h_u0_inout, w0_l, 0, hgz,
            F, E, m0, m0, row_w, m0, row_w, row_w,
            E * row_w, m0 * m0, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            h_u0_inout + (size_t)m0 * sizeof(uint16_t), w1_l, 0, hgz + (size_t)m0 * sizeof(uint16_t),
            F, E, m1, m1, row_w, m1, row_w, row_w,
            E * row_w, m1 * m1, E * row_w, E * row_w,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            hgz, gw_l, 0, hq_eff,
            F, E, lg, cf, row_w, lg, lg, lg,
            E * row_w, cf * lg, E * lg, E * lg,
            0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_bf16(
            h_u0_inout, gz, grad_w0_out + (size_t)layer * w0_bytes,
            F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_bf16(
            h_u0_inout + (size_t)m0 * sizeof(uint16_t), gz + (size_t)m0 * sizeof(uint16_t), grad_w1_out + (size_t)layer * w1_bytes,
            F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = mix_2nd_gate_bf16(hgz, hq_eff, up, z, gl, 0, h_u0_inout, gz_out_l, dq, total_gate, L, cf, stream);
        if (rc) return rc;
        rc = lt_block_bmm_bf16(
            dq, gw_l, gz_out_l, gz_out_l,
            F, E, cf, lg, lg, lg, row_w, row_w,
            E * lg, cf * lg, E * row_w, E * row_w,
            1, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_bf16(
            z, dq, grad_gw_out + (size_t)layer * gw_bytes,
            F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 0, workspace, ws_bytes, stream);
        if (rc) return rc;
        rc = lt_weight_grad_bf16(
            hgz, hq_eff, grad_gw_out + (size_t)layer * gw_bytes,
            F, cf, lg, E, row_w, lg, lg, E * row_w, E * lg, cf * lg, 1, workspace, ws_bytes, stream);
        if (rc) return rc;
    }

    uintptr_t w0_last = w0_all + (size_t)G * w0_bytes;
    uintptr_t w1_last = w1_all + (size_t)G * w1_bytes;
    int rc = lt_block_bmm_bf16(
        h_u0_inout, w0_last, 0, hgz,
        F, E, m0, m0, row_w, m0, row_w, row_w,
        E * row_w, m0 * m0, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = lt_block_bmm_bf16(
        h_u0_inout + (size_t)m0 * sizeof(uint16_t), w1_last, 0, hgz + (size_t)m0 * sizeof(uint16_t),
        F, E, m1, m1, row_w, m1, row_w, row_w,
        E * row_w, m1 * m1, E * row_w, E * row_w,
        0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    rc = mix_2nd_final_bf16(
        h_u0_inout, hgz, grad_out, x_local, alpha, gg_scale,
        grad_grad_out, grad_x_local_out, grad_alpha_in,
        E, F, (int)row_w, apply_alpha, stream);
    if (rc) return rc;
    rc = lt_weight_grad_bf16(
        h_u0_inout, hgz, grad_w0_out + (size_t)G * w0_bytes,
        F, m0, m0, E, row_w, row_w, m0, E * row_w, E * row_w, m0 * m0, 0, workspace, ws_bytes, stream);
    if (rc) return rc;
    return lt_weight_grad_bf16(
        h_u0_inout + (size_t)m0 * sizeof(uint16_t), hgz + (size_t)m0 * sizeof(uint16_t), grad_w1_out + (size_t)G * w1_bytes,
        F, m1, m1, E, row_w, row_w, m1, E * row_w, E * row_w, m1 * m1, 0, workspace, ws_bytes, stream);
}
