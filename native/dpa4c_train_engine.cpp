// Pure MUSA 4.3.5 Driver API C++ Training Engine v6 (7-Kernel Super-Fused!) for DPA4C Nano
// Per-step steady-state launches: ONLY 7 KERNELS TOTAL (down from 825 in baseline!):
//   1. k2_edge_fwd_moments
//   2. k3_node_fwd_bwd1       (576 thr, 6-way split-K)
//   3. k4_edge_force          (DST-reduced)
//   4. k5_jvp_and_residuals   (fuses k4b residuals concurrently on Block N!)
//   5. k6_node_jvp_dual_vjp   (576 thr, 6-way split-K)
//   6. k6b_k7_fused           (FittingNet wgrad + 16x16 zero-spill Edge Dual-VJP concurrent!)
//   7. k8_pfb_adam_nextpf     (PairFiLM bwd + full Sparse Adam + WT transpose + next step's k1!)
// Strictly MUSA 4.3.5 / Driver 3.3.8-server ABI (Zero PyTorch / Zero Triton / Zero TileLang).

#include <musa.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

#define K_MAX 8
#define KK_MAX 64
#define N_PARAMS 28921
#define OFF_FW0  3384
#define OFF_FW1  10200
#define OFF_FW2  19512
#define OFF_WT0  0
#define OFF_WT1  6912
#define OFF_WT2  16128
#define N_WT     25344
#define OFF_WBF0 0
#define OFF_WBF1 6720
#define OFF_WBF2 15936
#define N_W_BF16 25152
#ifndef USE_BF16_MLP
#define USE_BF16_MLP 0
#endif
#ifndef F_STRIPES_N
#define F_STRIPES_N 8
#endif
#ifndef NODE_SPLITS
#define NODE_SPLITS 16
#endif
#define NODE_THREADS (NODE_SPLITS * 24)

#define MU_CHECK(call)                                                                 \
    do {                                                                               \
        MUresult _err = (call);                                                        \
        if (_err != MUSA_SUCCESS) {                                                    \
            const char* _ename = nullptr;                                              \
            muGetErrorName(_err, &_ename);                                             \
            fprintf(stderr, "[dpa4c_train] MUSA Driver error %d (%s) at %s:%d: %s\n",  \
                    (int)_err, _ename ? _ename : "?", __FILE__, __LINE__, #call);      \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

#define MU_CHECK_PTR(call)                                                             \
    do {                                                                               \
        MUresult _err = (call);                                                        \
        if (_err != MUSA_SUCCESS) {                                                    \
            const char* _ename = nullptr;                                              \
            muGetErrorName(_err, &_ename);                                             \
            fprintf(stderr, "[dpa4c_train] MUSA Driver error %d (%s) at %s:%d: %s\n",  \
                    (int)_err, _ename ? _ename : "?", __FILE__, __LINE__, #call);      \
            return nullptr;                                                            \
        }                                                                              \
    } while (0)

static inline uint16_t f32_to_bf16_host(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7bffu);
    }
    uint32_t m = mant + 0xfffu + ((mant >> 13) & 1u);
    if (m & 0x800000u) { m = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7bffu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (m >> 13));
}

static void build_wt_host(const float* W, float* WT, uint16_t* W_bf16, uint16_t* WT_bf16) {
    std::memset(WT, 0, N_WT * sizeof(float));
    std::memset(W_bf16, 0, N_W_BF16 * sizeof(uint16_t));
    std::memset(WT_bf16, 0, N_WT * sizeof(uint16_t));
    for (int r = 0; r < 70; ++r)
        for (int c = 0; c < 96; ++c) {
            float v = W[OFF_FW0 + r * 96 + c];
            uint16_t b = f32_to_bf16_host(v);
            WT[OFF_WT0 + c * 72 + r] = v;
            W_bf16[OFF_WBF0 + r * 96 + c] = b;
            WT_bf16[OFF_WT0 + c * 72 + r] = b;
        }
    for (int r = 0; r < 96; ++r)
        for (int c = 0; c < 96; ++c) {
            float v = W[OFF_FW1 + r * 96 + c];
            uint16_t b = f32_to_bf16_host(v);
            WT[OFF_WT1 + c * 96 + r] = v;
            W_bf16[OFF_WBF1 + r * 96 + c] = b;
            WT_bf16[OFF_WT1 + c * 96 + r] = b;
        }
    for (int r = 0; r < 96; ++r)
        for (int c = 0; c < 96; ++c) {
            float v = W[OFF_FW2 + r * 96 + c];
            uint16_t b = f32_to_bf16_host(v);
            WT[OFF_WT2 + c * 96 + r] = v;
            W_bf16[OFF_WBF2 + r * 96 + c] = b;
            WT_bf16[OFF_WT2 + c * 96 + r] = b;
        }
}

struct K6bAdamPtrsHost {
    uint64_t W;
    uint64_t WT;
    uint64_t M;
    uint64_t V;
    uint64_t W_bf16;
    uint64_t WT_bf16;
    float beta1;
    float beta2;
    float eps;
    float pad;
};

struct K234PtrsHost {
    uint64_t pf_g, pf_v, pf_h, pf_th_gam, pf_th_bet, pf_gamma, pf_beta, desc_mean, desc_inv_std;
    uint64_t atom_row_ptr, atom_deg, atom_type_local, atom_div0, atom_inv_div0, atom_divp, atom_inv_divp;
    uint64_t edge_src, edge_g0, edge_g1;
    uint64_t ws_rbf, ws_drbf, ws_go, ws_dgo, ws_phi, ws_phi_dr;
    uint64_t ws_M, ws_x0, ws_z0, ws_h0, ws_z1, ws_h1, ws_z2, ws_h2, ws_e_raw, ws_ro_primal;
    uint64_t ws_dz0_dot, ws_dz1_dot, ws_dz2_dot, ws_dS_dot;
    uint64_t W_bf16, WT_bf16;
    uint64_t steps_g, g_state;
};

struct K56PtrsHost {
    uint64_t desc_inv_std;
    uint64_t atom_row_ptr, atom_deg, atom_type_local, atom_inv_div0, atom_inv_divp;
    uint64_t edge_src, edge_g0, edge_g1;
    uint64_t ws_phi, ws_phi_dr, ws_M, ws_e_raw, ws_F, atom_f_target;
    uint64_t ws_z0, ws_z1, ws_z2;
    uint64_t ws_v, ws_metrics, ws_x0_dot, ws_h0_dot, ws_h1_dot, ws_h2_dot;
    uint64_t ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot;
    uint64_t ws_dS, ws_dS_dot, ws_alpha_out;
    uint64_t grad_gam, grad_bet, G_stripe, ws_ro_primal, ws_pfw_snap;
    uint64_t W_bf16, WT_bf16;
    uint64_t steps_g, g_state;
    int32_t K, pad_k;
    double dir_e_target_adj, dir_pref_e_norm, dir_pref_f_norm, dir_inv_N2, dir_inv_3N;
};

struct K67PtrsHost {
    uint64_t edge_sd;
    uint64_t edge_g0;
    uint64_t edge_g1;
    uint64_t ws_rbf;
    uint64_t ws_drbf;
    uint64_t ws_go;
    uint64_t ws_dgo;
    uint64_t ws_v;
    uint64_t ws_dS;
    uint64_t ws_dS_dot;
    uint64_t G_stripe;
    uint64_t steps_g;
    uint64_t g_state;
};

struct K8PtrsHost {
    uint64_t W, WT, G, M, V, W_bf16, WT_bf16;
    uint64_t pf_g, pf_v, pf_h, pf_th_gam, pf_th_bet, pf_gamma, pf_beta;
    uint64_t grad_gam, grad_bet, G_stripe, ws_F, ws_pfw_snap;
    uint64_t steps_g, g_state;
};

struct PersCtxHost {
    uint64_t W, WT, G, M_adam, V_adam, desc_mean, desc_inv_std;
    uint64_t pf_g, pf_v, pf_h, pf_th_gam, pf_th_bet, pf_gamma, pf_beta, grad_gam, grad_bet;
    uint64_t atom_row_ptr, atom_deg, atom_type_local, atom_div0, atom_inv_div0, atom_divp, atom_inv_divp, atom_f_target;
    uint64_t edge_src, edge_sd, edge_g0, edge_g1;
    uint64_t ws_rbf, ws_drbf, ws_go, ws_dgo, ws_phi, ws_phi_dr, ws_M, ws_F;
    uint64_t ws_x0, ws_z0, ws_h0, ws_z1, ws_h1, ws_z2, ws_h2;
    uint64_t ws_e_raw, ws_tM, ws_d0_sum_bar, ws_dp_sum_bar, ws_v;
    uint64_t ws_x0_dot, ws_h0_dot, ws_h1_dot, ws_h2_dot;
    uint64_t ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot;
    uint64_t ws_dS, ws_dS_dot, ws_alpha, ws_metrics;
    uint64_t arrived, sense, err_flag;
    int32_t K;
    float beta1, beta2, eps;
    int32_t pad1, pad2;
};

struct PersStepHost {
    int32_t atom_off, N, edge_off, E;
    float step_size, inv_sqrt_bc2, eta_hi, eta_lo, e_grad_scale, f_grad_scale;
    int32_t nb_k7, next_N3;
    double e_target_adj, pref_e_norm, pref_f_norm, inv_N2, inv_3N;
};

struct Pers1CfgHost {
    int32_t off_rbf, off_drbf, off_go, off_dgo, off_phi, off_phidr;
    int32_t off_M, off_Md, off_d0d, off_dpd, off_F, off_v, off_eraw;
    int32_t off_tM, off_d0b, off_dpb, off_dS, off_dSd;
    int32_t off_x0, off_x0d;
    int32_t off_z0, off_h0, off_h0d, off_z1, off_h1, off_h1d, off_z2, off_h2, off_h2d;
    int32_t off_dz0, off_dz0d, off_dz1, off_dz1d, off_dz2, off_dz2d;
    int32_t K;
    float beta1, beta2, eps;
    int32_t pad;
};

struct DatasetGPU {
    bool loaded = false;
    int num_frames = 0;
    int total_atoms = 0;
    int total_edges = 0;
    int max_N = 0;
    int max_E = 0;
    int max_deg = 0;

    std::vector<int32_t> frame_atom_off;
    std::vector<int32_t> frame_N;
    std::vector<int32_t> frame_edge_off;
    std::vector<int32_t> frame_E;
    std::vector<int32_t> frame_max_deg;
    std::vector<int32_t> frame_nb_k7;
    int g_nb_k7 = 1;
    std::vector<double>  frame_e_target_adj;

    MUdeviceptr d_atom_row_ptr    = 0;
    MUdeviceptr d_atom_deg        = 0;
    MUdeviceptr d_atom_type_local = 0;
    MUdeviceptr d_atom_div0       = 0;
    MUdeviceptr d_atom_inv_div0   = 0;
    MUdeviceptr d_atom_divp       = 0;
    MUdeviceptr d_atom_inv_divp   = 0;
    MUdeviceptr d_atom_f_target   = 0;
    MUdeviceptr d_atom_meta4      = 0; // int4 {row_ptr, deg, type_local, 0}
    MUdeviceptr d_atom_div4       = 0; // float4 {div0, inv_div0, divp, inv_divp}

    MUdeviceptr d_edge_src        = 0;
    MUdeviceptr d_edge_sd         = 0; // int2 {src, dst}
    MUdeviceptr d_edge_g0         = 0; // float4 {ux, uy, uz, inv_r}
    MUdeviceptr d_edge_g1         = 0; // float4 {chi, dchi, r, (float)pid}
    MUdeviceptr d_k234_ptrs       = 0;
    MUdeviceptr d_k56_ptrs        = 0;
    MUdeviceptr d_k67_ptrs        = 0;

    void free_all() {
        auto fn = [](MUdeviceptr& p) { if (p) { muMemFree(p); p = 0; } };
        fn(d_atom_row_ptr); fn(d_atom_deg); fn(d_atom_type_local);
        fn(d_atom_div0); fn(d_atom_inv_div0); fn(d_atom_divp); fn(d_atom_inv_divp);
        fn(d_atom_f_target); fn(d_atom_meta4); fn(d_atom_div4);
        fn(d_edge_src); fn(d_edge_sd); fn(d_edge_g0); fn(d_edge_g1);
        fn(d_k234_ptrs); fn(d_k56_ptrs); fn(d_k67_ptrs);
        loaded = false;
        num_frames = total_atoms = total_edges = max_N = max_E = max_deg = 0;
        frame_max_deg.clear();
        frame_nb_k7.clear();
        g_nb_k7 = 1;
    }
};

struct DPA4CTrainEngine {
    MUdevice dev = 0;
    MUcontext ctx = nullptr;
    bool owns_primary_ctx = false;
    MUstream stream = nullptr;
    MUmodule mod = nullptr;

    // 4 core steady-state kernels + 384-thr variants (deg<=48) + k1/k4b/k_advance
    MUfunction fn_k1 = nullptr;
    MUfunction fn_k234 = nullptr;
    MUfunction fn_k234_384 = nullptr;
    MUfunction fn_k234_384_ovl = nullptr;
    MUfunction fn_k234_768_ovl = nullptr;
    MUfunction fn_k234_768_1p = nullptr;
    MUfunction fn_k4b = nullptr;
    MUfunction fn_k56 = nullptr;
    MUfunction fn_k56_384 = nullptr;
    MUfunction fn_k6b_k7_fast_k4 = nullptr;
    MUfunction fn_k6b_k7_fast_1c_k4 = nullptr;
    MUfunction fn_k6b_k7_fast_1c_str_k4 = nullptr;
    MUfunction fn_k6b_k7_fast16_1c_k4 = nullptr;
    MUfunction fn_k6b_k7_fast16_1c_str_k4 = nullptr;
    MUfunction fn_k6b_k7_1c_k4 = nullptr, fn_k67_tf_both = nullptr, fn_k67_tf_k7 = nullptr, fn_k67_tf_cr = nullptr, fn_k67_oz_k6b = nullptr, fn_k67_oz_both = nullptr, fn_k67_oz_16_ns = nullptr, fn_k67_oz_16_s16 = nullptr, fn_k67_tfk7_f16_s16 = nullptr, fn_k67_tfk7_f16_ns = nullptr, fn_k67_tfcr_16_s16 = nullptr, fn_k67_tfcr_16_ns = nullptr, fn_k67_tfcr_53_ns = nullptr;
    MUfunction fn_k6b_k7_fast_k8 = nullptr;
    MUfunction fn_k6b_k7_k4 = nullptr;
    MUfunction fn_k6b_k7_k8 = nullptr;
    MUfunction fn_k8_k4 = nullptr;
    MUfunction fn_k8_k4_str = nullptr;
    MUfunction fn_k8_k4_full = nullptr;
    MUfunction fn_k8_k4_str_full = nullptr;
    MUfunction fn_k8_k8 = nullptr;
    MUfunction fn_k8_k2_256_ns = nullptr;
    MUfunction fn_k8_k2_256_str16 = nullptr;
    MUfunction fn_k8_k3_448_ns = nullptr;
    MUfunction fn_k8_k3_448_str16 = nullptr;
    MUfunction fn_advance = nullptr, fn_sync_wt = nullptr;
    MUfunction fn_234_384_h = nullptr, fn_234_384o_h = nullptr, fn_234_768o_h = nullptr, fn_234_768p_h = nullptr;
    MUfunction fn_234_g06t_f = nullptr, fn_234_g06t_h = nullptr, fn_234_768o_f = nullptr;
    inline int get_g06_tiny() const { const char* e = std::getenv("DPA4C_G06_TINY"); return e ? std::atoi(e) : 0; }
    MUfunction fn_56_384_h = nullptr, fn_56_768_h = nullptr;
    MUfunction fn_67_f1c_h = nullptr, fn_67_f1cs_h = nullptr, fn_67_f16_h = nullptr, fn_67_f16s_h = nullptr, fn_67_1c_h = nullptr;
    MUfunction fn_67_tfcr16_s16_h = nullptr, fn_67_tfcr16_ns_h = nullptr, fn_67_tfk716_s16_h = nullptr, fn_67_tfk716_ns_h = nullptr;
    int cur_fhff_active = 0;
    bool wt_dirty_from_fhff = false;
    inline int get_fhff_on() const {
        const char* e = std::getenv("DPA4C_FHFF_ON");
        return e ? std::atoi(e) : 1;
    }
    inline int sync_wt_if_dirty() {
        if (wt_dirty_from_fhff) {
            void* sw_args[] = { &d_W, &d_WT };
            MU_CHECK(muLaunchKernel(fn_sync_wt, 99, 1, 1, 256, 1, 1, 0, stream, sw_args, nullptr));
            wt_dirty_from_fhff = false;
        }
        return 0;
    }

    int mp_count = 56;
    MUdeviceptr d_adam_ptrs = 0;
    MUdeviceptr d_k8_ptrs = 0;
    MUdeviceptr d_pers_steps = 0;
    PersStepHost* h_pers_steps = nullptr;
    int32_t* h_g_state = nullptr;
    int pers_steps_cap = 0;
    MUdeviceptr d_g_state = 0; // [2] ints: {chunk_base, n_steps_total}
    MUdeviceptr d_eval_metrics = 0;
    int eval_metrics_cap = 0;
    std::vector<float> h_eval_metrics;
    float* h_eval_metrics_pin = nullptr;
    float* h_last_metrics_pin = nullptr;
    float cached_b1 = -1.0f, cached_b2 = -1.0f, cached_eps = -1.0f;
    // Pre-uploaded full-run schedule state (0 ms host prep inside 2000-step steady windows!)
    bool sched_ready = false;
    int sched_n_total = 0;
    int sched_max_N = 0;
    int sched_g_nb_k7 = 1;
    bool sched_use_occ6 = false;
    bool sched_use_str_fast = false;
    int sched_mode_234 = 0;
    bool sched_use_384_56 = false;
    float sched_b1 = 0.0f, sched_b2 = 0.0f, sched_eps = 0.0f;
    std::vector<int32_t> sched_frame_N;

    struct GraphCache {
        bool valid = false;
        int slot = -1;
        int max_N = 0;
        int max_nb_k7 = 0;
        bool use_occ6 = false;
        unsigned bsz234 = 768;
        unsigned bsz56 = 768;
        float b1 = 0.0f, b2 = 0.0f, eps = 0.0f;
        MUdeviceptr d_steps_ptr = 0;
        MUdeviceptr d_ws_x0_ptr = 0;
        MUgraphExec ge_2000 = nullptr;
        MUgraphExec ge_500  = nullptr;
        MUgraphExec ge_200  = nullptr;
        MUgraphExec ge_50   = nullptr;
        MUgraphExec ge_1    = nullptr;
        void clear() {
            if (ge_2000) { muGraphExecDestroy(ge_2000); ge_2000 = nullptr; }
            if (ge_500)  { muGraphExecDestroy(ge_500);  ge_500  = nullptr; }
            if (ge_200)  { muGraphExecDestroy(ge_200);  ge_200  = nullptr; }
            if (ge_50)   { muGraphExecDestroy(ge_50);   ge_50   = nullptr; }
            if (ge_1)    { muGraphExecDestroy(ge_1);    ge_1    = nullptr; }
            valid = false;
        }
    } gcache, gcache_fp32;
    int cur_tf_active = 0;
    inline int get_tf_mode() const {
        const char* e = std::getenv("DPA4C_TF_MODE");
        return e ? std::atoi(e) : 0;
    }
    inline int get_tf_polish_stop() const {
        const char* e = std::getenv("DPA4C_TF_POLISH_STOP");
        if (e) return std::atoi(e);
        return (get_tf_mode() == 1) ? 999999 : 14000;
    }
    int active_polish_stop = 14000;
    inline int compute_polish_stop(const DatasetGPU& ds, int n_total) const {
        const char* e = std::getenv("DPA4C_TF_POLISH_STOP");
        if (e) return std::atoi(e);
        if (get_tf_mode() == 1) return std::max(0, n_total - std::min(2000, n_total / 4));
        int pol = (ds.max_N >= 48 && ds.max_E <= 3000) ? std::min(4000, n_total / 4) : std::min(2000, n_total / 4);
        return std::max(0, n_total - pol);
    }
    inline int want_tf_for_ds(const DatasetGPU& ds) const {
        if (K > 4 || get_tf_mode() == 2 || get_tf_polish_stop() <= 0) return 0;
        return (ds.max_E > 3000 || ds.max_N >= 48) ? 1 : 0;
    }

    int ensure_pers_steps(int n_steps) {
        if (!h_g_state) {
            if (muMemHostAlloc((void**)&h_g_state, 2 * sizeof(int32_t), 0) != MUSA_SUCCESS) h_g_state = nullptr;
        }
        if (n_steps <= pers_steps_cap && d_pers_steps) return 0;
        gcache.clear();
        if (d_pers_steps) { muMemFree(d_pers_steps); d_pers_steps = 0; }
        if (h_pers_steps) { muMemFreeHost(h_pers_steps); h_pers_steps = nullptr; }
        int cap = std::max(n_steps, 2048);
        MU_CHECK(muMemAlloc(&d_pers_steps, (size_t)cap * sizeof(PersStepHost)));
        if (muMemHostAlloc((void**)&h_pers_steps, (size_t)cap * sizeof(PersStepHost), 0) != MUSA_SUCCESS) {
            h_pers_steps = nullptr;
        }
        pers_steps_cap = cap;
        return sync_all_k67_ptrs();
    }

    int ensure_eval_metrics(int n_frames) {
        if (!h_last_metrics_pin) {
            if (muMemHostAlloc((void**)&h_last_metrics_pin, 4 * sizeof(float), 0) != MUSA_SUCCESS)
                h_last_metrics_pin = nullptr;
        }
        if (n_frames <= eval_metrics_cap && d_eval_metrics) return 0;
        if (d_eval_metrics) { muMemFree(d_eval_metrics); d_eval_metrics = 0; }
        if (h_eval_metrics_pin) { muMemFreeHost(h_eval_metrics_pin); h_eval_metrics_pin = nullptr; }
        int cap = std::max(n_frames, 64);
        MU_CHECK(muMemAlloc(&d_eval_metrics, (size_t)cap * 4 * sizeof(float)));
        h_eval_metrics.resize((size_t)cap * 4);
        if (muMemHostAlloc((void**)&h_eval_metrics_pin, (size_t)cap * 4 * sizeof(float), 0) != MUSA_SUCCESS)
            h_eval_metrics_pin = nullptr;
        eval_metrics_cap = cap;
        return 0;
    }

    inline int select_mode_234(int max_deg) const {
        if (K <= 4 && max_deg <= 28 && get_g06_tiny() > 0) return 5; // 384_g06_tiny (20.8 KB, tiny=1!)
        if (K <= 4 && max_deg <= 40) return 2; // branchless 384_ovl FAST_K1 (60 regs, 32.1 KB, occ=5)
        if (max_deg <= 48) return 1;           // branchless 384             (SMEM < 32 KB)
        int ovl768_lim = 84;                   // branchless 768_ovl FAST_K1=1 K4_SMEM8=1 (60 regs, NE2_CAP=92, optimal <=84!)
        if (const char* e = std::getenv("DPA4C_OVL768_MAXDEG")) {
            int v = std::atoi(e);
            if (v >= 0 && v <= 92) ovl768_lim = v;
        }
        if (K <= 4 && max_deg <= ovl768_lim) return 3;
        if (max_deg <= 96) return 4;           // 1-pass ebuf[96] 768_1p     (60 regs, 40.9 KB, occ=2)
        return 0;                              // multi-pass 768             (handles arbitrary deg > 96!)
    }

    inline MUfunction get_k234_fn(int mode_234, bool force_fp32 = false) const {
        if (!force_fp32 && cur_fhff_active) {
            if (mode_234 == 5) return fn_234_g06t_h;
            if (mode_234 == 2) return fn_234_384o_h;
            if (mode_234 == 1) return fn_234_384_h;
            if (mode_234 == 3) return fn_234_768o_h;
            if (mode_234 == 4) return fn_234_768p_h;
        }
        if (mode_234 == 5) return fn_234_g06t_f;
        if (mode_234 == 2) return fn_k234_384_ovl;
        if (mode_234 == 1) return fn_k234_384;
        if (mode_234 == 3) return fn_234_768o_f;
        if (mode_234 == 4) return fn_k234_768_1p;
        return fn_k234;
    }

    inline void select_k8_cfg(int K_val, int skip_fn_adam, int use_16str, int do_next_pf,
                              MUfunction& fn8, unsigned& nblk8, unsigned& bsz8) const {
        if (skip_fn_adam && !do_next_pf) {
            if (K_val == 2) {
                fn8   = use_16str ? fn_k8_k2_256_str16 : fn_k8_k2_256_ns;
                nblk8 = use_16str ? 27u : 15u;
                bsz8  = 256u;
                return;
            }
            if (K_val == 3) {
                fn8   = use_16str ? fn_k8_k3_448_str16 : fn_k8_k3_448_ns;
                nblk8 = use_16str ? 24u : 12u;
                bsz8  = 448u;
                return;
            }
        }
        fn8 = (K_val <= 4)
            ? (skip_fn_adam ? (use_16str ? fn_k8_k4_str : fn_k8_k4)
                            : (use_16str ? fn_k8_k4_str_full : fn_k8_k4_full))
            : fn_k8_k8;
        nblk8 = (K_val <= 4)
            ? (skip_fn_adam ? (use_16str ? 12u : 11u) : 10u)
            : (skip_fn_adam ? 2u : 9u);
        bsz8  = (K_val <= 4 && skip_fn_adam) ? 384u : 1024u;
    }

    int launch_graph_step_node(
        const DatasetGPU& ds,
        int max_N, int max_nb_k7, bool use_occ6, int mode_234, bool use_384_56,
        float beta1, float beta2, float eps,
        int step_off
    ) {
        int K_val = K;
        int zero_i = 0, one_i = 1, two_i = 2;
        float zero_f = 0.0f;
        MUfunction f234 = get_k234_fn(mode_234);
        unsigned bsz234 = (mode_234 == 1 || mode_234 == 2 || mode_234 == 5) ? 384u : 768u;
        MUfunction f56  = use_384_56  ? (cur_fhff_active ? fn_56_384_h : fn_k56_384) : (cur_fhff_active ? fn_56_768_h : fn_k56);
        unsigned bsz56  = use_384_56  ? 384u : 768u;

        // 1. K234 (384 thr if max_deg<=48 else 768 thr!)
        {
            void* args[] = {
                &d_W, &d_WT, &d_ws_F, (void*)&ds.d_k234_ptrs,
                &zero_i, &zero_i, &K_val, &two_i, &step_off
            };
            MU_CHECK(muLaunchKernel(f234, (unsigned)max_N, 1, 1, bsz234, 1, 1, 0, stream, args, nullptr));
        }

        // 2. K56 (max_N + 1 blocks: Block max_N records metrics ONLY on final step!)
        {
            void* args[] = {
                &d_W, &d_WT, &d_G, (void*)&ds.d_k56_ptrs,
                &zero_f,
                &zero_i, &zero_i, &max_N, &max_N, &zero_i,
                &zero_f, &zero_f, &zero_f, &step_off
            };
            MU_CHECK(muLaunchKernel(f56, (unsigned)(max_N + 1), 1, 1, bsz56, 1, 1, 0, stream, args, nullptr));
        }

        // 3. K6b + K7 (53 + max_nb_k7 blocks)
        {
            bool use_k6b16 = want_k6b16(use_occ6, K_val, ds.max_E, max_nb_k7, 1, ds.max_N);
            int eff_nb7 = (!use_occ6 && cur_tf_active && ds.max_N >= 48) ? std::max(1, (ds.max_E + 15) / 16) : max_nb_k7;
            unsigned tot = (unsigned)((use_k6b16 ? 104 : 53) + eff_nb7);
            bool _tff = (std::getenv("DPA4C_TFMMA_FAST") && std::atoi(std::getenv("DPA4C_TFMMA_FAST")) > 0);
            bool use_str_fast = (!use_occ6 && K_val <= 4 && ds.max_E > 800 && ds.max_E <= max_nb_k7 * (_tff ? 16 : 8));
            MUfunction fn_k67 = select_k67_fn(use_occ6, K_val, ds.max_E, max_nb_k7, use_str_fast, use_k6b16);
            void* args[] = {
                &d_W, &d_pf_gamma,
                &d_ws_x0, &d_ws_x0_dot, &d_ws_h0, &d_ws_h0_dot,
                &d_ws_h1, &d_ws_h1_dot, &d_ws_h2, &d_ws_h2_dot,
                &d_ws_dz0, &d_ws_dz0_dot, &d_ws_dz1, &d_ws_dz1_dot, &d_ws_dz2, &d_ws_dz2_dot,
                &d_ws_alpha,
                (void*)&ds.d_k67_ptrs,
                &d_G, &d_grad_gam, &d_grad_bet,
                &d_adam_ptrs, &zero_f, &zero_f, &one_i,
                &zero_i, &one_i, &zero_i, &zero_i, &K_val, &max_nb_k7,
                &step_off
            };
            MU_CHECK(muLaunchKernel(fn_k67, tot, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        }

        // 4. K8 Split-768 (K<=4: 7 blk [nostr] or 9 blk [16str] x 768 thr, 1-pass every block!)
        {
            bool _tffg = (std::getenv("DPA4C_TFMMA_FAST") && std::atoi(std::getenv("DPA4C_TFMMA_FAST")) > 0);
            bool use_16str_g = use_occ6 || (!use_occ6 && K_val <= 4 && ds.max_E > 800 && ds.max_E <= max_nb_k7 * (_tffg ? 16 : 8));
            MUfunction fn8; unsigned nblk8, bsz8;
            select_k8_cfg(K_val, 1, use_16str_g, 0, fn8, nblk8, bsz8);
            void* args[] = {
                &d_k8_ptrs,
                &zero_f, &zero_f, &beta1, &beta2, &eps,
                &K_val, &one_i, &one_i, &one_i, &one_i,
                &zero_i, &step_off
            };
            MU_CHECK(muLaunchKernel(fn8, nblk8, 1, 1, bsz8, 1, 1, 0, stream, args, nullptr));
        }
        return 0;
    }

    int ensure_graphs(int slot, int max_N, int max_nb_k7, bool use_occ6, int mode_234, bool use_384_56, float beta1, float beta2, float eps, bool want_g2000 = false) {
        unsigned req_bsz = ((mode_234 == 5) ? 386u : (mode_234 == 2) ? 385u : ((mode_234 == 1) ? 384u : ((mode_234 == 3) ? 769u : ((mode_234 == 4) ? 770u : 768u)))) + (unsigned)(cur_fhff_active * 1000u + cur_tf_active * 2000u + get_tf_mode() * 4000u);
        unsigned req_bsz56 = use_384_56 ? 384u : 768u;
        if (gcache.valid && gcache.slot == slot && gcache.max_N == max_N &&
            gcache.max_nb_k7 == max_nb_k7 && gcache.use_occ6 == use_occ6 &&
            gcache.bsz234 == req_bsz && gcache.bsz56 == req_bsz56 &&
            gcache.b1 == beta1 && gcache.b2 == beta2 && gcache.eps == eps &&
            gcache.d_steps_ptr == d_pers_steps && gcache.d_ws_x0_ptr == d_ws_x0) {
            if (want_g2000 && !gcache.ge_2000 && !std::getenv("DPA4C_NO_G2000")) {
                MU_CHECK(muStreamSynchronize(stream));
                MUgraph g = nullptr;
                MU_CHECK(muStreamBeginCapture(stream, MU_STREAM_CAPTURE_MODE_GLOBAL));
                bool ok = true;
                const DatasetGPU& ds = datasets[slot];
                for (int s = 0; s < 2000; ++s) {
                    if (launch_graph_step_node(ds, max_N, max_nb_k7, use_occ6, mode_234, use_384_56, beta1, beta2, eps, s) != 0) {
                        ok = false; break;
                    }
                }
                if (ok) {
                    int delta = 2000;
                    void* a_args[] = { &d_g_state, &delta };
                    if (muLaunchKernel(fn_advance, 1, 1, 1, 32, 1, 1, 0, stream, a_args, nullptr) != MUSA_SUCCESS) ok = false;
                }
                muStreamEndCapture(stream, &g);
                if (ok && g) {
                    if (muGraphInstantiate(&gcache.ge_2000, g, 0) != MUSA_SUCCESS) gcache.ge_2000 = nullptr;
                }
                if (g) muGraphDestroy(g);
            }
            return 0;
        }
        gcache.clear();
        const DatasetGPU& ds = datasets[slot];
        ensure_adam_ptrs(beta1, beta2, eps);
        MU_CHECK(muStreamSynchronize(stream));

        auto capture_n = [&](int n_unroll, MUgraphExec* out_ge) -> int {
            MUgraph g = nullptr;
            MU_CHECK(muStreamBeginCapture(stream, MU_STREAM_CAPTURE_MODE_GLOBAL));
            for (int s = 0; s < n_unroll; ++s) {
                if (launch_graph_step_node(ds, max_N, max_nb_k7, use_occ6, mode_234, use_384_56, beta1, beta2, eps, s) != 0) {
                    muStreamEndCapture(stream, &g);
                    if (g) muGraphDestroy(g);
                    return -1;
                }
            }
            int delta = n_unroll;
            void* a_args[] = { &d_g_state, &delta };
            MU_CHECK(muLaunchKernel(fn_advance, 1, 1, 1, 32, 1, 1, 0, stream, a_args, nullptr));
            MU_CHECK(muStreamEndCapture(stream, &g));
            MUresult r = muGraphInstantiate(out_ge, g, 0);
            muGraphDestroy(g);
            if (r != MUSA_SUCCESS) return -1;
            return 0;
        };

        if (want_g2000 && !std::getenv("DPA4C_NO_G2000")) {
            if (capture_n(2000, &gcache.ge_2000) != 0) gcache.ge_2000 = nullptr;
        }
        if (capture_n(500, &gcache.ge_500) != 0) { gcache.clear(); return -1; }
        if (capture_n(200, &gcache.ge_200) != 0) { gcache.clear(); return -1; }
        if (capture_n(50,  &gcache.ge_50)  != 0) { gcache.clear(); return -1; }
        if (capture_n(1,   &gcache.ge_1)   != 0) { gcache.clear(); return -1; }
        gcache.valid = true;
        gcache.slot = slot;
        gcache.max_N = max_N;
        gcache.max_nb_k7 = max_nb_k7;
        gcache.use_occ6 = use_occ6;
        gcache.bsz234 = req_bsz;
        gcache.bsz56  = req_bsz56;
        gcache.b1 = beta1; gcache.b2 = beta2; gcache.eps = eps;
        gcache.d_steps_ptr = d_pers_steps;
        gcache.d_ws_x0_ptr = d_ws_x0;
        return 0;
    }

    void ensure_adam_ptrs(float b1, float b2, float eps) {
        if (b1 == cached_b1 && b2 == cached_b2 && eps == cached_eps) return;
        K6bAdamPtrsHost hp{};
        hp.W = (uint64_t)d_W;
        hp.WT = (uint64_t)d_WT;
        hp.M = (uint64_t)d_M_adam;
        hp.V = (uint64_t)d_V_adam;
        hp.W_bf16 = (uint64_t)d_W_bf16;
        hp.WT_bf16 = (uint64_t)d_WT_bf16;
        hp.beta1 = b1; hp.beta2 = b2; hp.eps = eps; hp.pad = 0.0f;
        muMemcpyHtoDAsync(d_adam_ptrs, &hp, sizeof(hp), stream);
        cached_b1 = b1; cached_b2 = b2; cached_eps = eps;
    }

    inline bool want_k6b16(bool use_occ6, int K_val, int E_chk, int nb_chk, int split_n, int N_ref) const {
        const char* env = std::getenv("DPA4C_K6B16");
        if (env && std::atoi(env) == 0) return false;
        if (use_occ6 && K_val <= 4 && split_n == 1 && cur_tf_active) return true;
        if (!use_occ6 && K_val <= 4 && split_n == 1 && cur_tf_active && N_ref >= 48) return true;
        return (!use_occ6 && K_val <= 4 && split_n == 1 && E_chk <= nb_chk * 8 && N_ref >= 24);
    }

    inline MUfunction select_k67_fn(bool use_occ6, int K_val, int E_chk, int nb_chk, bool use_str_fast = false, bool use_k6b16 = false) const {
        if (use_occ6) {
            if (K_val <= 4) {
                bool fh = (cur_fhff_active != 0);
                if (cur_tf_active && E_chk <= nb_chk * 16) {
                    if (get_tf_mode() == 1) return fh ? fn_67_tfk716_s16_h : fn_k67_tfk7_f16_s16;
                    return fh ? fn_67_tfcr16_s16_h : fn_k67_tfcr_16_s16;
                }
                return (E_chk <= nb_chk * 16) ? (fh ? fn_67_1c_h : fn_k6b_k7_1c_k4) : fn_k6b_k7_k4;
            }
            return fn_k6b_k7_k8;
        } else {
            if (K_val <= 4) {
                bool fh = (cur_fhff_active != 0);
                if (cur_tf_active && use_k6b16 && E_chk <= nb_chk * 16) {
                    if (get_tf_mode() == 1) return use_str_fast ? (fh ? fn_67_tfk716_s16_h : fn_k67_tfk7_f16_s16) : (fh ? fn_67_tfk716_ns_h : fn_k67_tfk7_f16_ns);
                    return use_str_fast ? (fh ? fn_67_tfcr16_s16_h : fn_k67_tfcr_16_s16) : (fh ? fn_67_tfcr16_ns_h : fn_k67_tfcr_16_ns);
                }
                if (E_chk <= nb_chk * 8) {
                    if (use_k6b16) return use_str_fast ? (fh ? fn_67_f16s_h : fn_k6b_k7_fast16_1c_str_k4) : (fh ? fn_67_f16_h : fn_k6b_k7_fast16_1c_k4);
                    return use_str_fast ? (fh ? fn_67_f1cs_h : fn_k6b_k7_fast_1c_str_k4) : (fh ? fn_67_f1c_h : fn_k6b_k7_fast_1c_k4);
                }
                return fn_k6b_k7_fast_k4;
            }
            return fn_k6b_k7_fast_k8;
        }
    }

    inline int calc_nb_k7(int E, int split_n, bool use_occ6) const {
        if (!use_occ6 && std::getenv("DPA4C_TFMMA_FAST") && std::atoi(std::getenv("DPA4C_TFMMA_FAST")) > 0) {
            return std::max(1, (E + 15) / 16);
        }
        if (E <= 0) return 0;
        if (use_occ6) {
            if (const char* e = std::getenv("DPA4C_NB_K7_CAP")) {
                int cap = std::atoi(e);
                if (cap > 0) return std::min(cap, std::max(1, (E + 15) / 16));
            }
            int cap_2w = mp_count * 14 - 53 * split_n;
            int n16 = std::max(1, (E + 15) / 16);
            if (n16 <= cap_2w) return n16;
            int cap_1w = std::max(1, mp_count * 6 - 53 * split_n);
            int n32 = (E + 31) / 32;
            if (n32 <= cap_1w) return n32;
            return cap_1w;
        }
        // Fast small-E kernel (R68/O7 single-chunk covers 100% of E <= 3000!)
        int cap_fast = std::max(1, mp_count * 7);
        int n8 = std::max(1, (E + 7) / 8);
        if (n8 <= cap_fast) return n8;
        return std::min(cap_fast, (E + 15) / 16);
    }

    int K = 0;

    MUdeviceptr d_W = 0;
    MUdeviceptr d_WT = 0;
    MUdeviceptr d_W_bf16 = 0;
    MUdeviceptr d_WT_bf16 = 0;
    MUdeviceptr d_G = 0;
    MUdeviceptr d_M_adam = 0;
    MUdeviceptr d_V_adam = 0;
    MUdeviceptr d_desc_mean = 0;
    MUdeviceptr d_desc_inv_std = 0;

    MUdeviceptr d_pf_g = 0;
    MUdeviceptr d_pf_v = 0;
    MUdeviceptr d_pf_h = 0;
    MUdeviceptr d_pf_th_gam = 0;
    MUdeviceptr d_pf_th_bet = 0;
    MUdeviceptr d_pf_gamma = 0;
    MUdeviceptr d_pf_beta = 0;
    MUdeviceptr d_grad_gam = 0;
    MUdeviceptr d_grad_bet = 0;
    MUdeviceptr d_G_stripe = 0;

    MUdeviceptr d_ws_alpha = 0;
    MUdeviceptr d_ws_metrics = 0;
    MUdeviceptr d_ws_pfw_snap = 0;

    int ws_cap_N = 0;
    int ws_cap_E = 0;
    MUdeviceptr d_ws_rbf = 0;
    MUdeviceptr d_ws_drbf = 0;
    MUdeviceptr d_ws_go = 0;
    MUdeviceptr d_ws_dgo = 0;
    MUdeviceptr d_ws_phi = 0;
    MUdeviceptr d_ws_phi_dr = 0;
    MUdeviceptr d_ws_M = 0;
    MUdeviceptr d_ws_F = 0;
    MUdeviceptr d_ws_x0 = 0;
    MUdeviceptr d_ws_z0 = 0;
    MUdeviceptr d_ws_h0 = 0;
    MUdeviceptr d_ws_z1 = 0;
    MUdeviceptr d_ws_h1 = 0;
    MUdeviceptr d_ws_z2 = 0;
    MUdeviceptr d_ws_h2 = 0;
    MUdeviceptr d_ws_e_raw = 0;
    MUdeviceptr d_ws_tM = 0;
    MUdeviceptr d_ws_d0_sum_bar = 0;
    MUdeviceptr d_ws_dp_sum_bar = 0;
    MUdeviceptr d_ws_v = 0;
    MUdeviceptr d_ws_M_dot = 0;
    MUdeviceptr d_ws_div0_dot = 0;
    MUdeviceptr d_ws_divp_dot = 0;
    MUdeviceptr d_ws_x0_dot = 0;
    MUdeviceptr d_ws_h0_dot = 0;
    MUdeviceptr d_ws_h1_dot = 0;
    MUdeviceptr d_ws_h2_dot = 0;
    MUdeviceptr d_ws_dz0 = 0;
    MUdeviceptr d_ws_dz0_dot = 0;
    MUdeviceptr d_ws_dz1 = 0;
    MUdeviceptr d_ws_dz1_dot = 0;
    MUdeviceptr d_ws_dz2 = 0;
    MUdeviceptr d_ws_dz2_dot = 0;
    MUdeviceptr d_ws_dS = 0;
    MUdeviceptr d_ws_dS_dot = 0;
    MUdeviceptr d_ws_ro_primal = 0;

    DatasetGPU datasets[2];

    void free_workspace() {
        auto fn = [](MUdeviceptr& p) { if (p) { muMemFree(p); p = 0; } };
        fn(d_ws_rbf); fn(d_ws_drbf); fn(d_ws_go); fn(d_ws_dgo); fn(d_ws_phi); fn(d_ws_phi_dr); fn(d_ws_M); fn(d_ws_F);
        fn(d_ws_x0); fn(d_ws_z0); fn(d_ws_h0); fn(d_ws_z1); fn(d_ws_h1); fn(d_ws_z2); fn(d_ws_h2);
        fn(d_ws_e_raw); fn(d_ws_tM); fn(d_ws_d0_sum_bar); fn(d_ws_dp_sum_bar);
        fn(d_ws_v); fn(d_ws_M_dot); fn(d_ws_div0_dot); fn(d_ws_divp_dot);
        fn(d_ws_x0_dot); fn(d_ws_h0_dot); fn(d_ws_h1_dot); fn(d_ws_h2_dot);
        fn(d_ws_dz0); fn(d_ws_dz0_dot); fn(d_ws_dz1); fn(d_ws_dz1_dot); fn(d_ws_dz2); fn(d_ws_dz2_dot);
        fn(d_ws_dS); fn(d_ws_dS_dot); fn(d_ws_ro_primal);
        ws_cap_N = ws_cap_E = 0;
    }

    int ensure_workspace(int req_N, int req_E) {
        if (req_N <= ws_cap_N && req_E <= ws_cap_E) return 0;
        int new_N = std::max(ws_cap_N, std::max(req_N, 16));
        int new_E = std::max(ws_cap_E, std::max(req_E, 64));
        free_workspace();
        size_t sN = (size_t)new_N * sizeof(float);
        size_t sE = (size_t)new_E * sizeof(float);
        MU_CHECK(muMemAlloc(&d_ws_rbf, sE * 16));
        MU_CHECK(muMemAlloc(&d_ws_drbf, sE * 16));
        MU_CHECK(muMemAlloc(&d_ws_go, sE * 8));
        MU_CHECK(muMemAlloc(&d_ws_dgo, sE * 8));
        MU_CHECK(muMemAlloc(&d_ws_phi, sE * 8));
        MU_CHECK(muMemAlloc(&d_ws_phi_dr, sE * 8));
        MU_CHECK(muMemAlloc(&d_ws_M, sN * 40));
        MU_CHECK(muMemAlloc(&d_ws_F, sN * 3 * 16));
        MU_CHECK(muMemAlloc(&d_ws_x0, sN * 70));
        MU_CHECK(muMemAlloc(&d_ws_z0, sN * 192));
        MU_CHECK(muMemAlloc(&d_ws_h0, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_z1, sN * 192));
        MU_CHECK(muMemAlloc(&d_ws_h1, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_z2, sN * 192));
        MU_CHECK(muMemAlloc(&d_ws_h2, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_e_raw, sN));
        MU_CHECK(muMemAlloc(&d_ws_tM, sN * 40));
        MU_CHECK(muMemAlloc(&d_ws_d0_sum_bar, sN));
        MU_CHECK(muMemAlloc(&d_ws_dp_sum_bar, sN));
        MU_CHECK(muMemAlloc(&d_ws_v, sN * 3));
        MU_CHECK(muMemAlloc(&d_ws_M_dot, sN * 40));
        MU_CHECK(muMemAlloc(&d_ws_div0_dot, sN));
        MU_CHECK(muMemAlloc(&d_ws_divp_dot, sN));
        MU_CHECK(muMemAlloc(&d_ws_x0_dot, sN * 70));
        MU_CHECK(muMemAlloc(&d_ws_h0_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_h1_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_h2_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz0, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz0_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz1, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz1_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz2, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dz2_dot, sN * 96));
        MU_CHECK(muMemAlloc(&d_ws_dS, sN * 40));
        MU_CHECK(muMemAlloc(&d_ws_dS_dot, sN * 40));
        MU_CHECK(muMemAlloc(&d_ws_ro_primal, sN * 448));
        ws_cap_N = new_N;
        ws_cap_E = new_E;
        return sync_all_k67_ptrs();
    }

    int sync_k67_ptrs(DatasetGPU& ds) {
        if (!ds.loaded) return 0;
        if (!ds.d_k234_ptrs) MU_CHECK(muMemAlloc(&ds.d_k234_ptrs, sizeof(K234PtrsHost)));
        if (!ds.d_k56_ptrs)  MU_CHECK(muMemAlloc(&ds.d_k56_ptrs,  sizeof(K56PtrsHost)));
        if (!ds.d_k67_ptrs)  MU_CHECK(muMemAlloc(&ds.d_k67_ptrs,  sizeof(K67PtrsHost)));
        K234PtrsHost h234{};
        h234.pf_g            = (uint64_t)d_pf_g;
        h234.pf_v            = (uint64_t)d_pf_v;
        h234.pf_h            = (uint64_t)d_pf_h;
        h234.pf_th_gam       = (uint64_t)d_pf_th_gam;
        h234.pf_th_bet       = (uint64_t)d_pf_th_bet;
        h234.pf_gamma        = (uint64_t)d_pf_gamma;
        h234.pf_beta         = (uint64_t)d_pf_beta;
        h234.desc_mean       = (uint64_t)d_desc_mean;
        h234.desc_inv_std    = (uint64_t)d_desc_inv_std;
        h234.atom_row_ptr    = (uint64_t)ds.d_atom_row_ptr;
        h234.atom_deg        = (uint64_t)ds.d_atom_deg;
        h234.atom_type_local = (uint64_t)ds.d_atom_type_local;
        h234.atom_div0       = (uint64_t)ds.d_atom_div0;
        h234.atom_inv_div0   = (uint64_t)ds.d_atom_inv_div0;
        h234.atom_divp       = (uint64_t)ds.d_atom_divp;
        h234.atom_inv_divp   = (uint64_t)ds.d_atom_inv_divp;
        h234.edge_src        = (uint64_t)ds.d_edge_src;
        h234.edge_g0         = (uint64_t)ds.d_edge_g0;
        h234.edge_g1         = (uint64_t)ds.d_edge_g1;
        h234.ws_rbf          = (uint64_t)d_ws_rbf;
        h234.ws_drbf         = (uint64_t)d_ws_drbf;
        h234.ws_go           = (uint64_t)d_ws_go;
        h234.ws_dgo          = (uint64_t)d_ws_dgo;
        h234.ws_phi          = (uint64_t)d_ws_phi;
        h234.ws_phi_dr       = (uint64_t)d_ws_phi_dr;
        h234.ws_M            = (uint64_t)d_ws_M;
        h234.ws_x0           = (uint64_t)d_ws_x0;
        h234.ws_z0           = (uint64_t)d_ws_z0;
        h234.ws_h0           = (uint64_t)d_ws_h0;
        h234.ws_z1           = (uint64_t)d_ws_z1;
        h234.ws_h1           = (uint64_t)d_ws_h1;
        h234.ws_z2           = (uint64_t)d_ws_z2;
        h234.ws_h2           = (uint64_t)d_ws_h2;
        h234.ws_e_raw        = (uint64_t)d_ws_e_raw;
        h234.ws_ro_primal    = (uint64_t)d_ws_ro_primal;
        h234.ws_dz0_dot      = (uint64_t)d_ws_dz0_dot;
        h234.ws_dz1_dot      = (uint64_t)d_ws_dz1_dot;
        h234.ws_dz2_dot      = (uint64_t)d_ws_dz2_dot;
        h234.ws_dS_dot       = (uint64_t)d_ws_dS_dot;
        h234.W_bf16          = (uint64_t)d_W_bf16;
        h234.WT_bf16         = (uint64_t)d_WT_bf16;
        h234.steps_g         = (uint64_t)d_pers_steps;
        h234.g_state         = (uint64_t)d_g_state;
        MU_CHECK(muMemcpyHtoD(ds.d_k234_ptrs, &h234, sizeof(K234PtrsHost)));

        K56PtrsHost h56{};
        h56.desc_inv_std    = (uint64_t)d_desc_inv_std;
        h56.atom_row_ptr    = (uint64_t)ds.d_atom_row_ptr;
        h56.atom_deg        = (uint64_t)ds.d_atom_deg;
        h56.atom_type_local = (uint64_t)ds.d_atom_type_local;
        h56.atom_inv_div0   = (uint64_t)ds.d_atom_inv_div0;
        h56.atom_inv_divp   = (uint64_t)ds.d_atom_inv_divp;
        h56.edge_src        = (uint64_t)ds.d_edge_src;
        h56.edge_g0         = (uint64_t)ds.d_edge_g0;
        h56.edge_g1         = (uint64_t)ds.d_edge_g1;
        h56.ws_phi          = (uint64_t)d_ws_phi;
        h56.ws_phi_dr       = (uint64_t)d_ws_phi_dr;
        h56.ws_M            = (uint64_t)d_ws_M;
        h56.ws_e_raw        = (uint64_t)d_ws_e_raw;
        h56.ws_F            = (uint64_t)d_ws_F;
        h56.atom_f_target   = (uint64_t)ds.d_atom_f_target;
        h56.ws_z0           = (uint64_t)d_ws_z0;
        h56.ws_z1           = (uint64_t)d_ws_z1;
        h56.ws_z2           = (uint64_t)d_ws_z2;
        h56.ws_v            = (uint64_t)d_ws_v;
        h56.ws_metrics      = (uint64_t)d_ws_metrics;
        h56.ws_x0_dot       = (uint64_t)d_ws_x0_dot;
        h56.ws_h0_dot       = (uint64_t)d_ws_h0_dot;
        h56.ws_h1_dot       = (uint64_t)d_ws_h1_dot;
        h56.ws_h2_dot       = (uint64_t)d_ws_h2_dot;
        h56.ws_dz0          = (uint64_t)d_ws_dz0;
        h56.ws_dz0_dot      = (uint64_t)d_ws_dz0_dot;
        h56.ws_dz1          = (uint64_t)d_ws_dz1;
        h56.ws_dz1_dot      = (uint64_t)d_ws_dz1_dot;
        h56.ws_dz2          = (uint64_t)d_ws_dz2;
        h56.ws_dz2_dot      = (uint64_t)d_ws_dz2_dot;
        h56.ws_dS           = (uint64_t)d_ws_dS;
        h56.ws_dS_dot       = (uint64_t)d_ws_dS_dot;
        h56.ws_alpha_out    = (uint64_t)d_ws_alpha;
        h56.grad_gam        = (uint64_t)d_grad_gam;
        h56.grad_bet        = (uint64_t)d_grad_bet;
        h56.G_stripe        = (uint64_t)d_G_stripe;
        h56.ws_ro_primal    = (uint64_t)d_ws_ro_primal;
        h56.ws_pfw_snap     = (uint64_t)d_ws_pfw_snap;
        h56.W_bf16          = (uint64_t)d_W_bf16;
        h56.WT_bf16         = (uint64_t)d_WT_bf16;
        h56.steps_g         = (uint64_t)d_pers_steps;
        h56.g_state         = (uint64_t)d_g_state;
        h56.K               = K;
        h56.pad_k           = 0;
        MU_CHECK(muMemcpyHtoD(ds.d_k56_ptrs, &h56, sizeof(K56PtrsHost)));

        K67PtrsHost h;
        h.edge_sd    = (uint64_t)ds.d_edge_sd;
        h.edge_g0    = (uint64_t)ds.d_edge_g0;
        h.edge_g1    = (uint64_t)ds.d_edge_g1;
        h.ws_rbf     = (uint64_t)d_ws_rbf;
        h.ws_drbf    = (uint64_t)d_ws_drbf;
        h.ws_go      = (uint64_t)d_ws_go;
        h.ws_dgo     = (uint64_t)d_ws_dgo;
        h.ws_v       = (uint64_t)d_ws_v;
        h.ws_dS      = (uint64_t)d_ws_dS;
        h.ws_dS_dot  = (uint64_t)d_ws_dS_dot;
        h.G_stripe   = (uint64_t)d_G_stripe;
        h.steps_g    = (uint64_t)d_pers_steps;
        h.g_state    = (uint64_t)d_g_state;
        MU_CHECK(muMemcpyHtoD(ds.d_k67_ptrs, &h, sizeof(K67PtrsHost)));
        return 0;
    }

    int sync_k8_ptrs() {
        if (!d_k8_ptrs) MU_CHECK(muMemAlloc(&d_k8_ptrs, sizeof(K8PtrsHost)));
        K8PtrsHost h8{};
        h8.W         = (uint64_t)d_W;
        h8.WT        = (uint64_t)d_WT;
        h8.G         = (uint64_t)d_G;
        h8.M         = (uint64_t)d_M_adam;
        h8.V         = (uint64_t)d_V_adam;
        h8.W_bf16    = (uint64_t)d_W_bf16;
        h8.WT_bf16   = (uint64_t)d_WT_bf16;
        h8.pf_g      = (uint64_t)d_pf_g;
        h8.pf_v      = (uint64_t)d_pf_v;
        h8.pf_h      = (uint64_t)d_pf_h;
        h8.pf_th_gam = (uint64_t)d_pf_th_gam;
        h8.pf_th_bet = (uint64_t)d_pf_th_bet;
        h8.pf_gamma  = (uint64_t)d_pf_gamma;
        h8.pf_beta   = (uint64_t)d_pf_beta;
        h8.grad_gam  = (uint64_t)d_grad_gam;
        h8.grad_bet  = (uint64_t)d_grad_bet;
        h8.G_stripe  = (uint64_t)d_G_stripe;
        h8.ws_F        = (uint64_t)d_ws_F;
        h8.ws_pfw_snap = (uint64_t)d_ws_pfw_snap;
        h8.steps_g     = (uint64_t)d_pers_steps;
        h8.g_state   = (uint64_t)d_g_state;
        MU_CHECK(muMemcpyHtoD(d_k8_ptrs, &h8, sizeof(K8PtrsHost)));
        return 0;
    }

    int sync_all_k67_ptrs() {
        if (sync_k8_ptrs() != 0) return -1;
        for (int s = 0; s < 2; ++s) {
            if (datasets[s].loaded) {
                int rc = sync_k67_ptrs(datasets[s]);
                if (rc != 0) return rc;
            }
        }
        return 0;
    }

    int launch_k1() {
        int K_val = K;
        void* args[] = {
            &d_W, &d_pf_g, &d_pf_v, &d_pf_h,
            &d_pf_th_gam, &d_pf_th_bet, &d_pf_gamma, &d_pf_beta, &K_val
        };
        MU_CHECK(muLaunchKernel(fn_k1, (unsigned)(K * K), 1, 1, 96, 1, 1, 0, stream, args, nullptr));
        return 0;
    }

    // Launches 6 kernels for a training frame (k2, k3, k4, k5+k4b, k6, k6b+k7),
    // or 4 kernels for eval-only frame (k2, k3, k4, k4b).
    int launch_frame_fwd_bwd(
        const DatasetGPU& ds,
        int frame_id,
        double pref_e,
        double pref_f,
        int batch_size,
        int norm_exp,
        int accum_metrics,
        int do_backward,
        int record_metrics,
        int do_fused_adam = 0,
        float step_size = 0.0f,
        float inv_sqrt_bc2 = 1.0f,
        MUdeviceptr metrics_dst = 0
    ) {
        int atom_off = ds.frame_atom_off[frame_id];
        int N        = ds.frame_N[frame_id];
        int edge_off = ds.frame_edge_off[frame_id];
        int E        = ds.frame_E[frame_id];
        double e_target_adj = ds.frame_e_target_adj[frame_id];
        int K_val = K;

        double pref_e_norm  = pref_e / ((double)N * (double)batch_size);
        double pref_f_norm  = pref_f / (3.0 * (double)N * (double)batch_size);
        double e_grad_scale = 2.0 * pref_e_norm;
        double f_grad_scale_d = 2.0 * pref_f_norm;
        float  f_grad_scale = (float)f_grad_scale_d;
        double inv_N2 = 1.0 / ((double)N * (double)N);
        double inv_3N = 1.0 / (3.0 * (double)N);

        int md_f = ds.frame_max_deg[frame_id];
        int mode_234 = select_mode_234(md_f);
        bool use_384_56  = (md_f <= 96) && (std::getenv("DPA4C_K56_FORCE_768") == nullptr);
        MUfunction f234_d = get_k234_fn(mode_234, !do_backward);
        unsigned bsz234_d = (mode_234 == 1 || mode_234 == 2 || mode_234 == 5) ? 384u : 768u;
        MUfunction f56_d  = use_384_56  ? (cur_fhff_active ? fn_56_384_h : fn_k56_384) : (cur_fhff_active ? fn_56_768_h : fn_k56);
        unsigned bsz56_d  = use_384_56  ? 384u : 768u;

        // 1. K234 SUPER-FUSED (384 thr if deg<=48 else 768 thr)
        {
            int do_bwd1 = 1, direct_off = -1;
            void* args[] = {
                &d_W, &d_WT, &d_ws_F, (void*)&ds.d_k234_ptrs,
                &atom_off, &edge_off, &K_val, &do_bwd1, &direct_off
            };
            MU_CHECK(muLaunchKernel(f234_d, (unsigned)N, 1, 1, bsz234_d, 1, 1, 0, stream, args, nullptr));
        }

        if (!do_backward) {
            MUdeviceptr mdst = metrics_dst ? metrics_dst : d_ws_metrics;
            void* args[] = {
                &d_ws_e_raw, &d_ws_F, (void*)&ds.d_atom_f_target,
                &e_target_adj, &e_grad_scale, &f_grad_scale_d, &pref_e_norm, &pref_f_norm,
                &d_ws_alpha, &d_ws_v, &mdst,
                &atom_off, &N, &accum_metrics
            };
            MU_CHECK(muLaunchKernel(fn_k4b, 1, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            return 0;
        }

        // 2. K56 SUPER-FUSED (384 thr if deg<=48 else 768 thr)
        {
            if (record_metrics) {
                double m_dir[5] = { e_target_adj, pref_e_norm, pref_f_norm, inv_N2, inv_3N };
                MU_CHECK(muMemcpyHtoDAsync(ds.d_k56_ptrs + offsetof(K56PtrsHost, dir_e_target_adj), m_dir, sizeof(m_dir), stream));
            }
            unsigned nblk56 = record_metrics ? (unsigned)(N + 1) : (unsigned)N;
            float eta_hi = (float)e_target_adj;
            float eta_lo = (float)(e_target_adj - (double)eta_hi);
            float e_grad_scale_f = (float)e_grad_scale;
            int direct_off = -1;
            void* args[] = {
                &d_W, &d_WT, &d_G, (void*)&ds.d_k56_ptrs,
                &f_grad_scale,
                &atom_off, &edge_off, &N, &N, &accum_metrics,
                &eta_hi, &eta_lo, &e_grad_scale_f, &direct_off
            };
            MU_CHECK(muLaunchKernel(f56_d, nblk56, 1, 1, bsz56_d, 1, 1, 0, stream, args, nullptr));
        }

        // 3. K6b + K7 SUPER-FUSED v11: 53-blk 16x32 dot4 K6b + 8-edge w32 (small E) OR 16-edge w16 occ=6 (large E)!
        {
            int split_n = (N >= 160) ? 2 : 1;
            int fused_flag = (do_fused_adam && split_n == 1) ? 1 : 0;
            bool use_occ6 = (ds.max_N >= 160) || (ds.max_E > 3000) || (std::getenv("DPA4C_FORCE_OCC6") != nullptr);
            int nb_k7 = calc_nb_k7(E, split_n, use_occ6);
            bool use_k6b16 = want_k6b16(use_occ6, K_val, E, nb_k7, split_n, N);
            unsigned total_blocks = (unsigned)((use_k6b16 ? 104 : 53 * split_n) + nb_k7);
            int direct_off = -1;
            bool _tff2 = (std::getenv("DPA4C_TFMMA_FAST") && std::atoi(std::getenv("DPA4C_TFMMA_FAST")) > 0);
            bool use_str_fast = (!use_occ6 && K_val <= 4 && ds.max_E > 800 && E <= nb_k7 * (_tff2 ? 16 : 8) && split_n == 1 && do_fused_adam);
            MUfunction fn_k67 = select_k67_fn(use_occ6, K_val, E, nb_k7, use_str_fast, use_k6b16);
            void* args[] = {
                &d_W, &d_pf_gamma,
                &d_ws_x0, &d_ws_x0_dot, &d_ws_h0, &d_ws_h0_dot,
                &d_ws_h1, &d_ws_h1_dot, &d_ws_h2, &d_ws_h2_dot,
                &d_ws_dz0, &d_ws_dz0_dot, &d_ws_dz1, &d_ws_dz1_dot, &d_ws_dz2, &d_ws_dz2_dot,
                &d_ws_alpha,
                (void*)&ds.d_k67_ptrs,
                &d_G, &d_grad_gam, &d_grad_bet,
                &d_adam_ptrs, &step_size, &inv_sqrt_bc2, &fused_flag,
                &N, &split_n, &edge_off, &E, &K_val, &nb_k7,
                &direct_off
            };
            MU_CHECK(muLaunchKernel(fn_k67, total_blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
        }

        return 0;
    }

    // 4. K8 SUPER-FUSED v11: 3-Block x 1024-Thread ZERO-Next-K1 (+ Optional 16-Stripe Sum!)
    MUgraphExec ge_grad = nullptr;
    bool grad_graph_valid = false;

    void destroy_grad_graph() {
        if (ge_grad) { muGraphExecDestroy(ge_grad); ge_grad = nullptr; }
        grad_graph_valid = false;
    }

    // Multi-frame gradient accumulation WITHOUT an optimizer update.
    // Runs the direct per-frame forward+backward path with ``batch_size=n_frames``
    // (averaged loss/gradients over the batch), then a zero-step k8 pass folds
    // the PairFiLM T/PF_W gradients and the striped radial/readout gradients into
    // the flat N_PARAMS gradient buffer d_G.  Weights are untouched because the
    // zero-step k8 Adam uses step_size = 0, so only d_G (and the unused M/V
    // state) are modified.  Semantics mirror the batch>1 fallback of
    // ``run_steps`` (accum_metrics = 1 after the first frame so the k56 prologue
    // zeroing of grad_gam/bet/stripes happens exactly once).
    int launch_grad_accum(const int32_t* frame_ids, int n_frames,
                          double pref_e, double pref_f, int norm_exp) {
        const DatasetGPU& ds = datasets[0];
        if (!ds.loaded || n_frames <= 0 || !frame_ids) return -1;
        cur_tf_active = 0;
        cur_fhff_active = 0;
        if (sync_wt_if_dirty() != 0) return -1;
        ensure_adam_ptrs(0.0f, 0.0f, 1.0f);
        MU_CHECK(muMemsetD32Async(d_G, 0, N_PARAMS, stream));
        MU_CHECK(muMemsetD32Async(d_grad_gam, 0, KK_MAX * 8, stream));
        MU_CHECK(muMemsetD32Async(d_grad_bet, 0, KK_MAX * 8, stream));
        MU_CHECK(muMemsetD32Async(d_G_stripe, 0, 16 * 1280, stream));
        MU_CHECK(muMemsetD32Async(d_ws_F, 0, (size_t)ds.max_N * 3 * 16, stream));
        if (K > 4) { if (launch_k1() != 0) return -1; }
        for (int b = 0; b < n_frames; ++b) {
            int fid = frame_ids[b];
            if (fid < 0 || fid >= ds.num_frames) return -1;
            int accum = (b > 0) ? 1 : 0;
            int is_last = (b + 1 == n_frames) ? 1 : 0;
            MU_CHECK(muMemsetD32Async(d_ws_F, 0, (size_t)ds.frame_N[fid] * 3, stream));
            if (launch_frame_fwd_bwd(ds, fid, pref_e, pref_f, n_frames, norm_exp,
                                     accum, 1, is_last, 0, 0.0f, 1.0f, 0) != 0)
                return -1;
        }
        int use_16str = (ds.max_N >= 160 || ds.max_E > 3000) ? 1 : 0;
        if (launch_k8(1, 0.0f, 0.0f, 0.0f, 1.0f, 1, 0, 0, 0, 0, use_16str) != 0)
            return -1;
        return 0;
    }

    int launch_k8(int step_1based, float lr, float beta1, float beta2, float eps,
                  int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam = 0,
                  int next_N3 = 0, int use_16str = 0) {
        double bc1 = 1.0 - std::pow((double)beta1, (double)step_1based);
        double bc2 = 1.0 - std::pow((double)beta2, (double)step_1based);
        float step_size = (float)((double)lr / bc1);
        float inv_sqrt_bc2 = (float)(1.0 / std::sqrt(bc2));
        int K_val = K;
        int direct_off = -1;
        MUfunction fn8; unsigned nblk8, bsz8;
        select_k8_cfg(K_val, skip_fn_adam, use_16str, do_next_pf, fn8, nblk8, bsz8);
        void* args[] = {
            &d_k8_ptrs,
            &step_size, &inv_sqrt_bc2, &beta1, &beta2, &eps,
            &K_val, &do_adam, &do_zero_grad, &do_next_pf, &skip_fn_adam,
            &next_N3, &direct_off
        };
        MU_CHECK(muLaunchKernel(fn8, nblk8, 1, 1, bsz8, 1, 1, 0, stream, args, nullptr));
        return 0;
    }
};

extern "C" {

void* dpa4c_engine_create(const char* mubin_path, int K, const float* desc_mean, const float* desc_inv_std) {
    if (K <= 0 || K > K_MAX) {
        fprintf(stderr, "[dpa4c_train] Invalid K=%d (must be 1..%d)\n", K, K_MAX);
        return nullptr;
    }
    auto* eng = new DPA4CTrainEngine();
    eng->K = K;

    MU_CHECK_PTR(muInit(0));
    MU_CHECK_PTR(muCtxGetCurrent(&eng->ctx));
    if (eng->ctx == nullptr) {
        MU_CHECK_PTR(muDeviceGet(&eng->dev, 0));
        MU_CHECK_PTR(muDevicePrimaryCtxRetain(&eng->ctx, eng->dev));
        MU_CHECK_PTR(muCtxSetCurrent(eng->ctx));
        eng->owns_primary_ctx = true;
    } else {
        MU_CHECK_PTR(muCtxGetDevice(&eng->dev));
    }

    MU_CHECK_PTR(muDeviceGetAttribute(&eng->mp_count, MU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, eng->dev));
    if (eng->mp_count <= 0) eng->mp_count = 56;
    if (const char* env_mp = std::getenv("DPA4C_FORCE_MP_COUNT")) {
        int forced = std::atoi(env_mp);
        if (forced > 0 && forced < eng->mp_count) eng->mp_count = forced;
    }
    MU_CHECK_PTR(muStreamCreate(&eng->stream, MU_STREAM_NON_BLOCKING));

    std::ifstream ifs(mubin_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fprintf(stderr, "[dpa4c_train] Cannot open mubin: %s\n", mubin_path);
        delete eng;
        return nullptr;
    }
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<char> buf(sz);
    ifs.read(buf.data(), (std::streamsize)sz);

    MU_CHECK_PTR(muModuleLoadData(&eng->mod, buf.data()));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k1,             eng->mod, "k1_pairfilm_fwd"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k234,           eng->mod, "k234_edge_node_force"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k234_384,       eng->mod, "k234_edge_node_force_384"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k234_384_ovl,   eng->mod, "k234_edge_node_force_384_ovl"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k234_768_ovl,   eng->mod, "k234_edge_node_force_768_ovl"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k234_768_1p,    eng->mod, "k234_edge_node_force_768_1p"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k4b,            eng->mod, "k4b_loss_residuals"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k56,            eng->mod, "k56_jvp_node_dual_vjp"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k56_384,        eng->mod, "k56_jvp_node_dual_vjp_384"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast_k4, eng->mod, "k6b_k7_fused_fast_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast_1c_k4, eng->mod, "k6b_k7_fused_fast_1c_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast_1c_str_k4, eng->mod, "k6b_k7_fused_fast_1c_str_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast16_1c_k4, eng->mod, "k6b_k7_fused_fast16_1c_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast16_1c_str_k4, eng->mod, "k6b_k7_fused_fast16_1c_str_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_1c_k4,      eng->mod, "k6b_k7_fused_1c_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tf_both,       eng->mod, "k67_1c_tfmma_both"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tf_cr,         eng->mod, "k67_1c_tfmma_cr"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_oz_k6b,        eng->mod, "k67_1c_oz3_k6b_tfk7"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_oz_both,       eng->mod, "k67_1c_oz3_both"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_oz_16_ns,      eng->mod, "k67_1c_oz3_16_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_oz_16_s16,     eng->mod, "k67_1c_oz3_16_s16"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tfk7_f16_s16,  eng->mod, "k67_1c_tfk7_f16_s16"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tfk7_f16_ns,   eng->mod, "k67_1c_tfk7_f16_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tfcr_16_s16,   eng->mod, "k67_1c_tfcr_16_s16"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tfcr_16_ns,    eng->mod, "k67_1c_tfcr_16_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tfcr_53_ns,    eng->mod, "k67_1c_tfcr_53_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k67_tf_k7,         eng->mod, "k67_1c_tfmma_k7"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_fast_k8, eng->mod, "k6b_k7_fused_fast_k8"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_k4,      eng->mod, "k6b_k7_fused_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k6b_k7_k8,      eng->mod, "k6b_k7_fused_k8"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k4,          eng->mod, "k8_pfb_adam_nextpf_k4"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k4_str,      eng->mod, "k8_pfb_adam_nextpf_k4_str"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k4_full,     eng->mod, "k8_pfb_adam_nextpf_k4_full"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k4_str_full, eng->mod, "k8_pfb_adam_nextpf_k4_str_full"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k8,          eng->mod, "k8_pfb_adam_nextpf_k8"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k2_256_ns,   eng->mod, "k8_k2_256_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k2_256_str16,eng->mod, "k8_k2_256_str16"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k3_448_ns,   eng->mod, "k8_k3_448_ns"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_k8_k3_448_str16,eng->mod, "k8_k3_448_str16"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_advance,        eng->mod, "k_advance_base"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_sync_wt,        eng->mod, "k_sync_wt_from_w"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_384_h,      eng->mod, "k234_384_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_384o_h,     eng->mod, "k234_384_ovl_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_768o_h,     eng->mod, "k234_768_ovl_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_768p_h,     eng->mod, "k234_768_1p_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_g06t_f,     eng->mod, "k234_384_g06_tiny_fp32"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_g06t_h,     eng->mod, "k234_384_g06_tiny_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_234_768o_f,     eng->mod, "k234_768_ovl_k40_fp32"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_56_384_h,       eng->mod, "k56_384_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_56_768_h,       eng->mod, "k56_768_fhff"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_f1c_h,       eng->mod, "k67_f1c_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_f1cs_h,      eng->mod, "k67_f1cs_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_f16_h,       eng->mod, "k67_f16_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_f16s_h,      eng->mod, "k67_f16s_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_1c_h,        eng->mod, "k67_1c_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_tfcr16_s16_h,eng->mod, "k67_1c_tfcr_16_s16_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_tfcr16_ns_h, eng->mod, "k67_1c_tfcr_16_ns_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_tfk716_s16_h,eng->mod, "k67_1c_tfk7_f16_s16_h"));
    MU_CHECK_PTR(muModuleGetFunction(&eng->fn_67_tfk716_ns_h, eng->mod, "k67_1c_tfk7_f16_ns_h"));

    MU_CHECK_PTR(muMemAlloc(&eng->d_W, (28928 + 2336) * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_WT, N_WT * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_W_bf16, N_W_BF16 * sizeof(uint16_t)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_WT_bf16, N_WT * sizeof(uint16_t)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_G, N_PARAMS * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_M_adam, N_PARAMS * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_V_adam, N_PARAMS * sizeof(float)));
    MU_CHECK_PTR(muMemsetD32(eng->d_G, 0, N_PARAMS));
    MU_CHECK_PTR(muMemsetD32(eng->d_M_adam, 0, N_PARAMS));
    MU_CHECK_PTR(muMemsetD32(eng->d_V_adam, 0, N_PARAMS));

    MU_CHECK_PTR(muMemAlloc(&eng->d_desc_mean, 70 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_desc_inv_std, 70 * sizeof(float)));
    MU_CHECK_PTR(muMemcpyHtoD(eng->d_desc_mean, desc_mean, 70 * sizeof(float)));
    MU_CHECK_PTR(muMemcpyHtoD(eng->d_desc_inv_std, desc_inv_std, 70 * sizeof(float)));

    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_g, KK_MAX * 48 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_v, KK_MAX * 48 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_h, KK_MAX * 48 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_th_gam, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_th_bet, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_gamma, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_pf_beta, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_grad_gam, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_grad_bet, KK_MAX * 8 * sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_G_stripe, 16 * 1280 * sizeof(float)));
    MU_CHECK_PTR(muMemsetD32(eng->d_grad_gam, 0, KK_MAX * 8));
    MU_CHECK_PTR(muMemsetD32(eng->d_grad_bet, 0, KK_MAX * 8));
    MU_CHECK_PTR(muMemsetD32(eng->d_G_stripe, 0, 16 * 1280));

    MU_CHECK_PTR(muMemAlloc(&eng->d_ws_alpha, sizeof(float)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_ws_metrics, 4 * sizeof(float)));
    eng->d_ws_pfw_snap = eng->d_W + (size_t)28928 * sizeof(float);
    MU_CHECK_PTR(muMemAlloc(&eng->d_adam_ptrs, sizeof(K6bAdamPtrsHost)));
    MU_CHECK_PTR(muMemAlloc(&eng->d_g_state, 2 * sizeof(int32_t)));
    if (eng->ensure_pers_steps(2048) != 0) { delete eng; return nullptr; }
    eng->ensure_adam_ptrs(0.9f, 0.999f, 1e-8f);

    return eng;
}

int dpa4c_engine_upload_dataset(
    void* handle,
    int slot,
    int num_frames,
    int total_atoms,
    int total_edges,
    const int32_t* frame_atom_off,
    const int32_t* frame_N,
    const int32_t* frame_edge_off,
    const int32_t* frame_E,
    const double*  frame_e_target_adj,
    const int32_t* atom_row_ptr,
    const int32_t* atom_deg,
    const int32_t* atom_type_local,
    const float*   atom_div0,
    const float*   atom_inv_div0,
    const float*   atom_divp,
    const float*   atom_inv_divp,
    const float*   atom_f_target,
    const int32_t* edge_src,
    const int32_t* edge_dst,
    const int32_t* edge_pid,
    const float*   edge_r,
    const float*   edge_inv_r,
    const float*   edge_ux,
    const float*   edge_uy,
    const float*   edge_uz,
    const float*   edge_chi,
    const float*   edge_dchi
) {
    if (!handle || (slot != 0 && slot != 1)) return -1;
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    DatasetGPU& ds = eng->datasets[slot];
    ds.free_all();

    ds.num_frames = num_frames;
    ds.total_atoms = total_atoms;
    ds.total_edges = total_edges;
    ds.frame_atom_off.assign(frame_atom_off, frame_atom_off + num_frames);
    ds.frame_N.assign(frame_N, frame_N + num_frames);
    ds.frame_edge_off.assign(frame_edge_off, frame_edge_off + num_frames);
    ds.frame_E.assign(frame_E, frame_E + num_frames);
    ds.frame_e_target_adj.assign(frame_e_target_adj, frame_e_target_adj + num_frames);

    ds.max_N = 0; ds.max_E = 0; ds.max_deg = 0;
    ds.frame_max_deg.assign(num_frames, 0);
    for (int f = 0; f < num_frames; ++f) {
        if (ds.frame_N[f] > ds.max_N) ds.max_N = ds.frame_N[f];
        if (ds.frame_E[f] > ds.max_E) ds.max_E = ds.frame_E[f];
        int a0 = ds.frame_atom_off[f], nf = ds.frame_N[f], md = 0;
        for (int i = 0; i < nf; ++i) {
            if (atom_deg[a0 + i] > md) md = atom_deg[a0 + i];
        }
        ds.frame_max_deg[f] = md;
        if (md > ds.max_deg) ds.max_deg = md;
    }

    size_t a_i32 = (size_t)std::max(1, total_atoms) * sizeof(int32_t);
    size_t a_f32 = (size_t)std::max(1, total_atoms) * sizeof(float);
    size_t e_i32 = (size_t)std::max(1, total_edges) * sizeof(int32_t);

    auto alloc_up = [](MUdeviceptr& p, const void* src, size_t bytes) -> MUresult {
        MUresult r = muMemAlloc(&p, bytes);
        if (r != MUSA_SUCCESS) return r;
        if (src && bytes > 0) return muMemcpyHtoD(p, src, bytes);
        return MUSA_SUCCESS;
    };

    MU_CHECK(alloc_up(ds.d_atom_row_ptr,    atom_row_ptr,    a_i32));
    MU_CHECK(alloc_up(ds.d_atom_deg,        atom_deg,        a_i32));
    MU_CHECK(alloc_up(ds.d_atom_type_local, atom_type_local, a_i32));
    MU_CHECK(alloc_up(ds.d_atom_div0,       atom_div0,       a_f32));
    MU_CHECK(alloc_up(ds.d_atom_inv_div0,   atom_inv_div0,   a_f32));
    MU_CHECK(alloc_up(ds.d_atom_divp,       atom_divp,       a_f32));
    MU_CHECK(alloc_up(ds.d_atom_inv_divp,   atom_inv_divp,   a_f32));
    MU_CHECK(alloc_up(ds.d_atom_f_target,   atom_f_target,   a_f32 * 3));
    {
        int nA = std::max(1, total_atoms);
        std::vector<int32_t> h_m4((size_t)nA * 4, 0);
        std::vector<float>   h_d4((size_t)nA * 4, 0.0f);
        for (int a = 0; a < total_atoms; ++a) {
            h_m4[a * 4 + 0] = atom_row_ptr[a];
            h_m4[a * 4 + 1] = atom_deg[a];
            h_m4[a * 4 + 2] = atom_type_local[a];
            h_m4[a * 4 + 3] = 0;
            h_d4[a * 4 + 0] = atom_div0[a];
            h_d4[a * 4 + 1] = atom_inv_div0[a];
            h_d4[a * 4 + 2] = atom_divp[a];
            h_d4[a * 4 + 3] = atom_inv_divp[a];
        }
        MU_CHECK(alloc_up(ds.d_atom_meta4, h_m4.data(), (size_t)nA * 4 * sizeof(int32_t)));
        MU_CHECK(alloc_up(ds.d_atom_div4,  h_d4.data(), (size_t)nA * 4 * sizeof(float)));
    }

    MU_CHECK(alloc_up(ds.d_edge_src,   edge_src,   e_i32));
    {
        int nE = std::max(1, total_edges);
        std::vector<int32_t> h_sd((size_t)nE * 2, 0);
        std::vector<float>   h_g0((size_t)nE * 4, 0.0f);
        std::vector<float>   h_g1((size_t)nE * 4, 0.0f);
        for (int e = 0; e < total_edges; ++e) {
            h_sd[e * 2 + 0] = edge_src[e];
            h_sd[e * 2 + 1] = edge_dst[e];
            h_g0[e * 4 + 0] = edge_ux[e];
            h_g0[e * 4 + 1] = edge_uy[e];
            h_g0[e * 4 + 2] = edge_uz[e];
            h_g0[e * 4 + 3] = edge_inv_r[e];
            h_g1[e * 4 + 0] = edge_chi[e];
            h_g1[e * 4 + 1] = edge_dchi[e];
            h_g1[e * 4 + 2] = edge_r[e];
            h_g1[e * 4 + 3] = (float)edge_pid[e];
        }
        MU_CHECK(alloc_up(ds.d_edge_sd, h_sd.data(), (size_t)nE * 2 * sizeof(int32_t)));
        MU_CHECK(alloc_up(ds.d_edge_g0, h_g0.data(), (size_t)nE * 4 * sizeof(float)));
        MU_CHECK(alloc_up(ds.d_edge_g1, h_g1.data(), (size_t)nE * 4 * sizeof(float)));
    }

    bool up_occ6 = (ds.max_E > 3000);
    ds.frame_nb_k7.resize((size_t)num_frames);
    ds.g_nb_k7 = 1;
    for (int f = 0; f < num_frames; ++f) {
        int nb_f = std::max(1, eng->calc_nb_k7(ds.frame_E[f], 1, up_occ6));
        ds.frame_nb_k7[f] = nb_f;
        if (nb_f > ds.g_nb_k7) ds.g_nb_k7 = nb_f;
    }
    ds.loaded = true;
    eng->sched_ready = false;
    eng->gcache.clear();
    eng->gcache_fp32.clear();
    int rc = eng->ensure_workspace(ds.max_N, ds.max_E);
    if (rc != 0) return rc;
    return eng->sync_k67_ptrs(ds);
}

int dpa4c_engine_set_weights(void* handle, const float* W_host) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    std::vector<float> WT_host(N_WT);
    std::vector<uint16_t> W_bf16_host(N_W_BF16);
    std::vector<uint16_t> WT_bf16_host(N_WT);
    build_wt_host(W_host, WT_host.data(), W_bf16_host.data(), WT_bf16_host.data());
    MU_CHECK(muStreamSynchronize(eng->stream));
    MU_CHECK(muMemcpyHtoD(eng->d_W, W_host, N_PARAMS * sizeof(float)));
    MU_CHECK(muMemcpyHtoD(eng->d_WT, WT_host.data(), N_WT * sizeof(float)));
    MU_CHECK(muMemcpyHtoD(eng->d_W_bf16, W_bf16_host.data(), N_W_BF16 * sizeof(uint16_t)));
    MU_CHECK(muMemcpyHtoD(eng->d_WT_bf16, WT_bf16_host.data(), N_WT * sizeof(uint16_t)));
    eng->wt_dirty_from_fhff = false;
    MU_CHECK(muMemsetD32Async(eng->d_G, 0, N_PARAMS, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_grad_gam, 0, KK_MAX * 8, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_grad_bet, 0, KK_MAX * 8, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));
    MU_CHECK(muStreamSynchronize(eng->stream));
    return 0;
}

int dpa4c_engine_get_weights(void* handle, float* W_host) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    MU_CHECK(muStreamSynchronize(eng->stream));
    MU_CHECK(muMemcpyDtoH(W_host, eng->d_W, N_PARAMS * sizeof(float)));
    return 0;
}

int dpa4c_engine_set_adam_state(void* handle, const float* M_host, const float* V_host) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    MU_CHECK(muStreamSynchronize(eng->stream));
    if (M_host) { MU_CHECK(muMemcpyHtoD(eng->d_M_adam, M_host, N_PARAMS * sizeof(float))); }
    else { MU_CHECK(muMemsetD32Async(eng->d_M_adam, 0, N_PARAMS, eng->stream)); }
    if (V_host) { MU_CHECK(muMemcpyHtoD(eng->d_V_adam, V_host, N_PARAMS * sizeof(float))); }
    else { MU_CHECK(muMemsetD32Async(eng->d_V_adam, 0, N_PARAMS, eng->stream)); }
    MU_CHECK(muStreamSynchronize(eng->stream));
    return 0;
}

int dpa4c_engine_get_adam_state(void* handle, float* M_host, float* V_host) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    MU_CHECK(muStreamSynchronize(eng->stream));
    if (M_host) MU_CHECK(muMemcpyDtoH(M_host, eng->d_M_adam, N_PARAMS * sizeof(float)));
    if (V_host) MU_CHECK(muMemcpyDtoH(V_host, eng->d_V_adam, N_PARAMS * sizeof(float)));
    return 0;
}

int dpa4c_engine_get_grads(void* handle, float* G_host) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    MU_CHECK(muStreamSynchronize(eng->stream));
    MU_CHECK(muMemcpyDtoH(G_host, eng->d_G, N_PARAMS * sizeof(float)));
    return 0;
}

// Device-to-device variant used by the fused training loop: the flat gradient
// is copied straight into a caller-owned device buffer, so the 17-group
// param.grad handoff never round-trips through the host.
int dpa4c_engine_get_grads_device(void* handle, float* G_device) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (!G_device) return -1;
    MU_CHECK(muStreamSynchronize(eng->stream));
    MU_CHECK(muMemcpyDtoD(reinterpret_cast<MUdeviceptr>(G_device),
                          reinterpret_cast<MUdeviceptr>(eng->d_G),
                          N_PARAMS * sizeof(float)));
    return 0;
}

int dpa4c_engine_accumulate_grads(
    void* handle,
    int n_frames,
    const int32_t* frame_ids,
    double pref_e,
    double pref_f,
    int norm_exp
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (eng->launch_grad_accum(frame_ids, n_frames, pref_e, pref_f, norm_exp) != 0) return -1;
    MU_CHECK(muStreamSynchronize(eng->stream));
    return 0;
}

int dpa4c_engine_capture_grad_graph(
    void* handle,
    int n_frames,
    const int32_t* frame_ids,
    double pref_e,
    double pref_f,
    int norm_exp,
    int* out_capture_count
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (!eng || n_frames <= 0 || !frame_ids) return -1;
    eng->destroy_grad_graph();
    if (eng->launch_grad_accum(frame_ids, n_frames, pref_e, pref_f, norm_exp) != 0) return -1;
    MU_CHECK(muStreamSynchronize(eng->stream));
    MUgraph g = nullptr;
    MU_CHECK(muStreamBeginCapture(eng->stream, MU_STREAM_CAPTURE_MODE_GLOBAL));
    int rc = eng->launch_grad_accum(frame_ids, n_frames, pref_e, pref_f, norm_exp);
    if (rc == 0) {
        if (muStreamEndCapture(eng->stream, &g) != MUSA_SUCCESS || !g) rc = -1;
    } else {
        MUgraph gg = nullptr;
        muStreamEndCapture(eng->stream, &gg);
        if (gg) muGraphDestroy(gg);
    }
    if (rc != 0) { if (g) muGraphDestroy(g); return -1; }
    MUresult ir = muGraphInstantiate(&eng->ge_grad, g, 0);
    muGraphDestroy(g);
    if (ir != MUSA_SUCCESS) { eng->ge_grad = nullptr; return -1; }
    eng->grad_graph_valid = true;
    if (out_capture_count) *out_capture_count = 1;
    return 0;
}

int dpa4c_engine_replay_grad_graph(void* handle) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (!eng || !eng->grad_graph_valid || !eng->ge_grad) return -1;
    MU_CHECK(muGraphLaunch(eng->ge_grad, eng->stream));
    return 0;
}

int dpa4c_engine_synchronize(void* handle) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (!eng) return -1;
    MU_CHECK(muStreamSynchronize(eng->stream));
    return 0;
}

int dpa4c_engine_single_step_debug(
    void* handle,
    int slot,
    int frame_id,
    double pref_e,
    double pref_f,
    int norm_exp,
    int do_adam,
    int step_1based,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float* out_F,
    float* out_metrics
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    const DatasetGPU& ds = eng->datasets[slot];
    if (!ds.loaded || frame_id < 0 || frame_id >= ds.num_frames) return -1;

    eng->cur_tf_active = 0; eng->cur_fhff_active = 0;
    if (eng->sync_wt_if_dirty() != 0) return -1;
    int N0 = ds.frame_N[frame_id];
    MU_CHECK(muMemsetD32Async(eng->d_G, 0, N_PARAMS, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_grad_gam, 0, KK_MAX * 8, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_grad_bet, 0, KK_MAX * 8, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));
    MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)N0 * 3, eng->stream));

    int use_16str = (ds.max_N >= 160 || ds.max_E > 3000) ? 1 : 0;
    if (eng->launch_k1() != 0) return -1;
    if (eng->launch_frame_fwd_bwd(ds, frame_id, pref_e, pref_f, 1, norm_exp, 0, 1, 1) != 0) return -1;
    // Keep d_G intact (do_zero_grad=0) and keep d_ws_F intact (next_N3=0) so caller can inspect grads/forces!
    if (eng->launch_k8(step_1based, lr, beta1, beta2, eps, do_adam, 0, 0, 0, 0, use_16str) != 0) return -1;
    if (do_adam && use_16str) MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));

    MU_CHECK(muStreamSynchronize(eng->stream));
    if (out_F) {
        int N = ds.frame_N[frame_id];
        MU_CHECK(muMemcpyDtoH(out_F, eng->d_ws_F, (size_t)N * 3 * sizeof(float)));
    }
    if (out_metrics) {
        MU_CHECK(muMemcpyDtoH(out_metrics, eng->d_ws_metrics, 4 * sizeof(float)));
    }
    return 0;
}

int dpa4c_engine_run_steps(
    void* handle,
    int step_start_1based,
    int n_steps,
    int batch_size,
    const int32_t* frame_ids,
    const float*   lrs,
    const double*  pref_es,
    const double*  pref_fs,
    int norm_exp,
    float beta1,
    float beta2,
    float eps,
    float* out_last_metrics
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    const DatasetGPU& ds = eng->datasets[0];
    if (!ds.loaded || batch_size <= 0 || n_steps <= 0) return -1;
    {
        int stp = eng->get_tf_polish_stop();
        int in_fast = (stp > 0 && step_start_1based <= stp) ? 1 : 0;
        eng->cur_tf_active   = in_fast ? eng->want_tf_for_ds(ds) : 0;
        eng->cur_fhff_active = (in_fast && eng->get_fhff_on() > 0 && eng->K <= 4) ? 1 : 0;
        if (!eng->cur_fhff_active) { if (eng->sync_wt_if_dirty() != 0) return -1; }
        else eng->wt_dirty_from_fhff = true;
    }

    // Fast 4-Kernel Cached muGraph Path (batch_size == 1 && max_N < 160 -> 100% of A01, A08, G06!)
    if (batch_size == 1 && ds.max_N < 160) {
        if (eng->ensure_pers_steps(n_steps) != 0) return -1;
        bool use_occ6 = (ds.max_E > 3000) || (std::getenv("DPA4C_FORCE_OCC6") != nullptr);
        int mode_234 = eng->select_mode_234(ds.max_deg);
        bool use_384_56  = (ds.max_deg <= 96) && (std::getenv("DPA4C_K56_FORCE_768") == nullptr);
        int max_nb_k7 = 1;
        std::vector<PersStepHost> h_steps_fallback;
        PersStepHost* h_steps = eng->h_pers_steps;
        if (!h_steps) { h_steps_fallback.resize((size_t)n_steps); h_steps = h_steps_fallback.data(); }
        double b1_pow = std::pow((double)beta1, (double)(step_start_1based - 1));
        double b2_pow = std::pow((double)beta2, (double)(step_start_1based - 1));
        for (int s = 0; s < n_steps; ++s) {
            int fid = frame_ids[s];
            int N = ds.frame_N[fid];
            int E = ds.frame_E[fid];
            int nb7 = ds.frame_nb_k7[fid];
            if (nb7 > max_nb_k7) max_nb_k7 = nb7;
            double e_target_adj = ds.frame_e_target_adj[fid];
            double pe_norm = pref_es[s] / (double)N;
            double pf_norm = pref_fs[s] / (3.0 * (double)N);
            b1_pow *= (double)beta1;
            b2_pow *= (double)beta2;
            double bc1 = 1.0 - b1_pow;
            double bc2 = 1.0 - b2_pow;
            PersStepHost st{};
            st.atom_off = ds.frame_atom_off[fid];
            st.N = N;
            st.edge_off = ds.frame_edge_off[fid];
            st.E = E;
            st.step_size = (float)((double)lrs[s] / bc1);
            st.inv_sqrt_bc2 = (float)(1.0 / std::sqrt(bc2));
            st.eta_hi = (float)e_target_adj;
            st.eta_lo = (float)(e_target_adj - (double)st.eta_hi);
            st.e_grad_scale = (float)(2.0 * pe_norm);
            st.f_grad_scale = (float)(2.0 * pf_norm);
            st.nb_k7 = nb7;
            int nN = (s + 1 < n_steps) ? ds.frame_N[frame_ids[s + 1]] : 0;
            int nstr = (nN > 64 && nN <= 128) ? F_STRIPES_N : 1;
            st.next_N3 = nN * 3 * nstr;
            st.e_target_adj = e_target_adj;
            st.pref_e_norm = pe_norm;
            st.pref_f_norm = pf_norm;
            st.inv_N2 = 1.0 / ((double)N * (double)N);
            st.inv_3N = 1.0 / (3.0 * (double)N);
            h_steps[(size_t)s] = st;
        }
        int g_nb_k7 = std::max(max_nb_k7, ds.g_nb_k7);
        if (eng->ensure_graphs(0, ds.max_N, g_nb_k7, use_occ6, mode_234, use_384_56, beta1, beta2, eps, n_steps >= 2000) != 0) return -1;
        if (eng->h_pers_steps) {
            MU_CHECK(muMemcpyHtoDAsync(eng->d_pers_steps, h_steps, (size_t)n_steps * sizeof(PersStepHost), eng->stream));
        } else {
            MU_CHECK(muMemcpyHtoD(eng->d_pers_steps, h_steps, (size_t)n_steps * sizeof(PersStepHost)));
        }
        if (eng->h_g_state) {
            eng->h_g_state[0] = 0; eng->h_g_state[1] = n_steps;
            MU_CHECK(muMemcpyHtoDAsync(eng->d_g_state, eng->h_g_state, 2 * sizeof(int32_t), eng->stream));
        } else {
            int32_t h_gs[2] = { 0, n_steps };
            MU_CHECK(muMemcpyHtoD(eng->d_g_state, h_gs, sizeof(h_gs)));
        }
        int N0 = ds.frame_N[frame_ids[0]];
        int nstr0 = (N0 > 64 && N0 <= 128) ? F_STRIPES_N : 1;
        MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)N0 * 3 * nstr0, eng->stream));
        bool use_str_fast = (!use_occ6 && eng->K <= 4 && ds.max_E > 800 && ds.max_E <= g_nb_k7 * 8);
        if (use_occ6 || use_str_fast) MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));
        if (eng->K > 4) { if (eng->launch_k1() != 0) return -1; }
        int rem = n_steps;
        int n2000 = (eng->gcache.ge_2000 != nullptr) ? (rem / 2000) : 0; rem -= n2000 * 2000;
        int n500  = rem / 500; rem %= 500;
        int n200  = rem / 200; rem %= 200;
        int n50   = rem / 50;  rem %= 50;
        for (int c = 0; c < n2000; ++c) MU_CHECK(muGraphLaunch(eng->gcache.ge_2000, eng->stream));
        for (int c = 0; c < n500;  ++c) MU_CHECK(muGraphLaunch(eng->gcache.ge_500,  eng->stream));
        for (int c = 0; c < n200;  ++c) MU_CHECK(muGraphLaunch(eng->gcache.ge_200,  eng->stream));
        for (int c = 0; c < n50;   ++c) MU_CHECK(muGraphLaunch(eng->gcache.ge_50,   eng->stream));
        for (int c = 0; c < rem;   ++c) MU_CHECK(muGraphLaunch(eng->gcache.ge_1,    eng->stream));
        MU_CHECK(muStreamSynchronize(eng->stream));
        if (out_last_metrics) {
            MU_CHECK(muMemcpyDtoH(out_last_metrics, eng->d_ws_metrics, 4 * sizeof(float)));
        }
        return 0;
    }

    // Fallback direct path (batch_size > 1 or N >= 160)
    if (eng->launch_k1() != 0) return -1;
    eng->ensure_adam_ptrs(beta1, beta2, eps);
    for (int s = 0; s < n_steps; ++s) {
        double pe = pref_es[s];
        double pf = pref_fs[s];
        int is_last = (s == n_steps - 1) ? 1 : 0;
        int step1 = step_start_1based + s;
        int can_fuse = (batch_size == 1 && ds.frame_N[frame_ids[s]] < 160) ? 1 : 0;
        float step_size = 0.0f, inv_sqrt_bc2 = 1.0f;
        if (can_fuse) {
            double bc1 = 1.0 - std::pow((double)beta1, (double)step1);
            double bc2 = 1.0 - std::pow((double)beta2, (double)step1);
            step_size = (float)((double)lrs[s] / bc1);
            inv_sqrt_bc2 = (float)(1.0 / std::sqrt(bc2));
        }
        for (int b = 0; b < batch_size; ++b) {
            int fid = frame_ids[s * batch_size + b];
            int accum = (b > 0) ? 1 : 0;
            MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)ds.frame_N[fid] * 3, eng->stream));
            if (eng->launch_frame_fwd_bwd(ds, fid, pe, pf, batch_size, norm_exp, accum, 1, is_last,
                                          can_fuse, step_size, inv_sqrt_bc2) != 0)
                return -1;
        }
        int do_next_pf = (s + 1 < n_steps) ? 1 : 0;
        int use_16str = (ds.max_N >= 160 || ds.max_E > 3000 || (eng->K <= 4 && ds.max_E > 800 && can_fuse && ds.frame_E[frame_ids[s * batch_size]] <= eng->calc_nb_k7(ds.frame_E[frame_ids[s * batch_size]], 1, false) * 8)) ? 1 : 0;
        if (eng->launch_k8(step1, lrs[s], beta1, beta2, eps, 1, 1, do_next_pf, can_fuse, 0, use_16str) != 0)
            return -1;
    }

    MU_CHECK(muStreamSynchronize(eng->stream));
    if (out_last_metrics) {
        MU_CHECK(muMemcpyDtoH(out_last_metrics, eng->d_ws_metrics, 4 * sizeof(float)));
        if (batch_size > 1) {
            out_last_metrics[0] /= (float)batch_size;
            out_last_metrics[1] /= (float)batch_size;
        }
    }
    return 0;
}

int dpa4c_engine_eval_frames(
    void* handle,
    int slot,
    int n_frames,
    const int32_t* frame_ids,
    double pref_e,
    double pref_f,
    int norm_exp,
    double* out_rmse
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    const DatasetGPU& ds = eng->datasets[slot];
    if (!ds.loaded || n_frames <= 0) return -1;

    if (eng->sync_wt_if_dirty() != 0) return -1;
    if (eng->K > 4) { if (eng->launch_k1() != 0) return -1; }
    if (eng->ensure_eval_metrics(n_frames) != 0) return -1;
    double sum_e_mse = 0.0;
    double sum_f_sq = 0.0;
    double sum_loss = 0.0;
    int64_t tot_f_comps = 0;

    for (int i = 0; i < n_frames; ++i) {
        int fid = frame_ids[i];
        int N = ds.frame_N[fid];
        MUdeviceptr mdst = eng->d_eval_metrics + (size_t)i * 4 * sizeof(float);
        MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)N * 3, eng->stream));
        if (eng->launch_frame_fwd_bwd(ds, fid, pref_e, pref_f, 1, norm_exp, 0, 0, 1, 0, 0.0f, 1.0f, mdst) != 0) return -1;
    }
    MU_CHECK(muStreamSynchronize(eng->stream));
    MU_CHECK(muMemcpyDtoH(eng->h_eval_metrics.data(), eng->d_eval_metrics, (size_t)n_frames * 4 * sizeof(float)));
    for (int i = 0; i < n_frames; ++i) {
        int fid = frame_ids[i];
        int N = ds.frame_N[fid];
        const float* m = eng->h_eval_metrics.data() + (size_t)i * 4;
        sum_e_mse += (double)m[0];
        sum_f_sq  += (double)m[1] * (double)(3 * N);
        sum_loss  += (double)m[2];
        tot_f_comps += 3LL * N;
    }

    if (out_rmse) {
        out_rmse[0] = std::sqrt(sum_e_mse / (double)n_frames);
        out_rmse[1] = std::sqrt(sum_f_sq / (double)tot_f_comps);
        out_rmse[2] = sum_loss / (double)n_frames;
    }
    return 0;
}

// Per-kernel MEDIAN MUevent profiler for 7 super-fused kernels (out_us[8]: 7 kernels + total_no_events)
int dpa4c_engine_profile_step(
    void* handle,
    int slot,
    int frame_id,
    int n_iters,
    double* out_us // [8]: k2, k3, k4, k5_res, k6, k6b_k7, k8_all, total_no_events
) {
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    const DatasetGPU& ds = eng->datasets[slot];
    if (!ds.loaded || frame_id < 0 || frame_id >= ds.num_frames || n_iters <= 0) return -1;

    MUevent ev[8];
    for (int i = 0; i < 8; ++i) MU_CHECK(muEventCreate(&ev[i], MU_EVENT_DEFAULT));
    std::vector<double> samples[7];
    for (int k = 0; k < 7; ++k) samples[k].reserve(n_iters);

    int atom_off = ds.frame_atom_off[frame_id];
    int N        = ds.frame_N[frame_id];
    int edge_off = ds.frame_edge_off[frame_id];
    int E        = ds.frame_E[frame_id];
    double e_target_adj = ds.frame_e_target_adj[frame_id];
    int K_val = eng->K;

    // Warmup 20 steps (lr=0 so weights stay intact!)
    eng->launch_k1();
    eng->ensure_adam_ptrs(0.9f, 0.999f, 1e-8f);
    int can_fuse_p = (N < 160) ? 1 : 0;
    int split_n = (N >= 160) ? 2 : 1;
    int fused_flag = (split_n == 1) ? 1 : 0;
    bool use_occ6 = (ds.max_N >= 160) || (ds.max_E > 3000) || (std::getenv("DPA4C_FORCE_OCC6") != nullptr);
    int nb_k7 = eng->calc_nb_k7(E, split_n, use_occ6);
    bool use_str_fast_p = (!use_occ6 && K_val <= 4 && ds.max_E > 800 && E <= nb_k7 * 8 && fused_flag);
    int use_16str = (use_occ6 || use_str_fast_p) ? 1 : 0;
    MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)N * 3, eng->stream));
    if (use_16str) MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));
    for (int w = 0; w < 20; ++w) {
        eng->launch_frame_fwd_bwd(ds, frame_id, 0.02, 1000.0, 1, 1, 0, 1, 0, can_fuse_p, 0.0f, 1.0f);
        eng->launch_k8(1, 0.0f, 0.9f, 0.999f, 1e-8f, 1, 1, 1, can_fuse_p, N * 3, use_16str);
    }
    MU_CHECK(muStreamSynchronize(eng->stream));

    double pref_e_norm  = 0.02 / (double)N;
    double pref_f_norm  = 1000.0 / (3.0 * (double)N);
    double e_grad_scale = 2.0 * pref_e_norm;
    float  f_grad_scale = (float)(2.0 * pref_f_norm);
    double inv_N2 = 1.0 / ((double)N * (double)N);
    double inv_3N = 1.0 / (3.0 * (double)N);
    float eta_hi = (float)e_target_adj;
    float eta_lo = (float)(e_target_adj - (double)eta_hi);
    float e_grad_scale_f = (float)e_grad_scale;
    int do_bwd1 = (N > 64 && N <= 128) ? 2 : 1, accum = (N > 64 && N <= 128) ? 2 : 0;
    int do_adam = 1, do_zero = 1, do_next = 1, direct_off_p = -1;
    int nstr_p = (N > 64 && N <= 128) ? F_STRIPES_N : 1;
    int next_N3 = N * 3 * nstr_p;
    MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)next_N3, eng->stream));
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, step_size = 0.0f, inv_sqrt_bc2 = 1.0f;
    bool use_k6b16_p = eng->want_k6b16(use_occ6, K_val, E, nb_k7, split_n, N);
    unsigned tot_k6b_k7 = (unsigned)((use_k6b16_p ? 104 : 53 * split_n) + nb_k7);
    MUfunction fn_k67 = eng->select_k67_fn(use_occ6, K_val, E, nb_k7, use_str_fast_p, use_k6b16_p);

    int md_p = ds.frame_max_deg[frame_id];
    int mode_234_p = eng->select_mode_234(md_p);
    bool use_384_56_p  = (md_p <= 96) && (std::getenv("DPA4C_K56_FORCE_768") == nullptr);
    MUfunction f234_p = eng->get_k234_fn(mode_234_p);
    unsigned bsz234_p = (mode_234_p == 1 || mode_234_p == 2 || mode_234_p == 5) ? 384u : 768u;
    MUfunction f56_p  = use_384_56_p  ? (eng->cur_fhff_active ? eng->fn_56_384_h : eng->fn_k56_384) : (eng->cur_fhff_active ? eng->fn_56_768_h : eng->fn_k56);
    unsigned bsz56_p  = use_384_56_p  ? 384u : 768u;

    for (int it = 0; it < n_iters; ++it) {
        MU_CHECK(muEventRecord(ev[0], eng->stream));
        {
            void* args[] = {
                &eng->d_W, &eng->d_WT, &eng->d_ws_F, (void*)&ds.d_k234_ptrs,
                &atom_off, &edge_off, &K_val, &do_bwd1, &direct_off_p
            };
            MU_CHECK(muLaunchKernel(f234_p, (unsigned)N, 1, 1, bsz234_p, 1, 1, 0, eng->stream, args, nullptr));
        }
        MU_CHECK(muEventRecord(ev[1], eng->stream));
        {
            void* args[] = {
                &eng->d_W, &eng->d_WT, &eng->d_G, (void*)&ds.d_k56_ptrs,
                &f_grad_scale,
                &atom_off, &edge_off, &N, &N, &accum,
                &eta_hi, &eta_lo, &e_grad_scale_f, &direct_off_p
            };
            MU_CHECK(muLaunchKernel(f56_p, (unsigned)N, 1, 1, bsz56_p, 1, 1, 0, eng->stream, args, nullptr));
        }
        MU_CHECK(muEventRecord(ev[2], eng->stream));
        {
            void* args[] = {&eng->d_W, &eng->d_pf_gamma,
                            &eng->d_ws_x0, &eng->d_ws_x0_dot, &eng->d_ws_h0, &eng->d_ws_h0_dot,
                            &eng->d_ws_h1, &eng->d_ws_h1_dot, &eng->d_ws_h2, &eng->d_ws_h2_dot,
                            &eng->d_ws_dz0, &eng->d_ws_dz0_dot, &eng->d_ws_dz1, &eng->d_ws_dz1_dot,
                            &eng->d_ws_dz2, &eng->d_ws_dz2_dot, &eng->d_ws_alpha,
                            (void*)&ds.d_k67_ptrs,
                            &eng->d_G, &eng->d_grad_gam, &eng->d_grad_bet,
                            &eng->d_adam_ptrs, &step_size, &inv_sqrt_bc2, &fused_flag,
                            &N, &split_n, &edge_off, &E, &K_val, &nb_k7,
                            &direct_off_p};
            MU_CHECK(muLaunchKernel(fn_k67, tot_k6b_k7, 1, 1, 256, 1, 1, 0, eng->stream, args, nullptr));
        }
        MU_CHECK(muEventRecord(ev[3], eng->stream));
        {
            MUfunction fn8; unsigned nblk8, bsz8;
            eng->select_k8_cfg(K_val, fused_flag, use_16str, do_next, fn8, nblk8, bsz8);
            void* args[] = {&eng->d_k8_ptrs,
                            &step_size, &inv_sqrt_bc2, &b1, &b2, &eps, &K_val, &do_adam, &do_zero, &do_next, &fused_flag,
                            &next_N3, &direct_off_p};
            MU_CHECK(muLaunchKernel(fn8, nblk8, 1, 1, bsz8, 1, 1, 0, eng->stream, args, nullptr));
        }
        MU_CHECK(muEventRecord(ev[4], eng->stream));
        MU_CHECK(muStreamSynchronize(eng->stream));
        // Map 4 kernels cleanly into 7-slot ABI: [k234, 0, 0, 0, k56, k6b_k7, k8]
        int dst_slot[4] = {0, 4, 5, 6};
        for (int k = 0; k < 4; ++k) {
            float ms = 0.0f;
            MU_CHECK(muEventElapsedTime(&ms, ev[k], ev[k + 1]));
            samples[dst_slot[k]].push_back((double)ms * 1000.0);
        }
        samples[1].push_back(0.0);
        samples[2].push_back(0.0);
        samples[3].push_back(0.0);
    }
    for (int k = 0; k < 7; ++k) {
        std::sort(samples[k].begin(), samples[k].end());
        out_us[k] = samples[k][samples[k].size() / 2]; // exact median!
    }

    eng->sched_ready = false;
    // Uninstrumented back-to-back 600 steps using the REAL cached 200-step muGraph!
    int n_bench = ((std::max(n_iters, 600) + 199) / 200) * 200;
    if (N < 160) {
        if (eng->ensure_pers_steps(n_bench) != 0) return -1;
        PersStepHost st{};
        st.atom_off = atom_off; st.N = N; st.edge_off = edge_off; st.E = E;
        st.step_size = 0.0f; st.inv_sqrt_bc2 = 1.0f;
        st.eta_hi = eta_hi; st.eta_lo = eta_lo;
        st.e_grad_scale = e_grad_scale_f; st.f_grad_scale = f_grad_scale;
        st.nb_k7 = nb_k7; st.next_N3 = next_N3;
        st.e_target_adj = e_target_adj; st.pref_e_norm = pref_e_norm; st.pref_f_norm = pref_f_norm;
        st.inv_N2 = inv_N2; st.inv_3N = inv_3N;
        std::vector<PersStepHost> h_steps((size_t)n_bench, st);
        if (eng->ensure_graphs(slot, N, nb_k7, use_occ6, mode_234_p, use_384_56_p, b1, b2, eps) != 0) return -1;
        MU_CHECK(muMemcpyHtoD(eng->d_pers_steps, h_steps.data(), (size_t)n_bench * sizeof(PersStepHost)));
        int32_t h_gs[2] = { 0, n_bench };
        MU_CHECK(muMemcpyHtoD(eng->d_g_state, h_gs, sizeof(h_gs)));
        if (next_N3 > 0) MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)next_N3, eng->stream));
        // Warmup 1 graph launch (50 steps)
        MU_CHECK(muGraphLaunch(eng->gcache.ge_50, eng->stream));
        MU_CHECK(muStreamSynchronize(eng->stream));
        // Reset chunk_base = 0 and time n_bench steps!
        MU_CHECK(muMemcpyHtoD(eng->d_g_state, h_gs, sizeof(h_gs)));
        MU_CHECK(muEventRecord(ev[0], eng->stream));
        for (int c = 0; c < n_bench / 200; ++c) {
            MU_CHECK(muGraphLaunch(eng->gcache.ge_200, eng->stream));
        }
        MU_CHECK(muEventRecord(ev[1], eng->stream));
        MU_CHECK(muStreamSynchronize(eng->stream));
    } else {
        MU_CHECK(muEventRecord(ev[0], eng->stream));
        for (int it = 0; it < n_bench; ++it) {
            eng->launch_frame_fwd_bwd(ds, frame_id, 0.02, 1000.0, 1, 1, 0, 1, 0, can_fuse_p, 0.0f, 1.0f);
            eng->launch_k8(1, 0.0f, 0.9f, 0.999f, 1e-8f, 1, 1, 1, can_fuse_p, N * 3, use_16str);
        }
        MU_CHECK(muEventRecord(ev[1], eng->stream));
        MU_CHECK(muStreamSynchronize(eng->stream));
    }
    float tot_ms = 0.0f;
    MU_CHECK(muEventElapsedTime(&tot_ms, ev[0], ev[1]));
    out_us[7] = ((double)tot_ms * 1000.0) / (double)n_bench;

    for (int i = 0; i < 8; ++i) muEventDestroy(ev[i]);
    return 0;
}


// Pre-build & upload full PersStepHost schedule ONCE and pre-capture ge_2000/500/200/50/1
// BEFORE TrainingTimer starts (eliminates 100% of per-window host prep & 192 KB HtoD copies!).
// Returns 0 on success (fast scheduled path armed), 1 if unsupported (caller falls back to run_steps), <0 on error.
int dpa4c_engine_prepare_schedule(
    void* handle,
    int step_start_1based,
    int n_total,
    int batch_size,
    const int32_t* frame_ids,
    const float*   lrs,
    const double*  pref_es,
    const double*  pref_fs,
    int norm_exp,
    float beta1,
    float beta2,
    float eps,
    int disp_freq
) {
    (void)norm_exp;
    if (!handle) return -1;
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    eng->sched_ready = false;
    const DatasetGPU& ds = eng->datasets[0];
    if (!ds.loaded || batch_size != 1 || ds.max_N >= 160 || n_total <= 0 || n_total > 500000) {
        return 1; // clean fallback to chunked dpa4c_engine_run_steps
    }
    if (eng->ensure_pers_steps(n_total) != 0) return -1;
    if (eng->ensure_eval_metrics(64) != 0) return -1;

    bool use_occ6   = (ds.max_E > 3000);
    int  mode_234   = eng->select_mode_234(ds.max_deg);
    bool use_384_56 = (ds.max_deg <= 96) && (std::getenv("DPA4C_K56_FORCE_768") == nullptr);
    int  g_nb_k7    = ds.g_nb_k7;

    std::vector<PersStepHost> h_steps_fallback;
    PersStepHost* h_steps = eng->h_pers_steps;
    if (!h_steps) { h_steps_fallback.resize((size_t)n_total); h_steps = h_steps_fallback.data(); }
    eng->sched_frame_N.resize((size_t)n_total);

    double b1_pow = std::pow((double)beta1, (double)(step_start_1based - 1));
    double b2_pow = std::pow((double)beta2, (double)(step_start_1based - 1));
    for (int s = 0; s < n_total; ++s) {
        int fid = frame_ids[s];
        int N = ds.frame_N[fid];
        int E = ds.frame_E[fid];
        eng->sched_frame_N[(size_t)s] = N;
        double e_target_adj = ds.frame_e_target_adj[fid];
        double pe_norm = pref_es[s] / (double)N;
        double pf_norm = pref_fs[s] / (3.0 * (double)N);
        b1_pow *= (double)beta1; if (b1_pow < 1e-300) b1_pow = 0.0;
        b2_pow *= (double)beta2; if (b2_pow < 1e-300) b2_pow = 0.0;
        double bc1 = 1.0 - b1_pow;
        double bc2 = 1.0 - b2_pow;
        PersStepHost st{};
        st.atom_off = ds.frame_atom_off[fid];
        st.N = N;
        st.edge_off = ds.frame_edge_off[fid];
        st.E = E;
        st.step_size = (float)((double)lrs[s] / bc1);
        st.inv_sqrt_bc2 = (float)(1.0 / std::sqrt(bc2));
        st.eta_hi = (float)e_target_adj;
        st.eta_lo = (float)(e_target_adj - (double)st.eta_hi);
        st.e_grad_scale = (float)(2.0 * pe_norm);
        st.f_grad_scale = (float)(2.0 * pf_norm);
        st.nb_k7 = ds.frame_nb_k7[fid];
        int nN = (s + 1 < n_total) ? ds.frame_N[frame_ids[s + 1]] : 0;
        int nstr = (nN > 64 && nN <= 128) ? F_STRIPES_N : 1;
        st.next_N3 = nN * 3 * nstr;
        st.e_target_adj = e_target_adj;
        st.pref_e_norm = pe_norm;
        st.pref_f_norm = pf_norm;
        st.inv_N2 = 1.0 / ((double)N * (double)N);
        st.inv_3N = 1.0 / (3.0 * (double)N);
        h_steps[(size_t)s] = st;
    }

    bool want_g2000 = (disp_freq >= 2000 || n_total >= 2000);
    int stop_p = eng->compute_polish_stop(ds, n_total);
    eng->active_polish_stop = stop_p;
    int w_tf = (stop_p > 0) ? eng->want_tf_for_ds(ds) : 0;
    int w_fh = (stop_p > 0 && eng->get_fhff_on() > 0 && eng->K <= 4) ? 1 : 0;
    eng->cur_tf_active = w_tf;
    eng->cur_fhff_active = w_fh;
    if (eng->ensure_graphs(0, ds.max_N, g_nb_k7, use_occ6, mode_234, use_384_56, beta1, beta2, eps, want_g2000) != 0)
        return -1;
    if ((w_tf || w_fh) && stop_p < n_total) {
        auto saved_fast = eng->gcache;
        eng->gcache = eng->gcache_fp32;
        eng->cur_tf_active = 0;
        eng->cur_fhff_active = 0;
        // Polish tail only runs 2k-4k steps: capturing ge_500 (want_g2000=false) saves ~12s startup with 0.02 us/step cost!
        if (eng->ensure_graphs(0, ds.max_N, g_nb_k7, use_occ6, mode_234, use_384_56, beta1, beta2, eps, false) != 0)
            return -1;
        eng->gcache_fp32 = eng->gcache;
        eng->gcache = saved_fast;
        eng->cur_tf_active = w_tf;
        eng->cur_fhff_active = w_fh;
    }
    MU_CHECK(muMemcpyHtoDAsync(eng->d_pers_steps, h_steps, (size_t)n_total * sizeof(PersStepHost), eng->stream));
    bool use_str_fast = (!use_occ6 && eng->K <= 4 && ds.max_E > 800 && ds.max_E <= g_nb_k7 * 8);
    if (use_occ6 || use_str_fast) {
        MU_CHECK(muMemsetD32Async(eng->d_G_stripe, 0, 16 * 1280, eng->stream));
    }
    MU_CHECK(muStreamSynchronize(eng->stream));

    eng->sched_ready        = true;
    eng->sched_n_total      = n_total;
    eng->sched_max_N        = ds.max_N;
    eng->sched_g_nb_k7      = g_nb_k7;
    eng->sched_use_occ6     = use_occ6;
    eng->sched_use_str_fast = use_str_fast;
    eng->sched_mode_234     = mode_234;
    eng->sched_use_384_56   = use_384_56;
    eng->sched_b1           = beta1;
    eng->sched_b2           = beta2;
    eng->sched_eps          = eps;
    return 0;
}

// Single-sync execution of [step_offset, step_offset + n_steps) from pre-uploaded GPU schedule,
// optionally fusing validation eval_frames onto the SAME stream before ONE muStreamSynchronize!
int dpa4c_engine_run_scheduled_and_eval(
    void* handle,
    int step_offset,
    int n_steps,
    int val_slot,
    int n_val,
    const int32_t* val_frame_ids,
    double val_pref_e,
    double val_pref_f,
    int norm_exp,
    float* out_last_metrics,
    double* out_val_rmse
) {
    if (!handle) return -1;
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    if (!eng->sched_ready || step_offset < 0 || n_steps <= 0 || step_offset + n_steps > eng->sched_n_total) {
        return -1;
    }
    bool do_val = (n_val > 0 && val_frame_ids != nullptr && (val_slot == 0 || val_slot == 1) && eng->datasets[val_slot].loaded);
    if (do_val && eng->ensure_eval_metrics(n_val) != 0) return -1;

    // 1. Update 8-byte graph window {step_offset, step_offset + n_steps}
    if (eng->h_g_state) {
        eng->h_g_state[0] = step_offset;
        eng->h_g_state[1] = step_offset + n_steps;
        MU_CHECK(muMemcpyHtoDAsync(eng->d_g_state, eng->h_g_state, 2 * sizeof(int32_t), eng->stream));
    } else {
        int32_t h_gs[2] = { step_offset, step_offset + n_steps };
        MU_CHECK(muMemcpyHtoD(eng->d_g_state, h_gs, sizeof(h_gs)));
    }

    // 2. Always zero ws_F for step 0 of this window (safe even right after eval_frames!)
    int N0 = eng->sched_frame_N[(size_t)step_offset];
    int nstr0 = (N0 > 64 && N0 <= 128) ? F_STRIPES_N : 1;
    MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)N0 * 3 * nstr0, eng->stream));
    if (eng->K > 4) { if (eng->launch_k1() != 0) return -1; }

    // 3. Launch cached graphs (0.000 ms switch to pre-captured gcache_fp32 for polish tail, exact even on straddling windows!)
    auto launch_gc = [&](const decltype(eng->gcache)& g, int cnt) -> int {
        int r = cnt;
        int n2000 = (g.ge_2000 != nullptr) ? (r / 2000) : 0; r -= n2000 * 2000;
        int n500  = (g.ge_500  != nullptr) ? (r / 500)  : 0; r -= n500  * 500;
        int n200  = (g.ge_200  != nullptr) ? (r / 200)  : 0; r -= n200  * 200;
        int n50   = (g.ge_50   != nullptr) ? (r / 50)   : 0; r -= n50   * 50;
        for (int c = 0; c < n2000; ++c) MU_CHECK(muGraphLaunch(g.ge_2000, eng->stream));
        for (int c = 0; c < n500;  ++c) MU_CHECK(muGraphLaunch(g.ge_500,  eng->stream));
        for (int c = 0; c < n200;  ++c) MU_CHECK(muGraphLaunch(g.ge_200,  eng->stream));
        for (int c = 0; c < n50;   ++c) MU_CHECK(muGraphLaunch(g.ge_50,   eng->stream));
        for (int c = 0; c < r;     ++c) MU_CHECK(muGraphLaunch(g.ge_1,    eng->stream));
        return 0;
    };
    int stop_tf = eng->active_polish_stop;
    bool has_polish = ((eng->cur_tf_active || eng->cur_fhff_active) && stop_tf > 0 && eng->gcache_fp32.ge_1 != nullptr);
    if (!has_polish || step_offset + n_steps <= stop_tf) {
        if (eng->cur_fhff_active) eng->wt_dirty_from_fhff = true;
        if (launch_gc(eng->gcache, n_steps) != 0) return -1;
    } else if (step_offset >= stop_tf) {
        if (eng->sync_wt_if_dirty() != 0) return -1;
        if (launch_gc(eng->gcache_fp32, n_steps) != 0) return -1;
    } else {
        int n_fast = stop_tf - step_offset;
        if (eng->cur_fhff_active) eng->wt_dirty_from_fhff = true;
        if (launch_gc(eng->gcache, n_fast) != 0) return -1;
        if (eng->sync_wt_if_dirty() != 0) return -1;
        if (launch_gc(eng->gcache_fp32, n_steps - n_fast) != 0) return -1;
    }

    if (out_last_metrics && eng->h_last_metrics_pin) {
        MU_CHECK(muMemcpyDtoHAsync(eng->h_last_metrics_pin, eng->d_ws_metrics, 4 * sizeof(float), eng->stream));
    }

    // 4. Fuse validation eval_frames onto the SAME stream (ZERO extra sync!)
    if (do_val) {
        if (eng->sync_wt_if_dirty() != 0) return -1;
        const DatasetGPU& ds_v = eng->datasets[val_slot];
        if (eng->K > 4) { if (eng->launch_k1() != 0) return -1; }
        for (int i = 0; i < n_val; ++i) {
            int fid = val_frame_ids[i];
            int Nv = ds_v.frame_N[fid];
            MUdeviceptr mdst = eng->d_eval_metrics + (size_t)i * 4 * sizeof(float);
            MU_CHECK(muMemsetD32Async(eng->d_ws_F, 0, (size_t)Nv * 3, eng->stream));
            if (eng->launch_frame_fwd_bwd(ds_v, fid, val_pref_e, val_pref_f, 1, norm_exp, 0, 0, 1, 0, 0.0f, 1.0f, mdst) != 0)
                return -1;
        }
        if (eng->h_eval_metrics_pin) {
            MU_CHECK(muMemcpyDtoHAsync(eng->h_eval_metrics_pin, eng->d_eval_metrics, (size_t)n_val * 4 * sizeof(float), eng->stream));
        }
    }

    // 5. ONE SINGLE SYNC for entire training window + validation eval!
    MU_CHECK(muStreamSynchronize(eng->stream));

    if (out_last_metrics) {
        if (eng->h_last_metrics_pin) {
            std::memcpy(out_last_metrics, eng->h_last_metrics_pin, 4 * sizeof(float));
        } else {
            MU_CHECK(muMemcpyDtoH(out_last_metrics, eng->d_ws_metrics, 4 * sizeof(float)));
        }
    }

    if (do_val && out_val_rmse) {
        const float* em = eng->h_eval_metrics_pin;
        if (!em) {
            MU_CHECK(muMemcpyDtoH(eng->h_eval_metrics.data(), eng->d_eval_metrics, (size_t)n_val * 4 * sizeof(float)));
            em = eng->h_eval_metrics.data();
        }
        const DatasetGPU& ds_v = eng->datasets[val_slot];
        double sum_e_mse = 0.0, sum_f_sq = 0.0, sum_loss = 0.0;
        int64_t tot_f_comps = 0;
        for (int i = 0; i < n_val; ++i) {
            int Nv = ds_v.frame_N[val_frame_ids[i]];
            const float* m = em + (size_t)i * 4;
            sum_e_mse += (double)m[0];
            sum_f_sq  += (double)m[1] * (double)(3 * Nv);
            sum_loss  += (double)m[2];
            tot_f_comps += 3LL * Nv;
        }
        out_val_rmse[0] = std::sqrt(sum_e_mse / (double)n_val);
        out_val_rmse[1] = std::sqrt(sum_f_sq / (double)tot_f_comps);
        out_val_rmse[2] = sum_loss / (double)n_val;
    }
    return 0;
}


int dpa4c_engine_get_dataset_stats(void* handle, int slot, int32_t* out_stats) {
    if (!handle || (slot != 0 && slot != 1) || !out_stats) return -1;
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    const DatasetGPU& ds = eng->datasets[slot];
    if (!ds.loaded) return -1;
    out_stats[0] = ds.num_frames;
    out_stats[1] = ds.max_N;
    out_stats[2] = ds.max_E;
    out_stats[3] = ds.max_deg;
    return 0;
}

void dpa4c_engine_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<DPA4CTrainEngine*>(handle);
    eng->destroy_grad_graph();
    eng->gcache.clear();
    eng->datasets[0].free_all();
    eng->datasets[1].free_all();
    eng->free_workspace();
    auto fn = [](MUdeviceptr& p) { if (p) { muMemFree(p); p = 0; } };
    fn(eng->d_W); fn(eng->d_WT); fn(eng->d_W_bf16); fn(eng->d_WT_bf16); fn(eng->d_G); fn(eng->d_M_adam); fn(eng->d_V_adam);
    fn(eng->d_desc_mean); fn(eng->d_desc_inv_std);
    fn(eng->d_pf_g); fn(eng->d_pf_v); fn(eng->d_pf_h);
    fn(eng->d_pf_th_gam); fn(eng->d_pf_th_bet); fn(eng->d_pf_gamma); fn(eng->d_pf_beta);
    fn(eng->d_grad_gam); fn(eng->d_grad_bet); fn(eng->d_G_stripe);
    fn(eng->d_ws_alpha); fn(eng->d_ws_metrics); fn(eng->d_adam_ptrs); fn(eng->d_k8_ptrs);
    fn(eng->d_pers_steps); fn(eng->d_g_state); fn(eng->d_eval_metrics);
    if (eng->h_pers_steps) { muMemFreeHost(eng->h_pers_steps); eng->h_pers_steps = nullptr; }
    if (eng->h_g_state) { muMemFreeHost(eng->h_g_state); eng->h_g_state = nullptr; }
    if (eng->h_last_metrics_pin) { muMemFreeHost(eng->h_last_metrics_pin); eng->h_last_metrics_pin = nullptr; }
    if (eng->h_eval_metrics_pin) { muMemFreeHost(eng->h_eval_metrics_pin); eng->h_eval_metrics_pin = nullptr; }
    if (eng->mod) muModuleUnload(eng->mod);
    if (eng->stream) muStreamDestroy(eng->stream);
    if (eng->owns_primary_ctx) muDevicePrimaryCtxRelease(eng->dev);
    delete eng;
}

} // extern "C"


extern "C" void dpa4c_diag_tfmma67(DPA4CTrainEngine* eng, int slot, int frame_idx) {
    const DatasetGPU& ds = eng->datasets[slot];
    int N = ds.frame_N[frame_idx], E = ds.frame_E[frame_idx], eo = ds.frame_edge_off[frame_idx];
    int32_t fid[5] = {0,0,0,0,0}; float lrs[5] = {1e-5f,1e-5f,1e-5f,1e-5f,1e-5f}, met[4] = {0,0,0,0};
    double pe[5] = {0.02,0.02,0.02,0.02,0.02}, pf[5] = {1000,1000,1000,1000,1000};
    dpa4c_engine_run_steps(eng, 1, 5, 1, fid, lrs, pe, pf, 1, 0.9f, 0.999f, 1e-8f, met);
    muStreamSynchronize(eng->stream);
    auto b80 = [&](const char* nm, unsigned gx, void** args) -> double {
        MUfunction f; muModuleGetFunction(&f, eng->mod, nm);
        for (int r=0; r<10; ++r) muLaunchKernel(f, gx,1,1, 256,1,1, 0, eng->stream, args, nullptr);
        muStreamSynchronize(eng->stream);
        MUevent e0, e1; muEventCreate(&e0,0); muEventCreate(&e1,0);
        muEventRecord(e0, eng->stream);
        for (int r=0; r<80; ++r) muLaunchKernel(f, gx,1,1, 256,1,1, 0, eng->stream, args, nullptr);
        muEventRecord(e1, eng->stream); muEventSynchronize(e1);
        float ms=0; muEventElapsedTime(&ms, e0, e1);
        muEventDestroy(e0); muEventDestroy(e1);
        return ms * 1000.0 / 80.0;
    };
    int nb = (E + 15) / 16, K = eng->K, dfa = 1, sn = 1, step_off = -1;
    float ss = 1e-5f, ib2 = 1.0f;
    MUdeviceptr p67 = ds.d_k67_ptrs;
    void* a67[] = {&eng->d_W, &eng->d_pf_gamma, &eng->d_ws_x0, &eng->d_ws_x0_dot,
        &eng->d_ws_h0, &eng->d_ws_h0_dot, &eng->d_ws_h1, &eng->d_ws_h1_dot, &eng->d_ws_h2, &eng->d_ws_h2_dot,
        &eng->d_ws_dz0, &eng->d_ws_dz0_dot, &eng->d_ws_dz1, &eng->d_ws_dz1_dot, &eng->d_ws_dz2, &eng->d_ws_dz2_dot,
        &eng->d_ws_alpha, &p67, &eng->d_G, &eng->d_grad_gam, &eng->d_grad_bet, &eng->d_adam_ptrs,
        &ss, &ib2, &dfa, &N, &sn, &eo, &E, &K, &nb, &step_off};
    double t_base = b80("k6b_k7_fused_1c_k4",   53 + nb, a67);
    double t_tk7  = b80("k67_1c_tfmma_k7",      53 + nb, a67);
    double t_both = b80("k67_1c_tfmma_both",    53 + nb, a67);
    double t_cr   = b80("k67_1c_tfmma_cr",      53 + nb, a67);
    double t_ozk  = b80("k67_1c_oz3_k6b_tfk7",  53 + nb, a67);
    double t_ozb  = b80("k67_1c_oz3_both",      53 + nb, a67);
    double t_oz16 = b80("k67_1c_oz3_16_s16",   104 + nb, a67);
    double t_ok7z = b80("k67_1c_oz3_onlyk7",    53 + nb, a67);
    double t_ok6z = b80("k67_1c_oz3_onlyk6b",   53,      a67);
    double t_ok7  = b80("k67_1c_tfmma_onlyk7",  53 + nb, a67);
    double t_ok6b = b80("k67_1c_tfmma_onlyk6b", 53,      a67);
    printf("  (N=%3d,E=%4d) BASE=%5.2f | TF_CR=%5.2f(%+5.2f) | OZk6=%5.2f(%+5.2f) | OZall=%5.2f(%+5.2f) | OZ16=%5.2f(%+5.2f) || ozK7=%5.2f ozK6b=%5.2f\n",
           N, E, t_base, t_cr, t_cr-t_base, t_ozk, t_ozk-t_base, t_ozb, t_ozb-t_base, t_oz16, t_oz16-t_base, t_ok7z, t_ok6z);
    fflush(stdout);
}


extern "C" void dpa4c_iso_sweep_k67(DPA4CTrainEngine* eng, const char* kname) {
    const DatasetGPU& ds = eng->datasets[0];
    int N = ds.frame_N[0], E = ds.frame_E[0], eo = ds.frame_edge_off[0];
    int32_t fid[5] = {0,0,0,0,0}; float lrs[5] = {1e-5f,1e-5f,1e-5f,1e-5f,1e-5f}, met[4] = {0,0,0,0};
    double pe[5] = {0.02,0.02,0.02,0.02,0.02}, pf[5] = {1000,1000,1000,1000,1000};
    dpa4c_engine_run_steps(eng, 1, 5, 1, fid, lrs, pe, pf, 1, 0.9f, 0.999f, 1e-8f, met);
    muStreamSynchronize(eng->stream);
    MUfunction f; muModuleGetFunction(&f, eng->mod, kname);
    int K = eng->K, dfa = 0, sn = 1, step_off = -1;
    float ss = 1e-5f, ib2 = 1.0f;
    MUdeviceptr p67 = ds.d_k67_ptrs;
    printf("  ISOLATED sweep [%s]:", kname);
    for (int mult = 4; mult <= 9; ++mult) {
        int gx = mult * 60; // 60 real MPs on worker31001!
        int nb = gx - 53;
        void* a67[] = {&eng->d_W, &eng->d_pf_gamma, &eng->d_ws_x0, &eng->d_ws_x0_dot,
            &eng->d_ws_h0, &eng->d_ws_h0_dot, &eng->d_ws_h1, &eng->d_ws_h1_dot, &eng->d_ws_h2, &eng->d_ws_h2_dot,
            &eng->d_ws_dz0, &eng->d_ws_dz0_dot, &eng->d_ws_dz1, &eng->d_ws_dz1_dot, &eng->d_ws_dz2, &eng->d_ws_dz2_dot,
            &eng->d_ws_alpha, &p67, &eng->d_G, &eng->d_grad_gam, &eng->d_grad_bet, &eng->d_adam_ptrs,
            &ss, &ib2, &dfa, &N, &sn, &eo, &E, &K, &nb, &step_off};
        for (int r=0; r<5; ++r) { muLaunchKernel(f, gx,1,1, 256,1,1, 0, eng->stream, a67, nullptr); muStreamSynchronize(eng->stream); }
        double sum = 0.0;
        for (int r=0; r<25; ++r) {
            MUevent e0, e1; muEventCreate(&e0,0); muEventCreate(&e1,0);
            muEventRecord(e0, eng->stream);
            muLaunchKernel(f, gx,1,1, 256,1,1, 0, eng->stream, a67, nullptr);
            muEventRecord(e1, eng->stream); muEventSynchronize(e1);
            float ms=0; muEventElapsedTime(&ms, e0, e1);
            muEventDestroy(e0); muEventDestroy(e1);
            sum += ms * 1000.0;
        }
        printf(" %dx60=%5.2f", mult, sum / 25.0);
    }
    printf("\n"); fflush(stdout);
}
