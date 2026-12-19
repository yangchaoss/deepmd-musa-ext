// Pure MUSA C++ (MP31 / MUSA 4.3.5 ABI) Analytic Fused Training Kernels v3 for DPA4C Nano
// Key v3 Hardware-Sympathetic Upgrades:
//  - K2 & K7: 32 edges x 8 lanes/edge (256 threads/block) -> 0 B spill, 8x lower per-edge latency!
//  - K3 & K6: 384 threads/block (4-way split-K + 4x MLP unroll) -> breaks MP31 L2 load latency!
//  - K6b: 32-atom SMEM tiling + 4x unroll; K8a: SMEM-cached pf_w0/pf_w1 + 4x unroll!
//  - Zero static const device tables (pure ALU tri4_pack/unpack for mtrtc safety).

#define K_MAX 8
#define KK_MAX 64

#define OFF_T       0      // [K_MAX, 8]   = 64
#define OFF_FREQS   64     // [16]         = 16
#define OFF_RAD_W0  80     // [16, 48]     = 768
#define OFF_RAD_W1  848    // [24, 8]      = 192
#define OFF_PF_W0   1040   // [16, 96]     = 1536
#define OFF_PF_W1   2576   // [48, 16]     = 768
#define OFF_AL1     3344   // [4, 4]       = 16
#define OFF_AL2     3360   // [4, 4]       = 16
#define OFF_PR2     3376   // [4, 2]       = 8
#define OFF_FW0     3384   // [70, 96]     = 6720
#define OFF_FB0     10104  // [96]         = 96
#define OFF_FW1     10200  // [96, 96]     = 9216
#define OFF_FB1     19416  // [96]         = 96
#define OFF_FW2     19512  // [96, 96]     = 9216
#define OFF_FB2     28728  // [96]         = 96
#define OFF_FW3     28824  // [96]         = 96
#define OFF_FB3     28920  // [1]          = 1
#define N_PARAMS    28921

#define OFF_WT0     0      // [96, 72] padded for float4/uint4 = 6912
#define OFF_WT1     6912   // [96, 96] = 9216
#define OFF_WT2     16128  // [96, 96] = 9216
#define N_WT        25344

#define OFF_WBF0    0      // [70, 96] BF16 (70 x 12 uint4) = 6720
#define OFF_WBF1    6720   // [96, 96] BF16 (96 x 12 uint4) = 9216
#define OFF_WBF2    15936  // [96, 96] BF16 (96 x 12 uint4) = 9216
#define N_W_BF16    25152

#ifndef USE_BF16_MLP
#define USE_BF16_MLP 0
#endif

#ifndef NODE_SPLITS
#define NODE_SPLITS 16     // 16 splits x 24 float4-cols = 384 threads (6 float4 loads/layer!)
#endif

#define SQRT2_F     1.4142135623730951f
#define SQRT3_F     1.7320508075688772f
#define INV_SQRT2_F 0.7071067811865475f
#define INV_SQRT5_F 0.4472135954999579f
#define INV_SQRT6_F 0.4082482904638630f
#define C222_0_F    0.23904572186687872f
#define C222_1_F    0.20701966780270625f

static __device__ __forceinline__ void tri4_unpack(int idx, int& a, int& b) {
    if      (idx < 4) { a = 0; b = idx; }
    else if (idx < 7) { a = 1; b = idx - 3; }
    else if (idx < 9) { a = 2; b = idx - 5; }
    else              { a = 3; b = 3; }
}

static __device__ __forceinline__ int tri4_pack(int a, int b) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return ((lo * (7 - lo)) >> 1) + hi;
}

static __device__ __forceinline__ void c222_w_ptr(const float* p, const float* q, float* w) {
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], p4 = p[4];
    float q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];
    w[0] = C222_0_F * (p0 * q2 + p2 * q0) - C222_1_F * (p1 * q3 + p3 * q1);
    w[1] = -0.5f * C222_0_F * (p1 * q2 + p2 * q1) - C222_1_F * (p0 * q3 + p3 * q0)
           + C222_1_F * (p1 * q4 + p4 * q1);
    w[2] = C222_0_F * (p0 * q0 - p2 * q2 + p4 * q4) - 0.5f * C222_0_F * (p1 * q1 + p3 * q3);
    w[3] = -0.5f * C222_0_F * (p2 * q3 + p3 * q2) - C222_1_F * (p0 * q1 + p1 * q0)
           - C222_1_F * (p3 * q4 + p4 * q3);
    w[4] = C222_0_F * (p2 * q4 + p4 * q2) + C222_1_F * (p1 * q1 - p3 * q3);
}

static __device__ __forceinline__ void packed_to_stf_ptr(const float* p, float* Q) {
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], p4 = p[4];
    float qxy = p0 * INV_SQRT2_F;
    float qyz = p1 * INV_SQRT2_F;
    float qxz = p3 * INV_SQRT2_F;
    float m2  = -p2 * INV_SQRT6_F;
    float p4s = p4 * INV_SQRT2_F;
    Q[0] = m2 + p4s; Q[1] = qxy; Q[2] = qxz;
    Q[3] = qxy; Q[4] = m2 - p4s; Q[5] = qyz;
    Q[6] = qxz; Q[7] = qyz; Q[8] = -2.0f * m2;
}

static __device__ __forceinline__ float stf_adj_comp(const float* G, int m) {
    if (m == 0) return (G[1] + G[3]) * INV_SQRT2_F;
    if (m == 1) return (G[5] + G[7]) * INV_SQRT2_F;
    if (m == 2) return (-G[0] - G[4] + 2.0f * G[8]) * INV_SQRT6_F;
    if (m == 3) return (G[2] + G[6]) * INV_SQRT2_F;
    return (G[0] - G[4]) * INV_SQRT2_F;
}

static __device__ __forceinline__ void stf_adj_to_packed_ptr(const float* G, float* dp) {
    dp[0] = (G[1] + G[3]) * INV_SQRT2_F;
    dp[1] = (G[5] + G[7]) * INV_SQRT2_F;
    dp[2] = (-G[0] - G[4] + 2.0f * G[8]) * INV_SQRT6_F;
    dp[3] = (G[2] + G[6]) * INV_SQRT2_F;
    dp[4] = (G[0] - G[4]) * INV_SQRT2_F;
}

// ============================================================================
// K1: 96-Thread 2-Way Split Parallel Active OrderedPairFiLM Forward (0 B spill)
// Grid: K*K blocks x 96 threads (48 x 2 splits!)
// ============================================================================
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k1_pairfilm_fwd(
    const float* __restrict__ W,
    float* __restrict__ pf_g_out,
    float* __restrict__ pf_v_out,
    float* __restrict__ pf_h_out,
    float* __restrict__ pf_th_gam,
    float* __restrict__ pf_th_bet,
    float* __restrict__ pf_gamma,
    float* __restrict__ pf_beta,
    int K
) {
    __shared__ float s_z[16];
    __shared__ float s_h[48];
    __shared__ float s_part_g[2][48];
    __shared__ float s_part_v[2][48];
    __shared__ float s_part_o[4][16];

    int p = BID_X;
    int tid = TID_X; // 0..95
    int a = p / K;
    int b = p - a * K;

    if (tid < 8) {
        s_z[tid]     = W[OFF_T + a * 8 + tid];
        s_z[8 + tid] = W[OFF_T + b * 8 + tid];
    }
    __syncthreads();

    int sp = (tid >= 48) ? 1 : 0;
    int j = tid - sp * 48;
    const float* pf_w0 = W + OFF_PF_W0;
    int i0 = sp * 8;
    float g0 = 0.0f, g1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
    for (int i = i0; i < i0 + 8; i += 2) {
        float z0 = s_z[i], z1 = s_z[i + 1];
        g0 += z0 * pf_w0[i * 96 + j];
        g1 += z1 * pf_w0[(i + 1) * 96 + j];
        v0 += z0 * pf_w0[i * 96 + 48 + j];
        v1 += z1 * pf_w0[(i + 1) * 96 + 48 + j];
    }
    s_part_g[sp][j] = g0 + g1;
    s_part_v[sp][j] = v0 + v1;
    __syncthreads();

    if (sp == 0) {
        float gv = s_part_g[0][j] + s_part_g[1][j];
        float vv = s_part_v[0][j] + s_part_v[1][j];
        float s = sigmoidf(gv), sg = gv * s, hj = sg * vv;
        pf_g_out[p * 48 + j] = (s * (1.0f + gv * (1.0f - s))) * vv;
        pf_v_out[p * 48 + j] = sg;
        pf_h_out[p * 48 + j] = hj;
        s_h[j] = hj;
    }
    __syncthreads();

    // 4-way split on pf_w1 (64 threads: 4 splits x 16 outputs -> 12 rows/split = 3 waves!)
    if (tid < 64) {
        int osp = tid >> 4; // 0..3
        int oc  = tid & 15; // 0..15
        int h0 = osp * 12;
        const float* pf_w1 = W + OFF_PF_W1;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int hi = h0; hi < h0 + 12; hi += 4) {
            o0 += s_h[hi + 0] * pf_w1[(hi + 0) * 16 + oc];
            o1 += s_h[hi + 1] * pf_w1[(hi + 1) * 16 + oc];
            o2 += s_h[hi + 2] * pf_w1[(hi + 2) * 16 + oc];
            o3 += s_h[hi + 3] * pf_w1[(hi + 3) * 16 + oc];
        }
        s_part_o[osp][oc] = (o0 + o1) + (o2 + o3);
    }
    __syncthreads();

    if (tid < 16) {
        float out = (s_part_o[0][tid] + s_part_o[1][tid]) + (s_part_o[2][tid] + s_part_o[3][tid]);
        float th = tanhf(0.1f * out);
        if (tid < 8) {
            pf_th_gam[p * 8 + tid] = th;
            pf_gamma[p * 8 + tid]  = 1.0f + th;
        } else {
            int c = tid - 8;
            pf_th_bet[p * 8 + c] = th;
            pf_beta[p * 8 + c]   = s_z[c] + s_z[8 + c] + th;
        }
    }
}

// ============================================================================
// Step 8: 768-Thread Multi-Warp 4-Kernel Graph-Accelerated Engine (0 B Spill, occ=2 on 56-MP!)
//   1. k234_edge_node_force   (max_N blks x 768 thr):
//        - K2: 96 edges x 8 lanes (1-PASS A01_72 & A01_108!), 0-sync inner loop, 4-way unroll
//        - K3: Multi-warp zero-divergence Readout Fwd/Bwd1 + 8-way split-K swap8 MLP (3 float4/layer!)
//        - K4: Inline 4-lane linear-per-channel Edge Force (192 edges/pass, 0 loop, 10 regs/lane!)
//   2. k56_jvp_node_dual_vjp  ((max_N+1) blks x 768 thr):
//        - K5: 192 edges x 4 lanes + overlapped 5-step warp-shuffle TwoSum s_alpha (0.00 us!)
//        - K6: Multi-warp zero-divergence Readout JVP/Dual-VJP + 8-way split-K swap8 MLP (1-float4 stream -> <=76 regs!)
// ============================================================================

#ifndef PERS_STEP_DEFINED
#define PERS_STEP_DEFINED
struct PersStep {
    int atom_off;
    int N;
    int edge_off;
    int E;
    float step_size;
    float inv_sqrt_bc2;
    float eta_hi;
    float eta_lo;
    float e_grad_scale;
    float f_grad_scale;
    int nb_k7;
    int next_N3;
    double e_target_adj;
    double pref_e_norm;
    double pref_f_norm;
    double inv_N2;
    double inv_3N;
};
#endif

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k_advance_base(int* __restrict__ g_state, int delta) {
    if (TID_X == 0 && BID_X == 0) g_state[0] += delta;
}

static __device__ __forceinline__ int div3_u24(int x) {
    return (x * 11) >> 5;
}

static __device__ __forceinline__ int div3_u512(int x) {
    // Exact x / 3 for x in [0, 509]
    return (x * 171) >> 9;
}

static __device__ __forceinline__ float shfl_down_f(float v, unsigned delta) {
    union { float f; int i; } u, o;
    u.f = v;
    o.i = __musa_shfl_down_sync_i32(u.i, delta, 32);
    return o.f;
}

static __device__ __forceinline__ float swap4_reduce(float v) {
    v += __musa_swapY_f(v);
    v += __musa_swapX_f(v);
    return v;
}

static __device__ __forceinline__ float swap8_reduce(float v) {
    v += shfl_down_f(v, 4);
    v += __musa_swapY_f(v);
    v += __musa_swapX_f(v);
    return v;
}

static __device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

static __device__ __forceinline__ unsigned short f32_to_bf16_rn(float x) {
    union { float f; unsigned int u; } v;
    v.f = x;
    unsigned int u = v.u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

static __device__ __forceinline__ float bf16_lo_f32(unsigned int p) {
    union { unsigned int u; float f; } v;
    v.u = p << 16;
    return v.f;
}

static __device__ __forceinline__ float bf16_hi_f32(unsigned int p) {
    union { unsigned int u; float f; } v;
    v.u = p & 0xffff0000u;
    return v.f;
}

#ifndef G_PTR
#define G_PTR(T) T __attribute__((address_space(1)))*
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
typedef int   v2i __attribute__((ext_vector_type(2)));
#endif

static __device__ __forceinline__ float v4f_hsum(v4f v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

static __device__ __forceinline__ float dot8_bf16(float4 a0, float4 a1, v4u w) {
    float s0 = a0.x * bf16_lo_f32(w.x) + a0.y * bf16_hi_f32(w.x);
    float s1 = a0.z * bf16_lo_f32(w.y) + a0.w * bf16_hi_f32(w.y);
    float s2 = a1.x * bf16_lo_f32(w.z) + a1.y * bf16_hi_f32(w.z);
    float s3 = a1.z * bf16_lo_f32(w.w) + a1.w * bf16_hi_f32(w.w);
    return (s0 + s1) + (s2 + s3);
}

static __device__ __forceinline__ float mlp_dot_bf16_9(
    const float4* __restrict__ sx4, G_PTR(const v4u) row_u4, int g
) {
    int k0 = g, k1 = g + 4;
    float acc = dot8_bf16(sx4[k0 * 2], sx4[k0 * 2 + 1], row_u4[k0])
              + dot8_bf16(sx4[k1 * 2], sx4[k1 * 2 + 1], row_u4[k1]);
    if (g == 0) acc += dot8_bf16(sx4[16], sx4[17], row_u4[8]);
    return swap4_reduce(acc);
}

static __device__ __forceinline__ float mlp_dot_bf16_12(
    const float4* __restrict__ sx4, G_PTR(const v4u) row_u4, int g
) {
    float acc = dot8_bf16(sx4[(g + 0) * 2], sx4[(g + 0) * 2 + 1], row_u4[g + 0])
              + dot8_bf16(sx4[(g + 4) * 2], sx4[(g + 4) * 2 + 1], row_u4[g + 4])
              + dot8_bf16(sx4[(g + 8) * 2], sx4[(g + 8) * 2 + 1], row_u4[g + 8]);
    return swap4_reduce(acc);
}

static __device__ __forceinline__ void mlp_dual_dot_bf16_12(
    const float4* __restrict__ sx4, const float4* __restrict__ sxd4,
    G_PTR(const v4u) row_u4, int g, float& acc, float& accd
) {
    acc = 0.0f; accd = 0.0f;
    #pragma clang loop unroll(disable)
    for (int k = g; k < 12; k += 4) {
        v4u w = row_u4[k];
        acc  += dot8_bf16(sx4[k * 2],  sx4[k * 2 + 1],  w);
        accd += dot8_bf16(sxd4[k * 2], sxd4[k * 2 + 1], w);
    }
    acc = swap4_reduce(acc); accd = swap4_reduce(accd);
}

static __device__ __forceinline__ float4 f4_scale(float4 a, float s) {
    float4 r; r.x = a.x * s; r.y = a.y * s; r.z = a.z * s; r.w = a.w * s; return r;
}

static __device__ __forceinline__ float4 f4_fma(float4 a, float s, float4 b) {
    float4 r; r.x = a.x * s + b.x; r.y = a.y * s + b.y; r.z = a.z * s + b.z; r.w = a.w * s + b.w; return r;
}

#ifndef G_PTR
#define G_PTR(T) T __attribute__((address_space(1)))*
typedef float v4f __attribute__((ext_vector_type(4)));
typedef int   v2i __attribute__((ext_vector_type(2)));
#endif

struct K234Ptrs {
    G_PTR(float) pf_g;
    G_PTR(float) pf_v;
    G_PTR(float) pf_h;
    G_PTR(float) pf_th_gam;
    G_PTR(float) pf_th_bet;
    G_PTR(float) pf_gamma;
    G_PTR(float) pf_beta;
    G_PTR(const float) desc_mean;
    G_PTR(const float) desc_inv_std;
    G_PTR(const int)   atom_row_ptr;
    G_PTR(const int)   atom_deg;
    G_PTR(const int)   atom_type_local;
    G_PTR(const float) atom_div0;
    G_PTR(const float) atom_inv_div0;
    G_PTR(const float) atom_divp;
    G_PTR(const float) atom_inv_divp;
    G_PTR(const int)   edge_src;
    G_PTR(const v4f)   edge_g0;
    G_PTR(const v4f)   edge_g1;
    G_PTR(float) ws_rbf;
    G_PTR(float) ws_drbf;
    G_PTR(float) ws_go;
    G_PTR(float) ws_dgo;
    G_PTR(float) ws_phi;
    G_PTR(float) ws_phi_dr;
    G_PTR(float) ws_M;
    G_PTR(float) ws_x0;
    G_PTR(float) ws_z0;
    G_PTR(float) ws_h0;
    G_PTR(float) ws_z1;
    G_PTR(float) ws_h1;
    G_PTR(float) ws_z2;
    G_PTR(float) ws_h2;
    G_PTR(float) ws_e_raw;
    G_PTR(float) ws_ro_primal;
    G_PTR(float) ws_dz0_dot;
    G_PTR(float) ws_dz1_dot;
    G_PTR(float) ws_dz2_dot;
    G_PTR(float) ws_dS_dot;
    G_PTR(const v4u) W_bf16;
    G_PTR(const v4u) WT_bf16;
    G_PTR(const PersStep) steps_g;
    G_PTR(const int)      g_state;
};

#ifndef F_STRIPES_N
#define F_STRIPES_N 8
#endif

struct K56Ptrs {
    G_PTR(const float) desc_inv_std;
    G_PTR(const int)   atom_row_ptr;
    G_PTR(const int)   atom_deg;
    G_PTR(const int)   atom_type_local;
    G_PTR(const float) atom_inv_div0;
    G_PTR(const float) atom_inv_divp;
    G_PTR(const int)   edge_src;
    G_PTR(const v4f)   edge_g0;
    G_PTR(const v4f)   edge_g1;
    G_PTR(const float) ws_phi;
    G_PTR(const float) ws_phi_dr;
    G_PTR(const float) ws_M;
    G_PTR(const float) ws_e_raw;
    G_PTR(const float) ws_F;
    G_PTR(const float) atom_f_target;
    G_PTR(const float) ws_z0;
    G_PTR(const float) ws_z1;
    G_PTR(const float) ws_z2;
    G_PTR(float) ws_v;
    G_PTR(float) ws_metrics;
    G_PTR(float) ws_x0_dot;
    G_PTR(float) ws_h0_dot;
    G_PTR(float) ws_h1_dot;
    G_PTR(float) ws_h2_dot;
    G_PTR(float) ws_dz0;
    G_PTR(float) ws_dz0_dot;
    G_PTR(float) ws_dz1;
    G_PTR(float) ws_dz1_dot;
    G_PTR(float) ws_dz2;
    G_PTR(float) ws_dz2_dot;
    G_PTR(float) ws_dS;
    G_PTR(float) ws_dS_dot;
    G_PTR(float) ws_alpha_out;
    G_PTR(float) grad_gam;
    G_PTR(float) grad_bet;
    G_PTR(float) G_stripe;
    G_PTR(const float) ws_ro_primal;
    G_PTR(float) ws_pfw_snap;
    G_PTR(const v4u) W_bf16;
    G_PTR(const v4u) WT_bf16;
    G_PTR(const PersStep) steps_g;
    G_PTR(const int)      g_state;
    int K;
    int pad_k;
    double dir_e_target_adj;
    double dir_pref_e_norm;
    double dir_pref_f_norm;
    double dir_inv_N2;
    double dir_inv_3N;
};

template<int G_MLP>
static __device__ __forceinline__ float mlp_dot_18(const float4* __restrict__ sx, const float4* __restrict__ row, int g) {
    const v4f* sxv = reinterpret_cast<const v4f*>(sx);
    const v4f* rv  = reinterpret_cast<const v4f*>(row);
    if (G_MLP == 8) {
        v4f w0 = rv[g + 0], w1 = rv[g + 8];
        v4f v = __musa_fma_f_bst4_vvv(sxv[g + 8], w1, __musa_mul_f_bst4_vv(sxv[g + 0], w0));
        if (g < 2) v = __musa_fma_f_bst4_vvv(sxv[g + 16], rv[g + 16], v);
        return swap8_reduce(v4f_hsum(v));
    } else if (G_MLP == 4) {
        v4f w0 = rv[g + 0], w1 = rv[g + 4], w2 = rv[g + 8], w3 = rv[g + 12];
        v4f v0 = __musa_mul_f_bst4_vv(sxv[g + 0], w0);
        v4f v1 = __musa_mul_f_bst4_vv(sxv[g + 4], w1);
        v0 = __musa_fma_f_bst4_vvv(sxv[g + 8],  w2, v0);
        v1 = __musa_fma_f_bst4_vvv(sxv[g + 12], w3, v1);
        if (g < 2) v0 = __musa_fma_f_bst4_vvv(sxv[g + 16], rv[g + 16], v0);
        return swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(v0, v1)));
    } else {
        v4f v = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(disable)
        for (int k = g; k < 18; k += 2) v = __musa_fma_f_bst4_vvv(sxv[k], rv[k], v);
        float a = v4f_hsum(v);
        return a + __musa_swapX_f(a);
    }
}

template<int G_MLP>
static __device__ __forceinline__ float mlp_dot_24(const float4* __restrict__ sx, const float4* __restrict__ row, int g) {
    const v4f* sxv = reinterpret_cast<const v4f*>(sx);
    const v4f* rv  = reinterpret_cast<const v4f*>(row);
    if (G_MLP == 8) {
        v4f w0 = rv[g + 0], w1 = rv[g + 8], w2 = rv[g + 16];
        v4f v0 = __musa_mul_f_bst4_vv(sxv[g + 0],  w0);
        v4f v1 = __musa_mul_f_bst4_vv(sxv[g + 8],  w1);
        v0 = __musa_fma_f_bst4_vvv(sxv[g + 16], w2, v0);
        return swap8_reduce(v4f_hsum(__musa_add_f_bst4_vv(v0, v1)));
    } else if (G_MLP == 4) {
        v4f w0 = rv[g + 0],  w1 = rv[g + 4],  w2 = rv[g + 8];
        v4f w3 = rv[g + 12], w4 = rv[g + 16], w5 = rv[g + 20];
        v4f v0 = __musa_mul_f_bst4_vv(sxv[g + 0],  w0);
        v4f v1 = __musa_mul_f_bst4_vv(sxv[g + 4],  w1);
        v0 = __musa_fma_f_bst4_vvv(sxv[g + 8],  w2, v0);
        v1 = __musa_fma_f_bst4_vvv(sxv[g + 12], w3, v1);
        v0 = __musa_fma_f_bst4_vvv(sxv[g + 16], w4, v0);
        v1 = __musa_fma_f_bst4_vvv(sxv[g + 20], w5, v1);
        return swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(v0, v1)));
    } else {
        v4f v0 = {0.0f, 0.0f, 0.0f, 0.0f}, v1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(disable)
        for (int k = g; k < 24; k += 4) {
            v0 = __musa_fma_f_bst4_vvv(sxv[k],     rv[k],     v0);
            v1 = __musa_fma_f_bst4_vvv(sxv[k + 2], rv[k + 2], v1);
        }
        float a = v4f_hsum(__musa_add_f_bst4_vv(v0, v1));
        return a + __musa_swapX_f(a);
    }
}


typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

template<int G_MLP>
static __device__ __forceinline__ float mlp_dot_18_fhff(
    const float4* __restrict__ sx, G_PTR(const v4h) row4, int g
) {
    const v4f* sxv = reinterpret_cast<const v4f*>(sx);
    if constexpr (G_MLP == 8) {
        v4h w0 = row4[g + 0], w1 = row4[g + 8];
        v4f v = __musa_fma_fhff_bst4_vvv(w1, sxv[g + 8], __musa_mul_fhf_bst4_vv(w0, sxv[g + 0]));
        if (g < 2) v = __musa_fma_fhff_bst4_vvv(row4[g + 16], sxv[g + 16], v);
        return swap8_reduce(v4f_hsum(v));
    } else {
        G_PTR(const v8h) row8 = reinterpret_cast<G_PTR(const v8h)>(row4);
        int k0 = g << 1;
        v8h w0 = row8[g + 0], w1 = row8[g + 4];
        v4h w0a = {w0[0], w0[1], w0[2], w0[3]}, w0b = {w0[4], w0[5], w0[6], w0[7]};
        v4h w1a = {w1[0], w1[1], w1[2], w1[3]}, w1b = {w1[4], w1[5], w1[6], w1[7]};
        v4f acc0 = __musa_mul_fhf_bst4_vv(w0a, sxv[k0 + 0]);
        v4f acc1 = __musa_mul_fhf_bst4_vv(w0b, sxv[k0 + 1]);
        acc0 = __musa_fma_fhff_bst4_vvv(w1a, sxv[k0 + 8], acc0);
        acc1 = __musa_fma_fhff_bst4_vvv(w1b, sxv[k0 + 9], acc1);
        if (g == 0) {
            v8h w2 = row8[8];
            v4h w2a = {w2[0], w2[1], w2[2], w2[3]}, w2b = {w2[4], w2[5], w2[6], w2[7]};
            acc0 = __musa_fma_fhff_bst4_vvv(w2a, sxv[16], acc0);
            acc1 = __musa_fma_fhff_bst4_vvv(w2b, sxv[17], acc1);
        }
        return swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(acc0, acc1)));
    }
}

template<int G_MLP>
static __device__ __forceinline__ float mlp_dot_24_fhff(
    const float4* __restrict__ sx, G_PTR(const v4h) row4, int g
) {
    const v4f* sxv = reinterpret_cast<const v4f*>(sx);
    if constexpr (G_MLP == 8) {
        v4h w0 = row4[g + 0], w1 = row4[g + 8], w2 = row4[g + 16];
        v4f v0 = __musa_mul_fhf_bst4_vv(w0, sxv[g + 0]);
        v4f v1 = __musa_mul_fhf_bst4_vv(w1, sxv[g + 8]);
        v0 = __musa_fma_fhff_bst4_vvv(w2, sxv[g + 16], v0);
        return swap8_reduce(v4f_hsum(__musa_add_f_bst4_vv(v0, v1)));
    } else {
        G_PTR(const v8h) row8 = reinterpret_cast<G_PTR(const v8h)>(row4);
        int k0 = g << 1;
        v8h w0 = row8[g + 0], w1 = row8[g + 4], w2 = row8[g + 8];
        v4h w0a = {w0[0], w0[1], w0[2], w0[3]}, w0b = {w0[4], w0[5], w0[6], w0[7]};
        v4h w1a = {w1[0], w1[1], w1[2], w1[3]}, w1b = {w1[4], w1[5], w1[6], w1[7]};
        v4h w2a = {w2[0], w2[1], w2[2], w2[3]}, w2b = {w2[4], w2[5], w2[6], w2[7]};
        v4f acc0 = __musa_mul_fhf_bst4_vv(w0a, sxv[k0 + 0]);
        v4f acc1 = __musa_mul_fhf_bst4_vv(w0b, sxv[k0 + 1]);
        acc0 = __musa_fma_fhff_bst4_vvv(w1a, sxv[k0 + 8], acc0);
        acc1 = __musa_fma_fhff_bst4_vvv(w1b, sxv[k0 + 9], acc1);
        acc0 = __musa_fma_fhff_bst4_vvv(w2a, sxv[k0 + 16], acc0);
        acc1 = __musa_fma_fhff_bst4_vvv(w2b, sxv[k0 + 17], acc1);
        return swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(acc0, acc1)));
    }
}

template<int G_MLP>
static __device__ __forceinline__ void mlp_dual_dot_24(
    const float4* __restrict__ sx, const float4* __restrict__ sxd,
    const float4* __restrict__ row, int g, float& acc, float& accd
) {
    const v4f* sxv  = reinterpret_cast<const v4f*>(sx);
    const v4f* sxdv = reinterpret_cast<const v4f*>(sxd);
    const v4f* rv   = reinterpret_cast<const v4f*>(row);
    if (G_MLP == 8) {
        v4f w0 = rv[g + 0], w1 = rv[g + 8], w2 = rv[g + 16];
        v4f v  = __musa_mul_f_bst4_vv(sxv[g + 0], w0);
        v4f vd = __musa_mul_f_bst4_vv(sxdv[g + 0], w0);
        v  = __musa_fma_f_bst4_vvv(sxv[g + 8],  w1, v);
        vd = __musa_fma_f_bst4_vvv(sxdv[g + 8], w1, vd);
        v  = __musa_fma_f_bst4_vvv(sxv[g + 16],  w2, v);
        vd = __musa_fma_f_bst4_vvv(sxdv[g + 16], w2, vd);
        acc  = swap8_reduce(v4f_hsum(v));
        accd = swap8_reduce(v4f_hsum(vd));
    } else if (G_MLP == 4) {
        v4f w0 = rv[g + 0],  w1 = rv[g + 4],  w2 = rv[g + 8];
        v4f w3 = rv[g + 12], w4 = rv[g + 16], w5 = rv[g + 20];
        v4f v0  = __musa_mul_f_bst4_vv(sxv[g + 0],  w0);
        v4f v1  = __musa_mul_f_bst4_vv(sxv[g + 4],  w1);
        v4f vd0 = __musa_mul_f_bst4_vv(sxdv[g + 0], w0);
        v4f vd1 = __musa_mul_f_bst4_vv(sxdv[g + 4], w1);
        v0  = __musa_fma_f_bst4_vvv(sxv[g + 8],   w2, v0);
        v1  = __musa_fma_f_bst4_vvv(sxv[g + 12],  w3, v1);
        vd0 = __musa_fma_f_bst4_vvv(sxdv[g + 8],  w2, vd0);
        vd1 = __musa_fma_f_bst4_vvv(sxdv[g + 12], w3, vd1);
        v0  = __musa_fma_f_bst4_vvv(sxv[g + 16],  w4, v0);
        v1  = __musa_fma_f_bst4_vvv(sxv[g + 20],  w5, v1);
        vd0 = __musa_fma_f_bst4_vvv(sxdv[g + 16], w4, vd0);
        vd1 = __musa_fma_f_bst4_vvv(sxdv[g + 20], w5, vd1);
        acc  = swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(v0,  v1)));
        accd = swap4_reduce(v4f_hsum(__musa_add_f_bst4_vv(vd0, vd1)));
    } else {
        v4f v0 = {0.0f, 0.0f, 0.0f, 0.0f}, vd0 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f v1 = {0.0f, 0.0f, 0.0f, 0.0f}, vd1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(disable)
        for (int k = g; k < 24; k += 4) {
            v4f w0 = rv[k], w1 = rv[k + 2];
            v0  = __musa_fma_f_bst4_vvv(sxv[k],      w0, v0);
            vd0 = __musa_fma_f_bst4_vvv(sxdv[k],     w0, vd0);
            v1  = __musa_fma_f_bst4_vvv(sxv[k + 2],  w1, v1);
            vd1 = __musa_fma_f_bst4_vvv(sxdv[k + 2], w1, vd1);
        }
        float a  = v4f_hsum(__musa_add_f_bst4_vv(v0,  v1));
        float ad = v4f_hsum(__musa_add_f_bst4_vv(vd0, vd1));
        acc = a + __musa_swapX_f(a); accd = ad + __musa_swapX_f(ad);
    }
}

template<int NE2, int OVL_K1, int ONE_PASS = 0> struct K2U;
template<int NE2> struct K2U<NE2, 0, 1> {
    union {
        struct {
            __attribute__((aligned(16))) float s_pfw0[1536];
            __attribute__((aligned(16))) float s_pfw1T[16][49];
            __attribute__((aligned(16))) float s_pfh[16 * 48];
        } k1;
        union {
            struct { __attribute__((aligned(16))) float rbf[17]; __attribute__((aligned(16))) float drbf[17]; } b;
            struct { __attribute__((aligned(16))) float rh[28]; __attribute__((aligned(16))) float drh[28]; } h;
            float cp[5];
        } ebuf[NE2];
    };
};
template<int NE2> struct K2U<NE2, 0, 0> {
    union {
        struct {
            __attribute__((aligned(16))) float s_pfw0[1536];
            __attribute__((aligned(16))) float s_pfw1T[16][49];
            __attribute__((aligned(16))) float s_pfh[16 * 48];
        } k1;
        struct {
            float s_rbf[NE2][17];
            float s_drbf[NE2][17];
            __attribute__((aligned(16))) float s_rh[NE2][28];
            __attribute__((aligned(16))) float s_drh[NE2][28];
            float s_cp[NE2][5];
        } ed;
    };
};
template<int NE2> struct K2U<NE2, 1, 0> {
    struct {
        __attribute__((aligned(16))) float s_pfw0[1536];
        __attribute__((aligned(16))) float s_pfw1T[16][49];
        __attribute__((aligned(16))) float s_pfh[16 * 48];
    } k1;
    union {
        struct {
            __attribute__((aligned(16))) float rbf[17];
            __attribute__((aligned(16))) float drbf[17];
        } b;
        struct {
            __attribute__((aligned(16))) float rh[28];
            __attribute__((aligned(16))) float drh[28];
        } h;
        float cp[5];
    } ebuf[NE2];
};

template<int NE2> struct K2U<NE2, 2, 0> {
    struct {
        __attribute__((aligned(16))) float s_pfw1T[16][48];
        __attribute__((aligned(16))) float s_pfh[16 * 48];
    } k1;
    union {
        struct {
            __attribute__((aligned(16))) float rbf[16];
            __attribute__((aligned(16))) float drbf[16];
        } b;
        struct {
            __attribute__((aligned(16))) float rh[24];
            __attribute__((aligned(16))) float drh[24];
        } h;
        float cp[4];
    } ebuf[NE2];
};
template<int NE2, int NWARPS, int OVL_K1, int ONE_PASS = 0>
union K234Smem {
    struct {
        __attribute__((aligned(16))) float s_freqs[16];
        __attribute__((aligned(16))) float s_rw0[768];
        __attribute__((aligned(16))) float s_rw1T[8][(OVL_K1 == 2) ? 24 : 28];
        float s_gam[(OVL_K1 >= 1 ? 16 : KK_MAX) * 8];
        float s_bet[(OVL_K1 >= 1 ? 16 : KK_MAX) * 8];
        float s_pfT[32];
        K2U<NE2, OVL_K1, ONE_PASS> u;
    } k2;
    struct {
        __attribute__((aligned(16))) float s_x0[72];
        __attribute__((aligned(16))) float s_hA[96];
        __attribute__((aligned(16))) float s_hB[96];
        __attribute__((aligned(16))) float s_dzA[96];
        __attribute__((aligned(16))) float s_dzB[96];
        float s_A1[12], s_A2[20], s_P2[10];
        float s_A2_w1[20], s_P2_w1[10];
        float s_Q[18], s_tv[24];
        float s_w[15];
        __attribute__((aligned(16))) float s_ddesc[72];
        float s_red[96];
        float s_G1a[16], s_G2a[16];
        float s_dA1[12], s_dA2[20];
        float s_dtv[24], s_dtv_w1[24], s_dP1[12];
        float s_dQ[18], s_dp[10];
        __attribute__((aligned(16))) float s_dsA[96];
        __attribute__((aligned(16))) float s_d2sA[96];
        __attribute__((aligned(16))) float s_dsB[96];
        __attribute__((aligned(16))) float s_d2sB[96];
        __attribute__((aligned(16))) float s_fb0[96];
        __attribute__((aligned(16))) float s_fb1[96];
        __attribute__((aligned(16))) float s_fb2[96];
        __attribute__((aligned(16))) float s_fw3[96];
    } k3;
    struct {
        float s_wfx[NWARPS], s_wfy[NWARPS], s_wfz[NWARPS];
        float s_efx[NWARPS * 8], s_efy[NWARPS * 8], s_efz[NWARPS * 8];
        int   s_esrc[NWARPS * 8];
    } k4;
};

// ============================================================================
// K234 SUPER-FUSED v11: Templated NWARPS (24=768 thr, 12=384 thr, 6=192 thr!)
// ============================================================================
template<int NWARPS, int OVL_K1, int FAST_K1 = 0, int ONE_PASS = 0, int K4_SMEM8 = 0, int FHFF_MLP = 0>
static __device__ __forceinline__ void k234_edge_node_force_impl(
    const float* __restrict__ W,
    const float* __restrict__ WT,
    float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p,
    int atom_off,
    int edge_off,
    int K,
    int do_bwd1,
    int step_off
) {
    const int NTHR    = NWARPS * 32;
    const int NE2     = NTHR / 8;
    const int NE2_CAP = (OVL_K1 == 2) ? ((NWARPS == 12) ? 28 : 64) : ((OVL_K1 == 1) ? ((NWARPS == 12) ? 40 : (NE2 - 4)) : NE2);
    const int NE4     = NTHR / 4;
    const int G_MLP   = NTHR / 96;
    const int G_SH    = (G_MLP == 8) ? 3 : ((G_MLP == 4) ? 2 : 1);

    int i = BID_X;
    int tid = TID_X;
    int N_cur = GDIM_X;
    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = p->steps_g + (p->g_state[0] + step_off);
        N_cur = st->N;
        if (i >= N_cur) return;
        atom_off = st->atom_off;
        edge_off = st->edge_off;
    }
    #define pf_gamma        (p->pf_gamma)
    #define pf_beta         (p->pf_beta)
    #define desc_mean       (p->desc_mean)
    #define desc_inv_std    (p->desc_inv_std)
    #define atom_row_ptr    (p->atom_row_ptr)
    #define atom_deg        (p->atom_deg)
    #define atom_type_local (p->atom_type_local)
    #define atom_div0       (p->atom_div0)
    #define atom_inv_div0   (p->atom_inv_div0)
    #define atom_divp       (p->atom_divp)
    #define atom_inv_divp   (p->atom_inv_divp)
    #define edge_src        (p->edge_src)
    #define edge_g0         (p->edge_g0)
    #define edge_g1         (p->edge_g1)
    #define ws_rbf          (p->ws_rbf)
    #define ws_drbf         (p->ws_drbf)
    #define ws_go           (p->ws_go)
    #define ws_dgo          (p->ws_dgo)
    #define ws_phi          (p->ws_phi)
    #define ws_phi_dr       (p->ws_phi_dr)
    #define ws_M            (p->ws_M)
    #define ws_x0           (p->ws_x0)
    #define ws_z0           (p->ws_z0)
    #define ws_h0           (p->ws_h0)
    #define ws_z1           (p->ws_z1)
    #define ws_h1           (p->ws_h1)
    #define ws_z2           (p->ws_z2)
    #define ws_h2           (p->ws_h2)
    #define ws_e_raw        (p->ws_e_raw)

    __shared__ float s_M[40];
    __shared__ float s_tM[40];
    __shared__ float s_phi[NE2_CAP][8];
    __shared__ float s_phidr[NE2_CAP][8];
    __shared__ float s_al1[16], s_al2[16], s_pr2[8], s_T_atom[8];
    __shared__ float s_dmean[70], s_dinv[70];
    __shared__ float s_div0, s_divp, s_inv_d0, s_inv_dp;
    __shared__ float s_d0b, s_rp1, s_rp2, s_ddesc61;
    __shared__ float s_wred[(OVL_K1 == 2) ? ((NWARPS == 12) ? 8 : 16) : NWARPS][41];
    __shared__ __attribute__((aligned(16))) K234Smem<NE2_CAP, NWARPS, OVL_K1, ONE_PASS> sm;

    int warp_id = tid >> 5;  // 0..23
    int wlane   = tid & 31;  // 0..31
    int row_start = atom_row_ptr[atom_off + i];
    int row_end   = row_start + atom_deg[atom_off + i];

    // ==================== PHASE 1: ALL-THR 1-PASS K1 (K<=4) + NE2-EDGE K2! ====================
    int n_act_w2 = ((row_end - row_start) + 3) >> 2;
    if (n_act_w2 > NWARPS) n_act_w2 = NWARPS;
    {
        int e_tid     = tid >> 3;       // 0..NE2-1
        int lane      = tid & 7;        // 0..7
        int e_in_warp = (tid >> 3) & 3; // 0..3

        if (tid < 192) {
            reinterpret_cast<float4*>(sm.k2.s_rw0)[tid] = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        } else if (tid < 240) {
            int o = tid - 192;
            float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
            int r = o >> 1, c0 = (o & 1) << 2;
            sm.k2.s_rw1T[c0+0][r] = v.x; sm.k2.s_rw1T[c0+1][r] = v.y;
            sm.k2.s_rw1T[c0+2][r] = v.z; sm.k2.s_rw1T[c0+3][r] = v.w;
        } else if (tid < 310) {
            int o = tid - 240;
            s_dmean[o] = desc_mean[o];
            s_dinv[o]  = desc_inv_std[o];
        } else if (tid < 375) {
            int o = tid - 310;
            if (o < 16)      sm.k2.s_freqs[o] = W[OFF_FREQS + o];
            else if (o < 32) s_al1[o - 16]    = W[OFF_AL1 + (o - 16)];
            else if (o < 48) s_al2[o - 32]    = W[OFF_AL2 + (o - 32)];
            else if (o < 56) s_pr2[o - 48]    = W[OFF_PR2 + (o - 48)];
            else if (o < 64) {
                int a_loc = atom_type_local[atom_off + i];
                s_T_atom[o - 56] = W[OFF_T + a_loc * 8 + (o - 56)];
            } else {
                s_div0   = atom_div0[atom_off + i];
                s_divp   = atom_divp[atom_off + i];
                s_inv_d0 = atom_inv_div0[atom_off + i];
                s_inv_dp = atom_inv_divp[atom_off + i];
            }
        }
        if (OVL_K1 == 0 && K > 4) {
            if constexpr (OVL_K1 == 0) {
                int kk8 = K * K * 8;
                for (int k = tid; k < kk8; k += NTHR) {
                    sm.k2.s_gam[k] = pf_gamma[k];
                    sm.k2.s_bet[k] = pf_beta[k];
                }
            }
        } else {
            if constexpr (NWARPS >= 24) {
                if constexpr (OVL_K1 != 2) {
                    if (tid >= 384) {
                        reinterpret_cast<float4*>(sm.k2.u.k1.s_pfw0)[tid - 384] = reinterpret_cast<const float4*>(W + OFF_PF_W0)[tid - 384];
                    }
                }
                if (tid < 192) {
                    float4 v = reinterpret_cast<const float4*>(W + OFF_PF_W1)[tid];
                    int r = tid >> 2, c0 = (tid & 3) << 2;
                    sm.k2.u.k1.s_pfw1T[c0+0][r] = v.x; sm.k2.u.k1.s_pfw1T[c0+1][r] = v.y;
                    sm.k2.u.k1.s_pfw1T[c0+2][r] = v.z; sm.k2.u.k1.s_pfw1T[c0+3][r] = v.w;
                } else if (tid >= 192 && tid < 192 + K * 8) {
                    sm.k2.s_pfT[tid - 192] = W[OFF_T + (tid - 192)];
                }
            } else {
                if constexpr (OVL_K1 != 2) { reinterpret_cast<float4*>(sm.k2.u.k1.s_pfw0)[tid] = reinterpret_cast<const float4*>(W + OFF_PF_W0)[tid]; }
                if (tid < 192) {
                    float4 v = reinterpret_cast<const float4*>(W + OFF_PF_W1)[tid];
                    int r = tid >> 2, c0 = (tid & 3) << 2;
                    sm.k2.u.k1.s_pfw1T[c0+0][r] = v.x; sm.k2.u.k1.s_pfw1T[c0+1][r] = v.y;
                    sm.k2.u.k1.s_pfw1T[c0+2][r] = v.z; sm.k2.u.k1.s_pfw1T[c0+3][r] = v.w;
                } else if (tid < 192 + K * 8) {
                    sm.k2.s_pfT[tid - 192] = W[OFF_T + (tid - 192)];
                }
            }
        }
        __syncthreads();

        float acc_l0 = 0.0f;
        v4f va_sh = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (OVL_K1 >= 1) {
            int kk = K * K;
            int iw = warp_id - n_act_w2;
            int n_iw = NWARPS - n_act_w2;
            int e_loc = row_start + e_tid;
            int e_act = (warp_id < n_act_w2 && e_loc < row_end);
            int e_glb = e_act ? (edge_off + e_loc) : 0;

            float go_c = 0.0f, dgo_c = 0.0f;
            v4f g0_sv = {0.0f, 0.0f, 0.0f, 0.0f}, g1_sv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp_id < n_act_w2) {
                if (e_act) {
                    v4f g0 = edge_g0[e_glb];
                    v4f g1 = edge_g1[e_glb];
                    g0_sv = g0; g1_sv = g1;
                    float r = g1.z;
                    float inv_r = g0.w;
                    float inv_r2 = inv_r * inv_r;
                    {
                        v2f fr = {sm.k2.s_freqs[lane], sm.k2.s_freqs[lane + 8]};
                        v2f wr = __musa_mul_f_bst2_sv(r, fr);
                        v2f sw = {sinf(wr[0]), sinf(wr[1])};
                        v2f cw = {cosf(wr[0]), cosf(wr[1])};
                        v2f rb = __musa_mul_f_bst2_sv(inv_r, sw);
                        v2f drb = __musa_mul_f_bst2_sv(inv_r2, __musa_fma_f_bst2_vvv(wr, cw, -sw));
                        sm.k2.u.ebuf[e_tid].b.rbf[lane]      = rb[0];  sm.k2.u.ebuf[e_tid].b.rbf[lane + 8]  = rb[1];
                        sm.k2.u.ebuf[e_tid].b.drbf[lane]     = drb[0]; sm.k2.u.ebuf[e_tid].b.drbf[lane + 8] = drb[1];
                        ws_rbf[e_loc * 16 + lane]          = rb[0];  ws_rbf[e_loc * 16 + lane + 8]      = rb[1];
                        ws_drbf[e_loc * 16 + lane]         = drb[0]; ws_drbf[e_loc * 16 + lane + 8]     = drb[1];
                    }
                    asm volatile("" ::: "memory");

                    const float* rbf_e = sm.k2.u.ebuf[e_tid].b.rbf;
                    const float* drbf_e = sm.k2.u.ebuf[e_tid].b.drbf;
                    v2f vg0 = {0.0f, 0.0f}, vv0 = {0.0f, 0.0f};
                    v2f vg1 = {0.0f, 0.0f}, vv1 = {0.0f, 0.0f};
                    v2f vg2 = {0.0f, 0.0f}, vv2 = {0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 16; k += 2) {
                        v2f ra = {rbf_e[k],     drbf_e[k]};
                        v2f rb = {rbf_e[k + 1], drbf_e[k + 1]};
                        const float* rwa = sm.k2.s_rw0 + k * 48 + lane;
                        const float* rwb = rwa + 48;
                        vg0 = __musa_fma_f_bst2_vsv(ra, rwa[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(ra, rwa[24], vv0);
                        vg0 = __musa_fma_f_bst2_vsv(rb, rwb[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(rb, rwb[24], vv0);
                        vg1 = __musa_fma_f_bst2_vsv(ra, rwa[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(ra, rwa[32], vv1);
                        vg1 = __musa_fma_f_bst2_vsv(rb, rwb[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(rb, rwb[32], vv1);
                        vg2 = __musa_fma_f_bst2_vsv(ra, rwa[16], vg2); vv2 = __musa_fma_f_bst2_vsv(ra, rwa[40], vv2);
                        vg2 = __musa_fma_f_bst2_vsv(rb, rwb[16], vg2); vv2 = __musa_fma_f_bst2_vsv(rb, rwb[40], vv2);
                    }
                    asm volatile("" ::: "memory");
                    float rg0 = vg0[0], dg0 = vg0[1], rv0 = vv0[0], dv0 = vv0[1];
                    float rg1 = vg1[0], dg1 = vg1[1], rv1 = vv1[0], dv1 = vv1[1];
                    float rg2 = vg2[0], dg2 = vg2[1], rv2 = vv2[0], dv2 = vv2[1];
                    v4f vrg = {rg0, rg1, rg2, 0.0f};
                    v4f vex = __musa_exp2_f_bst4(__musa_mul_f_bst4_sv(-1.44269504088896340736f, vrg));
                    v4f vdn = __musa_add_f_bst4_sv(1.0f, vex);
                    float s0 = rcpf(vdn[0]), s1 = rcpf(vdn[1]), s2 = rcpf(vdn[2]);
                    float rsg0 = rg0 * s0, drsg0 = s0 * (1.0f + rg0 * (1.0f - s0));
                    float rsg1 = rg1 * s1, drsg1 = s1 * (1.0f + rg1 * (1.0f - s1));
                    float rsg2 = rg2 * s2, drsg2 = s2 * (1.0f + rg2 * (1.0f - s2));
                    sm.k2.u.ebuf[e_tid].h.rh[lane]      = rsg0 * rv0; sm.k2.u.ebuf[e_tid].h.drh[lane]      = (drsg0 * dg0) * rv0 + rsg0 * dv0;
                    sm.k2.u.ebuf[e_tid].h.rh[lane + 8]  = rsg1 * rv1; sm.k2.u.ebuf[e_tid].h.drh[lane + 8]  = (drsg1 * dg1) * rv1 + rsg1 * dv1;
                    sm.k2.u.ebuf[e_tid].h.rh[lane + 16] = rsg2 * rv2; sm.k2.u.ebuf[e_tid].h.drh[lane + 16] = (drsg2 * dg2) * rv2 + rsg2 * dv2;
                    asm volatile("" ::: "memory");

                    const float4* rh4  = reinterpret_cast<const float4*>(sm.k2.u.ebuf[e_tid].h.rh);
                    const float4* drh4 = reinterpret_cast<const float4*>(sm.k2.u.ebuf[e_tid].h.drh);
                    const float4* rw14 = reinterpret_cast<const float4*>(sm.k2.s_rw1T[lane]);
                    #pragma clang loop unroll(disable)
                    for (int j4 = 0; j4 < 6; ++j4) {
                        float4 w4 = rw14[j4];
                        go_c  += dot4(rh4[j4],  w4);
                        dgo_c += dot4(drh4[j4], w4);
                    }
                    asm volatile("" ::: "memory");
                    ws_go[e_loc * 8 + lane]  = go_c;
                    ws_dgo[e_loc * 8 + lane] = dgo_c;
                    s_phi[e_tid][lane]   = go_c;
                    s_phidr[e_tid][lane] = dgo_c;
                }
            } else if constexpr (FAST_K1 == 1) {
                int oc = wlane >> 1, g2 = wlane & 1;
                int col2 = (wlane < 16) ? (32 + wlane) : (64 + wlane);
                #pragma clang loop unroll(disable)
                for (int p_id = iw; p_id < kk; p_id += n_iw) {
                    int a, b;
                    if (K == 2)      { a = p_id >> 1; b = p_id & 1; }
                    else if (K == 3) { a = (p_id * 11) >> 5; b = p_id - a * 3; }
                    else             { a = p_id >> 2; b = p_id & 3; }
                    float* hp_dst = sm.k2.u.k1.s_pfh + p_id * 48;
                    float gv = 0.0f, vv = 0.0f, p2 = 0.0f;
                    const float* pfw0_p = W + OFF_PF_W0; if constexpr (OVL_K1 == 1) pfw0_p = sm.k2.u.k1.s_pfw0;
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; ++c) {
                        float za = sm.k2.s_pfT[a * 8 + c], zb = sm.k2.s_pfT[b * 8 + c];
                        gv += za * pfw0_p[c * 96 + wlane]      + zb * pfw0_p[(8 + c) * 96 + wlane];
                        vv += za * pfw0_p[c * 96 + 48 + wlane] + zb * pfw0_p[(8 + c) * 96 + 48 + wlane];
                        p2 += za * pfw0_p[c * 96 + col2]       + zb * pfw0_p[(8 + c) * 96 + col2];
                    }
                    float vv2 = shfl_down_f(p2, 16);
                    float s0 = sigmoidf(gv), sg0 = gv * s0, hj0 = sg0 * vv;
                    hp_dst[wlane] = hj0;
                    if (i == 0) {
                        int idx = p_id * 48 + wlane;
                        p->pf_g[idx] = (s0 * (1.0f + gv * (1.0f - s0))) * vv; p->pf_v[idx] = sg0; p->pf_h[idx] = hj0;
                    }
                    if (wlane < 16) {
                        float s1 = sigmoidf(p2), sg1 = p2 * s1, hj1 = sg1 * vv2;
                        hp_dst[32 + wlane] = hj1;
                        if (i == 0) {
                            int idx = p_id * 48 + 32 + wlane;
                            p->pf_g[idx] = (s1 * (1.0f + p2 * (1.0f - s1))) * vv2; p->pf_v[idx] = sg1; p->pf_h[idx] = hj1;
                        }
                    }
                    asm volatile("" ::: "memory");
                    const float* hp = hp_dst + g2 * 24;
                    const float* wp = sm.k2.u.k1.s_pfw1T[oc] + g2 * 24;
                    v4f va = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int hi = 0; hi < 24; hi += 4) {
                        v4f hv = {hp[hi], hp[hi+1], hp[hi+2], hp[hi+3]};
                        v4f wv = {wp[hi], wp[hi+1], wp[hi+2], wp[hi+3]};
                        va = __musa_fma_f_bst4_vvv(hv, wv, va);
                    }
                    float acc = v4f_hsum(va);
                    acc += __musa_swapX_f(acc);
                    if (g2 == 0) {
                        float th = __musa_tanh_f(0.1f * acc);
                        if (oc < 8) {
                            float gm = 1.0f + th;
                            sm.k2.s_gam[p_id * 8 + oc] = gm;
                            if (i == 0) { p->pf_th_gam[p_id * 8 + oc] = th; pf_gamma[p_id * 8 + oc] = gm; }
                        } else {
                            int c = oc - 8;
                            float bt = sm.k2.s_pfT[a * 8 + c] + sm.k2.s_pfT[b * 8 + c] + th;
                            sm.k2.s_bet[p_id * 8 + c] = bt;
                            if (i == 0) { p->pf_th_bet[p_id * 8 + c] = th; pf_beta[p_id * 8 + c] = bt; }
                        }
                    }
                }
            } else {
                int oc = wlane >> 1, g2 = wlane & 1;
                #pragma clang loop unroll(disable)
                for (int p_id = iw; p_id < kk; p_id += n_iw) {
                    int a, b;
                    if (K == 2)      { a = p_id >> 1; b = p_id & 1; }
                    else if (K == 3) { a = (p_id * 11) >> 5; b = p_id - a * 3; }
                    else             { a = p_id >> 2; b = p_id & 3; }
                    float* hp_dst = sm.k2.u.k1.s_pfh + p_id * 48;
                    {
                        float gv = 0.0f, vv = 0.0f;
                        const float* pfw0_p = W + OFF_PF_W0; if constexpr (OVL_K1 == 1) pfw0_p = sm.k2.u.k1.s_pfw0;
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < 8; ++c) {
                            float za = sm.k2.s_pfT[a * 8 + c], zb = sm.k2.s_pfT[b * 8 + c];
                            gv += za * pfw0_p[c * 96 + wlane]      + zb * pfw0_p[(8 + c) * 96 + wlane];
                            vv += za * pfw0_p[c * 96 + 48 + wlane] + zb * pfw0_p[(8 + c) * 96 + 48 + wlane];
                        }
                        float s = sigmoidf(gv), sg = gv * s, hj = sg * vv;
                        hp_dst[wlane] = hj;
                        if (i == 0) {
                            int idx = p_id * 48 + wlane;
                            p->pf_g[idx] = (s * (1.0f + gv * (1.0f - s))) * vv; p->pf_v[idx] = sg; p->pf_h[idx] = hj;
                        }
                    }
                    if (wlane < 16) {
                        int j1 = wlane + 32;
                        float gv = 0.0f, vv = 0.0f;
                        const float* pfw0_p2 = W + OFF_PF_W0; if constexpr (OVL_K1 == 1) pfw0_p2 = sm.k2.u.k1.s_pfw0;
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < 8; ++c) {
                            float za = sm.k2.s_pfT[a * 8 + c], zb = sm.k2.s_pfT[b * 8 + c];
                            gv += za * pfw0_p2[c * 96 + j1]      + zb * pfw0_p2[(8 + c) * 96 + j1];
                            vv += za * pfw0_p2[c * 96 + 48 + j1] + zb * pfw0_p2[(8 + c) * 96 + 48 + j1];
                        }
                        float s = sigmoidf(gv), sg = gv * s, hj = sg * vv;
                        hp_dst[j1] = hj;
                        if (i == 0) {
                            int idx = p_id * 48 + j1;
                            p->pf_g[idx] = (s * (1.0f + gv * (1.0f - s))) * vv; p->pf_v[idx] = sg; p->pf_h[idx] = hj;
                        }
                    }
                    asm volatile("" ::: "memory");
                    const float* hp = hp_dst + g2 * 24;
                    const float* wp = sm.k2.u.k1.s_pfw1T[oc] + g2 * 24;
                    v4f va = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int hi = 0; hi < 24; hi += 4) {
                        v4f hv = {hp[hi], hp[hi+1], hp[hi+2], hp[hi+3]};
                        v4f wv = {wp[hi], wp[hi+1], wp[hi+2], wp[hi+3]};
                        va = __musa_fma_f_bst4_vvv(hv, wv, va);
                    }
                    float acc = v4f_hsum(va);
                    acc += __musa_swapX_f(acc);
                    if (g2 == 0) {
                        float th = __musa_tanh_f(0.1f * acc);
                        if (oc < 8) {
                            float gm = 1.0f + th;
                            sm.k2.s_gam[p_id * 8 + oc] = gm;
                            if (i == 0) { p->pf_th_gam[p_id * 8 + oc] = th; pf_gamma[p_id * 8 + oc] = gm; }
                        } else {
                            int c = oc - 8;
                            float bt = sm.k2.s_pfT[a * 8 + c] + sm.k2.s_pfT[b * 8 + c] + th;
                            sm.k2.s_bet[p_id * 8 + c] = bt;
                            if (i == 0) { p->pf_th_bet[p_id * 8 + c] = th; pf_beta[p_id * 8 + c] = bt; }
                        }
                    }
                }
            }
            __syncthreads();
            if (e_act) {
                v4f g1b = g1_sv;
                int p8 = ((int)g1b.w) * 8 + lane;
                float chi = g1b.x, dchi = g1b.y;
                float gam = sm.k2.s_gam[p8];
                float go2  = s_phi[e_tid][lane];
                float dgo2 = s_phidr[e_tid][lane];
                float raw  = go2 * gam + sm.k2.s_bet[p8];
                float ph   = chi * raw;
                float phdr = dchi * raw + chi * (dgo2 * gam);
                ws_phi[e_loc * 8 + lane]    = ph;
                ws_phi_dr[e_loc * 8 + lane] = phdr;
                s_phi[e_tid][lane]   = ph;
                s_phidr[e_tid][lane] = phdr;
                acc_l0 = ph;
                if (lane < 4) sm.k2.u.ebuf[e_tid].cp[lane] = chi * ph;
                asm volatile("" ::: "memory");

                v4f g0b = g0_sv;
                float ux = g0b.x, uy = g0b.y, uz = g0b.z;
                float B_val;
                if      (lane == 0) B_val = ux;
                else if (lane == 1) B_val = uy;
                else if (lane == 2) B_val = uz;
                else if (lane == 3) B_val = SQRT3_F * ux * uy;
                else if (lane == 4) B_val = SQRT3_F * uy * uz;
                else if (lane == 5) B_val = 0.5f * (3.0f * uz * uz - (ux*ux + uy*uy + uz*uz));
                else if (lane == 6) B_val = SQRT3_F * ux * uz;
                else                B_val = 0.5f * SQRT3_F * (ux*ux - uy*uy);
                v4f vcp = {sm.k2.u.ebuf[e_tid].cp[0], sm.k2.u.ebuf[e_tid].cp[1],
                           sm.k2.u.ebuf[e_tid].cp[2], sm.k2.u.ebuf[e_tid].cp[3]};
                va_sh = __musa_mul_f_bst4_sv(B_val, vcp);
            }
        } else {
        if (K <= 4) {
            int kk = K * K, kk48 = kk * 48, kk16 = kk * 16;
            for (int idx = tid; idx < kk48; idx += NTHR) {
                int p_id = div3_u24(idx >> 4), j = idx - p_id * 48;
                int a, b;
                if (K == 2)      { a = p_id >> 1; b = p_id & 1; }
                else if (K == 3) { a = (p_id * 11) >> 5; b = p_id - a * 3; }
                else             { a = p_id >> 2; b = p_id & 3; }
                float gv = 0.0f, vv = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float za = sm.k2.s_pfT[a * 8 + c], zb = sm.k2.s_pfT[b * 8 + c];
                    gv += za * sm.k2.u.k1.s_pfw0[c * 96 + j]      + zb * sm.k2.u.k1.s_pfw0[(8 + c) * 96 + j];
                    vv += za * sm.k2.u.k1.s_pfw0[c * 96 + 48 + j] + zb * sm.k2.u.k1.s_pfw0[(8 + c) * 96 + 48 + j];
                }
                float s = sigmoidf(gv), sg = gv * s, hj = sg * vv;
                sm.k2.u.k1.s_pfh[idx] = hj;
                if (i == 0) {
                    p->pf_g[idx] = (s * (1.0f + gv * (1.0f - s))) * vv; p->pf_v[idx] = sg; p->pf_h[idx] = hj;
                }
            }
            __syncthreads();

            if (K <= 3) {
                for (int id4 = tid; id4 < kk16 * 4; id4 += NTHR) {
                    int id = id4 >> 2, g4 = id4 & 3;
                    int p_id = id >> 4, oc = id & 15;
                    const float* hp = sm.k2.u.k1.s_pfh + p_id * 48 + g4 * 12;
                    const float* wp = sm.k2.u.k1.s_pfw1T[oc] + g4 * 12;
                    v4f h0 = {hp[0],hp[1],hp[2],hp[3]}, w0 = {wp[0],wp[1],wp[2],wp[3]};
                    v4f h1 = {hp[4],hp[5],hp[6],hp[7]}, w1 = {wp[4],wp[5],wp[6],wp[7]};
                    v4f h2 = {hp[8],hp[9],hp[10],hp[11]}, w2 = {wp[8],wp[9],wp[10],wp[11]};
                    v4f va = __musa_mul_f_bst4_vv(h0, w0);
                    va = __musa_fma_f_bst4_vvv(h1, w1, va);
                    va = __musa_fma_f_bst4_vvv(h2, w2, va);
                    float acc = swap4_reduce(v4f_hsum(va));
                    if (g4 == 0) {
                        int a, b;
                        if (K == 2) { a = p_id >> 1; b = p_id & 1; }
                        else        { a = (p_id * 11) >> 5; b = p_id - a * 3; }
                        float th = __musa_tanh_f(0.1f * acc);
                        if (oc < 8) {
                            float gm = 1.0f + th;
                            sm.k2.s_gam[p_id * 8 + oc] = gm;
                            if (i == 0) { p->pf_th_gam[p_id * 8 + oc] = th; pf_gamma[p_id * 8 + oc] = gm; }
                        } else {
                            int c = oc - 8;
                            float bt = sm.k2.s_pfT[a * 8 + c] + sm.k2.s_pfT[b * 8 + c] + th;
                            sm.k2.s_bet[p_id * 8 + c] = bt;
                            if (i == 0) { p->pf_th_bet[p_id * 8 + c] = th; pf_beta[p_id * 8 + c] = bt; }
                        }
                    }
                }
            } else {
                for (int id2 = tid; id2 < kk16 * 2; id2 += NTHR) {
                    int id = id2 >> 1, g2 = id2 & 1;
                    int p_id = id >> 4, oc = id & 15;
                    const float* hp = sm.k2.u.k1.s_pfh + p_id * 48 + g2 * 24;
                    const float* wp = sm.k2.u.k1.s_pfw1T[oc] + g2 * 24;
                    v4f va = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int hi = 0; hi < 24; hi += 4) {
                        v4f hv = {hp[hi], hp[hi+1], hp[hi+2], hp[hi+3]};
                        v4f wv = {wp[hi], wp[hi+1], wp[hi+2], wp[hi+3]};
                        va = __musa_fma_f_bst4_vvv(hv, wv, va);
                    }
                    float acc = v4f_hsum(va);
                    acc += __musa_swapX_f(acc);
                    if (g2 == 0) {
                        int a = p_id >> 2, b = p_id & 3;
                        float th = __musa_tanh_f(0.1f * acc);
                        if (oc < 8) {
                            float gm = 1.0f + th;
                            sm.k2.s_gam[p_id * 8 + oc] = gm;
                            if (i == 0) { p->pf_th_gam[p_id * 8 + oc] = th; pf_gamma[p_id * 8 + oc] = gm; }
                        } else {
                            int c = oc - 8;
                            float bt = sm.k2.s_pfT[a * 8 + c] + sm.k2.s_pfT[b * 8 + c] + th;
                            sm.k2.s_bet[p_id * 8 + c] = bt;
                            if (i == 0) { p->pf_th_bet[p_id * 8 + c] = th; pf_beta[p_id * 8 + c] = bt; }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (ONE_PASS == 1) {
            int e_loc = row_start + e_tid;
            if (e_loc < row_end) {
                int e_glb = edge_off + e_loc;
                v4f g0 = edge_g0[e_glb];
                v4f g1 = edge_g1[e_glb];
                float r = g1.z, inv_r = g0.w, inv_r2 = inv_r * inv_r;
                {
                    v2f fr = {sm.k2.s_freqs[lane], sm.k2.s_freqs[lane + 8]};
                    v2f wr = __musa_mul_f_bst2_sv(r, fr);
                    v2f sw = {sinf(wr[0]), sinf(wr[1])};
                    v2f cw = {cosf(wr[0]), cosf(wr[1])};
                    v2f rb = __musa_mul_f_bst2_sv(inv_r, sw);
                    v2f drb = __musa_mul_f_bst2_sv(inv_r2, __musa_fma_f_bst2_vvv(wr, cw, -sw));
                    sm.k2.u.ebuf[e_tid].b.rbf[lane]      = rb[0];  sm.k2.u.ebuf[e_tid].b.rbf[lane + 8]  = rb[1];
                    sm.k2.u.ebuf[e_tid].b.drbf[lane]     = drb[0]; sm.k2.u.ebuf[e_tid].b.drbf[lane + 8] = drb[1];
                    ws_rbf[e_loc * 16 + lane]            = rb[0];  ws_rbf[e_loc * 16 + lane + 8]        = rb[1];
                    ws_drbf[e_loc * 16 + lane]           = drb[0]; ws_drbf[e_loc * 16 + lane + 8]       = drb[1];
                }
                asm volatile("" ::: "memory");
                const float* rbf_e  = sm.k2.u.ebuf[e_tid].b.rbf;
                const float* drbf_e = sm.k2.u.ebuf[e_tid].b.drbf;
                v2f vg0 = {0,0}, vv0 = {0,0}, vg1 = {0,0}, vv1 = {0,0}, vg2 = {0,0}, vv2 = {0,0};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; k += 2) {
                    v2f ra = {rbf_e[k], drbf_e[k]}, rb = {rbf_e[k+1], drbf_e[k+1]};
                    const float* rwa = sm.k2.s_rw0 + k * 48 + lane;
                    const float* rwb = rwa + 48;
                    vg0 = __musa_fma_f_bst2_vsv(ra, rwa[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(ra, rwa[24], vv0);
                    vg0 = __musa_fma_f_bst2_vsv(rb, rwb[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(rb, rwb[24], vv0);
                    vg1 = __musa_fma_f_bst2_vsv(ra, rwa[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(ra, rwa[32], vv1);
                    vg1 = __musa_fma_f_bst2_vsv(rb, rwb[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(rb, rwb[32], vv1);
                    vg2 = __musa_fma_f_bst2_vsv(ra, rwa[16], vg2); vv2 = __musa_fma_f_bst2_vsv(ra, rwa[40], vv2);
                    vg2 = __musa_fma_f_bst2_vsv(rb, rwb[16], vg2); vv2 = __musa_fma_f_bst2_vsv(rb, rwb[40], vv2);
                }
                asm volatile("" ::: "memory");
                float rg0 = vg0[0], dg0 = vg0[1], rv0 = vv0[0], dv0 = vv0[1];
                float rg1 = vg1[0], dg1 = vg1[1], rv1 = vv1[0], dv1 = vv1[1];
                float rg2 = vg2[0], dg2 = vg2[1], rv2 = vv2[0], dv2 = vv2[1];
                v4f vrg = {rg0, rg1, rg2, 0.0f};
                v4f vex = __musa_exp2_f_bst4(__musa_mul_f_bst4_sv(-1.44269504088896340736f, vrg));
                v4f vdn = __musa_add_f_bst4_sv(1.0f, vex);
                float s0 = rcpf(vdn[0]), s1 = rcpf(vdn[1]), s2 = rcpf(vdn[2]);
                float rsg0 = rg0 * s0, drsg0 = s0 * (1.0f + rg0 * (1.0f - s0));
                float rsg1 = rg1 * s1, drsg1 = s1 * (1.0f + rg1 * (1.0f - s1));
                float rsg2 = rg2 * s2, drsg2 = s2 * (1.0f + rg2 * (1.0f - s2));
                sm.k2.u.ebuf[e_tid].h.rh[lane]      = rsg0 * rv0; sm.k2.u.ebuf[e_tid].h.drh[lane]      = (drsg0 * dg0) * rv0 + rsg0 * dv0;
                sm.k2.u.ebuf[e_tid].h.rh[lane + 8]  = rsg1 * rv1; sm.k2.u.ebuf[e_tid].h.drh[lane + 8]  = (drsg1 * dg1) * rv1 + rsg1 * dv1;
                sm.k2.u.ebuf[e_tid].h.rh[lane + 16] = rsg2 * rv2; sm.k2.u.ebuf[e_tid].h.drh[lane + 16] = (drsg2 * dg2) * rv2 + rsg2 * dv2;
                asm volatile("" ::: "memory");
                const float4* rh4  = reinterpret_cast<const float4*>(sm.k2.u.ebuf[e_tid].h.rh);
                const float4* drh4 = reinterpret_cast<const float4*>(sm.k2.u.ebuf[e_tid].h.drh);
                const float4* rw14 = reinterpret_cast<const float4*>(sm.k2.s_rw1T[lane]);
                float go_c = 0.0f, dgo_c = 0.0f;
                #pragma clang loop unroll(disable)
                for (int j4 = 0; j4 < 6; ++j4) {
                    float4 w4 = rw14[j4];
                    go_c  += dot4(rh4[j4],  w4);
                    dgo_c += dot4(drh4[j4], w4);
                }
                asm volatile("" ::: "memory");
                ws_go[e_loc * 8 + lane]  = go_c;
                ws_dgo[e_loc * 8 + lane] = dgo_c;
                int p8 = ((int)g1.w) * 8 + lane;
                float chi = g1.x, dchi = g1.y;
                float gam = sm.k2.s_gam[p8];
                float raw = go_c * gam + sm.k2.s_bet[p8];
                float ph  = chi * raw;
                float phdr = dchi * raw + chi * (dgo_c * gam);
                ws_phi[e_loc * 8 + lane]    = ph;
                ws_phi_dr[e_loc * 8 + lane] = phdr;
                s_phi[e_tid][lane]   = ph;
                s_phidr[e_tid][lane] = phdr;
                acc_l0 = ph;
                if (lane < 4) sm.k2.u.ebuf[e_tid].cp[lane] = chi * ph;
                asm volatile("" ::: "memory");
                float ux = g0.x, uy = g0.y, uz = g0.z;
                float B_val;
                if      (lane == 0) B_val = ux;
                else if (lane == 1) B_val = uy;
                else if (lane == 2) B_val = uz;
                else if (lane == 3) B_val = SQRT3_F * ux * uy;
                else if (lane == 4) B_val = SQRT3_F * uy * uz;
                else if (lane == 5) B_val = 0.5f * (3.0f * uz * uz - (ux*ux + uy*uy + uz*uz));
                else if (lane == 6) B_val = SQRT3_F * ux * uz;
                else                B_val = 0.5f * SQRT3_F * (ux * ux - uy * uy);
                v4f vcp = {sm.k2.u.ebuf[e_tid].cp[0], sm.k2.u.ebuf[e_tid].cp[1],
                           sm.k2.u.ebuf[e_tid].cp[2], sm.k2.u.ebuf[e_tid].cp[3]};
                va_sh = __musa_mul_f_bst4_sv(B_val, vcp);
            }
        } else {
        #pragma clang loop unroll(disable)
        for (int base = row_start; base < row_end; base += NE2) {
            int e_loc = base + e_tid;
            if (e_loc < row_end) {
                int e_glb = edge_off + e_loc;
                v4f g0 = edge_g0[e_glb];
                v4f g1 = edge_g1[e_glb];
                float r = g1.z;
                float inv_r = g0.w;
                float inv_r2 = inv_r * inv_r;
                {
                    v2f fr = {sm.k2.s_freqs[lane], sm.k2.s_freqs[lane + 8]};
                    v2f wr = __musa_mul_f_bst2_sv(r, fr);
                    v2f sw = {sinf(wr[0]), sinf(wr[1])};
                    v2f cw = {cosf(wr[0]), cosf(wr[1])};
                    v2f rb = __musa_mul_f_bst2_sv(inv_r, sw);
                    v2f drb = __musa_mul_f_bst2_sv(inv_r2, __musa_fma_f_bst2_vvv(wr, cw, -sw));
                    sm.k2.u.ed.s_rbf[e_tid][lane]      = rb[0];  sm.k2.u.ed.s_rbf[e_tid][lane + 8]  = rb[1];
                    sm.k2.u.ed.s_drbf[e_tid][lane]     = drb[0]; sm.k2.u.ed.s_drbf[e_tid][lane + 8] = drb[1];
                    ws_rbf[e_loc * 16 + lane]          = rb[0];  ws_rbf[e_loc * 16 + lane + 8]      = rb[1];
                    ws_drbf[e_loc * 16 + lane]         = drb[0]; ws_drbf[e_loc * 16 + lane + 8]     = drb[1];
                }
                asm volatile("" ::: "memory");

                const float* rbf_e  = sm.k2.u.ed.s_rbf[e_tid];
                const float* drbf_e = sm.k2.u.ed.s_drbf[e_tid];
                v2f vg0 = {0.0f, 0.0f}, vv0 = {0.0f, 0.0f};
                v2f vg1 = {0.0f, 0.0f}, vv1 = {0.0f, 0.0f};
                v2f vg2 = {0.0f, 0.0f}, vv2 = {0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; k += 2) {
                    v2f ra = {rbf_e[k],     drbf_e[k]};
                    v2f rb = {rbf_e[k + 1], drbf_e[k + 1]};
                    const float* rwa = sm.k2.s_rw0 + k * 48 + lane;
                    const float* rwb = rwa + 48;
                    vg0 = __musa_fma_f_bst2_vsv(ra, rwa[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(ra, rwa[24], vv0);
                    vg0 = __musa_fma_f_bst2_vsv(rb, rwb[0],  vg0); vv0 = __musa_fma_f_bst2_vsv(rb, rwb[24], vv0);
                    vg1 = __musa_fma_f_bst2_vsv(ra, rwa[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(ra, rwa[32], vv1);
                    vg1 = __musa_fma_f_bst2_vsv(rb, rwb[8],  vg1); vv1 = __musa_fma_f_bst2_vsv(rb, rwb[32], vv1);
                    vg2 = __musa_fma_f_bst2_vsv(ra, rwa[16], vg2); vv2 = __musa_fma_f_bst2_vsv(ra, rwa[40], vv2);
                    vg2 = __musa_fma_f_bst2_vsv(rb, rwb[16], vg2); vv2 = __musa_fma_f_bst2_vsv(rb, rwb[40], vv2);
                }
                float rg0 = vg0[0], dg0 = vg0[1], rv0 = vv0[0], dv0 = vv0[1];
                float rg1 = vg1[0], dg1 = vg1[1], rv1 = vv1[0], dv1 = vv1[1];
                float rg2 = vg2[0], dg2 = vg2[1], rv2 = vv2[0], dv2 = vv2[1];
                v4f vrg = {rg0, rg1, rg2, 0.0f};
                v4f vex = __musa_exp2_f_bst4(__musa_mul_f_bst4_sv(-1.44269504088896340736f, vrg));
                v4f vdn = __musa_add_f_bst4_sv(1.0f, vex);
                float s0 = rcpf(vdn[0]), s1 = rcpf(vdn[1]), s2 = rcpf(vdn[2]);
                float rsg0 = rg0 * s0, drsg0 = s0 * (1.0f + rg0 * (1.0f - s0));
                float rsg1 = rg1 * s1, drsg1 = s1 * (1.0f + rg1 * (1.0f - s1));
                float rsg2 = rg2 * s2, drsg2 = s2 * (1.0f + rg2 * (1.0f - s2));
                sm.k2.u.ed.s_rh[e_tid][lane]      = rsg0 * rv0; sm.k2.u.ed.s_drh[e_tid][lane]      = (drsg0 * dg0) * rv0 + rsg0 * dv0;
                sm.k2.u.ed.s_rh[e_tid][lane + 8]  = rsg1 * rv1; sm.k2.u.ed.s_drh[e_tid][lane + 8]  = (drsg1 * dg1) * rv1 + rsg1 * dv1;
                sm.k2.u.ed.s_rh[e_tid][lane + 16] = rsg2 * rv2; sm.k2.u.ed.s_drh[e_tid][lane + 16] = (drsg2 * dg2) * rv2 + rsg2 * dv2;
                asm volatile("" ::: "memory");

                const float4* rh4  = reinterpret_cast<const float4*>(sm.k2.u.ed.s_rh[e_tid]);
                const float4* drh4 = reinterpret_cast<const float4*>(sm.k2.u.ed.s_drh[e_tid]);
                const float4* rw14 = reinterpret_cast<const float4*>(sm.k2.s_rw1T[lane]);
                float go_c = 0.0f, dgo_c = 0.0f;
                #pragma clang loop unroll(disable)
                for (int j4 = 0; j4 < 6; ++j4) {
                    float4 w4 = rw14[j4];
                    go_c  += dot4(rh4[j4],  w4);
                    dgo_c += dot4(drh4[j4], w4);
                }
                ws_go[e_loc * 8 + lane]  = go_c;
                ws_dgo[e_loc * 8 + lane] = dgo_c;
                v4f g1b = g1;
                int p8 = ((int)g1b.w) * 8 + lane;
                float chi = g1b.x, dchi = g1b.y;
                float gam = sm.k2.s_gam[p8];
                float raw = go_c * gam + sm.k2.s_bet[p8];
                float ph  = chi * raw;
                float phdr = dchi * raw + chi * (dgo_c * gam);
                ws_phi[e_loc * 8 + lane]    = ph;
                ws_phi_dr[e_loc * 8 + lane] = phdr;
                if (base == row_start) {
                    s_phi[e_tid][lane]   = ph;
                    s_phidr[e_tid][lane] = phdr;
                }
                acc_l0 += ph;
                if (lane < 4) sm.k2.u.ed.s_cp[e_tid][lane] = chi * ph;
                asm volatile("" ::: "memory");

                v4f g0b = g0;
                float ux = g0b.x, uy = g0b.y, uz = g0b.z;
                float B_val;
                if      (lane == 0) B_val = ux;
                else if (lane == 1) B_val = uy;
                else if (lane == 2) B_val = uz;
                else if (lane == 3) B_val = SQRT3_F * ux * uy;
                else if (lane == 4) B_val = SQRT3_F * uy * uz;
                else if (lane == 5) B_val = 0.5f * (3.0f * uz * uz - (ux*ux + uy*uy + uz*uz));
                else if (lane == 6) B_val = SQRT3_F * ux * uz;
                else                B_val = 0.5f * SQRT3_F * (ux * ux - uy * uy);

                v4f vcp = {sm.k2.u.ed.s_cp[e_tid][0], sm.k2.u.ed.s_cp[e_tid][1],
                           sm.k2.u.ed.s_cp[e_tid][2], sm.k2.u.ed.s_cp[e_tid][3]};
                va_sh = __musa_fma_f_bst4_svv(B_val, vcp, va_sh);
            }
        }
        }

        }
        // Reduce 4 edges per warp ONLY on active warps!
        if (warp_id < n_act_w2) {
            float a0 = va_sh[0], a1 = va_sh[1], a2 = va_sh[2], a3 = va_sh[3];
            acc_l0 += shfl_down_f(acc_l0, 16); acc_l0 += shfl_down_f(acc_l0, 8);
            a0     += shfl_down_f(a0, 16);     a0     += shfl_down_f(a0, 8);
            a1     += shfl_down_f(a1, 16);     a1     += shfl_down_f(a1, 8);
            a2     += shfl_down_f(a2, 16);     a2     += shfl_down_f(a2, 8);
            a3     += shfl_down_f(a3, 16);     a3     += shfl_down_f(a3, 8);
            if (e_in_warp == 0) {
                s_wred[warp_id][lane]            = acc_l0;
                s_wred[warp_id][8 + lane*4 + 0]  = a0;
                s_wred[warp_id][8 + lane*4 + 1]  = a1;
                s_wred[warp_id][8 + lane*4 + 2]  = a2;
                s_wred[warp_id][8 + lane*4 + 3]  = a3;
            }
        }
        __syncthreads();
    }

    // ==================== PHASE 2: K3 (Fused s_M Reduce + RO_Fwd Overlap + ws_ro_primal + MLP!) ====================
    {
        #define SUM_M2(col_, dst_) do { \
            int _c = (col_); \
            float _t0 = 0.0f, _t1 = 0.0f; \
            int _w = 0; \
            for (; _w + 1 < n_act_w2; _w += 2) { _t0 += s_wred[_w][_c]; _t1 += s_wred[_w + 1][_c]; } \
            if (_w < n_act_w2) _t0 += s_wred[_w][_c]; \
            (dst_) = _t0 + _t1; \
        } while (0)

        #define STORE_X0(idx_, val_) do { \
            int _k = (idx_); \
            sm.k3.s_x0[_k] = ((val_) - s_dmean[_k]) * s_dinv[_k]; \
        } while (0)

        // ---- ZERO-BARRIER 1-SYNC RO_Fwd v2 (18-thr parallel Q, zero-div W0, deferred ws_M/ws_ro_primal!) ----
        if (warp_id == 0) {
            float smv;
            SUM_M2(8 + wlane, smv);
            s_M[8 + wlane] = smv * s_inv_dp;
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {s_M[8+m*4+0], s_M[8+m*4+1], s_M[8+m*4+2], s_M[8+m*4+3]};
                v4f vl = {s_al1[0*4+cc], s_al1[1*4+cc], s_al1[2*4+cc], s_al1[3*4+cc]};
                sm.k3.s_A1[wlane] = s_M[8 + wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            } else {
                int l = wlane - 12, m = l >> 2, cc = l & 3;
                v4f vm = {s_M[20+m*4+0], s_M[20+m*4+1], s_M[20+m*4+2], s_M[20+m*4+3]};
                v4f vl = {s_al2[0*4+cc], s_al2[1*4+cc], s_al2[2*4+cc], s_al2[3*4+cc]};
                sm.k3.s_A2[l] = s_M[20 + l] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int b = (wlane >= 5) ? 1 : 0, m = wlane - b * 5;
                v4f va = {sm.k3.s_A2[m*4+0], sm.k3.s_A2[m*4+1], sm.k3.s_A2[m*4+2], sm.k3.s_A2[m*4+3]};
                v4f vp = {s_pr2[0*2+b], s_pr2[1*2+b], s_pr2[2*2+b], s_pr2[3*2+b]};
                sm.k3.s_P2[wlane] = v4f_hsum(__musa_mul_f_bst4_vv(va, vp));
            }
            asm volatile("" ::: "memory");
            if (wlane < 18) {
                int b = (wlane >= 9) ? 1 : 0, r = wlane - b * 9;
                const float* pp = sm.k3.s_P2 + b * 5;
                float qv;
                if      (r == 0) qv = -pp[2]*INV_SQRT6_F + pp[4]*INV_SQRT2_F;
                else if (r == 4) qv = -pp[2]*INV_SQRT6_F - pp[4]*INV_SQRT2_F;
                else if (r == 8) qv =  2.0f*pp[2]*INV_SQRT6_F;
                else if (r == 1 || r == 3) qv = pp[0]*INV_SQRT2_F;
                else if (r == 2 || r == 6) qv = pp[3]*INV_SQRT2_F;
                else                       qv = pp[1]*INV_SQRT2_F;
                sm.k3.s_Q[wlane] = qv;
            }
            asm volatile("" ::: "memory");
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a = div3_u24(rem), d = rem - a * 3;
                int qo = b * 9 + d * 3;
                sm.k3.s_tv[wlane] = sm.k3.s_Q[qo]*sm.k3.s_A1[0*4+a] + sm.k3.s_Q[qo+1]*sm.k3.s_A1[1*4+a] + sm.k3.s_Q[qo+2]*sm.k3.s_A1[2*4+a];
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int pair = wlane >> 1, b = wlane & 1;
                int a1, a2; tri4_unpack(pair, a1, a2);
                float sc = (-INV_SQRT5_F) * ((a1 == a2) ? 1.0f : SQRT2_F);
                int to = b * 12 + a2 * 3;
                float v28 = (sm.k3.s_A1[0*4+a1]*sm.k3.s_tv[to] + sm.k3.s_A1[1*4+a1]*sm.k3.s_tv[to+1] + sm.k3.s_A1[2*4+a1]*sm.k3.s_tv[to+2]) * sc;
                STORE_X0(28 + wlane, v28);
            } else if (wlane < 28) {
                int to = (wlane - 20) * 3;
                float t0 = sm.k3.s_tv[to], t1 = sm.k3.s_tv[to+1], t2 = sm.k3.s_tv[to+2];
                STORE_X0(52 + (wlane - 20), t0*t0 + t1*t1 + t2*t2);
            }
        } else if (warp_id == 1) {
            if (wlane < 20) {
                float smv; SUM_M2(20 + wlane, smv);
                sm.k3.s_A2_w1[wlane] = smv * s_inv_dp;
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {sm.k3.s_A2_w1[m*4+0], sm.k3.s_A2_w1[m*4+1], sm.k3.s_A2_w1[m*4+2], sm.k3.s_A2_w1[m*4+3]};
                v4f vl = {s_al2[0*4+cc], s_al2[1*4+cc], s_al2[2*4+cc], s_al2[3*4+cc]};
                sm.k3.s_A2_w1[wlane] = sm.k3.s_A2_w1[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int b = (wlane >= 5) ? 1 : 0, m = wlane - b * 5;
                v4f va = {sm.k3.s_A2_w1[m*4+0], sm.k3.s_A2_w1[m*4+1], sm.k3.s_A2_w1[m*4+2], sm.k3.s_A2_w1[m*4+3]};
                v4f vp = {s_pr2[0*2+b], s_pr2[1*2+b], s_pr2[2*2+b], s_pr2[3*2+b]};
                sm.k3.s_P2_w1[wlane] = v4f_hsum(__musa_mul_f_bst4_vv(va, vp));
            } else if (wlane < 20) {
                int l = wlane - 10, a, b; tri4_unpack(l, a, b);
                float d2 = sm.k3.s_A2_w1[0*4+a]*sm.k3.s_A2_w1[0*4+b] + sm.k3.s_A2_w1[1*4+a]*sm.k3.s_A2_w1[1*4+b] + sm.k3.s_A2_w1[2*4+a]*sm.k3.s_A2_w1[2*4+b]
                         + sm.k3.s_A2_w1[3*4+a]*sm.k3.s_A2_w1[3*4+b] + sm.k3.s_A2_w1[4*4+a]*sm.k3.s_A2_w1[4*4+b];
                STORE_X0(18 + l, d2 * ((a == b) ? 1.0f : SQRT2_F));
            }
            asm volatile("" ::: "memory");
            if (wlane < 3) {
                int p_a = (wlane == 1) ? 5 : 0;
                int p_b = (wlane == 0) ? 0 : 5;
                c222_w_ptr(sm.k3.s_P2_w1 + p_a, sm.k3.s_P2_w1 + p_b, sm.k3.s_w + wlane * 5);
            }
            asm volatile("" ::: "memory");
            if (wlane < 4) {
                int wo = (wlane <= 1) ? 0 : 5;
                int po = (wlane == 0 || wlane == 2) ? 0 : 5;
                float sc = (wlane == 1 || wlane == 2) ? SQRT3_F : 1.0f;
                float v48 = (sm.k3.s_w[wo]*sm.k3.s_P2_w1[po] + sm.k3.s_w[wo+1]*sm.k3.s_P2_w1[po+1]
                           + sm.k3.s_w[wo+2]*sm.k3.s_P2_w1[po+2] + sm.k3.s_w[wo+3]*sm.k3.s_P2_w1[po+3]
                           + sm.k3.s_w[wo+4]*sm.k3.s_P2_w1[po+4]) * sc;
                STORE_X0(48 + wlane, v48);
            }
        } else if (warp_id == 2) {
            if (wlane < 8) {
                float smv; SUM_M2(wlane, smv);
                float mv = smv * s_inv_d0;
                s_M[wlane] = mv;
                STORE_X0(wlane, mv);
                STORE_X0(62 + wlane, s_T_atom[wlane]);
            } else if (wlane < 20) {
                int l = wlane - 8;
                float smv; SUM_M2(8 + l, smv);
                sm.k3.s_dA1[l] = smv * s_inv_dp;
            } else if (wlane == 20) {
                STORE_X0(60, s_div0);
                STORE_X0(61, s_divp);
                sm.k3.s_x0[70] = 0.0f;
                sm.k3.s_x0[71] = 0.0f;
            }
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {sm.k3.s_dA1[m*4+0], sm.k3.s_dA1[m*4+1], sm.k3.s_dA1[m*4+2], sm.k3.s_dA1[m*4+3]};
                v4f vl = {s_al1[0*4+cc], s_al1[1*4+cc], s_al1[2*4+cc], s_al1[3*4+cc]};
                sm.k3.s_dP1[wlane] = sm.k3.s_dA1[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int a, b; tri4_unpack(wlane, a, b);
                float d1 = sm.k3.s_dP1[0*4+a]*sm.k3.s_dP1[0*4+b] + sm.k3.s_dP1[1*4+a]*sm.k3.s_dP1[1*4+b] + sm.k3.s_dP1[2*4+a]*sm.k3.s_dP1[2*4+b];
                STORE_X0(8 + wlane, d1 * ((a == b) ? 1.0f : SQRT2_F));
            }
        } else {
            int o4 = tid - 96;
            if (o4 < 24)      reinterpret_cast<v4f*>(sm.k3.s_fb0)[o4]      = reinterpret_cast<const v4f*>(W + OFF_FB0)[o4];
            else if (o4 < 48) reinterpret_cast<v4f*>(sm.k3.s_fb1)[o4 - 24] = reinterpret_cast<const v4f*>(W + OFF_FB1)[o4 - 24];
            else if (o4 < 72) reinterpret_cast<v4f*>(sm.k3.s_fb2)[o4 - 48] = reinterpret_cast<const v4f*>(W + OFF_FB2)[o4 - 48];
            else if (o4 < 96) reinterpret_cast<v4f*>(sm.k3.s_fw3)[o4 - 72] = reinterpret_cast<const v4f*>(W + OFF_FW3)[o4 - 72];
        }
        #undef SUM_M2
        #undef STORE_X0
        __syncthreads();
        if (tid < 70) ws_x0[i * 70 + tid] = sm.k3.s_x0[tid];
        else if (tid < 110) ws_M[i * 40 + (tid - 70)] = s_M[tid - 70];
        else if (do_bwd1 && tid < 209) {
            int k = tid - 110;
            G_PTR(float) rp = p->ws_ro_primal + i * 448;
            float v = 0.0f;
            if      (k < 12) v = sm.k3.s_A1[k];
            else if (k < 32) v = sm.k3.s_A2[k - 12];
            else if (k < 42) v = sm.k3.s_P2[k - 32];
            else if (k < 60) v = sm.k3.s_Q[k - 42];
            else if (k < 75) v = sm.k3.s_w[k - 60];
            else             v = sm.k3.s_tv[k - 75];
            rp[k] = v;
        }

        // ---- K3_MLP: BF16 uint4 (384 thr = 96x4, 2x less L2 BW!) or FP32 fallback ----
        #if USE_BF16_MLP
        const float4* sx0_4 = reinterpret_cast<const float4*>(sm.k3.s_x0);
        const float4* shA_4 = reinterpret_cast<const float4*>(sm.k3.s_hA);
        const float4* shB_4 = reinterpret_cast<const float4*>(sm.k3.s_hB);
        G_PTR(const v4u) wt0_u4 = p->WT_bf16 + (OFF_WT0 >> 3);
        G_PTR(const v4u) wt1_u4 = p->WT_bf16 + (OFF_WT1 >> 3);
        G_PTR(const v4u) wt2_u4 = p->WT_bf16 + (OFF_WT2 >> 3);

        int c = tid >> 2;
        int g = tid & 3;
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, h0 = 0.0f, h1 = 0.0f, fw3_j = 0.0f;

        if (tid < 384) {
            float fb = (g == 0) ? W[OFF_FB0 + c] : 0.0f;
            float acc = mlp_dot_bf16_9(sx0_4, wt0_u4 + c * 9, g);
            if (g == 0) {
                float z0 = fb + acc;
                float s0 = sigmoidf(z0);
                ds0 = s0 * (1.0f + z0 * (1.0f - s0));
                h0 = z0 * s0;
                sm.k3.s_hA[c] = h0;
                ws_z0[i * 96 + c] = z0; ws_h0[i * 96 + c] = h0;
            }
        }
        __syncthreads();

        if (tid < 384) {
            float fb = (g == 0) ? W[OFF_FB1 + c] : 0.0f;
            float acc = mlp_dot_bf16_12(shA_4, wt1_u4 + c * 12, g);
            if (g == 0) {
                float z1 = fb + acc;
                float s1 = sigmoidf(z1);
                ds1 = s1 * (1.0f + z1 * (1.0f - s1));
                h1 = h0 + z1 * s1;
                sm.k3.s_hB[c] = h1;
                ws_z1[i * 96 + c] = z1; ws_h1[i * 96 + c] = h1;
            }
        }
        __syncthreads();

        if (tid < 384) {
            float fb = (g == 0) ? W[OFF_FB2 + c] : 0.0f;
            if (g == 0) fw3_j = W[OFF_FW3 + c];
            float acc = mlp_dot_bf16_12(shB_4, wt2_u4 + c * 12, g);
            if (g == 0) {
                float z2 = fb + acc;
                float s2 = sigmoidf(z2);
                ds2 = s2 * (1.0f + z2 * (1.0f - s2));
                float h2 = h1 + z2 * s2;
                ws_z2[i * 96 + c] = z2; ws_h2[i * 96 + c] = h2;
                sm.k3.s_red[c] = h2 * fw3_j;
                sm.k3.s_dzA[c] = fw3_j * ds2;
            }
        }
        __syncthreads();

        if (!do_bwd1) {
            if (tid < 32) {
                float e = sm.k3.s_red[tid] + sm.k3.s_red[tid + 32] + sm.k3.s_red[tid + 64];
                e += shfl_down_f(e, 16); e += shfl_down_f(e, 8); e += shfl_down_f(e, 4);
                e = swap4_reduce(e);
                if (tid == 0) ws_e_raw[i] = W[OFF_FB3] + e;
            }
            return;
        }

        G_PTR(const v4u) fw0_u4 = p->W_bf16 + (OFF_WBF0 >> 3);
        G_PTR(const v4u) fw1_u4 = p->W_bf16 + (OFF_WBF1 >> 3);
        G_PTR(const v4u) fw2_u4 = p->W_bf16 + (OFF_WBF2 >> 3);
        const float4* sdzA_4 = reinterpret_cast<const float4*>(sm.k3.s_dzA);
        const float4* sdzB_4 = reinterpret_cast<const float4*>(sm.k3.s_dzB);

        float dh1 = 0.0f;
        if (tid < 384) {
            float acc = mlp_dot_bf16_12(sdzA_4, fw2_u4 + c * 12, g);
            if (g == 0) { dh1 = fw3_j + acc; sm.k3.s_dzB[c] = dh1 * ds1; }
        }
        __syncthreads();

        if (tid < 384) {
            float acc = mlp_dot_bf16_12(sdzB_4, fw1_u4 + c * 12, g);
            if (g == 0) { sm.k3.s_dzA[c] = (dh1 + acc) * ds0; }
        }
        __syncthreads();

        if (tid < 280) {
            float inv_s = (g == 0) ? s_dinv[c] : 0.0f;
            float acc = mlp_dot_bf16_12(sdzA_4, fw0_u4 + c * 12, g);
            if (g == 0) sm.k3.s_ddesc[c] = acc * inv_s;
        } else if (tid >= 352 && tid < 384) {
            int l = tid - 352;
            float e = sm.k3.s_red[l] + sm.k3.s_red[l + 32] + sm.k3.s_red[l + 64];
            e += shfl_down_f(e, 16); e += shfl_down_f(e, 8); e += shfl_down_f(e, 4);
            e = swap4_reduce(e);
            if (l == 0) ws_e_raw[i] = W[OFF_FB3] + e;
        }
        __syncthreads();
        #else
        const int G_K3 = 4;
        int c = tid >> 2;
        int g = tid & 3;
        const float4* wt0_4 = reinterpret_cast<const float4*>(WT + OFF_WT0);
        const float4* wt1_4 = reinterpret_cast<const float4*>(WT + OFF_WT1);
        const float4* wt2_4 = reinterpret_cast<const float4*>(WT + OFF_WT2);
        G_PTR(const v4h) wt0_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT0 >> 2);
        G_PTR(const v4h) wt1_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT1 >> 2);
        G_PTR(const v4h) wt2_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT2 >> 2);
        const float4* sx0_4 = reinterpret_cast<const float4*>(sm.k3.s_x0);
        const float4* shA_4 = reinterpret_cast<const float4*>(sm.k3.s_hA);
        const float4* shB_4 = reinterpret_cast<const float4*>(sm.k3.s_hB);
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, h0 = 0.0f, h1 = 0.0f, fw3_j = 0.0f;

        if (tid < 384) {
            float fb = (g == 0) ? sm.k3.s_fb0[c] : 0.0f;
            float acc = (FHFF_MLP >= 1 ? mlp_dot_18_fhff<G_K3>(sx0_4, wt0_h4 + c * 18, g) : mlp_dot_18<G_K3>(sx0_4, wt0_4 + c * 18, g));
            if (g == 0) {
                float z0 = fb + acc, s0 = sigmoidf(z0), om0 = 1.0f - s0;
                ds0 = s0 * (1.0f + z0 * om0);
                h0 = z0 * s0;
                sm.k3.s_hA[c] = h0;
                ws_h0[i * 96 + c] = h0; v2f vz0 = {ds0, s0 * om0 * (2.0f + z0 * (1.0f - 2.0f * s0))}; reinterpret_cast<G_PTR(v2f)>(ws_z0 + i * 192)[c] = vz0;
            }
        }
        __syncthreads();


        if (tid < 384) {
            float fb = (g == 0) ? sm.k3.s_fb1[c] : 0.0f;
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K3>(shA_4, wt1_h4 + c * 24, g) : mlp_dot_24<G_K3>(shA_4, wt1_4 + c * 24, g));
            if (g == 0) {
                float z1 = fb + acc, s1 = sigmoidf(z1), om1 = 1.0f - s1;
                ds1 = s1 * (1.0f + z1 * om1);
                h1 = h0 + z1 * s1;
                sm.k3.s_hB[c] = h1;
                ws_h1[i * 96 + c] = h1; v2f vz1 = {ds1, s1 * om1 * (2.0f + z1 * (1.0f - 2.0f * s1))}; reinterpret_cast<G_PTR(v2f)>(ws_z1 + i * 192)[c] = vz1;
            }
        }
        __syncthreads();


        if (tid < 384) {
            float fb = (g == 0) ? sm.k3.s_fb2[c] : 0.0f;
            if (g == 0) fw3_j = sm.k3.s_fw3[c];
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K3>(shB_4, wt2_h4 + c * 24, g) : mlp_dot_24<G_K3>(shB_4, wt2_4 + c * 24, g));
            if (g == 0) {
                float z2 = fb + acc, s2 = sigmoidf(z2), om2 = 1.0f - s2;
                ds2 = s2 * (1.0f + z2 * om2);
                float h2 = h1 + z2 * s2;
                sm.k3.s_hA[c]  = h2;
                sm.k3.s_red[c] = h2 * fw3_j;
                float dz2_v = fw3_j * ds2;
                sm.k3.s_dzA[c] = dz2_v;
                sm.k3.s_dsA[c] = dz2_v;
                ws_h2[i * 96 + c] = h2; v2f vz2 = {ds2, s2 * om2 * (2.0f + z2 * (1.0f - 2.0f * s2))}; reinterpret_cast<G_PTR(v2f)>(ws_z2 + i * 192)[c] = vz2;
            }
        }
        __syncthreads();


        if (!do_bwd1) {
            if (tid < 32) {
                float e = sm.k3.s_red[tid] + sm.k3.s_red[tid + 32] + sm.k3.s_red[tid + 64];
                e += shfl_down_f(e, 16); e += shfl_down_f(e, 8); e += shfl_down_f(e, 4);
                e = swap4_reduce(e);
                if (tid == 0) ws_e_raw[i] = W[OFF_FB3] + e;
            }
            return;
        }

        const float4* fw0_4 = reinterpret_cast<const float4*>(W + OFF_FW0);
        const float4* fw1_4 = reinterpret_cast<const float4*>(W + OFF_FW1);
        const float4* fw2_4 = reinterpret_cast<const float4*>(W + OFF_FW2);
        G_PTR(const v4h) fw0_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF0 >> 2);
        G_PTR(const v4h) fw1_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF1 >> 2);
        G_PTR(const v4h) fw2_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF2 >> 2);
        const float4* sdzA_4 = reinterpret_cast<const float4*>(sm.k3.s_dzA);
        const float4* sdzB_4 = reinterpret_cast<const float4*>(sm.k3.s_dzB);
        float dh1 = 0.0f;
        if (tid < 384) {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K3>(sdzA_4, fw2_h4 + c * 24, g) : mlp_dot_24<G_K3>(sdzA_4, fw2_4 + c * 24, g));
            if (g == 0) {
                dh1 = fw3_j + acc;
                sm.k3.s_dzB[c]  = dh1 * ds1;
                sm.k3.s_d2sA[c] = dh1;
            }
        }
        __syncthreads();
        if (tid < 384) {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K3>(sdzB_4, fw1_h4 + c * 24, g) : mlp_dot_24<G_K3>(sdzB_4, fw1_4 + c * 24, g));
            if (g == 0) {
                float dh0 = dh1 + acc;
                sm.k3.s_dzA[c]  = dh0 * ds0;
                sm.k3.s_d2sB[c] = dh0;
            }
        }
        __syncthreads();
        if (tid < 280) {
            float inv_s = (g == 0) ? s_dinv[c] : 0.0f;
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K3>(sdzA_4, fw0_h4 + c * 24, g) : mlp_dot_24<G_K3>(sdzA_4, fw0_4 + c * 24, g));
            if (g == 0) sm.k3.s_ddesc[c] = acc * inv_s;
        } else if (tid >= NTHR - 32) {
            int l = tid - (NTHR - 32);
            float e = sm.k3.s_red[l] + sm.k3.s_red[l + 32] + sm.k3.s_red[l + 64];
            e += shfl_down_f(e, 16); e += shfl_down_f(e, 8); e += shfl_down_f(e, 4);
            e = swap4_reduce(e);
            if (l == 0) ws_e_raw[i] = W[OFF_FB3] + e;
        }
        __syncthreads();
        #endif

        // ---- FUSED ZERO-BARRIER RO_Bwd1 Stage 1+2: 3 Independent Warps (Deletes 1 full-block sync!) ----
        if (warp_id == 0) {
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a2 = div3_u24(rem), d = rem - a2 * 3;
                const float* dd = sm.k3.s_ddesc + 28 + b;
                const float* a1r = sm.k3.s_A1 + d * 4;
                float c0 = (a2 == 0) ? (dd[0*2]*(-INV_SQRT5_F)) : (dd[a2*2]*(-INV_SQRT5_F*SQRT2_F));
                float c1 = (a2 < 1) ? 0.0f : ((a2 == 1) ? (dd[4*2]*(-INV_SQRT5_F)) : (dd[(3+a2)*2]*(-INV_SQRT5_F*SQRT2_F)));
                float c2 = (a2 < 2) ? 0.0f : ((a2 == 2) ? (dd[7*2]*(-INV_SQRT5_F)) : (dd[8*2]*(-INV_SQRT5_F*SQRT2_F)));
                float c3 = (a2 == 3) ? (dd[9*2]*(-INV_SQRT5_F)) : 0.0f;
                v4f vc = {c0, c1, c2, c3};
                v4f va = {a1r[0], a1r[1], a1r[2], a1r[3]};
                float dtv_v = 2.0f * sm.k3.s_ddesc[52 + b * 4 + a2] * sm.k3.s_tv[wlane]
                            + v4f_hsum(__musa_mul_f_bst4_vv(vc, va));
                sm.k3.s_dtv[wlane] = dtv_v;
                p->ws_ro_primal[i * 448 + 356 + wlane] = dtv_v;
            }
            if (wlane < 16) {
                int a = wlane >> 2, b = wlane & 3;
                float sc = (a == b) ? 2.0f : SQRT2_F;
                sm.k3.s_G1a[wlane] = sc * sm.k3.s_ddesc[8 + tri4_pack(a, b)];
            } else if (wlane < 28) {
                int l = wlane - 16, d = l >> 2, a1 = l & 3;
                float v = 0.0f;
                for (int a2 = a1; a2 < 4; ++a2) {
                    int pair = tri4_pack(a1, a2);
                    float sc = (-INV_SQRT5_F) * ((a1 == a2) ? 1.0f : SQRT2_F);
                    v += (sm.k3.s_ddesc[28 + pair * 2 + 0] * sc) * sm.k3.s_tv[0 * 12 + a2 * 3 + d]
                       + (sm.k3.s_ddesc[28 + pair * 2 + 1] * sc) * sm.k3.s_tv[1 * 12 + a2 * 3 + d];
                }
                sm.k3.s_dP1[l] = v;
            }
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                float s = sm.k3.s_dP1[wlane];
                v4f va = {sm.k3.s_A1[m*4+0], sm.k3.s_A1[m*4+1], sm.k3.s_A1[m*4+2], sm.k3.s_A1[m*4+3]};
                v4f vg = {sm.k3.s_G1a[0*4+cc], sm.k3.s_G1a[1*4+cc], sm.k3.s_G1a[2*4+cc], sm.k3.s_G1a[3*4+cc]};
                s += v4f_hsum(__musa_mul_f_bst4_vv(va, vg));
                s += sm.k3.s_Q[0*9+0*3+m]*sm.k3.s_dtv[0*12+cc*3+0] + sm.k3.s_Q[1*9+0*3+m]*sm.k3.s_dtv[1*12+cc*3+0]
                   + sm.k3.s_Q[0*9+1*3+m]*sm.k3.s_dtv[0*12+cc*3+1] + sm.k3.s_Q[1*9+1*3+m]*sm.k3.s_dtv[1*12+cc*3+1]
                   + sm.k3.s_Q[0*9+2*3+m]*sm.k3.s_dtv[0*12+cc*3+2] + sm.k3.s_Q[1*9+2*3+m]*sm.k3.s_dtv[1*12+cc*3+2];
                sm.k3.s_dA1[wlane] = s;
                p->ws_ro_primal[i * 448 + 390 + wlane] = s;
            }
            asm volatile("" ::: "memory");
            float r = 0.0f;
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vd = {sm.k3.s_dA1[m*4+0], sm.k3.s_dA1[m*4+1], sm.k3.s_dA1[m*4+2], sm.k3.s_dA1[m*4+3]};
                v4f vl = {s_al1[cc*4+0], s_al1[cc*4+1], s_al1[cc*4+2], s_al1[cc*4+3]};
                float dm = sm.k3.s_dA1[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vd, vl));
                float tmv = dm * s_inv_dp;
                s_tM[8 + wlane] = tmv;
                p->ws_dS_dot[i * 40 + 8 + wlane] = tmv;
                r = dm * s_M[8 + wlane];
            }
            r += shfl_down_f(r, 16); r += shfl_down_f(r, 8); r += shfl_down_f(r, 4); r = swap4_reduce(r);
            if (wlane == 0) s_rp1 = r;
        } else if (warp_id == 1) {
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a2 = div3_u24(rem), d = rem - a2 * 3;
                const float* dd = sm.k3.s_ddesc + 28 + b;
                const float* a1r = sm.k3.s_A1 + d * 4;
                float c0 = (a2 == 0) ? (dd[0*2]*(-INV_SQRT5_F)) : (dd[a2*2]*(-INV_SQRT5_F*SQRT2_F));
                float c1 = (a2 < 1) ? 0.0f : ((a2 == 1) ? (dd[4*2]*(-INV_SQRT5_F)) : (dd[(3+a2)*2]*(-INV_SQRT5_F*SQRT2_F)));
                float c2 = (a2 < 2) ? 0.0f : ((a2 == 2) ? (dd[7*2]*(-INV_SQRT5_F)) : (dd[8*2]*(-INV_SQRT5_F*SQRT2_F)));
                float c3 = (a2 == 3) ? (dd[9*2]*(-INV_SQRT5_F)) : 0.0f;
                v4f vc = {c0, c1, c2, c3};
                v4f va = {a1r[0], a1r[1], a1r[2], a1r[3]};
                sm.k3.s_dtv_w1[wlane] = 2.0f * sm.k3.s_ddesc[52 + b * 4 + a2] * sm.k3.s_tv[wlane]
                                      + v4f_hsum(__musa_mul_f_bst4_vv(vc, va));
            }
            asm volatile("" ::: "memory");
            if (wlane < 18) {
                int b = (wlane >= 9) ? 1 : 0, rem = wlane - b * 9;
                int d = div3_u24(rem), cl = rem - d * 3;
                v4f vt = {sm.k3.s_dtv_w1[b*12+0*3+d], sm.k3.s_dtv_w1[b*12+1*3+d], sm.k3.s_dtv_w1[b*12+2*3+d], sm.k3.s_dtv_w1[b*12+3*3+d]};
                v4f va = {sm.k3.s_A1[cl*4+0], sm.k3.s_A1[cl*4+1], sm.k3.s_A1[cl*4+2], sm.k3.s_A1[cl*4+3]};
                sm.k3.s_dQ[wlane] = v4f_hsum(__musa_mul_f_bst4_vv(vt, va));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int j2 = (wlane >= 5) ? 1 : 0, m = wlane - j2 * 5;
                float dp = stf_adj_comp(sm.k3.s_dQ + j2 * 9, m);
                float c0 = (j2 == 0) ? (3.0f * sm.k3.s_ddesc[48]) : (SQRT3_F * sm.k3.s_ddesc[49]);
                float c1 = (j2 == 0) ? (2.0f * SQRT3_F * sm.k3.s_ddesc[49]) : (2.0f * SQRT3_F * sm.k3.s_ddesc[50]);
                float c2 = (j2 == 0) ? (SQRT3_F * sm.k3.s_ddesc[50]) : (3.0f * sm.k3.s_ddesc[51]);
                float dp_v = dp + c0 * sm.k3.s_w[m] + c1 * sm.k3.s_w[10 + m] + c2 * sm.k3.s_w[5 + m];
                sm.k3.s_dp[wlane] = dp_v;
                p->ws_ro_primal[i * 448 + 380 + wlane] = dp_v;
            } else if (wlane >= 16) {
                int l = wlane - 16, a = l >> 2, b = l & 3;
                float sc = (a == b) ? 2.0f : SQRT2_F;
                sm.k3.s_G2a[l] = sc * sm.k3.s_ddesc[18 + tri4_pack(a, b)];
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f va = {sm.k3.s_A2[m*4+0], sm.k3.s_A2[m*4+1], sm.k3.s_A2[m*4+2], sm.k3.s_A2[m*4+3]};
                v4f vg = {sm.k3.s_G2a[0*4+cc], sm.k3.s_G2a[1*4+cc], sm.k3.s_G2a[2*4+cc], sm.k3.s_G2a[3*4+cc]};
                float s = v4f_hsum(__musa_mul_f_bst4_vv(va, vg))
                        + sm.k3.s_dp[m] * s_pr2[cc * 2 + 0] + sm.k3.s_dp[5 + m] * s_pr2[cc * 2 + 1];
                sm.k3.s_dA2[wlane] = s;
                p->ws_ro_primal[i * 448 + 402 + wlane] = s;
            }
            asm volatile("" ::: "memory");
            float r = 0.0f;
            if (wlane < 20) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vd = {sm.k3.s_dA2[m*4+0], sm.k3.s_dA2[m*4+1], sm.k3.s_dA2[m*4+2], sm.k3.s_dA2[m*4+3]};
                v4f vl = {s_al2[cc*4+0], s_al2[cc*4+1], s_al2[cc*4+2], s_al2[cc*4+3]};
                float dm = sm.k3.s_dA2[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vd, vl));
                float tmv = dm * s_inv_dp;
                s_tM[20 + wlane] = tmv;
                p->ws_dS_dot[i * 40 + 20 + wlane] = tmv;
                r = dm * s_M[20 + wlane];
            }
            r += shfl_down_f(r, 16); r += shfl_down_f(r, 8); r += shfl_down_f(r, 4); r = swap4_reduce(r);
            if (wlane == 0) s_rp2 = r;
        } else if (warp_id == 2) {
            float r = 0.0f;
            if (wlane < 8) {
                float dm = sm.k3.s_ddesc[wlane];
                float tmv = dm * s_inv_d0;
                s_tM[wlane] = tmv;
                p->ws_dS_dot[i * 40 + wlane] = tmv;
                r = dm * s_M[wlane];
            } else if (wlane == 8) {
                s_ddesc61 = sm.k3.s_ddesc[61];
            }
            r = swap8_reduce(r);
            if (wlane == 0) s_d0b = (sm.k3.s_ddesc[60] - r * s_inv_d0) * (0.5f * s_inv_d0);
        } else if (warp_id == 3) {
            if (wlane < 24) reinterpret_cast<G_PTR(v4f)>(p->ws_dz2_dot + i * 96)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_dsA)[wlane];
        } else if (warp_id == 4) {
            if (wlane < 24) reinterpret_cast<G_PTR(v4f)>(p->ws_dz1_dot + i * 96)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_dzB)[wlane];
        } else if (warp_id == 5) {
            if (wlane < 24) reinterpret_cast<G_PTR(v4f)>(p->ws_dz0_dot + i * 96)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_dzA)[wlane];
        } else if (warp_id == 6) {
            if (wlane < 24) reinterpret_cast<G_PTR(v4f)>(p->ws_ro_primal + i * 448 + 104)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_d2sA)[wlane];
        } else if (warp_id == 7) {
            if (wlane < 24) reinterpret_cast<G_PTR(v4f)>(p->ws_ro_primal + i * 448 + 200)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_d2sB)[wlane];
        } else if (warp_id == 8) {
            if (wlane < 15) reinterpret_cast<G_PTR(v4f)>(p->ws_ro_primal + i * 448 + 296)[wlane] = reinterpret_cast<const v4f*>(sm.k3.s_ddesc)[wlane];
        }
        __syncthreads();
    }

    // ==================== PHASE 3: INLINE K4 (Unified F_STRIPES_N Striped ws_F -> Zero Contention & <=76 regs!) ====================
    {
        int deg_i = row_end - row_start;
        if constexpr (OVL_K1 == 0) {
            if (deg_i > NE2) {
                __musa_membar_gl();
                __syncthreads();
            }
        }
        int e_tid = tid >> 2;
        int c     = tid & 3;
        float d0b  = s_d0b;
        float dpb  = (s_ddesc61 - (s_rp1 + s_rp2) * s_inv_dp) * (0.5f * s_inv_dp);
        int f_striped = (do_bwd1 == 2 && N_cur > 64 && N_cur <= 128) ? 1 : 0;
        float* ws_F_dst = f_striped ? (ws_F + (i & (F_STRIPES_N - 1)) * (N_cur * 3)) : ws_F;
        int use_k4_smem = (K4_SMEM8 && !f_striped && N_cur <= 8 && deg_i <= NE4) ? 1 : 0;
        if constexpr (K4_SMEM8) {
            if (use_k4_smem && c == 0 && e_tid < deg_i) sm.k4.s_esrc[e_tid] = -1;
        }

        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        #pragma clang loop unroll(disable)
        for (int e_loc = row_start + e_tid; e_loc < row_end; e_loc += NE4) {
            int e_glb = edge_off + e_loc;
            int src = edge_src[e_glb];
            if (src == i) continue;

            v4f g0 = edge_g0[e_glb];
            v4f g1 = edge_g1[e_glb];
            float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w;
            float chi = g1.x, dchi = g1.y;

            int loc_off = e_loc - row_start;
            float phic, phidr0, phidr4;
            if constexpr (OVL_K1 >= 1) {
                phic   = s_phi[loc_off][c];
                phidr0 = s_phidr[loc_off][c];
                phidr4 = s_phidr[loc_off][4 + c];
            } else {
                phic   = (loc_off < NE2) ? s_phi[loc_off][c]       : ws_phi[e_loc * 8 + c];
                phidr0 = (loc_off < NE2) ? s_phidr[loc_off][c]     : ws_phi_dr[e_loc * 8 + c];
                phidr4 = (loc_off < NE2) ? s_phidr[loc_off][4 + c] : ws_phi_dr[e_loc * 8 + 4 + c];
            }

            float r2  = ux * ux + uy * uy + uz * uz;
            float b20 = SQRT3_F * ux * uy;
            float b21 = SQRT3_F * uy * uz;
            float b22 = 0.5f * (3.0f * uz * uz - r2);
            float b23 = SQRT3_F * ux * uz;
            float b24 = 0.5f * SQRT3_F * (ux * ux - uy * uy);

            float tmx = s_tM[8 + c], tmy = s_tM[12 + c], tmz = s_tM[16 + c];
            float tmb0 = s_tM[20 + c], tmb1 = s_tM[24 + c], tmb2 = s_tM[28 + c], tmb3 = s_tM[32 + c], tmb4 = s_tM[36 + c];
            float c_ang = tmx * ux + tmy * uy + tmz * uz
                        + tmb0 * b20 + tmb1 * b21 + tmb2 * b22 + tmb3 * b23 + tmb4 * b24;
            float g_rad_c = s_tM[c] * phidr0 + s_tM[4 + c] * phidr4 + (dchi * phic + chi * phidr0) * c_ang;
            if (c == 0) {
                float chi2 = chi * chi;
                g_rad_c += (2.0f * chi * dchi) * d0b + (4.0f * chi2 * chi * dchi) * dpb;
            }

            float cp = chi * phic;
            float ax_c = cp * (tmx + SQRT3_F * uy * tmb0 - ux * tmb2 + SQRT3_F * uz * tmb3 + SQRT3_F * ux * tmb4);
            float ay_c = cp * (tmy + SQRT3_F * ux * tmb0 + SQRT3_F * uz * tmb1 - uy * tmb2 - SQRT3_F * uy * tmb4);
            float az_c = cp * (tmz + SQRT3_F * uy * tmb1 + 2.0f * uz * tmb2 + SQRT3_F * ux * tmb3);

            float a_dot_u_c = ax_c * ux + ay_c * uy + az_c * uz;
            float gx_c = g_rad_c * ux + (ax_c - a_dot_u_c * ux) * inv_r;
            float gy_c = g_rad_c * uy + (ay_c - a_dot_u_c * uy) * inv_r;
            float gz_c = g_rad_c * uz + (az_c - a_dot_u_c * uz) * inv_r;

            fx += gx_c; fy += gy_c; fz += gz_c;
            float gx = swap4_reduce(gx_c);
            float gy = swap4_reduce(gy_c);
            float gz = swap4_reduce(gz_c);
            if (c == 0) {
                if constexpr (K4_SMEM8) {
                    if (use_k4_smem) {
                        sm.k4.s_efx[e_tid] = -gx;
                        sm.k4.s_efy[e_tid] = -gy;
                        sm.k4.s_efz[e_tid] = -gz;
                        sm.k4.s_esrc[e_tid] = src;
                    } else {
                        atomicAdd_g(&ws_F_dst[src * 3 + 0], -gx);
                        atomicAdd_g(&ws_F_dst[src * 3 + 1], -gy);
                        atomicAdd_g(&ws_F_dst[src * 3 + 2], -gz);
                    }
                } else {
                    atomicAdd_g(&ws_F_dst[src * 3 + 0], -gx);
                    atomicAdd_g(&ws_F_dst[src * 3 + 1], -gy);
                    atomicAdd_g(&ws_F_dst[src * 3 + 2], -gz);
                }
            }
        }

        int n_act_w4 = (deg_i + 7) >> 3;
        if (n_act_w4 > NWARPS) n_act_w4 = NWARPS;
        if (warp_id < n_act_w4) {
            fx += shfl_down_f(fx, 16); fx += shfl_down_f(fx, 8); fx += shfl_down_f(fx, 4); fx = swap4_reduce(fx);
            fy += shfl_down_f(fy, 16); fy += shfl_down_f(fy, 8); fy += shfl_down_f(fy, 4); fy = swap4_reduce(fy);
            fz += shfl_down_f(fz, 16); fz += shfl_down_f(fz, 8); fz += shfl_down_f(fz, 4); fz = swap4_reduce(fz);
            if (wlane == 0) {
                sm.k4.s_wfx[warp_id] = fx;
                sm.k4.s_wfy[warp_id] = fy;
                sm.k4.s_wfz[warp_id] = fz;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float v = (wlane < n_act_w4) ? sm.k4.s_wfx[wlane] : 0.0f;
            v += shfl_down_f(v, 16); v += shfl_down_f(v, 8); v += shfl_down_f(v, 4); v = swap4_reduce(v);
            if (wlane == 0) atomicAdd_g(&ws_F_dst[i * 3 + 0], v);
        } else if (warp_id == 1) {
            float v = (wlane < n_act_w4) ? sm.k4.s_wfy[wlane] : 0.0f;
            v += shfl_down_f(v, 16); v += shfl_down_f(v, 8); v += shfl_down_f(v, 4); v = swap4_reduce(v);
            if (wlane == 0) atomicAdd_g(&ws_F_dst[i * 3 + 1], v);
        } else if (warp_id == 2) {
            float v = (wlane < n_act_w4) ? sm.k4.s_wfz[wlane] : 0.0f;
            v += shfl_down_f(v, 16); v += shfl_down_f(v, 8); v += shfl_down_f(v, 4); v = swap4_reduce(v);
            if (wlane == 0) atomicAdd_g(&ws_F_dst[i * 3 + 2], v);
        } else if constexpr (K4_SMEM8) {
            if (use_k4_smem) {
                int a = warp_id - 3;
                if (a < N_cur) {
                    float ax = 0.0f, ay = 0.0f, az = 0.0f;
                    for (int e = wlane; e < deg_i; e += 32) {
                        if (sm.k4.s_esrc[e] == a) {
                            ax += sm.k4.s_efx[e]; ay += sm.k4.s_efy[e]; az += sm.k4.s_efz[e];
                        }
                    }
                    ax += shfl_down_f(ax, 16); ax += shfl_down_f(ax, 8); ax += shfl_down_f(ax, 4); ax = swap4_reduce(ax);
                    ay += shfl_down_f(ay, 16); ay += shfl_down_f(ay, 8); ay += shfl_down_f(ay, 4); ay = swap4_reduce(ay);
                    az += shfl_down_f(az, 16); az += shfl_down_f(az, 8); az += shfl_down_f(az, 4); az = swap4_reduce(az);
                    if (wlane == 0) {
                        if (ax != 0.0f) atomicAdd_g(&ws_F_dst[a * 3 + 0], ax);
                        if (ay != 0.0f) atomicAdd_g(&ws_F_dst[a * 3 + 1], ay);
                        if (az != 0.0f) atomicAdd_g(&ws_F_dst[a * 3 + 2], az);
                    }
                }
            }
        }
    }
    #undef pf_gamma
    #undef pf_beta
    #undef desc_mean
    #undef desc_inv_std
    #undef atom_row_ptr
    #undef atom_deg
    #undef atom_type_local
    #undef atom_div0
    #undef atom_inv_div0
    #undef atom_divp
    #undef atom_inv_divp
    #undef edge_src
    #undef edge_g0
    #undef edge_g1
    #undef ws_rbf
    #undef ws_drbf
    #undef ws_go
    #undef ws_dgo
    #undef ws_phi
    #undef ws_phi_dr
    #undef ws_M
    #undef ws_x0
    #undef ws_z0
    #undef ws_h0
    #undef ws_z1
    #undef ws_h1
    #undef ws_z2
    #undef ws_h2
    #undef ws_e_raw
}

extern "C" __global__ void k234_edge_node_force(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p, int atom_off, int edge_off, int K, int do_bwd1, int step_off
) {
    k234_edge_node_force_impl<24, 0>(W, WT, ws_F, p, atom_off, edge_off, K, do_bwd1, step_off);
}

extern "C" __global__ void k234_edge_node_force_384(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p, int atom_off, int edge_off, int K, int do_bwd1, int step_off
) {
    k234_edge_node_force_impl<12, 0>(W, WT, ws_F, p, atom_off, edge_off, K, do_bwd1, step_off);
}

extern "C" __global__ void k234_edge_node_force_384_ovl(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p, int atom_off, int edge_off, int K, int do_bwd1, int step_off
) {
    k234_edge_node_force_impl<12, 1, 1, 0, 0>(W, WT, ws_F, p, atom_off, edge_off, K, do_bwd1, step_off);
}

extern "C" __global__ void k234_edge_node_force_768_ovl(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p, int atom_off, int edge_off, int K, int do_bwd1, int step_off
) {
    k234_edge_node_force_impl<24, 1, 0, 0, 1>(W, WT, ws_F, p, atom_off, edge_off, K, do_bwd1, step_off);
}

extern "C" __global__ void k234_edge_node_force_768_1p(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ ws_F,
    const K234Ptrs* __restrict__ p, int atom_off, int edge_off, int K, int do_bwd1, int step_off
) {
    k234_edge_node_force_impl<24, 0, 0, 1, 0>(W, WT, ws_F, p, atom_off, edge_off, K, do_bwd1, step_off);
}
extern "C" __global__ void k234_384_fhff(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<12, 0, 0, 0, 0, 1>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ void k234_384_ovl_fhff(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<12, 1, 1, 0, 0, 1>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ void k234_768_ovl_fhff(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<24, 1, 1, 0, 1, 1>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k234_384_g06_tiny_fp32(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<12, 2, 1, 0, 0, 0>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k234_384_g06_tiny_fhff(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<12, 2, 1, 0, 0, 1>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ void k234_768_ovl_k40_fp32(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<24, 1, 1, 0, 1, 0>(W, WT, F, p, ao, eo, K, db, so);
}
extern "C" __global__ void k234_768_1p_fhff(const float* W, const float* WT, float* F, const K234Ptrs* p, int ao, int eo, int K, int db, int so) {
    k234_edge_node_force_impl<24, 0, 0, 1, 0, 1>(W, WT, F, p, ao, eo, K, db, so);
}


// ============================================================================
// K4b: Kept intact for eval_frames!
// ============================================================================
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k4b_loss_residuals(
    const float* __restrict__ ws_e_raw,
    const float* __restrict__ ws_F,
    const float* __restrict__ atom_f_target,
    double e_target_adj,
    double e_grad_scale,
    double f_grad_scale,
    double pref_e_norm,
    double pref_f_norm,
    float* __restrict__ ws_alpha,
    float* __restrict__ ws_v,
    float* __restrict__ ws_metrics,
    int atom_off,
    int N,
    int accum_metrics
) {
    __shared__ float  s_fsq[128];
    __shared__ double s_eraw[32];
    int tid = TID_X;

    float fgs = (float)f_grad_scale;
    float fsq = 0.0f;
    int n3 = N * 3;
    const float* ft = atom_f_target + atom_off * 3;
    for (int k = tid; k < n3; k += 128) {
        float df = ws_F[k] - ft[k];
        ws_v[k] = fgs * df;
        fsq += df * df;
    }
    s_fsq[tid] = fsq;
    if (tid < 32) {
        double es = 0.0;
        for (int i = tid; i < N; i += 32) es += (double)ws_e_raw[i];
        s_eraw[tid] = es;
    }
    __syncthreads();

    if (tid < 32) s_fsq[tid] += s_fsq[tid + 32] + s_fsq[tid + 64] + s_fsq[tid + 96];
    __syncthreads();
    if (tid < 16) { s_fsq[tid] += s_fsq[tid + 16]; s_eraw[tid] += s_eraw[tid + 16]; }
    __syncthreads();
    if (tid < 8)  { s_fsq[tid] += s_fsq[tid + 8];  s_eraw[tid] += s_eraw[tid + 8];  }
    __syncthreads();
    if (tid < 4)  { s_fsq[tid] += s_fsq[tid + 4];  s_eraw[tid] += s_eraw[tid + 4];  }
    __syncthreads();

    if (tid == 0) {
        double e_raw   = (s_eraw[0] + s_eraw[1]) + (s_eraw[2] + s_eraw[3]);
        double fsq_tot = (double)((s_fsq[0] + s_fsq[1]) + (s_fsq[2] + s_fsq[3]));
        double de = e_raw - e_target_adj;
        ws_alpha[0] = (float)(e_grad_scale * de);
        double e_mse_pa = (de * de) / (double)(N * N);
        double f_mse = fsq_tot / (double)(3 * N);
        double loss_contrib = pref_e_norm * (de * de) + pref_f_norm * fsq_tot;
        if (accum_metrics) {
            ws_metrics[0] += (float)e_mse_pa; ws_metrics[1] += (float)f_mse;
            ws_metrics[2] += (float)loss_contrib; ws_metrics[3] = (float)e_raw;
        } else {
            ws_metrics[0] = (float)e_mse_pa; ws_metrics[1] = (float)f_mse;
            ws_metrics[2] = (float)loss_contrib; ws_metrics[3] = (float)e_raw;
        }
    }
}

// ============================================================================
// K56 SUPER-FUSED v11: Templated NWARPS (24=768 thr, 12=384 thr, 6=192 thr!)
// ============================================================================
template<int NWARPS, int ONE_PASS_K5 = 0, int FHFF_MLP = 0>
static __device__ __forceinline__ void k56_jvp_node_dual_vjp_impl(
    const float* __restrict__ W,
    const float* __restrict__ WT,
    float* __restrict__ G,
    const K56Ptrs* __restrict__ p,
    float  f_grad_scale,
    int atom_off,
    int edge_off,
    int N,
    int max_N,
    int accum_metrics,
    float eta_hi,
    float eta_lo,
    float e_grad_scale,
    int step_off
) {
    const int NTHR  = NWARPS * 32;
    const int NE5   = NTHR / 4;
    const int G_MLP = NTHR / 96;
    const int G_SH  = (G_MLP == 8) ? 3 : ((G_MLP == 4) ? 2 : 1);

    int i = BID_X;
    int tid = TID_X;
    int sidx = 0;
    int f_striped = (step_off >= 0 || accum_metrics == 2) ? 1 : 0;
    if (accum_metrics == 2) accum_metrics = 0;
    if (step_off >= 0) {
        sidx = p->g_state[0] + step_off;
        int n_tot = p->g_state[1];
        const PersStep __attribute__((address_space(1)))* st = p->steps_g + sidx;
        N = st->N;
        if (i == max_N) {
            if (p->ws_pfw_snap != nullptr && p->K <= 4) {
                G_PTR(v4f) sn4 = reinterpret_cast<G_PTR(v4f)>(p->ws_pfw_snap);
                if (tid < 384) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W0)[tid];
                if constexpr (NTHR >= 768) {
                    if (tid >= 384 && tid < 576) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W1)[tid - 384];
                    else if (tid >= 576 && tid < 584) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_T)[tid - 576];
                } else {
                    if (tid < 192) sn4[384 + tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W1)[tid];
                    else if (tid < 200) sn4[576 + (tid - 192)] = reinterpret_cast<const v4f*>(W + OFF_T)[tid - 192];
                }
            }
            if (sidx != n_tot - 1) return;
            atom_off = st->atom_off;
            accum_metrics = 0;
        } else if (i >= N) {
            return;
        } else {
            atom_off     = st->atom_off;
            edge_off     = st->edge_off;
            eta_hi       = st->eta_hi;
            eta_lo       = st->eta_lo;
            e_grad_scale = st->e_grad_scale;
            f_grad_scale = st->f_grad_scale;
        }
    }
    #define desc_inv_std    (p->desc_inv_std)
    #define atom_row_ptr    (p->atom_row_ptr)
    #define atom_deg        (p->atom_deg)
    #define atom_type_local (p->atom_type_local)
    #define atom_inv_div0   (p->atom_inv_div0)
    #define atom_inv_divp   (p->atom_inv_divp)
    #define edge_src        (p->edge_src)
    #define edge_g0         (p->edge_g0)
    #define edge_g1         (p->edge_g1)
    #define ws_phi          (p->ws_phi)
    #define ws_phi_dr       (p->ws_phi_dr)
    #define ws_M            (p->ws_M)
    #define ws_e_raw        (p->ws_e_raw)
    #define ws_F            (p->ws_F)
    #define atom_f_target   (p->atom_f_target)
    #define ws_z0           (p->ws_z0)
    #define ws_z1           (p->ws_z1)
    #define ws_z2           (p->ws_z2)
    #define ws_v            (p->ws_v)
    #define ws_metrics      (p->ws_metrics)
    #define ws_x0_dot       (p->ws_x0_dot)
    #define ws_h0_dot       (p->ws_h0_dot)
    #define ws_h1_dot       (p->ws_h1_dot)
    #define ws_h2_dot       (p->ws_h2_dot)
    #define ws_dz0          (p->ws_dz0)
    #define ws_dz0_dot      (p->ws_dz0_dot)
    #define ws_dz1          (p->ws_dz1)
    #define ws_dz1_dot      (p->ws_dz1_dot)
    #define ws_dz2          (p->ws_dz2)
    #define ws_dz2_dot      (p->ws_dz2_dot)
    #define ws_dS           (p->ws_dS)
    #define ws_dS_dot       (p->ws_dS_dot)
    #define ws_alpha_out    (p->ws_alpha_out)
    G_PTR(const float) ft = atom_f_target + atom_off * 3;

    // Optional Block max_N (runs ONLY on logging/last step!)
    if (i == max_N) {
        if (step_off < 0) {
            if (p->ws_pfw_snap != nullptr && p->K <= 4) {
                G_PTR(v4f) sn4 = reinterpret_cast<G_PTR(v4f)>(p->ws_pfw_snap);
                if (tid < 384) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W0)[tid];
                if constexpr (NTHR >= 768) {
                    if (tid >= 384 && tid < 576) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W1)[tid - 384];
                    else if (tid >= 576 && tid < 584) sn4[tid] = reinterpret_cast<const v4f*>(W + OFF_T)[tid - 576];
                } else {
                    if (tid < 192) sn4[384 + tid] = reinterpret_cast<const v4f*>(W + OFF_PF_W1)[tid];
                    else if (tid < 200) sn4[576 + (tid - 192)] = reinterpret_cast<const v4f*>(W + OFF_T)[tid - 192];
                }
            }
        }
        __shared__ double s_eraw[32];
        __shared__ float  s_fsq[NWARPS];
        float fsq = 0.0f;
        int n3 = N * 3;
        int n_fstr = (f_striped && N > 64 && N <= 128) ? F_STRIPES_N : 1;
        for (int k = tid; k < n3; k += NTHR) {
            float fv = ws_F[k];
            for (int s = 1; s < n_fstr; ++s) fv += ws_F[s * n3 + k];
            float df = fv - ft[k];
            fsq += df * df;
        }
        fsq += shfl_down_f(fsq, 16); fsq += shfl_down_f(fsq, 8); fsq += shfl_down_f(fsq, 4);
        fsq = swap4_reduce(fsq);
        if ((tid & 31) == 0) s_fsq[tid >> 5] = fsq;
        if (tid < 32) {
            double es = 0.0;
            for (int a = tid; a < N; a += 32) es += (double)ws_e_raw[a];
            s_eraw[tid] = es;
        }
        __syncthreads();
        if (tid == 0) {
            double e_target_adj = (step_off >= 0) ? p->steps_g[sidx].e_target_adj : p->dir_e_target_adj;
            double pref_e_norm  = (step_off >= 0) ? p->steps_g[sidx].pref_e_norm  : p->dir_pref_e_norm;
            double pref_f_norm  = (step_off >= 0) ? p->steps_g[sidx].pref_f_norm  : p->dir_pref_f_norm;
            double inv_N2       = (step_off >= 0) ? p->steps_g[sidx].inv_N2       : p->dir_inv_N2;
            double inv_3N       = (step_off >= 0) ? p->steps_g[sidx].inv_3N       : p->dir_inv_3N;
            double e_raw = 0.0;
            for (int k = 0; k < 32; ++k) e_raw += s_eraw[k];
            float fsq_f = 0.0f;
            for (int w = 0; w < NWARPS; ++w) fsq_f += s_fsq[w];
            double de = e_raw - e_target_adj;
            double e_mse_pa = (de * de) * inv_N2;
            double f_mse = (double)fsq_f * inv_3N;
            double loss_contrib = pref_e_norm * (de * de) + pref_f_norm * (double)fsq_f;
            if (accum_metrics) {
                ws_metrics[0] += (float)e_mse_pa; ws_metrics[1] += (float)f_mse;
                ws_metrics[2] += (float)loss_contrib; ws_metrics[3] = (float)e_raw;
            } else {
                ws_metrics[0] = (float)e_mse_pa; ws_metrics[1] = (float)f_mse;
                ws_metrics[2] = (float)loss_contrib; ws_metrics[3] = (float)e_raw;
            }
        }
        return;
    }

    int warp_id = tid >> 5;  // 0..23
    int wlane   = tid & 31;  // 0..31

    __shared__ float s_M[40], s_Md[40];
    __shared__ float s_al1[16], s_al2[16], s_pr2[8], s_dinv[70];
    __shared__ float s_inv_d0, s_inv_dp, s_d0_dot, s_dp_dot, s_dp_dot_w2, s_alpha;
    __shared__ float s_v[384];
    __shared__ float s_wred[NWARPS][43]; // outside k6 so K5 reduce + RO_JVP Stage 1 fuse in 1 sync!
    __shared__ struct {
        __attribute__((aligned(16))) float s_x0d[72];
        __attribute__((aligned(16))) float s_hdA[96];
        __attribute__((aligned(16))) float s_hdB[96];
        __attribute__((aligned(16))) float s_dzA[96];
        __attribute__((aligned(16))) float s_dzB[96];
        __attribute__((aligned(16))) float s_dzdA[96];
        __attribute__((aligned(16))) float s_dzdB[96];
        float s_ds0[96], s_d2s0[96], s_ds1[96], s_d2s1[96], s_ds2[96], s_d2s2[96], s_fw3[96];
        float s_d2z0[96], s_d2z1[96], s_dh[96], s_dhd[96];
        float s_A1[12], s_A1d[12], s_A2[20], s_A2d[20];
        float s_P2[10], s_P2d[10];
        float s_A2d_w2[20], s_P2d_w2[10], s_A1d_w3[12], s_dpd_w[4];
        float s_Q[18], s_Qd[18], s_tv[24], s_tvd[24];
        float s_w[35];
        __attribute__((aligned(16))) float s_ddesc[72];
        __attribute__((aligned(16))) float s_ddescd[72];
        float s_G1a[16], s_G1da[16], s_G2a[16], s_G2da[16];
        float s_dA1[12], s_dA1d[12], s_dA2[20], s_dA2d[20];
        float s_dtv[24], s_dtvd[24], s_dtvd_w3[24], s_dP1[12], s_dP1d[12];
        float s_dQ[18], s_dQd[18], s_dp[10], s_dpd[10];
    } k6;

    int row_start = atom_row_ptr[atom_off + i];
    int deg_i     = atom_deg[atom_off + i];
    int row_end   = row_start + deg_i;
    int n_act_w   = (deg_i + 7) >> 3;
    if (n_act_w > NWARPS) n_act_w = NWARPS;

    // ==================== PHASE 1: OVERLAPPED STRIPED-F->s_v PROLOGUE + SMEM-v K5! ====================
    {
        int e_idx     = tid >> 2;       // 0..191
        int c         = tid & 3;        // 0..3
        int e_in_warp = (tid >> 2) & 7; // 0..7
        int use_sv    = (f_striped && N > 64 && N <= 128) ? 1 : 0;

        // Overlap PARALLEL-UNROLLED s_v (only when striped N in 49..128) with s_al1/al2/pr2/dinv/M/s_alpha!
        const int sv_thr = (NWARPS - 3) * 32; // 288 for 384-thr, 672 for 768-thr -> ZERO overlap with prologue warps!
        if (use_sv && tid < sv_thr) {
            int n3 = N * 3;
            for (int k = tid; k < n3; k += sv_thr) {
                #if F_STRIPES_N == 8
                float f0 = ws_F[0 * n3 + k], f1 = ws_F[1 * n3 + k], f2 = ws_F[2 * n3 + k], f3 = ws_F[3 * n3 + k];
                float f4 = ws_F[4 * n3 + k], f5 = ws_F[5 * n3 + k], f6 = ws_F[6 * n3 + k], f7 = ws_F[7 * n3 + k];
                float fv = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                #elif F_STRIPES_N == 4
                float f0 = ws_F[0 * n3 + k], f1 = ws_F[1 * n3 + k], f2 = ws_F[2 * n3 + k], f3 = ws_F[3 * n3 + k];
                float fv = (f0 + f1) + (f2 + f3);
                #else
                float fv = ws_F[k];
                for (int s = 1; s < F_STRIPES_N; ++s) fv += ws_F[s * n3 + k];
                #endif
                float vv = f_grad_scale * (fv - ft[k]);
                s_v[k] = vv;
                if (i == 0) ws_v[k] = vv;
            }
        } else if (warp_id >= NWARPS - 3) {
            if (warp_id == NWARPS - 3) {
                if (wlane < 16) s_al1[wlane] = W[OFF_AL1 + wlane];
                else            s_al2[wlane - 16] = W[OFF_AL2 + (wlane - 16)];
                s_dinv[wlane] = desc_inv_std[wlane];
                if (accum_metrics == 0 && p->K <= 4) {
                    int kk8 = p->K * p->K * 8;
                    if (i == 0) {
                        for (int k = wlane; k < kk8; k += 32) {
                            p->grad_gam[k] = 0.0f;
                            p->grad_bet[k] = 0.0f;
                        }
                    }
                    if (p->G_stripe != nullptr && i < 8) {
                        for (int r = i; r < 8; r += N) {
                            G_PTR(float) gs_gb = p->G_stripe + 15616 + r * 256;
                            for (int k = wlane; k < kk8; k += 32) {
                                gs_gb[k]       = 0.0f;
                                gs_gb[128 + k] = 0.0f;
                            }
                        }
                    }
                }
                {
                    G_PTR(const float) rp = p->ws_ro_primal + i * 448;
                    if (wlane < 15)      k6.s_w[wlane]        = rp[60 + wlane];
                    if (wlane < 24)      k6.s_tv[wlane]       = rp[75 + wlane];
                }
            } else if (warp_id == NWARPS - 2) {
                if (wlane < 8)       s_pr2[wlane] = W[OFF_PR2 + wlane];
                else if (wlane == 8) { s_inv_d0 = atom_inv_div0[atom_off + i]; s_inv_dp = atom_inv_divp[atom_off + i]; }
                s_M[wlane] = ws_M[i * 40 + wlane];
                if (wlane < 8) s_M[32 + wlane] = ws_M[i * 40 + 32 + wlane];
                s_dinv[32 + wlane] = desc_inv_std[32 + wlane];
                if (wlane < 6) s_dinv[64 + wlane] = desc_inv_std[64 + wlane];
                {
                    G_PTR(const float) rp = p->ws_ro_primal + i * 448;
                    if (wlane < 12)      k6.s_A1[wlane]       = rp[wlane];
                    else                 k6.s_A2[wlane - 12]  = rp[wlane];
                    if (wlane < 10)      k6.s_P2[wlane]       = rp[32 + wlane];
                    else if (wlane < 28) k6.s_Q[wlane - 10]   = rp[32 + wlane];
                }
            } else { // warp_id == NWARPS - 1: 5-step warp-shuffle Knuth TwoSum s_alpha!
                float hi = (wlane == 0) ? -eta_hi : 0.0f;
                float lo = (wlane == 0) ? -eta_lo : 0.0f;
                #pragma clang loop unroll(disable)
                for (int a = wlane; a < N; a += 32) {
                    float x = ws_e_raw[a];
                    float s = hi + x;
                    float bb = s - hi;
                    lo += (hi - (s - bb)) + (x - bb);
                    hi = s;
                }
                #pragma unroll
                for (unsigned d = 16; d >= 1; d >>= 1) {
                    float o_hi = shfl_down_f(hi, d);
                    float o_lo = shfl_down_f(lo, d);
                    float s = hi + o_hi;
                    float bb = s - hi;
                    lo += (hi - (s - bb)) + (o_hi - bb) + o_lo;
                    hi = s;
                }
                if (wlane == 0) {
                    float al = e_grad_scale * (hi + lo);
                    s_alpha = al;
                    if (i == 0) ws_alpha_out[0] = al;
                }
            }
        }
        if (use_sv || n_act_w > NWARPS - 3) __syncthreads();

        if (warp_id < n_act_w) {
            float vdx, vdy, vdz;
            if (use_sv) {
                vdx = s_v[i * 3 + 0];
                vdy = s_v[i * 3 + 1];
                vdz = s_v[i * 3 + 2];
            } else {
                vdx = f_grad_scale * (ws_F[i * 3 + 0] - ft[i * 3 + 0]);
                vdy = f_grad_scale * (ws_F[i * 3 + 1] - ft[i * 3 + 1]);
                vdz = f_grad_scale * (ws_F[i * 3 + 2] - ft[i * 3 + 2]);
                if (tid == 0)      ws_v[i * 3 + 0] = vdx;
                else if (tid == 1) ws_v[i * 3 + 1] = vdy;
                else if (tid == 2) ws_v[i * 3 + 2] = vdz;
            }

            float m0_lo = 0.0f, m0_hi = 0.0f;
            v4f vm0 = {0.0f, 0.0f, 0.0f, 0.0f}, vm1 = {0.0f, 0.0f, 0.0f, 0.0f};
            float d_acc = 0.0f;

            if constexpr (ONE_PASS_K5 == 1) {
                int e_loc = row_start + e_idx;
                if (e_loc < row_end) {
                    int e_glb = edge_off + e_loc;
                    int src = edge_src[e_glb];
                    float dx, dy, dz;
                    if (use_sv) {
                        dx = vdx - s_v[src * 3 + 0];
                        dy = vdy - s_v[src * 3 + 1];
                        dz = vdz - s_v[src * 3 + 2];
                    } else {
                        dx = vdx - f_grad_scale * (ws_F[src * 3 + 0] - ft[src * 3 + 0]);
                        dy = vdy - f_grad_scale * (ws_F[src * 3 + 1] - ft[src * 3 + 1]);
                        dz = vdz - f_grad_scale * (ws_F[src * 3 + 2] - ft[src * 3 + 2]);
                    }
                    v4f g0 = edge_g0[e_glb];
                    v4f g1 = edge_g1[e_glb];
                    float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w;
                    float chi = g1.x, dchi = g1.y;
                    float r_dot = dx * ux + dy * uy + dz * uz;
                    float udx = (dx - r_dot * ux) * inv_r;
                    float udy = (dy - r_dot * uy) * inv_r;
                    float udz = (dz - r_dot * uz) * inv_r;
                    float chi_dot = dchi * r_dot;
                    if (c == 0)      d_acc = 2.0f * chi * chi_dot;
                    else if (c == 1) d_acc = 4.0f * chi * chi * chi * chi_dot;
                    float phi_c   = ws_phi[e_loc * 8 + c];
                    float phidr_c = ws_phi_dr[e_loc * 8 + c];
                    m0_lo = phidr_c * r_dot;
                    m0_hi = ws_phi_dr[e_loc * 8 + c + 4] * r_dot;
                    float cp = chi * phi_c;
                    float cd = chi_dot * phi_c + chi * (phidr_c * r_dot);
                    v4f vB0  = {ux, uy, uz, SQRT3_F * ux * uy};
                    v4f vBd0 = {udx, udy, udz, SQRT3_F * (uy * udx + ux * udy)};
                    v4f vB1  = {SQRT3_F * uy * uz, 0.5f * (2.0f * uz * uz - ux * ux - uy * uy),
                                SQRT3_F * ux * uz, 0.5f * SQRT3_F * (ux * ux - uy * uy)};
                    v4f vBd1 = {SQRT3_F * (uz * udy + uy * udz), -ux * udx - uy * udy + 2.0f * uz * udz,
                                SQRT3_F * (uz * udx + ux * udz), SQRT3_F * (ux * udx - uy * udy)};
                    vm0 = __musa_fma_f_bst4_svv(cd, vB0, __musa_mul_f_bst4_sv(cp, vBd0));
                    vm1 = __musa_fma_f_bst4_svv(cd, vB1, __musa_mul_f_bst4_sv(cp, vBd1));
                }
            } else {
            #pragma clang loop unroll(disable)
            for (int e_loc = row_start + e_idx; e_loc < row_end; e_loc += NE5) {
                int e_glb = edge_off + e_loc;
                int src = edge_src[e_glb];
                float dx, dy, dz;
                if (use_sv) {
                    dx = vdx - s_v[src * 3 + 0];
                    dy = vdy - s_v[src * 3 + 1];
                    dz = vdz - s_v[src * 3 + 2];
                } else {
                    dx = vdx - f_grad_scale * (ws_F[src * 3 + 0] - ft[src * 3 + 0]);
                    dy = vdy - f_grad_scale * (ws_F[src * 3 + 1] - ft[src * 3 + 1]);
                    dz = vdz - f_grad_scale * (ws_F[src * 3 + 2] - ft[src * 3 + 2]);
                }
                v4f g0 = edge_g0[e_glb];
                v4f g1 = edge_g1[e_glb];
                float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w;
                float chi = g1.x, dchi = g1.y;

                float r_dot = dx * ux + dy * uy + dz * uz;
                float udx = (dx - r_dot * ux) * inv_r;
                float udy = (dy - r_dot * uy) * inv_r;
                float udz = (dz - r_dot * uz) * inv_r;
                float chi_dot = dchi * r_dot;

                if (c == 0)      d_acc += 2.0f * chi * chi_dot;
                else if (c == 1) d_acc += 4.0f * chi * chi * chi * chi_dot;

                float phi_c   = ws_phi[e_loc * 8 + c];
                float phidr_c = ws_phi_dr[e_loc * 8 + c];
                m0_lo += phidr_c * r_dot;
                m0_hi += ws_phi_dr[e_loc * 8 + c + 4] * r_dot;

                float cp = chi * phi_c;
                float cd = chi_dot * phi_c + chi * (phidr_c * r_dot);

                v4f vB0  = {ux, uy, uz, SQRT3_F * ux * uy};
                v4f vBd0 = {udx, udy, udz, SQRT3_F * (uy * udx + ux * udy)};
                v4f vB1  = {SQRT3_F * uy * uz, 0.5f * (2.0f * uz * uz - ux * ux - uy * uy),
                            SQRT3_F * ux * uz, 0.5f * SQRT3_F * (ux * ux - uy * uy)};
                v4f vBd1 = {SQRT3_F * (uz * udy + uy * udz), -ux * udx - uy * udy + 2.0f * uz * udz,
                            SQRT3_F * (uz * udx + ux * udz), SQRT3_F * (ux * udx - uy * udy)};
                vm0 = __musa_fma_f_bst4_svv(cd, vB0, __musa_fma_f_bst4_svv(cp, vBd0, vm0));
                vm1 = __musa_fma_f_bst4_svv(cd, vB1, __musa_fma_f_bst4_svv(cp, vBd1, vm1));
            }
            }

            float mx = vm0[0], my = vm0[1], mz = vm0[2], mb0 = vm0[3];
            float mb1 = vm1[0], mb2 = vm1[1], mb3 = vm1[2], mb4 = vm1[3];
            #define REDUCE_E8(v) do { v += shfl_down_f(v, 16); v += shfl_down_f(v, 8); v += shfl_down_f(v, 4); } while (0)
            REDUCE_E8(m0_lo); REDUCE_E8(m0_hi);
            REDUCE_E8(mx);    REDUCE_E8(my);    REDUCE_E8(mz);
            REDUCE_E8(mb0);   REDUCE_E8(mb1);   REDUCE_E8(mb2); REDUCE_E8(mb3); REDUCE_E8(mb4);
            REDUCE_E8(d_acc);
            #undef REDUCE_E8

            if (e_in_warp == 0) {
                s_wred[warp_id][c]          = m0_lo;
                s_wred[warp_id][4 + c]      = m0_hi;
                s_wred[warp_id][8  + 0*4+c] = mx;
                s_wred[warp_id][8  + 1*4+c] = my;
                s_wred[warp_id][8  + 2*4+c] = mz;
                s_wred[warp_id][20 + 0*4+c] = mb0;
                s_wred[warp_id][20 + 1*4+c] = mb1;
                s_wred[warp_id][20 + 2*4+c] = mb2;
                s_wred[warp_id][20 + 3*4+c] = mb3;
                s_wred[warp_id][20 + 4*4+c] = mb4;
                if (c == 0)      s_wred[warp_id][40] = d_acc;
                else if (c == 1) s_wred[warp_id][41] = d_acc;
            }
        }
        __syncthreads();
    }

    // ==================== PHASE 2: K6 (Fused K5-Reduce + Multi-Warp RO_JVP + 8-Way swap8 MLP + RO_DVJP!) ====================
    {
        // ---- Fused K5 Active-Warp Reduce (2-way pipelined!) + RO_JVP Stage 1 on 3 Independent Warps ----
        auto sum24 = [&](int col) -> float {
            float t0 = 0.0f, t1 = 0.0f;
            int w = 0;
            for (; w + 1 < n_act_w; w += 2) {
                t0 += s_wred[w][col];
                t1 += s_wred[w + 1][col];
            }
            if (w < n_act_w) t0 += s_wred[w][col];
            return t0 + t1;
        };

        #define STORE_X0D(idx_, val_) do { \
            int _k = (idx_); \
            k6.s_x0d[_k] = (val_) * s_dinv[_k]; \
        } while (0)

        // ---- FIXED 1-SYNC RO_JVP (Warp-Parallel 5-instr col40/41 reduce -> fast on ALL N & deg!) ----
        auto warp_sum_col = [&](int col) -> float {
            float v = (wlane < n_act_w) ? s_wred[wlane][col] : 0.0f;
            v += shfl_down_f(v, 16); v += shfl_down_f(v, 8); v += shfl_down_f(v, 4);
            return swap4_reduce(v);
        };
        if (warp_id == 0) {
            float d0s = warp_sum_col(40);
            float dps = warp_sum_col(41);
            if (wlane == 0) {
                float d0d = d0s * (0.5f * s_inv_d0);
                float dpd = dps * (0.5f * s_inv_dp);
                s_d0_dot = d0d; s_dp_dot = dpd;
                STORE_X0D(60, d0d); STORE_X0D(61, dpd);
                k6.s_x0d[70] = 0.0f; k6.s_x0d[71] = 0.0f;
            }
            if (wlane < 8) {
                k6.s_x0d[62 + wlane] = 0.0f;
            }
            float raw_m = (wlane < 8) ? sum24(wlane) : 0.0f;
            asm volatile("" ::: "memory");
            if (wlane < 8) {
                float md = (raw_m - s_M[wlane] * s_d0_dot) * s_inv_d0;
                s_Md[wlane] = md;
                STORE_X0D(wlane, md);
            }
        } else if (warp_id == 1) {
            float dps = warp_sum_col(41);
            if (wlane == 0) k6.s_dpd_w[0] = dps * (0.5f * s_inv_dp);
            float raw_m = sum24(8 + wlane);
            asm volatile("" ::: "memory");
            float md = (raw_m - s_M[8 + wlane] * k6.s_dpd_w[0]) * s_inv_dp;
            s_Md[8 + wlane] = md;
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {s_Md[8+m*4+0], s_Md[8+m*4+1], s_Md[8+m*4+2], s_Md[8+m*4+3]};
                v4f vl = {s_al1[0*4+cc], s_al1[1*4+cc], s_al1[2*4+cc], s_al1[3*4+cc]};
                k6.s_A1d[wlane] = s_Md[8 + wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            } else {
                int l = wlane - 12, m = l >> 2, cc = l & 3;
                v4f vm = {s_Md[20+m*4+0], s_Md[20+m*4+1], s_Md[20+m*4+2], s_Md[20+m*4+3]};
                v4f vl = {s_al2[0*4+cc], s_al2[1*4+cc], s_al2[2*4+cc], s_al2[3*4+cc]};
                k6.s_A2d[l] = s_Md[20 + l] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int b = (wlane >= 5) ? 1 : 0, m = wlane - b * 5;
                v4f va = {k6.s_A2d[m*4+0], k6.s_A2d[m*4+1], k6.s_A2d[m*4+2], k6.s_A2d[m*4+3]};
                v4f vp = {s_pr2[0*2+b], s_pr2[1*2+b], s_pr2[2*2+b], s_pr2[3*2+b]};
                k6.s_P2d[wlane] = v4f_hsum(__musa_mul_f_bst4_vv(va, vp));
            }
            asm volatile("" ::: "memory");
            if (wlane < 18) {
                int b = (wlane >= 9) ? 1 : 0, r = wlane - b * 9;
                const float* pp = k6.s_P2d + b * 5;
                float qv;
                if      (r == 0) qv = -pp[2]*INV_SQRT6_F + pp[4]*INV_SQRT2_F;
                else if (r == 4) qv = -pp[2]*INV_SQRT6_F - pp[4]*INV_SQRT2_F;
                else if (r == 8) qv =  2.0f*pp[2]*INV_SQRT6_F;
                else if (r == 1 || r == 3) qv = pp[0]*INV_SQRT2_F;
                else if (r == 2 || r == 6) qv = pp[3]*INV_SQRT2_F;
                else                       qv = pp[1]*INV_SQRT2_F;
                k6.s_Qd[wlane] = qv;
            }
            asm volatile("" ::: "memory");
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a = div3_u24(rem), d = rem - a * 3;
                int qo = b * 9 + d * 3;
                float v0 = k6.s_A1[0*4+a],  v1 = k6.s_A1[1*4+a],  v2 = k6.s_A1[2*4+a];
                float vd0 = k6.s_A1d[0*4+a], vd1 = k6.s_A1d[1*4+a], vd2 = k6.s_A1d[2*4+a];
                k6.s_tvd[wlane] = (k6.s_Qd[qo]*v0 + k6.s_Qd[qo+1]*v1 + k6.s_Qd[qo+2]*v2)
                                + (k6.s_Q[qo]*vd0 + k6.s_Q[qo+1]*vd1 + k6.s_Q[qo+2]*vd2);
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int pair = wlane >> 1, b = wlane & 1;
                int a1, a2; tri4_unpack(pair, a1, a2);
                float sc = (-INV_SQRT5_F) * ((a1 == a2) ? 1.0f : SQRT2_F);
                int to = b * 12 + a2 * 3;
                float v28 = (k6.s_A1d[0*4+a1]*k6.s_tv[to] + k6.s_A1d[1*4+a1]*k6.s_tv[to+1] + k6.s_A1d[2*4+a1]*k6.s_tv[to+2]
                           + k6.s_A1[0*4+a1]*k6.s_tvd[to] + k6.s_A1[1*4+a1]*k6.s_tvd[to+1] + k6.s_A1[2*4+a1]*k6.s_tvd[to+2]) * sc;
                STORE_X0D(28 + wlane, v28);
            } else if (wlane < 28) {
                int to = (wlane - 20) * 3;
                float v52 = 2.0f * (k6.s_tv[to]*k6.s_tvd[to] + k6.s_tv[to+1]*k6.s_tvd[to+1] + k6.s_tv[to+2]*k6.s_tvd[to+2]);
                STORE_X0D(52 + (wlane - 20), v52);
            }
        } else if (warp_id == 2) {
            float dps = warp_sum_col(41);
            if (wlane == 0) k6.s_dpd_w[1] = dps * (0.5f * s_inv_dp);
            float raw_m = (wlane < 20) ? sum24(20 + wlane) : 0.0f;
            asm volatile("" ::: "memory");
            if (wlane < 20) k6.s_A2d_w2[wlane] = (raw_m - s_M[20 + wlane] * k6.s_dpd_w[1]) * s_inv_dp;
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {k6.s_A2d_w2[m*4+0], k6.s_A2d_w2[m*4+1], k6.s_A2d_w2[m*4+2], k6.s_A2d_w2[m*4+3]};
                v4f vl = {s_al2[0*4+cc], s_al2[1*4+cc], s_al2[2*4+cc], s_al2[3*4+cc]};
                k6.s_A2d_w2[wlane] = k6.s_A2d_w2[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int b = (wlane >= 5) ? 1 : 0, m = wlane - b * 5;
                v4f va = {k6.s_A2d_w2[m*4+0], k6.s_A2d_w2[m*4+1], k6.s_A2d_w2[m*4+2], k6.s_A2d_w2[m*4+3]};
                v4f vp = {s_pr2[0*2+b], s_pr2[1*2+b], s_pr2[2*2+b], s_pr2[3*2+b]};
                k6.s_P2d_w2[wlane] = v4f_hsum(__musa_mul_f_bst4_vv(va, vp));
            } else if (wlane < 20) {
                int l = wlane - 10, a, b; tri4_unpack(l, a, b);
                float d2 = 0.0f;
                #pragma unroll
                for (int m = 0; m < 5; ++m) d2 += k6.s_A2d_w2[m*4+a]*k6.s_A2[m*4+b] + k6.s_A2[m*4+a]*k6.s_A2d_w2[m*4+b];
                STORE_X0D(18 + l, d2 * ((a == b) ? 1.0f : SQRT2_F));
            }
            asm volatile("" ::: "memory");
            if (wlane < 4) {
                int pa_o = (wlane & 1) ? 5 : 0;
                int pb_o = (wlane >= 2) ? 5 : 0;
                c222_w_ptr(k6.s_P2 + pa_o, k6.s_P2d_w2 + pb_o, k6.s_w + (15 + wlane * 5));
            } else if (wlane < 8) {
                int q = wlane - 4;
                float s = 0.0f;
                if (q == 0) {
                    #pragma unroll
                    for (int m = 0; m < 5; ++m) s += 3.0f * k6.s_w[m] * k6.s_P2d_w2[m];
                    STORE_X0D(48, s);
                } else if (q == 1) {
                    #pragma unroll
                    for (int m = 0; m < 5; ++m) s += 2.0f*k6.s_w[10+m]*k6.s_P2d_w2[m] + k6.s_w[m]*k6.s_P2d_w2[5+m];
                    STORE_X0D(49, SQRT3_F * s);
                } else if (q == 2) {
                    #pragma unroll
                    for (int m = 0; m < 5; ++m) s += k6.s_w[5+m]*k6.s_P2d_w2[m] + 2.0f*k6.s_w[10+m]*k6.s_P2d_w2[5+m];
                    STORE_X0D(50, SQRT3_F * s);
                } else {
                    #pragma unroll
                    for (int m = 0; m < 5; ++m) s += 3.0f * k6.s_w[5+m] * k6.s_P2d_w2[5 + m];
                    STORE_X0D(51, s);
                }
            }
        } else if (warp_id == 3) {
            float dps = warp_sum_col(41);
            if (wlane == 0) k6.s_dpd_w[2] = dps * (0.5f * s_inv_dp);
            float raw_m = (wlane < 12) ? sum24(8 + wlane) : 0.0f;
            asm volatile("" ::: "memory");
            if (wlane < 12) k6.s_A1d_w3[wlane] = (raw_m - s_M[8 + wlane] * k6.s_dpd_w[2]) * s_inv_dp;
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f vm = {k6.s_A1d_w3[m*4+0], k6.s_A1d_w3[m*4+1], k6.s_A1d_w3[m*4+2], k6.s_A1d_w3[m*4+3]};
                v4f vl = {s_al1[0*4+cc], s_al1[1*4+cc], s_al1[2*4+cc], s_al1[3*4+cc]};
                k6.s_A1d_w3[wlane] = k6.s_A1d_w3[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vm, vl));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int a, b; tri4_unpack(wlane, a, b);
                float d1 = (k6.s_A1d_w3[0*4+a]*k6.s_A1[0*4+b] + k6.s_A1[0*4+a]*k6.s_A1d_w3[0*4+b])
                         + (k6.s_A1d_w3[1*4+a]*k6.s_A1[1*4+b] + k6.s_A1[1*4+a]*k6.s_A1d_w3[1*4+b])
                         + (k6.s_A1d_w3[2*4+a]*k6.s_A1[2*4+b] + k6.s_A1[2*4+a]*k6.s_A1d_w3[2*4+b]);
                STORE_X0D(8 + wlane, d1 * ((a == b) ? 1.0f : SQRT2_F));
            }
        } else {
            G_PTR(const float) rp = p->ws_ro_primal + i * 448;
            int lo = tid - 128;
            if (lo < 24) {
                reinterpret_cast<v4f*>(k6.s_dzdA)[lo] = reinterpret_cast<G_PTR(const v4f)>(rp + 104)[lo];
                reinterpret_cast<v4f*>(k6.s_dzdB)[lo] = reinterpret_cast<G_PTR(const v4f)>(rp + 200)[lo];
            } else if (lo < 39) {
                int q = lo - 24;
                reinterpret_cast<v4f*>(k6.s_ddescd)[q] = reinterpret_cast<G_PTR(const v4f)>(rp + 296)[q];
            } else if (lo < 105) {
                int k = lo - 39;
                if      (k < 24) k6.s_dtvd[k]      = rp[356 + k];
                else if (k < 34) k6.s_dpd[k - 24]  = rp[380 + (k - 24)];
                else if (k < 46) k6.s_dA1d[k - 34] = rp[390 + (k - 34)];
                else             k6.s_dA2d[k - 46] = rp[402 + (k - 46)];
            }
            for (int o = lo; o < 288; o += NTHR - 128) {
                if (o < 96) {
                    v2f vz = reinterpret_cast<G_PTR(const v2f)>(ws_z0 + i*192)[o]; k6.s_ds0[o] = vz[0]; k6.s_d2s0[o] = vz[1]; k6.s_fw3[o] = W[OFF_FW3 + o];
                } else if (o < 192) {
                    int k = o - 96;
                    v2f vz = reinterpret_cast<G_PTR(const v2f)>(ws_z1 + i*192)[k]; k6.s_ds1[k] = vz[0]; k6.s_d2s1[k] = vz[1];
                } else {
                    int k = o - 192;
                    v2f vz = reinterpret_cast<G_PTR(const v2f)>(ws_z2 + i*192)[k]; k6.s_ds2[k] = vz[0]; k6.s_d2s2[k] = vz[1];
                }
            }
        }
        #undef STORE_X0D
        __syncthreads();
        if (tid < 70) ws_x0_dot[i * 70 + tid] = k6.s_x0d[tid];

        // ---- K6_MLP: BF16 uint4 (384 thr = 96x4, 2x less L2 BW!) or FP32 fallback ----
        #if USE_BF16_MLP
        int c = tid >> 2;
        int g = tid & 3;
        int a_loc = atom_type_local[atom_off + i];

        G_PTR(const v4u) wt0_u4 = p->WT_bf16 + (OFF_WT0 >> 3);
        G_PTR(const v4u) wt1_u4 = p->WT_bf16 + (OFF_WT1 >> 3);
        G_PTR(const v4u) wt2_u4 = p->WT_bf16 + (OFF_WT2 >> 3);
        const float4* sx0d_4 = reinterpret_cast<const float4*>(k6.s_x0d);
        const float4* shdA_4 = reinterpret_cast<const float4*>(k6.s_hdA);
        const float4* shdB_4 = reinterpret_cast<const float4*>(k6.s_hdB);

        if (tid < 384) {
            float z0 = (g == 0) ? ws_z0[i * 96 + c] : 0.0f;
            float acc = mlp_dot_bf16_9(sx0d_4, wt0_u4 + c * 9, g);
            if (g == 0) {
                float s0 = sigmoidf(z0);
                float ds0 = s0*(1.0f + z0*(1.0f - s0));
                float d2s0 = s0*(1.0f - s0)*(2.0f + z0*(1.0f - 2.0f*s0));
                float h0d = ds0 * acc;
                k6.s_ds0[c] = ds0; k6.s_d2z0[c] = d2s0 * acc;
                k6.s_hdA[c] = h0d; ws_h0_dot[i * 96 + c] = h0d;
            }
        }
        __syncthreads();

        if (tid < 384) {
            float z1 = (g == 0) ? ws_z1[i * 96 + c] : 0.0f;
            float acc = mlp_dot_bf16_12(shdA_4, wt1_u4 + c * 12, g);
            if (g == 0) {
                float s1 = sigmoidf(z1);
                float ds1 = s1*(1.0f + z1*(1.0f - s1));
                float d2s1 = s1*(1.0f - s1)*(2.0f + z1*(1.0f - 2.0f*s1));
                float h1d = k6.s_hdA[c] + ds1 * acc;
                k6.s_ds1[c] = ds1; k6.s_d2z1[c] = d2s1 * acc;
                k6.s_hdB[c] = h1d; ws_h1_dot[i * 96 + c] = h1d;
            }
        }
        __syncthreads();

        if (tid < 384) {
            float z2    = (g == 0) ? ws_z2[i * 96 + c] : 0.0f;
            float alpha = (g == 0) ? s_alpha : 0.0f;
            float fw3_j = (g == 0) ? W[OFF_FW3 + c] : 0.0f;
            float acc = mlp_dot_bf16_12(shdB_4, wt2_u4 + c * 12, g);
            if (g == 0) {
                float s2 = sigmoidf(z2);
                float ds2 = s2*(1.0f + z2*(1.0f - s2));
                float d2s2 = s2*(1.0f - s2)*(2.0f + z2*(1.0f - 2.0f*s2));
                ws_h2_dot[i * 96 + c] = k6.s_hdB[c] + ds2 * acc;
                float dh2 = alpha * fw3_j, dh2d = fw3_j;
                k6.s_dh[c] = dh2; k6.s_dhd[c] = dh2d;
                float dz2d = dh2d * ds2;
                float dz2  = dh2 * ds2 + dh2d * (d2s2 * acc);
                k6.s_dzA[c] = dz2; k6.s_dzdA[c] = dz2d;
                ws_dz2[i * 96 + c] = dz2; ws_dz2_dot[i * 96 + c] = dz2d;
            }
        }
        __syncthreads();

        G_PTR(const v4u) fw0_u4 = p->W_bf16 + (OFF_WBF0 >> 3);
        G_PTR(const v4u) fw1_u4 = p->W_bf16 + (OFF_WBF1 >> 3);
        G_PTR(const v4u) fw2_u4 = p->W_bf16 + (OFF_WBF2 >> 3);
        const float4* sdzA_4  = reinterpret_cast<const float4*>(k6.s_dzA);
        const float4* sdzB_4  = reinterpret_cast<const float4*>(k6.s_dzB);
        const float4* sdzdA_4 = reinterpret_cast<const float4*>(k6.s_dzdA);
        const float4* sdzdB_4 = reinterpret_cast<const float4*>(k6.s_dzdB);

        if (tid < 384) {
            float acc, accd;
            mlp_dual_dot_bf16_12(sdzA_4, sdzdA_4, fw2_u4 + c * 12, g, acc, accd);
            if (g == 0) {
                float dh1 = k6.s_dh[c] + acc, dh1d = k6.s_dhd[c] + accd;
                k6.s_dh[c] = dh1; k6.s_dhd[c] = dh1d;
                float ds1 = k6.s_ds1[c];
                float dz1d = dh1d * ds1;
                float dz1  = dh1 * ds1 + dh1d * k6.s_d2z1[c];
                k6.s_dzB[c] = dz1; k6.s_dzdB[c] = dz1d;
                ws_dz1[i * 96 + c] = dz1; ws_dz1_dot[i * 96 + c] = dz1d;
            }
        }
        __syncthreads();

        if (tid < 384) {
            float acc, accd;
            mlp_dual_dot_bf16_12(sdzB_4, sdzdB_4, fw1_u4 + c * 12, g, acc, accd);
            if (g == 0) {
                float dh0 = k6.s_dh[c] + acc, dh0d = k6.s_dhd[c] + accd;
                float ds0 = k6.s_ds0[c];
                float dz0d = dh0d * ds0;
                float dz0  = dh0 * ds0 + dh0d * k6.s_d2z0[c];
                k6.s_dzA[c] = dz0; k6.s_dzdA[c] = dz0d;
                ws_dz0[i * 96 + c] = dz0; ws_dz0_dot[i * 96 + c] = dz0d;
            }
        }
        __syncthreads();

        if (tid < 280) {
            float inv_s = (g == 0) ? s_dinv[c] : 0.0f;
            float acc, accd;
            mlp_dual_dot_bf16_12(sdzA_4, sdzdA_4, fw0_u4 + c * 12, g, acc, accd);
            if (g == 0) {
                k6.s_ddesc[c]  = acc  * inv_s;
                k6.s_ddescd[c] = accd * inv_s;
                if (c >= 62) atomicAdd_g(&G[OFF_T + a_loc * 8 + (c - 62)], acc * inv_s);
            }
        }
        __syncthreads();
        #else
        const int G_K6 = G_MLP;
        int c = tid >> G_SH;
        int g = tid & (G_MLP - 1);
        int a_loc = atom_type_local[atom_off + i];
        const float4* wt0_4 = reinterpret_cast<const float4*>(WT + OFF_WT0);
        const float4* wt1_4 = reinterpret_cast<const float4*>(WT + OFF_WT1);
        const float4* wt2_4 = reinterpret_cast<const float4*>(WT + OFF_WT2);
        G_PTR(const v4h) wt0_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT0 >> 2);
        G_PTR(const v4h) wt1_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT1 >> 2);
        G_PTR(const v4h) wt2_h4 = reinterpret_cast<G_PTR(const v4h)>(p->WT_bf16) + (OFF_WT2 >> 2);
        const float4* sx0d_4 = reinterpret_cast<const float4*>(k6.s_x0d);
        const float4* shdA_4 = reinterpret_cast<const float4*>(k6.s_hdA);
        const float4* shdB_4 = reinterpret_cast<const float4*>(k6.s_hdB);
        float r_dh = 0.0f, r_d2z0 = 0.0f, r_d2z1 = 0.0f, r_hd0 = 0.0f, r_hd1 = 0.0f;

        {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_18_fhff<G_K6>(sx0d_4, wt0_h4 + c * 18, g) : mlp_dot_18<G_K6>(sx0d_4, wt0_4 + c * 18, g));
            if (g == 0) {
                float h0d = k6.s_ds0[c] * acc;
                r_hd0 = h0d; r_d2z0 = k6.s_d2s0[c] * acc;
                k6.s_hdA[c] = h0d; ws_h0_dot[i * 96 + c] = h0d;
            }
        }
        __syncthreads();
        {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K6>(shdA_4, wt1_h4 + c * 24, g) : mlp_dot_24<G_K6>(shdA_4, wt1_4 + c * 24, g));
            if (g == 0) {
                float h1d = r_hd0 + k6.s_ds1[c] * acc;
                r_hd1 = h1d; r_d2z1 = k6.s_d2s1[c] * acc;
                k6.s_hdB[c] = h1d; ws_h1_dot[i * 96 + c] = h1d;
            }
        }
        __syncthreads();
        {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K6>(shdB_4, wt2_h4 + c * 24, g) : mlp_dot_24<G_K6>(shdB_4, wt2_4 + c * 24, g));
            if (g == 0) {
                float ds2 = k6.s_ds2[c], d2s2 = k6.s_d2s2[c], fw3_j = k6.s_fw3[c];
                float h2d = r_hd1 + ds2 * acc;
                float dh2 = s_alpha * fw3_j;
                r_dh = dh2;
                float dz2 = dh2 * ds2 + fw3_j * (d2s2 * acc);
                k6.s_dzA[c] = dz2;
                ws_h2_dot[i * 96 + c] = h2d; ws_dz2[i * 96 + c] = dz2;
            }
        }
        __syncthreads();

        // SINGLE-VECTOR BACKWARD ONLY (tangent dh1d/dh0d/dz*_dot/ddescd already exact from K234!)
        const float4* fw0_4 = reinterpret_cast<const float4*>(W + OFF_FW0);
        const float4* fw1_4 = reinterpret_cast<const float4*>(W + OFF_FW1);
        const float4* fw2_4 = reinterpret_cast<const float4*>(W + OFF_FW2);
        G_PTR(const v4h) fw0_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF0 >> 2);
        G_PTR(const v4h) fw1_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF1 >> 2);
        G_PTR(const v4h) fw2_h4 = reinterpret_cast<G_PTR(const v4h)>(p->W_bf16) + (OFF_WBF2 >> 2);
        const float4* sdzA_4 = reinterpret_cast<const float4*>(k6.s_dzA);
        const float4* sdzB_4 = reinterpret_cast<const float4*>(k6.s_dzB);
        {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K6>(sdzA_4, fw2_h4 + c * 24, g) : mlp_dot_24<G_K6>(sdzA_4, fw2_4 + c * 24, g));
            if (g == 0) {
                float dh1 = r_dh + acc; r_dh = dh1;
                float dz1 = dh1 * k6.s_ds1[c] + k6.s_dzdA[c] * r_d2z1; // s_dzdA == s_dh1d!
                k6.s_dzB[c] = dz1; ws_dz1[i * 96 + c] = dz1;
            }
        }
        __syncthreads();
        {
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K6>(sdzB_4, fw1_h4 + c * 24, g) : mlp_dot_24<G_K6>(sdzB_4, fw1_4 + c * 24, g));
            if (g == 0) {
                float dh0 = r_dh + acc;
                float dz0 = dh0 * k6.s_ds0[c] + k6.s_dzdB[c] * r_d2z0; // s_dzdB == s_dh0d!
                k6.s_dzA[c] = dz0; ws_dz0[i * 96 + c] = dz0;
            }
        }
        __syncthreads();
        if (c < 70) {
            float inv_s = (g == 0) ? s_dinv[c] : 0.0f;
            float acc = (FHFF_MLP >= 1 ? mlp_dot_24_fhff<G_K6>(sdzA_4, fw0_h4 + c * 24, g) : mlp_dot_24<G_K6>(sdzA_4, fw0_4 + c * 24, g));
            if (g == 0) {
                float ddv = acc * inv_s;
                k6.s_ddesc[c] = ddv;
                if (c >= 62) atomicAdd_g(&G[OFF_T + a_loc * 8 + (c - 62)], ddv);
            }
        }
        __syncthreads();
        #endif

        // ---- ZERO-BARRIER SINGLE-PATH RO_DVJP (Reuses K234 tangent + DELETES last __syncthreads() in K56!) ----
        if (warp_id == 0) {
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a2 = div3_u24(rem), d = rem - a2 * 3;
                const float* dd  = k6.s_ddesc  + 28 + b;
                const float* ddd = k6.s_ddescd + 28 + b;
                const float* a1r  = k6.s_A1  + d * 4;
                const float* a1dr = k6.s_A1d + d * 4;
                float sc0 = (a2 == 0) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F);
                int p0 = (a2 == 0) ? 0 : a2;
                float sc1 = (a2 < 1) ? 0.0f : ((a2 == 1) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F));
                int p1 = (a2 <= 1) ? 4 : (3 + a2);
                float sc2 = (a2 < 2) ? 0.0f : ((a2 == 2) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F));
                int p2 = (a2 <= 2) ? 7 : 8;
                float sc3 = (a2 == 3) ? (-INV_SQRT5_F) : 0.0f;
                v4f vc  = {dd[p0*2]*sc0,  dd[p1*2]*sc1,  dd[p2*2]*sc2,  dd[9*2]*sc3};
                v4f vcd = {ddd[p0*2]*sc0, ddd[p1*2]*sc1, ddd[p2*2]*sc2, ddd[9*2]*sc3};
                v4f va  = {a1r[0],  a1r[1],  a1r[2],  a1r[3]};
                v4f vad = {a1dr[0], a1dr[1], a1dr[2], a1dr[3]};
                float q2 = 2.0f * k6.s_ddesc[52 + b * 4 + a2], q2d = 2.0f * k6.s_ddescd[52 + b * 4 + a2];
                k6.s_dtv[wlane] = q2 * k6.s_tv[wlane] + q2d * k6.s_tvd[wlane]
                                + v4f_hsum(__musa_fma_f_bst4_vvv(vcd, vad, __musa_mul_f_bst4_vv(vc, va)));
            }
            if (wlane < 16) {
                int a = wlane >> 2, b = wlane & 3;
                float sc = (a == b) ? 2.0f : SQRT2_F;
                int idx = tri4_pack(a, b);
                k6.s_G1a[wlane]  = sc * k6.s_ddesc[8 + idx];
                k6.s_G1da[wlane] = sc * k6.s_ddescd[8 + idx];
            } else if (wlane < 28) {
                int l = wlane - 16, d = l >> 2, a1 = l & 3;
                float v = 0.0f;
                for (int a2 = a1; a2 < 4; ++a2) {
                    int pair = tri4_pack(a1, a2);
                    float sc = (-INV_SQRT5_F) * ((a1 == a2) ? 1.0f : SQRT2_F);
                    float c0 = k6.s_ddesc[28 + pair * 2 + 0] * sc, cd0 = k6.s_ddescd[28 + pair * 2 + 0] * sc;
                    float c1 = k6.s_ddesc[28 + pair * 2 + 1] * sc, cd1 = k6.s_ddescd[28 + pair * 2 + 1] * sc;
                    int t0 = 0 * 12 + a2 * 3 + d, t1 = 1 * 12 + a2 * 3 + d;
                    v += c0*k6.s_tv[t0] + cd0*k6.s_tvd[t0] + c1*k6.s_tv[t1] + cd1*k6.s_tvd[t1];
                }
                k6.s_dP1[l] = v;
            }
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f va  = {k6.s_A1[m*4+0],  k6.s_A1[m*4+1],  k6.s_A1[m*4+2],  k6.s_A1[m*4+3]};
                v4f vg  = {k6.s_G1a[0*4+cc],  k6.s_G1a[1*4+cc],  k6.s_G1a[2*4+cc],  k6.s_G1a[3*4+cc]};
                v4f vad = {k6.s_A1d[m*4+0], k6.s_A1d[m*4+1], k6.s_A1d[m*4+2], k6.s_A1d[m*4+3]};
                v4f vgd = {k6.s_G1da[0*4+cc], k6.s_G1da[1*4+cc], k6.s_G1da[2*4+cc], k6.s_G1da[3*4+cc]};
                float s = k6.s_dP1[wlane] + v4f_hsum(__musa_fma_f_bst4_vvv(vad, vgd, __musa_mul_f_bst4_vv(va, vg)));
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    s += k6.s_Q[0*9+d*3+m]*k6.s_dtv[0*12+cc*3+d] + k6.s_Q[1*9+d*3+m]*k6.s_dtv[1*12+cc*3+d]
                       + k6.s_Qd[0*9+d*3+m]*k6.s_dtvd[0*12+cc*3+d] + k6.s_Qd[1*9+d*3+m]*k6.s_dtvd[1*12+cc*3+d];
                }
                k6.s_dA1[wlane] = s;
            }
            asm volatile("" ::: "memory");
            if (wlane < 12) {
                float inv_dp = s_inv_dp, ratiop = s_dp_dot * inv_dp;
                int m = wlane >> 2, cc = wlane & 3;
                v4f vw = {s_al1[cc*4+0], s_al1[cc*4+1], s_al1[cc*4+2], s_al1[cc*4+3]};
                v4f vd = {k6.s_dA1[m*4+0], k6.s_dA1[m*4+1], k6.s_dA1[m*4+2], k6.s_dA1[m*4+3]};
                float dm = k6.s_dA1[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vd, vw));
                float dS_dot = ws_dS_dot[i * 40 + 8 + wlane];
                ws_dS[i * 40 + 8 + wlane] = dm * inv_dp - dS_dot * ratiop;
            } else if (wlane >= 16) {
                int l = wlane - 16, a = l >> 2, b = l & 3;
                float g1 = s_M[8+0*4+a]*k6.s_dA1[0*4+b] + s_Md[8+0*4+a]*k6.s_dA1d[0*4+b]
                         + s_M[8+1*4+a]*k6.s_dA1[1*4+b] + s_Md[8+1*4+a]*k6.s_dA1d[1*4+b]
                         + s_M[8+2*4+a]*k6.s_dA1[2*4+b] + s_Md[8+2*4+a]*k6.s_dA1d[2*4+b];
                atomicAdd_g(&G[OFF_AL1 + l], g1);
            }
        } else if (warp_id == 1) {
            if (wlane < 24) {
                int b = (wlane >= 12) ? 1 : 0, rem = wlane - b * 12;
                int a2 = div3_u24(rem), d = rem - a2 * 3;
                const float* dd  = k6.s_ddesc  + 28 + b;
                const float* ddd = k6.s_ddescd + 28 + b;
                const float* a1r  = k6.s_A1  + d * 4;
                const float* a1dr = k6.s_A1d + d * 4;
                float sc0 = (a2 == 0) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F);
                int p0 = (a2 == 0) ? 0 : a2;
                float sc1 = (a2 < 1) ? 0.0f : ((a2 == 1) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F));
                int p1 = (a2 <= 1) ? 4 : (3 + a2);
                float sc2 = (a2 < 2) ? 0.0f : ((a2 == 2) ? (-INV_SQRT5_F) : (-INV_SQRT5_F*SQRT2_F));
                int p2 = (a2 <= 2) ? 7 : 8;
                float sc3 = (a2 == 3) ? (-INV_SQRT5_F) : 0.0f;
                v4f vc  = {dd[p0*2]*sc0,  dd[p1*2]*sc1,  dd[p2*2]*sc2,  dd[9*2]*sc3};
                v4f vcd = {ddd[p0*2]*sc0, ddd[p1*2]*sc1, ddd[p2*2]*sc2, ddd[9*2]*sc3};
                v4f va  = {a1r[0],  a1r[1],  a1r[2],  a1r[3]};
                v4f vad = {a1dr[0], a1dr[1], a1dr[2], a1dr[3]};
                float q2 = 2.0f * k6.s_ddesc[52 + b * 4 + a2], q2d = 2.0f * k6.s_ddescd[52 + b * 4 + a2];
                k6.s_dtvd_w3[wlane] = q2 * k6.s_tv[wlane] + q2d * k6.s_tvd[wlane]
                                    + v4f_hsum(__musa_fma_f_bst4_vvv(vcd, vad, __musa_mul_f_bst4_vv(vc, va)));
            }
            asm volatile("" ::: "memory");
            if (wlane < 18) {
                int b = (wlane >= 9) ? 1 : 0, rem = wlane - b * 9;
                int d = div3_u24(rem), cl = rem - d * 3;
                v4f vt  = {k6.s_dtvd_w3[b*12+0*3+d], k6.s_dtvd_w3[b*12+1*3+d], k6.s_dtvd_w3[b*12+2*3+d], k6.s_dtvd_w3[b*12+3*3+d]};
                v4f vtd = {k6.s_dtvd[b*12+0*3+d],    k6.s_dtvd[b*12+1*3+d],    k6.s_dtvd[b*12+2*3+d],    k6.s_dtvd[b*12+3*3+d]};
                v4f va  = {k6.s_A1[cl*4+0],  k6.s_A1[cl*4+1],  k6.s_A1[cl*4+2],  k6.s_A1[cl*4+3]};
                v4f vad = {k6.s_A1d[cl*4+0], k6.s_A1d[cl*4+1], k6.s_A1d[cl*4+2], k6.s_A1d[cl*4+3]};
                k6.s_dQ[wlane] = v4f_hsum(__musa_fma_f_bst4_vvv(vtd, vad, __musa_mul_f_bst4_vv(vt, va)));
            }
            asm volatile("" ::: "memory");
            if (wlane < 10) {
                int j2 = (wlane >= 5) ? 1 : 0, m = wlane - j2 * 5;
                float dp = stf_adj_comp(k6.s_dQ + j2 * 9, m);
                float c0 = j2 ? (SQRT3_F*k6.s_ddesc[49]) : (3.0f*k6.s_ddesc[48]);
                float c1 = j2 ? (2.0f*SQRT3_F*k6.s_ddesc[50]) : (2.0f*SQRT3_F*k6.s_ddesc[49]);
                float c2 = j2 ? (3.0f*k6.s_ddesc[51]) : (SQRT3_F*k6.s_ddesc[50]);
                float d0 = j2 ? (2.0f*SQRT3_F*k6.s_ddescd[49]) : (6.0f*k6.s_ddescd[48]);
                float d1 = j2 ? (2.0f*SQRT3_F*k6.s_ddescd[50]) : (2.0f*SQRT3_F*k6.s_ddescd[49]);
                float d2 = j2 ? (6.0f*k6.s_ddescd[51]) : (2.0f*SQRT3_F*k6.s_ddescd[50]);
                k6.s_dp[wlane] = dp + (c0*k6.s_w[m] + c1*k6.s_w[10+m] + c2*k6.s_w[5+m])
                                    + (d0*k6.s_w[15+m] + d1*(k6.s_w[20+m]+k6.s_w[25+m]) + d2*k6.s_w[30+m]);
            } else if (wlane >= 16) {
                int l = wlane - 16, a = l >> 2, b = l & 3;
                float sc = (a == b) ? 2.0f : SQRT2_F;
                int idx = tri4_pack(a, b);
                k6.s_G2a[l]  = sc * k6.s_ddesc[18 + idx];
                k6.s_G2da[l] = sc * k6.s_ddescd[18 + idx];
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                int m = wlane >> 2, cc = wlane & 3;
                v4f va  = {k6.s_A2[m*4+0],  k6.s_A2[m*4+1],  k6.s_A2[m*4+2],  k6.s_A2[m*4+3]};
                v4f vg  = {k6.s_G2a[0*4+cc],  k6.s_G2a[1*4+cc],  k6.s_G2a[2*4+cc],  k6.s_G2a[3*4+cc]};
                v4f vad = {k6.s_A2d[m*4+0], k6.s_A2d[m*4+1], k6.s_A2d[m*4+2], k6.s_A2d[m*4+3]};
                v4f vgd = {k6.s_G2da[0*4+cc], k6.s_G2da[1*4+cc], k6.s_G2da[2*4+cc], k6.s_G2da[3*4+cc]};
                k6.s_dA2[wlane] = k6.s_dp[m] * s_pr2[cc*2+0] + k6.s_dp[5 + m] * s_pr2[cc*2+1]
                                + v4f_hsum(__musa_fma_f_bst4_vvv(vad, vgd, __musa_mul_f_bst4_vv(va, vg)));
            } else if (wlane < 28) {
                int id = wlane - 20, a = id >> 1, b = id & 1;
                float gv = 0.0f;
                #pragma unroll
                for (int m = 0; m < 5; ++m) gv += k6.s_A2[m*4+a]*k6.s_dp[b*5+m] + k6.s_A2d[m*4+a]*k6.s_dpd[b*5+m];
                atomicAdd_g(&G[OFF_PR2 + id], gv);
            }
            asm volatile("" ::: "memory");
            if (wlane < 20) {
                float inv_dp = s_inv_dp, ratiop = s_dp_dot * inv_dp;
                int m = wlane >> 2, cc = wlane & 3;
                v4f vw = {s_al2[cc*4+0], s_al2[cc*4+1], s_al2[cc*4+2], s_al2[cc*4+3]};
                v4f vd = {k6.s_dA2[m*4+0], k6.s_dA2[m*4+1], k6.s_dA2[m*4+2], k6.s_dA2[m*4+3]};
                float dm = k6.s_dA2[wlane] + v4f_hsum(__musa_mul_f_bst4_vv(vd, vw));
                float dS_dot = ws_dS_dot[i * 40 + 20 + wlane];
                ws_dS[i * 40 + 20 + wlane] = dm * inv_dp - dS_dot * ratiop;
            }
            if (wlane < 16) {
                int a = wlane >> 2, b = wlane & 3;
                float g2 = 0.0f;
                #pragma unroll
                for (int m = 0; m < 5; ++m) g2 += s_M[20+m*4+a]*k6.s_dA2[m*4+b] + s_Md[20+m*4+a]*k6.s_dA2d[m*4+b];
                atomicAdd_g(&G[OFF_AL2 + wlane], g2);
            }
        } else if (warp_id == 2) {
            if (wlane < 8) {
                float inv_d0 = s_inv_d0, ratio0 = s_d0_dot * inv_d0;
                ws_dS[i * 40 + wlane] = (k6.s_ddesc[wlane] - k6.s_ddescd[wlane] * ratio0) * inv_d0;
            }
        }
    }
    #undef desc_inv_std
    #undef atom_row_ptr
    #undef atom_deg
    #undef atom_type_local
    #undef atom_inv_div0
    #undef atom_inv_divp
    #undef edge_src
    #undef edge_g0
    #undef edge_g1
    #undef ws_phi
    #undef ws_phi_dr
    #undef ws_M
    #undef ws_e_raw
    #undef ws_F
    #undef atom_f_target
    #undef ws_z0
    #undef ws_z1
    #undef ws_z2
    #undef ws_v
    #undef ws_metrics
    #undef ws_x0_dot
    #undef ws_h0_dot
    #undef ws_h1_dot
    #undef ws_h2_dot
    #undef ws_dz0
    #undef ws_dz0_dot
    #undef ws_dz1
    #undef ws_dz1_dot
    #undef ws_dz2
    #undef ws_dz2_dot
    #undef ws_dS
    #undef ws_dS_dot
    #undef ws_alpha_out
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k56_jvp_node_dual_vjp(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ G,
    const K56Ptrs* __restrict__ p, float f_grad_scale, int atom_off, int edge_off,
    int N, int max_N, int accum_metrics, float eta_hi, float eta_lo, float e_grad_scale, int step_off
) {
    k56_jvp_node_dual_vjp_impl<24>(W, WT, G, p, f_grad_scale, atom_off, edge_off,
        N, max_N, accum_metrics, eta_hi, eta_lo, e_grad_scale, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k56_jvp_node_dual_vjp_384(
    const float* __restrict__ W, const float* __restrict__ WT, float* __restrict__ G,
    const K56Ptrs* __restrict__ p, float f_grad_scale, int atom_off, int edge_off,
    int N, int max_N, int accum_metrics, float eta_hi, float eta_lo, float e_grad_scale, int step_off
) {
    k56_jvp_node_dual_vjp_impl<12, 1>(W, WT, G, p, f_grad_scale, atom_off, edge_off,
        N, max_N, accum_metrics, eta_hi, eta_lo, e_grad_scale, step_off);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k56_384_fhff(
    const float* W, const float* WT, float* G, const K56Ptrs* p, float fgs,
    int ao, int eo, int N, int mb, int am, float eh, float el, float egs, int so
) { k56_jvp_node_dual_vjp_impl<12, 1, 1>(W, WT, G, p, fgs, ao, eo, N, mb, am, eh, el, egs, so); }
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k56_768_fhff(
    const float* W, const float* WT, float* G, const K56Ptrs* p, float fgs,
    int ao, int eo, int N, int mb, int am, float eh, float el, float egs, int so
) { k56_jvp_node_dual_vjp_impl<24, 0, 1>(W, WT, G, p, fgs, ao, eo, N, mb, am, eh, el, egs, so); }
// ============================================================================
// Step 2: Super-Fused K6b(+Adam+WT) + K7 (2-Sync, Div-Free, addrspace(1) K67Ptrs)
//         + Ultra-Compact 2-Block 256-Thread K8_small!
// ============================================================================

#ifndef G_PTR
#define G_PTR(T) T __attribute__((address_space(1)))*
typedef float v4f __attribute__((ext_vector_type(4)));
typedef int   v2i __attribute__((ext_vector_type(2)));
#endif

struct K6bAdamPtrs {
    G_PTR(float) W;
    G_PTR(float) WT;
    G_PTR(float) M;
    G_PTR(float) V;
    G_PTR(unsigned short) W_bf16;
    G_PTR(unsigned short) WT_bf16;
    float beta1;
    float beta2;
    float eps;
    float pad;
};

struct K67Ptrs {
    G_PTR(const v2i)   edge_sd;
    G_PTR(const v4f)   edge_g0;
    G_PTR(const v4f)   edge_g1;
    G_PTR(const float) ws_rbf;
    G_PTR(const float) ws_drbf;
    G_PTR(const float) ws_go;
    G_PTR(const float) ws_dgo;
    G_PTR(const float) ws_v;
    G_PTR(const float) ws_dS;
    G_PTR(const float) ws_dS_dot;
    G_PTR(float)       G_stripe;
    G_PTR(const PersStep) steps_g;
    G_PTR(const int)      g_state;
};

struct K8Ptrs {
    G_PTR(float) W;
    G_PTR(float) WT;
    G_PTR(float) G;
    G_PTR(float) M;
    G_PTR(float) V;
    G_PTR(unsigned short) W_bf16;
    G_PTR(unsigned short) WT_bf16;
    G_PTR(float) pf_g;
    G_PTR(float) pf_v;
    G_PTR(float) pf_h;
    G_PTR(float) pf_th_gam;
    G_PTR(float) pf_th_bet;
    G_PTR(float) pf_gamma;
    G_PTR(float) pf_beta;
    G_PTR(float) grad_gam;
    G_PTR(float) grad_bet;
    G_PTR(float) G_stripe;
    G_PTR(float) ws_F;
    G_PTR(float) ws_pfw_snap;
    G_PTR(const PersStep) steps_g;
    G_PTR(const int)      g_state;
};

static __device__ __forceinline__ float k6b_adam_store_ret(
    const K6bAdamPtrs* __restrict__ ap,
    int w_idx, float g, float step_size, float inv_sqrt_bc2
) {
    float b1 = ap->beta1, b2 = ap->beta2, eps = ap->eps;
    float m0 = ap->M[w_idx], v0 = ap->V[w_idx], w0 = ap->W[w_idx];
    float m = b1 * m0 + (1.0f - b1) * g;
    float v = b2 * v0 + (1.0f - b2) * g * g;
    ap->M[w_idx] = m; ap->V[w_idx] = v;
    float wn = w0 - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
    ap->W[w_idx] = wn;
    return wn;
}
static __device__ __forceinline__ void k6b_adam_dual_store_ret(
    const K6bAdamPtrs* __restrict__ ap,
    int idx0, float g0, int idx1, float g1,
    float step_size, float inv_sqrt_bc2,
    float& wn0, float& wn1
) {
    float b1 = ap->beta1, b2 = ap->beta2, eps = ap->eps;
    float b1c = 1.0f - b1, b2c = 1.0f - b2;
    float m0 = ap->M[idx0], v0 = ap->V[idx0], w0 = ap->W[idx0];
    float m1 = ap->M[idx1], v1 = ap->V[idx1], w1 = ap->W[idx1];
    m0 = b1 * m0 + b1c * g0; v0 = b2 * v0 + b2c * g0 * g0;
    m1 = b1 * m1 + b1c * g1; v1 = b2 * v1 + b2c * g1 * g1;
    ap->M[idx0] = m0; ap->V[idx0] = v0;
    ap->M[idx1] = m1; ap->V[idx1] = v1;
    wn0 = w0 - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
    wn1 = w1 - step_size * (m1 * rcpf(sqrtf(v1) * inv_sqrt_bc2 + eps));
    ap->W[idx0] = wn0; ap->W[idx1] = wn1;
}

static __device__ __forceinline__ void k6b_adam_store(
    const K6bAdamPtrs* __restrict__ ap,
    int w_idx, float g, float step_size, float inv_sqrt_bc2,
    int wt_idx
) {
    float wn = k6b_adam_store_ret(ap, w_idx, g, step_size, inv_sqrt_bc2);
    if (wt_idx >= 0) ap->WT[wt_idx] = wn;
}

// Ultra-Fast 53-Block 16x32 dot4 K6b (51 matrix + 2 bias blocks, 59 regs, 0 B spill, Coalesced SMEM WT!)
template<typename SmemF, int F16_W = 0>
static __device__ __forceinline__ void run_k6b_block(
    SmemF& smf,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    float* __restrict__ G,
    const K6bAdamPtrs* __restrict__ ap,
    float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int gbid, int tid, int N, int split_n
) {
    int sn  = (split_n == 1) ? 0 : (gbid / 53);
    int bid = gbid - sn * 53;
    int n_beg = (split_n == 1) ? 0 : ((N * sn) / split_n);
    int n_end = (split_n == 1) ? N : ((N * (sn + 1)) / split_n);
    if (n_beg >= n_end) return;

    if (bid < 51) {
        const float *A, *Ad, *B, *Bd;
        int R, C = 96, g_base, wbf_base, wt_base, wt_stride, tile_r, tile_c;
        if (bid < 15) {
            A = ws_x0; Ad = ws_x0_dot; B = ws_dz0; Bd = ws_dz0_dot;
            R = 70; g_base = OFF_FW0; wbf_base = OFF_WBF0; wt_base = OFF_WT0; wt_stride = 72;
            int q = div3_u512(bid); tile_r = q * 16; tile_c = (bid - q * 3) * 32;
        } else if (bid < 33) {
            int b1 = bid - 15;
            A = ws_h0; Ad = ws_h0_dot; B = ws_dz1; Bd = ws_dz1_dot;
            R = 96; g_base = OFF_FW1; wbf_base = OFF_WBF1; wt_base = OFF_WT1; wt_stride = 96;
            int q = div3_u512(b1); tile_r = q * 16; tile_c = (b1 - q * 3) * 32;
        } else {
            int b2 = bid - 33;
            A = ws_h1; Ad = ws_h1_dot; B = ws_dz2; Bd = ws_dz2_dot;
            R = 96; g_base = OFF_FW2; wbf_base = OFF_WBF2; wt_base = OFF_WT2; wt_stride = 96;
            int q = div3_u512(b2); tile_r = q * 16; tile_c = (b2 - q * 3) * 32;
        }

        int lr = tid >> 4, lc = tid & 15;
        int gr = tile_r + lr, gc0 = tile_c + lc, gc1 = gc0 + 16, ar = tile_r + lc;
        v4f v0 = {0.0f, 0.0f, 0.0f, 0.0f}, v1 = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int n0 = n_beg; n0 < n_end; n0 += 16) {
            int nt = n_end - n0;
            if (nt > 16) nt = 16;
            int ni = n0 + lr;
            if (lr < nt) {
                smf.m.s_A[lc][lr]    = (ar < R) ? A[ni * R + ar]  : 0.0f;
                smf.m.s_Ad[lc][lr]   = (ar < R) ? Ad[ni * R + ar] : 0.0f;
                smf.m.s_B[lc][lr]    = B[ni * C + gc0];
                smf.m.s_Bd[lc][lr]   = Bd[ni * C + gc0];
                smf.m.s_B[lc+16][lr] = B[ni * C + gc1];
                smf.m.s_Bd[lc+16][lr]= Bd[ni * C + gc1];
            } else {
                smf.m.s_A[lc][lr] = 0.0f; smf.m.s_Ad[lc][lr] = 0.0f;
                smf.m.s_B[lc][lr] = 0.0f; smf.m.s_Bd[lc][lr] = 0.0f;
                smf.m.s_B[lc+16][lr] = 0.0f; smf.m.s_Bd[lc+16][lr] = 0.0f;
            }
            __syncthreads();
            const v4f* A4   = reinterpret_cast<const v4f*>(smf.m.s_A[lr]);
            const v4f* Ad4  = reinterpret_cast<const v4f*>(smf.m.s_Ad[lr]);
            const v4f* B04  = reinterpret_cast<const v4f*>(smf.m.s_B[lc]);
            const v4f* B14  = reinterpret_cast<const v4f*>(smf.m.s_B[lc + 16]);
            const v4f* Bd04 = reinterpret_cast<const v4f*>(smf.m.s_Bd[lc]);
            const v4f* Bd14 = reinterpret_cast<const v4f*>(smf.m.s_Bd[lc + 16]);
            {
                v4f xa = A4[0], da = Ad4[0];
                v0 = __musa_fma_f_bst4_vvv(xa, B04[0], v0); v0 = __musa_fma_f_bst4_vvv(da, Bd04[0], v0);
                v1 = __musa_fma_f_bst4_vvv(xa, B14[0], v1); v1 = __musa_fma_f_bst4_vvv(da, Bd14[0], v1);
            }
            if (nt > 4) {
                v4f xa = A4[1], da = Ad4[1];
                v0 = __musa_fma_f_bst4_vvv(xa, B04[1], v0); v0 = __musa_fma_f_bst4_vvv(da, Bd04[1], v0);
                v1 = __musa_fma_f_bst4_vvv(xa, B14[1], v1); v1 = __musa_fma_f_bst4_vvv(da, Bd14[1], v1);
            }
            if (nt > 8) {
                v4f xa = A4[2], da = Ad4[2];
                v0 = __musa_fma_f_bst4_vvv(xa, B04[2], v0); v0 = __musa_fma_f_bst4_vvv(da, Bd04[2], v0);
                v1 = __musa_fma_f_bst4_vvv(xa, B14[2], v1); v1 = __musa_fma_f_bst4_vvv(da, Bd14[2], v1);
            }
            if (nt > 12) {
                v4f xa = A4[3], da = Ad4[3];
                v0 = __musa_fma_f_bst4_vvv(xa, B04[3], v0); v0 = __musa_fma_f_bst4_vvv(da, Bd04[3], v0);
                v1 = __musa_fma_f_bst4_vvv(xa, B14[3], v1); v1 = __musa_fma_f_bst4_vvv(da, Bd14[3], v1);
            }
            __syncthreads();
        }
        float a0 = v4f_hsum(v0), a1 = v4f_hsum(v1);
        if (do_fused_adam) {
            if constexpr (F16_W == 1) {
                if (gr < R) {
                    float wn0, wn1;
                    k6b_adam_dual_store_ret(ap, g_base + gr * C + gc0, a0, g_base + gr * C + gc1, a1,
                                            step_size, inv_sqrt_bc2, wn0, wn1);
                    smf.s_wt[lc][lr]    = wn0;
                    smf.s_wt[lc+16][lr] = wn1;
                    int wb = (bid < 15) ? OFF_WBF0 : ((bid < 33) ? OFF_WBF1 : OFF_WBF2);
                    G_PTR(_Float16) wbf_p = reinterpret_cast<G_PTR(_Float16)>(ap->W_bf16) + wb + gr * C;
                    wbf_p[gc0] = (_Float16)wn0;
                    wbf_p[gc1] = (_Float16)wn1;
                }
                __syncthreads();
                if (ar < R) {
                    float t0 = smf.s_wt[lr][lc], t1 = smf.s_wt[lr + 16][lc];
                    G_PTR(_Float16) wt_p = reinterpret_cast<G_PTR(_Float16)>(ap->WT_bf16) + wt_base;
                    wt_p[(tile_c + lr) * wt_stride + ar]      = (_Float16)t0;
                    wt_p[(tile_c + lr + 16) * wt_stride + ar] = (_Float16)t1;
                }
            } else {
                if (gr < R) {
                    float wn0, wn1;
                    k6b_adam_dual_store_ret(ap, g_base + gr * C + gc0, a0, g_base + gr * C + gc1, a1,
                                            step_size, inv_sqrt_bc2, wn0, wn1);
                    smf.s_wt[lc][lr]    = wn0;
                    smf.s_wt[lc+16][lr] = wn1;
                }
                __syncthreads();
                if (ar < R) {
                    float t0 = smf.s_wt[lr][lc], t1 = smf.s_wt[lr + 16][lc];
                    ap->WT[wt_base + (tile_c + lr) * wt_stride + ar]      = t0;
                    ap->WT[wt_base + (tile_c + lr + 16) * wt_stride + ar] = t1;
                }
            }
        } else if (gr < R) {
            if (split_n == 1) { G[g_base + gr * C + gc0] += a0; G[g_base + gr * C + gc1] += a1; }
            else { atomicAdd_g(&G[g_base + gr * C + gc0], a0); atomicAdd_g(&G[g_base + gr * C + gc1], a1); }
        }
    } else {
        int s = (bid - 51) * 256 + tid;
        if (s >= 385) return;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int g_off = 0;
        if (s < 288) {
            const float* src_dz = (s < 96) ? ws_dz0 : ((s < 192) ? ws_dz1 : ws_dz2);
            int c = (s < 96) ? s : ((s < 192) ? (s - 96) : (s - 192));
            g_off = (s < 96) ? (OFF_FB0 + c) : ((s < 192) ? (OFF_FB1 + c) : (OFF_FB2 + c));
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += src_dz[(i + 0) * 96 + c];
                acc1 += src_dz[(i + 1) * 96 + c];
                acc2 += src_dz[(i + 2) * 96 + c];
                acc3 += src_dz[(i + 3) * 96 + c];
            }
            for (; i < n_end; ++i) acc0 += src_dz[i * 96 + c];
        } else if (s < 384) {
            int r = s - 288; g_off = OFF_FW3 + r;
            float alpha = ws_alpha[0];
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += ws_h2[(i + 0) * 96 + r] * alpha + ws_h2_dot[(i + 0) * 96 + r];
                acc1 += ws_h2[(i + 1) * 96 + r] * alpha + ws_h2_dot[(i + 1) * 96 + r];
                acc2 += ws_h2[(i + 2) * 96 + r] * alpha + ws_h2_dot[(i + 2) * 96 + r];
                acc3 += ws_h2[(i + 3) * 96 + r] * alpha + ws_h2_dot[(i + 3) * 96 + r];
            }
            for (; i < n_end; ++i) acc0 += ws_h2[i * 96 + r] * alpha + ws_h2_dot[i * 96 + r];
        } else {
            if (sn > 0) return;
            g_off = OFF_FB3;
            acc0 = ws_alpha[0] * (float)N;
        }
        float tot = (acc0 + acc1) + (acc2 + acc3);
        if (do_fused_adam) {
            k6b_adam_store(ap, g_off, tot, step_size, inv_sqrt_bc2, -1);
        } else if (split_n == 1) {
            G[g_off] += tot;
        } else {
            atomicAdd_g(&G[g_off], tot);
        }
    }
}


template<typename SmemF16, int F16_W = 0>
static __device__ __forceinline__ void run_k6b_16x16(
    SmemF16& smf,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    float* __restrict__ G,
    const K6bAdamPtrs* __restrict__ ap,
    float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int bid, int tid, int N
) {
    if (N <= 0) return;
    if (bid < 102) {
        const float *A, *Ad, *B, *Bd;
        int R, C = 96, g_base, wbf_base, wt_base, wt_stride, tile_r, tile_c;
        if (bid < 30) {
            A = ws_x0; Ad = ws_x0_dot; B = ws_dz0; Bd = ws_dz0_dot;
            R = 70; g_base = OFF_FW0; wbf_base = OFF_WBF0; wt_base = OFF_WT0; wt_stride = 72;
            int q = div3_u512(bid >> 1); tile_r = q * 16; tile_c = (bid - q * 6) * 16;
        } else if (bid < 66) {
            int b1 = bid - 30;
            A = ws_h0; Ad = ws_h0_dot; B = ws_dz1; Bd = ws_dz1_dot;
            R = 96; g_base = OFF_FW1; wbf_base = OFF_WBF1; wt_base = OFF_WT1; wt_stride = 96;
            int q = div3_u512(b1 >> 1); tile_r = q * 16; tile_c = (b1 - q * 6) * 16;
        } else {
            int b2 = bid - 66;
            A = ws_h1; Ad = ws_h1_dot; B = ws_dz2; Bd = ws_dz2_dot;
            R = 96; g_base = OFF_FW2; wbf_base = OFF_WBF2; wt_base = OFF_WT2; wt_stride = 96;
            int q = div3_u512(b2 >> 1); tile_r = q * 16; tile_c = (b2 - q * 6) * 16;
        }

        int lr = tid >> 4, lc = tid & 15;
        int gr = tile_r + lr, gc = tile_c + lc, ar = tile_r + lc;
        v4f v0 = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma clang loop unroll(disable)
        for (int n0 = 0; n0 < N; n0 += 32) {
            int nt = N - n0;
            if (nt > 32) nt = 32;
            int ni0 = n0 + lr;
            if (lr < nt) {
                smf.m16.s_A[lc][lr]  = (ar < R) ? A[ni0 * R + ar]  : 0.0f;
                smf.m16.s_Ad[lc][lr] = (ar < R) ? Ad[ni0 * R + ar] : 0.0f;
                smf.m16.s_B[lc][lr]  = B[ni0 * C + gc];
                smf.m16.s_Bd[lc][lr] = Bd[ni0 * C + gc];
            } else {
                smf.m16.s_A[lc][lr] = 0.0f; smf.m16.s_Ad[lc][lr] = 0.0f;
                smf.m16.s_B[lc][lr] = 0.0f; smf.m16.s_Bd[lc][lr] = 0.0f;
            }
            if (nt > 16) {
                int ni1 = n0 + 16 + lr;
                if (16 + lr < nt) {
                    smf.m16.s_A[lc][16 + lr]  = (ar < R) ? A[ni1 * R + ar]  : 0.0f;
                    smf.m16.s_Ad[lc][16 + lr] = (ar < R) ? Ad[ni1 * R + ar] : 0.0f;
                    smf.m16.s_B[lc][16 + lr]  = B[ni1 * C + gc];
                    smf.m16.s_Bd[lc][16 + lr] = Bd[ni1 * C + gc];
                } else {
                    smf.m16.s_A[lc][16 + lr] = 0.0f; smf.m16.s_Ad[lc][16 + lr] = 0.0f;
                    smf.m16.s_B[lc][16 + lr] = 0.0f; smf.m16.s_Bd[lc][16 + lr] = 0.0f;
                }
            }
            __syncthreads();
            const v4f* A4  = reinterpret_cast<const v4f*>(smf.m16.s_A[lr]);
            const v4f* Ad4 = reinterpret_cast<const v4f*>(smf.m16.s_Ad[lr]);
            const v4f* B4  = reinterpret_cast<const v4f*>(smf.m16.s_B[lc]);
            const v4f* Bd4 = reinterpret_cast<const v4f*>(smf.m16.s_Bd[lc]);
            int n4 = (nt + 3) >> 2;
            #pragma clang loop unroll(disable)
            for (int k4 = 0; k4 < n4; ++k4) {
                v0 = __musa_fma_f_bst4_vvv(A4[k4],  B4[k4],  v0);
                v0 = __musa_fma_f_bst4_vvv(Ad4[k4], Bd4[k4], v0);
            }
            __syncthreads();
        }
        float a0 = v4f_hsum(v0);
        if (do_fused_adam) {
            if constexpr (F16_W == 1) {
                _Float16* s_wh  = reinterpret_cast<_Float16*>(smf.s_wt16);
                _Float16* s_wth = s_wh + 256;
                _Float16 h0 = (_Float16)0.0f;
                if (gr < R) {
                    float wn0 = k6b_adam_store_ret(ap, g_base + gr * C + gc, a0, step_size, inv_sqrt_bc2);
                    h0 = (_Float16)wn0;
                }
                s_wh[lr * 16 + lc]  = h0;
                s_wth[lc * 16 + lr] = h0;
                __syncthreads();
                if (tid < 32) {
                    int r8 = tid >> 1, c8 = (tid & 1) << 3;
                    if (tile_r + r8 < R) {
                        reinterpret_cast<G_PTR(v8h)>(ap->W_bf16)[(wbf_base + (tile_r + r8) * C + tile_c + c8) >> 3] =
                            reinterpret_cast<const v8h*>(s_wh)[tid];
                    }
                } else if (tid < 64) {
                    int k = tid - 32;
                    int tc = k >> 1, r8 = (k & 1) << 3;
                    if (tile_r + r8 < wt_stride) {
                        reinterpret_cast<G_PTR(v8h)>(ap->WT_bf16)[(wt_base + (tile_c + tc) * wt_stride + tile_r + r8) >> 3] =
                            reinterpret_cast<const v8h*>(s_wth)[k];
                    }
                }
            } else {
                if (gr < R) {
                    float wn0 = k6b_adam_store_ret(ap, g_base + gr * C + gc, a0, step_size, inv_sqrt_bc2);
                    smf.s_wt16[lc][lr] = wn0;
                }
                __syncthreads();
                if (ar < R) {
                    ap->WT[wt_base + (tile_c + lr) * wt_stride + ar] = smf.s_wt16[lr][lc];
                }
            }
        } else if (gr < R) {
            G[g_base + gr * C + gc] += a0;
        }
    } else {
        int s = (bid - 102) * 256 + tid;
        if (s >= 385) return;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int g_off = 0;
        if (s < 288) {
            const float* src_dz = (s < 96) ? ws_dz0 : ((s < 192) ? ws_dz1 : ws_dz2);
            int c = (s < 96) ? s : ((s < 192) ? (s - 96) : (s - 192));
            g_off = (s < 96) ? (OFF_FB0 + c) : ((s < 192) ? (OFF_FB1 + c) : (OFF_FB2 + c));
            int i = 0;
            for (; i + 3 < N; i += 4) {
                acc0 += src_dz[(i + 0) * 96 + c];
                acc1 += src_dz[(i + 1) * 96 + c];
                acc2 += src_dz[(i + 2) * 96 + c];
                acc3 += src_dz[(i + 3) * 96 + c];
            }
            for (; i < N; ++i) acc0 += src_dz[i * 96 + c];
        } else if (s < 384) {
            int r = s - 288; g_off = OFF_FW3 + r;
            float alpha = ws_alpha[0];
            int i = 0;
            for (; i + 3 < N; i += 4) {
                acc0 += ws_h2[(i + 0) * 96 + r] * alpha + ws_h2_dot[(i + 0) * 96 + r];
                acc1 += ws_h2[(i + 1) * 96 + r] * alpha + ws_h2_dot[(i + 1) * 96 + r];
                acc2 += ws_h2[(i + 2) * 96 + r] * alpha + ws_h2_dot[(i + 2) * 96 + r];
                acc3 += ws_h2[(i + 3) * 96 + r] * alpha + ws_h2_dot[(i + 3) * 96 + r];
            }
            for (; i < N; ++i) acc0 += ws_h2[i * 96 + r] * alpha + ws_h2_dot[i * 96 + r];
        } else {
            g_off = OFF_FB3;
            acc0 = ws_alpha[0] * (float)N;
        }
        float tot = (acc0 + acc1) + (acc2 + acc3);
        if (do_fused_adam) {
            k6b_adam_store(ap, g_off, tot, step_size, inv_sqrt_bc2, -1);
        } else {
            G[g_off] += tot;
        }
    }
}

// Fast 8-edge/blk 32-lane/edge K7 (float4 dot4 Stage 3/4!) + 53-blk 16x32 dot4 K6b (small E <= 3000!)
template<int KK_CAP>
static __device__ __forceinline__ void k6b_k7_fused_fast_impl(
    const float* __restrict__ W,
    const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    __shared__ __attribute__((aligned(16))) union {
        union {
            struct {
                __attribute__((aligned(16))) float s_A[16][20];
                __attribute__((aligned(16))) float s_Ad[16][20];
                __attribute__((aligned(16))) float s_B[32][20];
                __attribute__((aligned(16))) float s_Bd[32][20];
            } m;
            float s_wt[32][17];
        } f;
        struct {
            __attribute__((aligned(16))) float s_rw0[16][52];
            __attribute__((aligned(16))) float s_rbf[16][12];
            __attribute__((aligned(16))) float s_drbf[16][12];
            __attribute__((aligned(16))) float s_rh[24][12];
            __attribute__((aligned(16))) float s_drh[24][12];
            __attribute__((aligned(16))) float s_drh0[48][12];
            __attribute__((aligned(16))) float s_ddrh0[48][12];
            __attribute__((aligned(16))) float s_dg[8][12];
            __attribute__((aligned(16))) float s_ddg[8][12];
            __attribute__((aligned(16))) float s_gfreq[16][12];
            float s_acc_w0[3][256];
            float s_acc_w1f[256];
            float s_freqs[16];
            float s_inv_freqs[16];
            float s_rw1[24][9];
            float s_gam[KK_CAP * 8];
            float s_acc_gam[KK_CAP * 8];
            float s_acc_bet[KK_CAP * 8];
            __attribute__((aligned(16))) float s_araw[8][12];
            __attribute__((aligned(16))) float s_bdg[8][12];
            float s_e[8][10];
            int   s_dst[8];
            int   s_pid[8];
            float s_r[8];
        } e;
    } sm;

    int gbid = BID_X;
    int tid = TID_X; // 0..255
    const int k6b_blocks = 53 * split_n;

    if (gbid < k6b_blocks) {
        if (step_off >= 0) {
            const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
            N = st->N;
            step_size = st->step_size;
            inv_sqrt_bc2 = st->inv_sqrt_bc2;
        }
        run_k6b_block(sm.f,
            ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
            ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
            G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        return;
    }

    // ---- 8-edge/block x 32-lane/edge (1 full warp per edge!) K7 (dot4 Stage 3/4, 0 B spill!) ----
    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
        edge_off = st->edge_off;
        E = st->E;
        nb_k7 = st->nb_k7;
    }
    int bid = gbid - k6b_blocks;
    if (E <= 0 || bid >= nb_k7) return;
    int e_tid = tid >> 5; // 0..7 (warp_id)
    int lane  = tid & 31; // 0..31 (wlane)
    int kk8 = K * K * 8;

    // Concurrent 1-LDG.128-per-thread K7 prologue across all 256 threads!
    if (tid < 192) {
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        int kr = div3_u512(tid >> 2);
        reinterpret_cast<float4*>(sm.e.s_rw0[kr])[tid - kr * 12] = v;
    } else if (tid < 240) {
        int o = tid - 192;
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
        int r = o >> 1, c0 = (o & 1) << 2;
        sm.e.s_rw1[r][c0 + 0] = v.x; sm.e.s_rw1[r][c0 + 1] = v.y;
        sm.e.s_rw1[r][c0 + 2] = v.z; sm.e.s_rw1[r][c0 + 3] = v.w;
    } else {
        int f = tid - 240;
        float fk = W[OFF_FREQS + f];
        sm.e.s_freqs[f] = fk;
        sm.e.s_inv_freqs[f] = rcpf(fk);
    }
    for (int k = tid; k < kk8; k += 256) {
        sm.e.s_gam[k] = pf_gamma[k];
        sm.e.s_acc_gam[k] = 0.0f;
        sm.e.s_acc_bet[k] = 0.0f;
    }
    sm.e.s_acc_w0[0][tid] = 0.0f;
    sm.e.s_acc_w0[1][tid] = 0.0f;
    sm.e.s_acc_w0[2][tid] = 0.0f;
    sm.e.s_acc_w1f[tid]   = 0.0f;
    __syncthreads();

    int e_begin = (E * bid) / nb_k7;
    int e_end   = (E * (bid + 1)) / nb_k7;
    if (e_begin >= e_end) return;

    #pragma clang loop unroll(disable)
    for (int base = e_begin; base < e_end; base += 8) {
        int n_t = e_end - base;
        if (n_t > 8) n_t = 8;
        int active = (e_tid < n_t);

        if (active) {
            int e_loc = base + e_tid;
            int e_glb = edge_off + e_loc;
            if (lane == 0) {
                v2i sd = kp->edge_sd[e_glb];
                v4f g0 = kp->edge_g0[e_glb];
                v4f g1 = kp->edge_g1[e_glb];
                int src = sd.x, dst = sd.y;
                float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w;
                float chi = g1.x, dchi = g1.y;
                sm.e.s_dst[e_tid] = dst;
                sm.e.s_r[e_tid]   = g1.z;
                sm.e.s_pid[e_tid] = (int)g1.w;
                G_PTR(const float) wv = kp->ws_v;
                float dx = wv[dst*3+0] - wv[src*3+0];
                float dy = wv[dst*3+1] - wv[src*3+1];
                float dz = wv[dst*3+2] - wv[src*3+2];
                float r_dot = dx * ux + dy * uy + dz * uz;
                sm.e.s_e[e_tid][0] = ux;
                sm.e.s_e[e_tid][1] = uy;
                sm.e.s_e[e_tid][2] = uz;
                sm.e.s_e[e_tid][3] = (dx - r_dot * ux) * inv_r;
                sm.e.s_e[e_tid][4] = (dy - r_dot * uy) * inv_r;
                sm.e.s_e[e_tid][5] = (dz - r_dot * uz) * inv_r;
                sm.e.s_e[e_tid][6] = chi;
                sm.e.s_e[e_tid][7] = dchi;
                sm.e.s_e[e_tid][8] = r_dot;
                sm.e.s_e[e_tid][9] = dchi * r_dot;
            }
            if (lane < 16) sm.e.s_rbf[lane][e_tid]       = kp->ws_rbf[e_loc * 16 + lane];
            else           sm.e.s_drbf[lane - 16][e_tid] = kp->ws_drbf[e_loc * 16 + (lane - 16)];
            asm volatile("" ::: "memory");

            // ZERO-LOOP 32-lane coalesced Stage 2!
            {
                int dst = sm.e.s_dst[e_tid];
                G_PTR(const float) dSi  = kp->ws_dS + dst * 40;
                G_PTR(const float) dSdi = kp->ws_dS_dot + dst * 40;
                float ux  = sm.e.s_e[e_tid][0], uy  = sm.e.s_e[e_tid][1], uz  = sm.e.s_e[e_tid][2];
                float udx = sm.e.s_e[e_tid][3], udy = sm.e.s_e[e_tid][4], udz = sm.e.s_e[e_tid][5];
                int m = lane >> 2;
                float bm, bdm;
                if      (m == 0) { bm = ux;                                  bdm = udx; }
                else if (m == 1) { bm = uy;                                  bdm = udy; }
                else if (m == 2) { bm = uz;                                  bdm = udz; }
                else if (m == 3) { bm = SQRT3_F * ux * uy;                   bdm = SQRT3_F * (uy * udx + ux * udy); }
                else if (m == 4) { bm = SQRT3_F * uy * uz;                   bdm = SQRT3_F * (uz * udy + uy * udz); }
                else if (m == 5) { bm = 0.5f * (2.0f*uz*uz - ux*ux - uy*uy); bdm = -ux*udx - uy*udy + 2.0f*uz*udz; }
                else if (m == 6) { bm = SQRT3_F * ux * uz;                   bdm = SQRT3_F * (uz * udx + ux * udz); }
                else             { bm = 0.5f * SQRT3_F * (ux*ux - uy*uy);    bdm = SQRT3_F * (ux * udx - uy * udy); }
                float s_m  = dSi[8 + lane];
                float sd_m = dSdi[8 + lane];
                float cS  = s_m  * bm;
                float cSd = sd_m * bm;
                float cBd = sd_m * bdm;
                cS  += shfl_down_f(cS, 16);  cS  += shfl_down_f(cS, 8);  cS  += shfl_down_f(cS, 4);
                cSd += shfl_down_f(cSd, 16); cSd += shfl_down_f(cSd, 8); cSd += shfl_down_f(cSd, 4);
                cBd += shfl_down_f(cBd, 16); cBd += shfl_down_f(cBd, 8); cBd += shfl_down_f(cBd, 4);
                if (lane < 8) {
                    float chi = sm.e.s_e[e_tid][6], dchi = sm.e.s_e[e_tid][7];
                    float r_dot = sm.e.s_e[e_tid][8], chi_dot = sm.e.s_e[e_tid][9];
                    float dp = dSi[lane], dpd = dSdi[lane];
                    if (lane < 4) {
                        dp  += chi * cS + chi_dot * cSd + chi * cBd;
                        dpd += chi * cSd;
                    }
                    float dphi_dr = dpd * r_dot;
                    float ar = chi * dp + dchi * dphi_dr;
                    float bd = chi * dphi_dr;
                    float gam = sm.e.s_gam[sm.e.s_pid[e_tid] * 8 + lane];
                    sm.e.s_araw[lane][e_tid] = ar;
                    sm.e.s_bdg[lane][e_tid]  = ar * kp->ws_go[e_loc * 8 + lane] + bd * kp->ws_dgo[e_loc * 8 + lane];
                    sm.e.s_dg[lane][e_tid]   = ar * gam;
                    sm.e.s_ddg[lane][e_tid]  = bd * gam;
                }
            }
            asm volatile("" ::: "memory");

            // Stage 3: 1 SINGLE PASS across lanes 0..23 (ZERO bank conflicts via s_rw0[16][49] & s_rw1[24][9]!)
            if (lane < 24) {
                int j = lane;
                v2f vg = {0.0f, 0.0f}, vv = {0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; k += 2) {
                    v2f r0 = {sm.e.s_rbf[k][e_tid],     sm.e.s_drbf[k][e_tid]};
                    v2f r1 = {sm.e.s_rbf[k + 1][e_tid], sm.e.s_drbf[k + 1][e_tid]};
                    vg = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][24 + j], vv);
                    vg = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][24 + j], vv);
                }
                float rg = vg[0], drg = vg[1], rv = vv[0], drv = vv[1];
                float s = sigmoidf(rg);
                float rsg = rg * s;
                float drsg = s * (1.0f + rg * (1.0f - s));
                float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                sm.e.s_rh[j][e_tid]  = rsg * rv;
                sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;

                const float* w1row = sm.e.s_rw1[j];
                v4f vr = {0.0f, 0.0f, 0.0f, 0.0f}, vd = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int c0 = 0; c0 < 8; c0 += 4) {
                    v4f w1 = {w1row[c0+0], w1row[c0+1], w1row[c0+2], w1row[c0+3]};
                    v4f g  = {sm.e.s_dg[c0+0][e_tid],  sm.e.s_dg[c0+1][e_tid],  sm.e.s_dg[c0+2][e_tid],  sm.e.s_dg[c0+3][e_tid]};
                    v4f dg = {sm.e.s_ddg[c0+0][e_tid], sm.e.s_ddg[c0+1][e_tid], sm.e.s_ddg[c0+2][e_tid], sm.e.s_ddg[c0+3][e_tid]};
                    vr = __musa_fma_f_bst4_vvv(g,  w1, vr);
                    vd = __musa_fma_f_bst4_vvv(dg, w1, vd);
                }
                float d_rh = v4f_hsum(vr), d_drh = v4f_hsum(vd);
                sm.e.s_drh0[j][e_tid]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                sm.e.s_drh0[24 + j][e_tid]  = d_rh * rsg + d_drh * (drsg * drg);
                sm.e.s_ddrh0[j][e_tid]      = d_drh * (drsg * rv);
                sm.e.s_ddrh0[24 + j][e_tid] = d_drh * rsg;
            }
            asm volatile("" ::: "memory");

            // Stage 4: 2x split-K across all 32 lanes (float4 LDS.128 via s_rw0[16][52]!)
            int kf = lane & 15;
            int j4_0 = (lane >> 4) * 6;
            const v4f* row4 = reinterpret_cast<const v4f*>(sm.e.s_rw0[kf]);
            v4f vdr = {0.0f, 0.0f, 0.0f, 0.0f}, vddr = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int j4 = j4_0; j4 < j4_0 + 6; ++j4) {
                v4f w = row4[j4];
                int j = j4 << 2;
                v4f h  = {sm.e.s_drh0[j+0][e_tid],  sm.e.s_drh0[j+1][e_tid],  sm.e.s_drh0[j+2][e_tid],  sm.e.s_drh0[j+3][e_tid]};
                v4f dh = {sm.e.s_ddrh0[j+0][e_tid], sm.e.s_ddrh0[j+1][e_tid], sm.e.s_ddrh0[j+2][e_tid], sm.e.s_ddrh0[j+3][e_tid]};
                vdr  = __musa_fma_f_bst4_vvv(h,  w, vdr);
                vddr = __musa_fma_f_bst4_vvv(dh, w, vddr);
            }
            float dr = v4f_hsum(vdr), ddr = v4f_hsum(vddr);
            dr  += shfl_down_f(dr, 16);
            ddr += shfl_down_f(ddr, 16);
            if (lane < 16) {
                float r_e = sm.e.s_r[e_tid];
                float rb = sm.e.s_rbf[lane][e_tid], drb = sm.e.s_drbf[lane][e_tid];
                float sw = rb * r_e;
                float cw = (drb * r_e + rb) * sm.e.s_inv_freqs[lane];
                sm.e.s_gfreq[lane][e_tid] = dr * cw - ddr * (sm.e.s_freqs[lane] * sw);
            }
        } else {
            if (lane == 0) sm.e.s_pid[e_tid] = -1;
            if (lane < 8) { sm.e.s_araw[lane][e_tid] = 0.0f; sm.e.s_bdg[lane][e_tid] = 0.0f; }
            if (lane < 16) {
                sm.e.s_rbf[lane][e_tid] = 0.0f;
                sm.e.s_gfreq[lane][e_tid] = 0.0f;
            } else {
                sm.e.s_drbf[lane - 16][e_tid] = 0.0f;
            }
            if (lane < 8) { sm.e.s_dg[lane][e_tid] = 0.0f; sm.e.s_ddg[lane][e_tid] = 0.0f; }
            if (lane < 24) {
                sm.e.s_rh[lane][e_tid] = 0.0f; sm.e.s_drh[lane][e_tid] = 0.0f;
                sm.e.s_drh0[lane][e_tid] = 0.0f; sm.e.s_drh0[24 + lane][e_tid] = 0.0f;
                sm.e.s_ddrh0[lane][e_tid] = 0.0f; sm.e.s_ddrh0[24 + lane][e_tid] = 0.0f;
            }
        }
        __syncthreads();

        // Stage 5a: unrolled k4=0..1 + 1-pass Stage 5d (-0.85 us on A08 & G06!)
        {
            int r5 = tid >> 4, c5 = tid & 15;
            const v4f* rb4  = reinterpret_cast<const v4f*>(sm.e.s_rbf[r5]);
            const v4f* drb4 = reinterpret_cast<const v4f*>(sm.e.s_drbf[r5]);
            v4f rb0 = rb4[0], rb1 = rb4[1], drb0 = drb4[0], drb1 = drb4[1];
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 3; ++p) {
                int c = c5 + (p << 4);
                const v4f* h4 = reinterpret_cast<const v4f*>(sm.e.s_drh0[c]);
                const v4f* d4 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[c]);
                v4f vt = __musa_mul_f_bst4_vv(rb0, h4[0]);
                vt = __musa_fma_f_bst4_vvv(drb0, d4[0], vt);
                vt = __musa_fma_f_bst4_vvv(rb1,  h4[1], vt);
                vt = __musa_fma_f_bst4_vvv(drb1, d4[1], vt);
                sm.e.s_acc_w0[p][tid] += v4f_hsum(vt);
            }
        }
        // Stage 5b/5c/5d overlapped with 1-pass Stage 5d!
        if (tid < 192) {
            int w1_r = tid >> 3, w1_c = tid & 7;
            const v4f* rh4  = reinterpret_cast<const v4f*>(sm.e.s_rh[w1_r]);
            const v4f* drh4 = reinterpret_cast<const v4f*>(sm.e.s_drh[w1_r]);
            const v4f* dg4  = reinterpret_cast<const v4f*>(sm.e.s_dg[w1_c]);
            const v4f* ddg4 = reinterpret_cast<const v4f*>(sm.e.s_ddg[w1_c]);
            v4f vt = __musa_mul_f_bst4_vv(rh4[0], dg4[0]);
            vt = __musa_fma_f_bst4_vvv(drh4[0], ddg4[0], vt);
            vt = __musa_fma_f_bst4_vvv(rh4[1],  dg4[1],  vt);
            vt = __musa_fma_f_bst4_vvv(drh4[1], ddg4[1], vt);
            sm.e.s_acc_w1f[tid] += v4f_hsum(vt);
        } else if (tid < 208) {
            const float4* gf4 = reinterpret_cast<const float4*>(sm.e.s_gfreq[tid - 192]);
            float4 s0 = gf4[0], s1 = gf4[1];
            sm.e.s_acc_w1f[tid] += ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
        }
        {
            int s0 = (tid >= 208) ? (tid - 208) : ((tid >= 192) ? (tid - 144) : (tid + 64));
            if (KK_CAP == 16) {
                if (s0 < kk8) {
                    int p = s0 >> 3, c = s0 & 7;
                    const v4f* bdg4 = reinterpret_cast<const v4f*>(sm.e.s_bdg[c]);
                    const v4f* ar4  = reinterpret_cast<const v4f*>(sm.e.s_araw[c]);
                    v4f vm0 = { (sm.e.s_pid[0]==p)?1.0f:0.0f, (sm.e.s_pid[1]==p)?1.0f:0.0f,
                                (sm.e.s_pid[2]==p)?1.0f:0.0f, (sm.e.s_pid[3]==p)?1.0f:0.0f };
                    v4f vm1 = { (sm.e.s_pid[4]==p)?1.0f:0.0f, (sm.e.s_pid[5]==p)?1.0f:0.0f,
                                (sm.e.s_pid[6]==p)?1.0f:0.0f, (sm.e.s_pid[7]==p)?1.0f:0.0f };
                    v4f vgg = __musa_fma_f_bst4_vvv(vm1, bdg4[1], __musa_mul_f_bst4_vv(vm0, bdg4[0]));
                    v4f vgb = __musa_fma_f_bst4_vvv(vm1, ar4[1],  __musa_mul_f_bst4_vv(vm0, ar4[0]));
                    sm.e.s_acc_gam[s0] += v4f_hsum(vgg);
                    sm.e.s_acc_bet[s0] += v4f_hsum(vgb);
                }
            } else {
                for (int s = s0; s < kk8; s += 256) {
                    int p = s >> 3, c = s & 7;
                    float gg = 0.0f, gb = 0.0f;
                    #pragma clang loop unroll(disable)
                    for (int e = 0; e < n_t; ++e) {
                        float mp = (sm.e.s_pid[e] == p) ? 1.0f : 0.0f;
                        gg += mp * sm.e.s_bdg[c][e];
                        gb += mp * sm.e.s_araw[c][e];
                    }
                    sm.e.s_acc_gam[s] += gg;
                    sm.e.s_acc_bet[s] += gb;
                }
            }
        }
        __syncthreads();
    }

    int r5 = tid >> 4, c5 = tid & 15;
    int w0_base = OFF_RAD_W0 + r5 * 48 + c5;
    atomicAdd_g(&G[w0_base + 0],  sm.e.s_acc_w0[0][tid]);
    atomicAdd_g(&G[w0_base + 16], sm.e.s_acc_w0[1][tid]);
    atomicAdd_g(&G[w0_base + 32], sm.e.s_acc_w0[2][tid]);
    if (tid < 192) atomicAdd_g(&G[OFF_RAD_W1 + tid], sm.e.s_acc_w1f[tid]);
    else if (tid < 208) atomicAdd_g(&G[OFF_FREQS + (tid - 192)], sm.e.s_acc_w1f[tid]);
    for (int s = tid; s < kk8; s += 256) {
        float gg = sm.e.s_acc_gam[s], gb = sm.e.s_acc_bet[s];
        if (gg != 0.0f) atomicAdd_g(&grad_gam[s], gg);
        if (gb != 0.0f) atomicAdd_g(&grad_bet[s], gb);
    }
}

template<int KK_CAP>
static __device__ __forceinline__ void k6b_k7_fused_impl(
    const float* __restrict__ W,
    const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    __shared__ __attribute__((aligned(16))) union {
        union {
            struct {
                __attribute__((aligned(16))) float s_A[16][20];
                __attribute__((aligned(16))) float s_Ad[16][20];
                __attribute__((aligned(16))) float s_B[32][20];
                __attribute__((aligned(16))) float s_Bd[32][20];
            } m;
            float s_wt[32][17];
        } f;
        struct {
            __attribute__((aligned(16))) float s_rw0[16][52];
            __attribute__((aligned(16))) float s_rbf[16][20];
            __attribute__((aligned(16))) float s_drbf[16][20];
            __attribute__((aligned(16))) float s_rh[24][20];
            __attribute__((aligned(16))) float s_drh[24][20];
            __attribute__((aligned(16))) float s_drh0[48][20];
            __attribute__((aligned(16))) float s_ddrh0[48][20];
            __attribute__((aligned(16))) float s_dg[8][20];
            __attribute__((aligned(16))) float s_ddg[8][20];
            __attribute__((aligned(16))) float s_gfreq[16][20];
            float s_freqs[16];
            float s_inv_freqs[16];
            float s_rw1[24][9];
            float s_gam[KK_CAP * 8];
            float s_acc_gam[KK_CAP * 8];
            float s_acc_bet[KK_CAP * 8];
            float s_araw[8][17];
            float s_bdg[8][17];
            float s_e[16][10];
            int   s_dst[16];
            int   s_pid[16];
            float s_r[16];
        } e;
    } sm;

    int gbid = BID_X;
    int tid = TID_X;
    int k6b_blocks = 53 * split_n;

    if (gbid < k6b_blocks) {
        if (step_off >= 0) {
            const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
            N = st->N;
            step_size = st->step_size;
            inv_sqrt_bc2 = st->inv_sqrt_bc2;
        }
        run_k6b_block(sm.f,
            ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
            ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
            G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        return;
    }

    // ---- K7 Edge Dual-VJP Blocks (occ=6 <=78 regs, Coalesced 16-lane Stage 2 + dot4 Stage 3/4!) ----
    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
        edge_off = st->edge_off;
        E = st->E;
        nb_k7 = st->nb_k7;
    }
    int bid = gbid - k6b_blocks;
    if (E <= 0 || bid >= nb_k7) return;
    int e_tid = tid >> 4;
    int lane  = tid & 15;
    int kk8 = K * K * 8;

    // Concurrent 1-LDG.128-per-thread K7 prologue across all 256 threads!
    if (tid < 192) {
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        int kr = div3_u512(tid >> 2);
        reinterpret_cast<float4*>(sm.e.s_rw0[kr])[tid - kr * 12] = v;
    } else if (tid < 240) {
        int o = tid - 192;
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
        int r = o >> 1, c0 = (o & 1) << 2;
        sm.e.s_rw1[r][c0 + 0] = v.x; sm.e.s_rw1[r][c0 + 1] = v.y;
        sm.e.s_rw1[r][c0 + 2] = v.z; sm.e.s_rw1[r][c0 + 3] = v.w;
    } else {
        int f = tid - 240;
        float fk = W[OFF_FREQS + f];
        sm.e.s_freqs[f] = fk;
        sm.e.s_inv_freqs[f] = rcpf(fk);
    }
    for (int k = tid; k < kk8; k += 256) {
        sm.e.s_gam[k] = pf_gamma[k];
        if (KK_CAP != 16) { sm.e.s_acc_gam[k] = 0.0f; sm.e.s_acc_bet[k] = 0.0f; }
    }
    __syncthreads();

    int e_begin = (E * bid) / nb_k7;
    int e_end   = (E * (bid + 1)) / nb_k7;
    if (e_begin >= e_end) return;

    float acc_w0_0 = 0.0f, acc_w0_1 = 0.0f, acc_w0_2 = 0.0f;
    float acc_w1 = 0.0f;
    float acc_freq = 0.0f;
    float acc_gam_r = 0.0f, acc_bet_r = 0.0f;
    int s0_5d = (tid >= 208) ? (tid - 208) : ((tid >= 192) ? (tid - 144) : (tid + 64));

    #pragma clang loop unroll(disable)
    for (int base = e_begin; base < e_end; base += 16) {
        int n_t = e_end - base;
        if (n_t > 16) n_t = 16;
        int active = (e_tid < n_t);

        if (active) {
            int e_loc = base + e_tid;
            int e_glb = edge_off + e_loc;
            if (lane == 0) {
                v2i sd = kp->edge_sd[e_glb];
                v4f g0 = kp->edge_g0[e_glb];
                v4f g1 = kp->edge_g1[e_glb];
                int src = sd.x, dst = sd.y;
                float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w;
                float chi = g1.x, dchi = g1.y;
                sm.e.s_dst[e_tid] = dst;
                sm.e.s_r[e_tid]   = g1.z;
                sm.e.s_pid[e_tid] = (int)g1.w;
                G_PTR(const float) vv = kp->ws_v;
                float dx = vv[dst*3+0] - vv[src*3+0];
                float dy = vv[dst*3+1] - vv[src*3+1];
                float dz = vv[dst*3+2] - vv[src*3+2];
                float r_dot = dx * ux + dy * uy + dz * uz;
                sm.e.s_e[e_tid][0] = ux;
                sm.e.s_e[e_tid][1] = uy;
                sm.e.s_e[e_tid][2] = uz;
                sm.e.s_e[e_tid][3] = (dx - r_dot * ux) * inv_r;
                sm.e.s_e[e_tid][4] = (dy - r_dot * uy) * inv_r;
                sm.e.s_e[e_tid][5] = (dz - r_dot * uz) * inv_r;
                sm.e.s_e[e_tid][6] = chi;
                sm.e.s_e[e_tid][7] = dchi;
                sm.e.s_e[e_tid][8] = r_dot;
                sm.e.s_e[e_tid][9] = dchi * r_dot;
            }
            sm.e.s_rbf[lane][e_tid]  = kp->ws_rbf[e_loc * 16 + lane];
            sm.e.s_drbf[lane][e_tid] = kp->ws_drbf[e_loc * 16 + lane];
            asm volatile("" ::: "memory");

            {
                int dst = sm.e.s_dst[e_tid];
                G_PTR(const float) dSi  = kp->ws_dS + dst * 40;
                G_PTR(const float) dSdi = kp->ws_dS_dot + dst * 40;
                float ux  = sm.e.s_e[e_tid][0], uy  = sm.e.s_e[e_tid][1], uz  = sm.e.s_e[e_tid][2];
                float udx = sm.e.s_e[e_tid][3], udy = sm.e.s_e[e_tid][4], udz = sm.e.s_e[e_tid][5];
                int m0 = lane >> 2;
                float bm0, bdm0, bm1, bdm1;
                if (m0 == 0) {
                    bm0 = ux;  bdm0 = udx;
                    bm1 = SQRT3_F * uy * uz; bdm1 = SQRT3_F * (uz * udy + uy * udz);
                } else if (m0 == 1) {
                    bm0 = uy;  bdm0 = udy;
                    bm1 = 0.5f * (2.0f * uz * uz - ux * ux - uy * uy); bdm1 = -ux * udx - uy * udy + 2.0f * uz * udz;
                } else if (m0 == 2) {
                    bm0 = uz;  bdm0 = udz;
                    bm1 = SQRT3_F * ux * uz; bdm1 = SQRT3_F * (uz * udx + ux * udz);
                } else {
                    bm0 = SQRT3_F * ux * uy; bdm0 = SQRT3_F * (uy * udx + ux * udy);
                    bm1 = 0.5f * SQRT3_F * (ux * ux - uy * uy); bdm1 = SQRT3_F * (ux * udx - uy * udy);
                }
                float s0 = dSi[8 + lane],       sd0 = dSdi[8 + lane];
                float s1 = dSi[8 + 16 + lane],  sd1 = dSdi[8 + 16 + lane];
                float cS  = s0  * bm0  + s1  * bm1;
                float cSd = sd0 * bm0  + sd1 * bm1;
                float cBd = sd0 * bdm0 + sd1 * bdm1;
                cS  += shfl_down_f(cS, 8);  cS  += shfl_down_f(cS, 4);
                cSd += shfl_down_f(cSd, 8); cSd += shfl_down_f(cSd, 4);
                cBd += shfl_down_f(cBd, 8); cBd += shfl_down_f(cBd, 4);
                if (lane < 8) {
                    float chi = sm.e.s_e[e_tid][6], dchi = sm.e.s_e[e_tid][7];
                    float r_dot = sm.e.s_e[e_tid][8], chi_dot = sm.e.s_e[e_tid][9];
                    float dp = dSi[lane], dpd = dSdi[lane];
                    if (lane < 4) {
                        dp  += chi * cS + chi_dot * cSd + chi * cBd;
                        dpd += chi * cSd;
                    }
                    float dphi_dr = dpd * r_dot;
                    float ar = chi * dp + dchi * dphi_dr;
                    float bd = chi * dphi_dr;
                    float gam = sm.e.s_gam[sm.e.s_pid[e_tid] * 8 + lane];
                    sm.e.s_araw[lane][e_tid] = ar;
                    sm.e.s_bdg[lane][e_tid]  = ar * kp->ws_go[e_loc * 8 + lane] + bd * kp->ws_dgo[e_loc * 8 + lane];
                    sm.e.s_dg[lane][e_tid]   = ar * gam;
                    sm.e.s_ddg[lane][e_tid]  = bd * gam;
                }
            }
            asm volatile("" ::: "memory");

            // Stage 3: low-VGPR bank-conflict-free s_rw0[16][49] & s_rw1[24][9] -> <=78 regs occ=6!
            int n_pass = (lane < 8) ? 2 : 1;
            #pragma clang loop unroll(disable)
            for (int u = 0; u < n_pass; ++u) {
                int j = lane + u * 16;
                v2f vg = {0.0f, 0.0f}, vv = {0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; k += 2) {
                    v2f r0 = {sm.e.s_rbf[k][e_tid],     sm.e.s_drbf[k][e_tid]};
                    v2f r1 = {sm.e.s_rbf[k + 1][e_tid], sm.e.s_drbf[k + 1][e_tid]};
                    vg = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][24 + j], vv);
                    vg = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][24 + j], vv);
                }
                float rg = vg[0], drg = vg[1], rv = vv[0], drv = vv[1];
                float s = sigmoidf(rg);
                float rsg = rg * s;
                float drsg = s * (1.0f + rg * (1.0f - s));
                float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                sm.e.s_rh[j][e_tid]  = rsg * rv;
                sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;

                float d_rh = 0.0f, d_drh = 0.0f;
                const float* w1row = sm.e.s_rw1[j];
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 8; c += 2) {
                    float w1a = w1row[c], w1b = w1row[c + 1];
                    d_rh  += sm.e.s_dg[c][e_tid]  * w1a + sm.e.s_dg[c + 1][e_tid]  * w1b;
                    d_drh += sm.e.s_ddg[c][e_tid] * w1a + sm.e.s_ddg[c + 1][e_tid] * w1b;
                }
                sm.e.s_drh0[j][e_tid]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                sm.e.s_drh0[24 + j][e_tid]  = d_rh * rsg + d_drh * (drsg * drg);
                sm.e.s_ddrh0[j][e_tid]      = d_drh * (drsg * rv);
                sm.e.s_ddrh0[24 + j][e_tid] = d_drh * rsg;
            }
            asm volatile("" ::: "memory");

            const v4f* row4 = reinterpret_cast<const v4f*>(sm.e.s_rw0[lane]);
            v4f vdr = {0.0f, 0.0f, 0.0f, 0.0f}, vddr = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int j4 = 0; j4 < 12; ++j4) {
                v4f w = row4[j4];
                int j = j4 << 2;
                v4f h  = {sm.e.s_drh0[j+0][e_tid],  sm.e.s_drh0[j+1][e_tid],  sm.e.s_drh0[j+2][e_tid],  sm.e.s_drh0[j+3][e_tid]};
                v4f dh = {sm.e.s_ddrh0[j+0][e_tid], sm.e.s_ddrh0[j+1][e_tid], sm.e.s_ddrh0[j+2][e_tid], sm.e.s_ddrh0[j+3][e_tid]};
                vdr  = __musa_fma_f_bst4_vvv(h,  w, vdr);
                vddr = __musa_fma_f_bst4_vvv(dh, w, vddr);
            }
            float dr = v4f_hsum(vdr), ddr = v4f_hsum(vddr);
            float r_e = sm.e.s_r[e_tid];
            float rb = sm.e.s_rbf[lane][e_tid], drb = sm.e.s_drbf[lane][e_tid];
            float sw = rb * r_e;
            float cw = (drb * r_e + rb) * sm.e.s_inv_freqs[lane];
            sm.e.s_gfreq[lane][e_tid] = dr * cw - ddr * (sm.e.s_freqs[lane] * sw);
        } else {
            if (lane == 0) sm.e.s_pid[e_tid] = -1;
            if (lane < 8) { sm.e.s_araw[lane][e_tid] = 0.0f; sm.e.s_bdg[lane][e_tid] = 0.0f; }
            sm.e.s_rbf[lane][e_tid]   = 0.0f;
            sm.e.s_drbf[lane][e_tid]  = 0.0f;
            sm.e.s_gfreq[lane][e_tid] = 0.0f;
            if (lane < 8) { sm.e.s_dg[lane][e_tid] = 0.0f; sm.e.s_ddg[lane][e_tid] = 0.0f; }
            int n_pass = (lane < 8) ? 2 : 1;
            for (int u = 0; u < n_pass; ++u) {
                int j = lane + u * 16;
                sm.e.s_rh[j][e_tid] = 0.0f; sm.e.s_drh[j][e_tid] = 0.0f;
                sm.e.s_drh0[j][e_tid] = 0.0f; sm.e.s_drh0[24 + j][e_tid] = 0.0f;
                sm.e.s_ddrh0[j][e_tid] = 0.0f; sm.e.s_ddrh0[24 + j][e_tid] = 0.0f;
            }
        }
        __syncthreads();

        // Low-VGPR bst4_vvv Stage 5a: 4-way FP32 burst FMA over p=0..2 -> occ=6, 0 B spill!
        {
            const v4f* rb4  = reinterpret_cast<const v4f*>(sm.e.s_rbf[e_tid]);
            const v4f* drb4 = reinterpret_cast<const v4f*>(sm.e.s_drbf[e_tid]);
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 3; ++p) {
                int c = lane + (p << 4);
                const v4f* h4 = reinterpret_cast<const v4f*>(sm.e.s_drh0[c]);
                const v4f* d4 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[c]);
                v4f vt = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int k4 = 0; k4 < 4; ++k4) {
                    vt = __musa_fma_f_bst4_vvv(rb4[k4],  h4[k4], vt);
                    vt = __musa_fma_f_bst4_vvv(drb4[k4], d4[k4], vt);
                }
                float tot = v4f_hsum(vt);
                if (p == 0) acc_w0_0 += tot;
                else if (p == 1) acc_w0_1 += tot;
                else acc_w0_2 += tot;
            }
        }
        if (tid < 192) {
            int w1_r = tid >> 3, w1_c = tid & 7;
            const v4f* rh4  = reinterpret_cast<const v4f*>(sm.e.s_rh[w1_r]);
            const v4f* drh4 = reinterpret_cast<const v4f*>(sm.e.s_drh[w1_r]);
            const v4f* dg4  = reinterpret_cast<const v4f*>(sm.e.s_dg[w1_c]);
            const v4f* ddg4 = reinterpret_cast<const v4f*>(sm.e.s_ddg[w1_c]);
            v4f vt = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int k4 = 0; k4 < 4; ++k4) {
                vt = __musa_fma_f_bst4_vvv(rh4[k4],  dg4[k4],  vt);
                vt = __musa_fma_f_bst4_vvv(drh4[k4], ddg4[k4], vt);
            }
            acc_w1 += v4f_hsum(vt);
        } else if (tid < 208) {
            const float4* gf4 = reinterpret_cast<const float4*>(sm.e.s_gfreq[tid - 192]);
            float gf = 0.0f;
            #pragma clang loop unroll(disable)
            for (int k4 = 0; k4 < 4; ++k4) {
                float4 s = gf4[k4];
                gf += (s.x + s.y) + (s.z + s.w);
            }
            acc_freq += gf;
        }
        if (KK_CAP == 16) {
            if (s0_5d < kk8) {
                int p = s0_5d >> 3, c = s0_5d & 7;
                float gg = 0.0f, gb = 0.0f;
                #pragma clang loop unroll(disable)
                for (int e = 0; e < n_t; ++e) {
                    float mp = (sm.e.s_pid[e] == p) ? 1.0f : 0.0f;
                    gg += mp * sm.e.s_bdg[c][e];
                    gb += mp * sm.e.s_araw[c][e];
                }
                acc_gam_r += gg;
                acc_bet_r += gb;
            }
        } else {
            for (int s = s0_5d; s < kk8; s += 256) {
                int p = s >> 3, c = s & 7;
                float gg = 0.0f, gb = 0.0f;
                #pragma clang loop unroll(disable)
                for (int e = 0; e < n_t; ++e) {
                    float mp = (sm.e.s_pid[e] == p) ? 1.0f : 0.0f;
                    gg += mp * sm.e.s_bdg[c][e];
                    gb += mp * sm.e.s_araw[c][e];
                }
                sm.e.s_acc_gam[s] += gg;
                sm.e.s_acc_bet[s] += gb;
            }
        }
        __syncthreads();
    }

    if (KK_CAP == 16) {
        G_PTR(float) gs = kp->G_stripe + (bid & 15) * 976;
        int w0_base = 16 + e_tid * 48 + lane;
        atomicAdd_g(&gs[w0_base + 0],  acc_w0_0);
        atomicAdd_g(&gs[w0_base + 16], acc_w0_1);
        atomicAdd_g(&gs[w0_base + 32], acc_w0_2);
        if (tid < 192) atomicAdd_g(&gs[784 + tid], acc_w1);
        else if (tid < 208) atomicAdd_g(&gs[tid - 192], acc_freq);
        if (s0_5d < kk8) {
            G_PTR(float) gs_gb = kp->G_stripe + 15616 + (bid & 7) * 256;
            atomicAdd_g(&gs_gb[s0_5d],       acc_gam_r);
            atomicAdd_g(&gs_gb[128 + s0_5d], acc_bet_r);
        }
    } else {
        int w0_base = OFF_RAD_W0 + e_tid * 48 + lane;
        atomicAdd_g(&G[w0_base + 0],  acc_w0_0);
        atomicAdd_g(&G[w0_base + 16], acc_w0_1);
        atomicAdd_g(&G[w0_base + 32], acc_w0_2);
        if (tid < 192) atomicAdd_g(&G[OFF_RAD_W1 + tid], acc_w1);
        else if (tid < 208) atomicAdd_g(&G[OFF_FREQS + (tid - 192)], acc_freq);
        for (int s = tid; s < kk8; s += 256) {
            atomicAdd_g(&grad_gam[s], sm.e.s_acc_gam[s]);
            atomicAdd_g(&grad_bet[s], sm.e.s_acc_bet[s]);
        }
    }
}

template<int KK_CAP, int USE_16STR, int K6B16, int F16_W = 0>
static __device__ __forceinline__ void k6b_k7_fused_fast_1c_impl(
    const float* __restrict__ W,
    const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    __shared__ __attribute__((aligned(16))) union {
        union {
            struct {
                __attribute__((aligned(16))) float s_A[16][20];
                __attribute__((aligned(16))) float s_Ad[16][20];
                __attribute__((aligned(16))) float s_B[32][20];
                __attribute__((aligned(16))) float s_Bd[32][20];
            } m;
            struct {
                __attribute__((aligned(16))) float s_A[16][36];
                __attribute__((aligned(16))) float s_Ad[16][36];
                __attribute__((aligned(16))) float s_B[16][36];
                __attribute__((aligned(16))) float s_Bd[16][36];
            } m16;
            float s_wt[32][17];
            __attribute__((aligned(16))) float s_wt16[16][17];
        } f;
        struct {
            __attribute__((aligned(16))) float s_rw0[16][52];
            __attribute__((aligned(16))) float s_rbf[16][12];
            __attribute__((aligned(16))) float s_drbf[16][12];
            __attribute__((aligned(16))) float s_rh[24][12];
            __attribute__((aligned(16))) float s_drh[24][12];
            __attribute__((aligned(16))) float s_drh0[48][12];
            __attribute__((aligned(16))) float s_ddrh0[48][12];
            __attribute__((aligned(16))) float s_dg[8][12];
            __attribute__((aligned(16))) float s_ddg[8][12];
            __attribute__((aligned(16))) float s_gfreq[16][12];
            float s_acc_w0_dummy;
            float s_freqs[16];
            float s_inv_freqs[16];
            float s_rw1[24][9];
            float s_gam[KK_CAP * 8];
            float s_acc_gb_dummy;
            __attribute__((aligned(16))) float s_araw[8][12];
            __attribute__((aligned(16))) float s_bdg[8][12];
            float s_e[8][10];
            int   s_dst[8];
            int   s_pid[8];
            float s_r[8];
        } e;
    } sm;

    int gbid = BID_X;
    int tid = TID_X; // 0..255
    const int k6b_blocks = K6B16 ? 104 : (53 * split_n);

    if (gbid < k6b_blocks) {
        if (step_off >= 0) {
            const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
            N = st->N;
            step_size = st->step_size;
            inv_sqrt_bc2 = st->inv_sqrt_bc2;
        }
        if constexpr (K6B16) {
            run_k6b_16x16<decltype(sm.f), F16_W>(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N);
        } else {
            run_k6b_block<decltype(sm.f), F16_W>(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        }
        return;
    }

    // ---- 8-edge/block x 32-lane/edge (1 full warp per edge!) K7 (dot4 Stage 3/4, 0 B spill!) ----
    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
        edge_off = st->edge_off;
        E = st->E;
        nb_k7 = st->nb_k7;
    }
    int bid = gbid - k6b_blocks;
    if (E <= 0 || bid >= nb_k7) return;
    int e_tid = tid >> 5; // 0..7 (warp_id)
    int lane  = tid & 31; // 0..31 (wlane)
    int kk8 = K * K * 8;

    int base = bid << 3;
    int n_t = E - base;
    if (n_t <= 0) return;
    if (n_t > 8) n_t = 8;
    // Concurrent 1-LDG.128-per-thread K7 prologue + coalesced edge preload on tid=240..247!
    if (tid < 192) {
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        int kr = div3_u512(tid >> 2);
        reinterpret_cast<float4*>(sm.e.s_rw0[kr])[tid - kr * 12] = v;
    } else if (tid < 240) {
        int o = tid - 192;
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
        int r = o >> 1, c0 = (o & 1) << 2;
        sm.e.s_rw1[r][c0 + 0] = v.x; sm.e.s_rw1[r][c0 + 1] = v.y;
        sm.e.s_rw1[r][c0 + 2] = v.z; sm.e.s_rw1[r][c0 + 3] = v.w;
    } else {
        int f = tid - 240;
        float fk = W[OFF_FREQS + f];
        sm.e.s_freqs[f] = fk;
        sm.e.s_inv_freqs[f] = rcpf(fk);
        if (f < n_t) {
            int e_glb = edge_off + base + f;
            v2i sd = kp->edge_sd[e_glb]; v4f g0 = kp->edge_g0[e_glb]; v4f g1 = kp->edge_g1[e_glb];
            int src = sd.x, dst = sd.y;
            float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w, chi = g1.x, dchi = g1.y;
            sm.e.s_dst[f] = dst; sm.e.s_r[f] = g1.z; sm.e.s_pid[f] = (int)g1.w;
            G_PTR(const float) wv = kp->ws_v;
            float dx = wv[dst*3+0] - wv[src*3+0], dy = wv[dst*3+1] - wv[src*3+1], dz = wv[dst*3+2] - wv[src*3+2];
            float r_dot = dx * ux + dy * uy + dz * uz;
            sm.e.s_e[f][0] = ux; sm.e.s_e[f][1] = uy; sm.e.s_e[f][2] = uz;
            sm.e.s_e[f][3] = (dx - r_dot * ux) * inv_r; sm.e.s_e[f][4] = (dy - r_dot * uy) * inv_r; sm.e.s_e[f][5] = (dz - r_dot * uz) * inv_r;
            sm.e.s_e[f][6] = chi; sm.e.s_e[f][7] = dchi; sm.e.s_e[f][8] = r_dot; sm.e.s_e[f][9] = dchi * r_dot;
        }
    }
    for (int k = tid; k < kk8; k += 256) {
        sm.e.s_gam[k] = pf_gamma[k];
    }
    __syncthreads();

    {
        int active = (e_tid < n_t);
        if (active) {
            int e_loc = base + e_tid;
            if (lane < 16) sm.e.s_rbf[lane][e_tid]       = kp->ws_rbf[e_loc * 16 + lane];
            else           sm.e.s_drbf[lane - 16][e_tid] = kp->ws_drbf[e_loc * 16 + (lane - 16)];
            asm volatile("" ::: "memory");

            // ZERO-LOOP 32-lane coalesced Stage 2!
            {
                int dst = sm.e.s_dst[e_tid];
                G_PTR(const float) dSi  = kp->ws_dS + dst * 40;
                G_PTR(const float) dSdi = kp->ws_dS_dot + dst * 40;
                float ux  = sm.e.s_e[e_tid][0], uy  = sm.e.s_e[e_tid][1], uz  = sm.e.s_e[e_tid][2];
                float udx = sm.e.s_e[e_tid][3], udy = sm.e.s_e[e_tid][4], udz = sm.e.s_e[e_tid][5];
                int m = lane >> 2;
                float bm, bdm;
                if      (m == 0) { bm = ux;                                  bdm = udx; }
                else if (m == 1) { bm = uy;                                  bdm = udy; }
                else if (m == 2) { bm = uz;                                  bdm = udz; }
                else if (m == 3) { bm = SQRT3_F * ux * uy;                   bdm = SQRT3_F * (uy * udx + ux * udy); }
                else if (m == 4) { bm = SQRT3_F * uy * uz;                   bdm = SQRT3_F * (uz * udy + uy * udz); }
                else if (m == 5) { bm = 0.5f * (2.0f*uz*uz - ux*ux - uy*uy); bdm = -ux*udx - uy*udy + 2.0f*uz*udz; }
                else if (m == 6) { bm = SQRT3_F * ux * uz;                   bdm = SQRT3_F * (uz * udx + ux * udz); }
                else             { bm = 0.5f * SQRT3_F * (ux*ux - uy*uy);    bdm = SQRT3_F * (ux * udx - uy * udy); }
                float s_m  = dSi[8 + lane];
                float sd_m = dSdi[8 + lane];
                float cS  = s_m  * bm;
                float cSd = sd_m * bm;
                float cBd = sd_m * bdm;
                cS  += shfl_down_f(cS, 16);  cS  += shfl_down_f(cS, 8);  cS  += shfl_down_f(cS, 4);
                cSd += shfl_down_f(cSd, 16); cSd += shfl_down_f(cSd, 8); cSd += shfl_down_f(cSd, 4);
                cBd += shfl_down_f(cBd, 16); cBd += shfl_down_f(cBd, 8); cBd += shfl_down_f(cBd, 4);
                if (lane < 8) {
                    float chi = sm.e.s_e[e_tid][6], dchi = sm.e.s_e[e_tid][7];
                    float r_dot = sm.e.s_e[e_tid][8], chi_dot = sm.e.s_e[e_tid][9];
                    float dp = dSi[lane], dpd = dSdi[lane];
                    if (lane < 4) {
                        dp  += chi * cS + chi_dot * cSd + chi * cBd;
                        dpd += chi * cSd;
                    }
                    float dphi_dr = dpd * r_dot;
                    float ar = chi * dp + dchi * dphi_dr;
                    float bd = chi * dphi_dr;
                    float gam = sm.e.s_gam[sm.e.s_pid[e_tid] * 8 + lane];
                    sm.e.s_araw[lane][e_tid] = ar;
                    sm.e.s_bdg[lane][e_tid]  = ar * kp->ws_go[e_loc * 8 + lane] + bd * kp->ws_dgo[e_loc * 8 + lane];
                    sm.e.s_dg[lane][e_tid]   = ar * gam;
                    sm.e.s_ddg[lane][e_tid]  = bd * gam;
                }
            }
            asm volatile("" ::: "memory");

            // Stage 3: 1 SINGLE PASS across lanes 0..23 (ZERO bank conflicts via s_rw0[16][49] & s_rw1[24][9]!)
            if (lane < 24) {
                int j = lane;
                v2f vg = {0.0f, 0.0f}, vv = {0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; k += 2) {
                    v2f r0 = {sm.e.s_rbf[k][e_tid],     sm.e.s_drbf[k][e_tid]};
                    v2f r1 = {sm.e.s_rbf[k + 1][e_tid], sm.e.s_drbf[k + 1][e_tid]};
                    vg = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][24 + j], vv);
                    vg = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][j],      vg);
                    vv = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][24 + j], vv);
                }
                float rg = vg[0], drg = vg[1], rv = vv[0], drv = vv[1];
                float s = sigmoidf(rg);
                float rsg = rg * s;
                float drsg = s * (1.0f + rg * (1.0f - s));
                float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                sm.e.s_rh[j][e_tid]  = rsg * rv;
                sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;

                const float* w1row = sm.e.s_rw1[j];
                v4f vr = {0.0f, 0.0f, 0.0f, 0.0f}, vd = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma clang loop unroll(disable)
                for (int c0 = 0; c0 < 8; c0 += 4) {
                    v4f w1 = {w1row[c0+0], w1row[c0+1], w1row[c0+2], w1row[c0+3]};
                    v4f g  = {sm.e.s_dg[c0+0][e_tid],  sm.e.s_dg[c0+1][e_tid],  sm.e.s_dg[c0+2][e_tid],  sm.e.s_dg[c0+3][e_tid]};
                    v4f dg = {sm.e.s_ddg[c0+0][e_tid], sm.e.s_ddg[c0+1][e_tid], sm.e.s_ddg[c0+2][e_tid], sm.e.s_ddg[c0+3][e_tid]};
                    vr = __musa_fma_f_bst4_vvv(g,  w1, vr);
                    vd = __musa_fma_f_bst4_vvv(dg, w1, vd);
                }
                float d_rh = v4f_hsum(vr), d_drh = v4f_hsum(vd);
                sm.e.s_drh0[j][e_tid]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                sm.e.s_drh0[24 + j][e_tid]  = d_rh * rsg + d_drh * (drsg * drg);
                sm.e.s_ddrh0[j][e_tid]      = d_drh * (drsg * rv);
                sm.e.s_ddrh0[24 + j][e_tid] = d_drh * rsg;
            }
            asm volatile("" ::: "memory");

            // Stage 4: 2x split-K across all 32 lanes (float4 LDS.128 via s_rw0[16][52]!)
            int kf = lane & 15;
            int j4_0 = (lane >> 4) * 6;
            const v4f* row4 = reinterpret_cast<const v4f*>(sm.e.s_rw0[kf]);
            v4f vdr = {0.0f, 0.0f, 0.0f, 0.0f}, vddr = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int j4 = j4_0; j4 < j4_0 + 6; ++j4) {
                v4f w = row4[j4];
                int j = j4 << 2;
                v4f h  = {sm.e.s_drh0[j+0][e_tid],  sm.e.s_drh0[j+1][e_tid],  sm.e.s_drh0[j+2][e_tid],  sm.e.s_drh0[j+3][e_tid]};
                v4f dh = {sm.e.s_ddrh0[j+0][e_tid], sm.e.s_ddrh0[j+1][e_tid], sm.e.s_ddrh0[j+2][e_tid], sm.e.s_ddrh0[j+3][e_tid]};
                vdr  = __musa_fma_f_bst4_vvv(h,  w, vdr);
                vddr = __musa_fma_f_bst4_vvv(dh, w, vddr);
            }
            float dr = v4f_hsum(vdr), ddr = v4f_hsum(vddr);
            dr  += shfl_down_f(dr, 16);
            ddr += shfl_down_f(ddr, 16);
            if (lane < 16) {
                float r_e = sm.e.s_r[e_tid];
                float rb = sm.e.s_rbf[lane][e_tid], drb = sm.e.s_drbf[lane][e_tid];
                float sw = rb * r_e;
                float cw = (drb * r_e + rb) * sm.e.s_inv_freqs[lane];
                sm.e.s_gfreq[lane][e_tid] = dr * cw - ddr * (sm.e.s_freqs[lane] * sw);
            }
        } else {
            if (lane == 0) sm.e.s_pid[e_tid] = -1;
            if (lane < 8) { sm.e.s_araw[lane][e_tid] = 0.0f; sm.e.s_bdg[lane][e_tid] = 0.0f; }
            if (lane < 16) {
                sm.e.s_rbf[lane][e_tid] = 0.0f;
                sm.e.s_gfreq[lane][e_tid] = 0.0f;
            } else {
                sm.e.s_drbf[lane - 16][e_tid] = 0.0f;
            }
            if (lane < 8) { sm.e.s_dg[lane][e_tid] = 0.0f; sm.e.s_ddg[lane][e_tid] = 0.0f; }
            if (lane < 24) {
                sm.e.s_rh[lane][e_tid] = 0.0f; sm.e.s_drh[lane][e_tid] = 0.0f;
                sm.e.s_drh0[lane][e_tid] = 0.0f; sm.e.s_drh0[24 + lane][e_tid] = 0.0f;
                sm.e.s_ddrh0[lane][e_tid] = 0.0f; sm.e.s_ddrh0[24 + lane][e_tid] = 0.0f;
            }
        }
        __syncthreads();

        // Single-Chunk Direct-Atomic Stage 5a/5b/5c/5d (Optional 16-Stripe for G06 ZERO Contention!)
        G_PTR(float) gs = kp->G_stripe + (bid & 15) * 976;
        {
            int r5 = tid >> 4, c5 = tid & 15;
            const v4f* rb4  = reinterpret_cast<const v4f*>(sm.e.s_rbf[r5]);
            const v4f* drb4 = reinterpret_cast<const v4f*>(sm.e.s_drbf[r5]);
            v4f rb0 = rb4[0], rb1 = rb4[1], drb0 = drb4[0], drb1 = drb4[1];
            int w0_base = (USE_16STR ? 16 : OFF_RAD_W0) + r5 * 48 + c5;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 3; ++p) {
                int c = c5 + (p << 4);
                const v4f* h4 = reinterpret_cast<const v4f*>(sm.e.s_drh0[c]);
                const v4f* d4 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[c]);
                v4f vt = __musa_mul_f_bst4_vv(rb0, h4[0]);
                vt = __musa_fma_f_bst4_vvv(drb0, d4[0], vt);
                vt = __musa_fma_f_bst4_vvv(rb1,  h4[1], vt);
                vt = __musa_fma_f_bst4_vvv(drb1, d4[1], vt);
                if constexpr (USE_16STR) atomicAdd_g(&gs[w0_base + (p << 4)], v4f_hsum(vt));
                else                     atomicAdd_g(&G[w0_base + (p << 4)],  v4f_hsum(vt));
            }
        }
        if (tid < 192) {
            int w1_r = tid >> 3, w1_c = tid & 7;
            const v4f* rh4  = reinterpret_cast<const v4f*>(sm.e.s_rh[w1_r]);
            const v4f* drh4 = reinterpret_cast<const v4f*>(sm.e.s_drh[w1_r]);
            const v4f* dg4  = reinterpret_cast<const v4f*>(sm.e.s_dg[w1_c]);
            const v4f* ddg4 = reinterpret_cast<const v4f*>(sm.e.s_ddg[w1_c]);
            v4f vt = __musa_mul_f_bst4_vv(rh4[0], dg4[0]);
            vt = __musa_fma_f_bst4_vvv(drh4[0], ddg4[0], vt);
            vt = __musa_fma_f_bst4_vvv(rh4[1],  dg4[1],  vt);
            vt = __musa_fma_f_bst4_vvv(drh4[1], ddg4[1], vt);
            if constexpr (USE_16STR) atomicAdd_g(&gs[784 + tid],       v4f_hsum(vt));
            else                     atomicAdd_g(&G[OFF_RAD_W1 + tid], v4f_hsum(vt));
        } else if (tid < 208) {
            const float4* gf4 = reinterpret_cast<const float4*>(sm.e.s_gfreq[tid - 192]);
            float4 s0 = gf4[0], s1 = gf4[1];
            float gfv = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
            if constexpr (USE_16STR) atomicAdd_g(&gs[tid - 192],               gfv);
            else                     atomicAdd_g(&G[OFF_FREQS + (tid - 192)],  gfv);
        }
        {
            int s0 = (tid >= 208) ? (tid - 208) : ((tid >= 192) ? (tid - 144) : (tid + 64));
            if (s0 < kk8) {
                int p = s0 >> 3, c = s0 & 7;
                const v4f* bdg4 = reinterpret_cast<const v4f*>(sm.e.s_bdg[c]);
                const v4f* ar4  = reinterpret_cast<const v4f*>(sm.e.s_araw[c]);
                v4f vm0 = { (sm.e.s_pid[0]==p)?1.0f:0.0f, (sm.e.s_pid[1]==p)?1.0f:0.0f,
                            (sm.e.s_pid[2]==p)?1.0f:0.0f, (sm.e.s_pid[3]==p)?1.0f:0.0f };
                v4f vm1 = { (sm.e.s_pid[4]==p)?1.0f:0.0f, (sm.e.s_pid[5]==p)?1.0f:0.0f,
                            (sm.e.s_pid[6]==p)?1.0f:0.0f, (sm.e.s_pid[7]==p)?1.0f:0.0f };
                float gg = v4f_hsum(__musa_fma_f_bst4_vvv(vm1, bdg4[1], __musa_mul_f_bst4_vv(vm0, bdg4[0])));
                float gb = v4f_hsum(__musa_fma_f_bst4_vvv(vm1, ar4[1],  __musa_mul_f_bst4_vv(vm0, ar4[0])));
                if constexpr (USE_16STR) {
                    G_PTR(float) gs_gb = kp->G_stripe + 15616 + (bid & 7) * 256;
                    if (gg != 0.0f) atomicAdd_g(&gs_gb[s0],       gg);
                    if (gb != 0.0f) atomicAdd_g(&gs_gb[128 + s0], gb);
                } else {
                    if (gg != 0.0f) atomicAdd_g(&grad_gam[s0], gg);
                    if (gb != 0.0f) atomicAdd_g(&grad_bet[s0], gb);
                }
            }
        }
    }
}

template<int KK_CAP, int F16_W = 0>
static __device__ __forceinline__ void k6b_k7_fused_1c_impl(
    const float* __restrict__ W,
    const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    __shared__ __attribute__((aligned(16))) union {
        union {
            struct {
                __attribute__((aligned(16))) float s_A[16][20];
                __attribute__((aligned(16))) float s_Ad[16][20];
                __attribute__((aligned(16))) float s_B[32][20];
                __attribute__((aligned(16))) float s_Bd[32][20];
            } m;
            float s_wt[32][17];
        } f;
        struct {
            __attribute__((aligned(16))) float s_rw0[16][52];      // 3328 B
            __attribute__((aligned(16))) float s_rbf[16][20];      // 1280 B
            __attribute__((aligned(16))) float s_drbf[16][20];     // 1280 B
            __attribute__((aligned(16))) float s_rh[24][20];       // 1920 B
            __attribute__((aligned(16))) float s_drh[24][20];      // 1920 B
            __attribute__((aligned(16))) float s_drh0[16][52];     // 3328 B (edge-major -> LDS.128 in St4 & St5a!)
            __attribute__((aligned(16))) float s_ddrh0[16][52];    // 3328 B
            __attribute__((aligned(16))) float s_dg[8][20];        //  640 B (for Stage 5b LDS.128)
            __attribute__((aligned(16))) float s_ddg[8][20];       //  640 B
            __attribute__((aligned(16))) float s_dg_e[16][8];      //  512 B (for Stage 3 LDS.128!)
            __attribute__((aligned(16))) float s_ddg_e[16][8];     //  512 B
            __attribute__((aligned(16))) float s_gfreq[16][20];    // 1280 B
            __attribute__((aligned(16))) float s_rw1[24][12];      // 1152 B (aligned 16 -> LDS.128!)
            float s_freqs[16];
            float s_inv_freqs[16];
            float s_gam[KK_CAP * 8];
            __attribute__((aligned(16))) float s_araw[8][20];      //  640 B
            __attribute__((aligned(16))) float s_bdg[8][20];       //  640 B
            float s_e[16][10];
            int   s_dst[16];
            int   s_pid[16];
            float s_r[16];
        } e;
    } sm;

    int gbid = BID_X;
    int tid = TID_X;
    int k6b_blocks = 53 * split_n;

    if (gbid < k6b_blocks) {
        if (step_off >= 0) {
            const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
            N = st->N;
            step_size = st->step_size;
            inv_sqrt_bc2 = st->inv_sqrt_bc2;
        }
        run_k6b_block<decltype(sm.f), F16_W>(sm.f,
            ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
            ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
            G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        return;
    }

    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
        N = st->N;
        edge_off = st->edge_off;
        E = st->E;
        nb_k7 = st->nb_k7;
    }
    int bid = gbid - k6b_blocks;
    if (E <= 0 || bid >= nb_k7) return;
    int e_tid = tid >> 4;
    int lane  = tid & 15;
    int kk8 = K * K * 8;

    int base = bid << 4;
    int n_t = E - base;
    if (n_t <= 0) return;
    if (n_t > 16) n_t = 16;
    // Concurrent 1-LDG.128 K7 prologue + coalesced edge preload on tid=240..255!
    if (tid < 192) {
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        int kr = div3_u512(tid >> 2);
        reinterpret_cast<float4*>(sm.e.s_rw0[kr])[tid - kr * 12] = v;
    } else if (tid < 240) {
        int o = tid - 192;
        reinterpret_cast<float4*>(sm.e.s_rw1[o >> 1])[o & 1] = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
    } else {
        int f = tid - 240;
        float fk = W[OFF_FREQS + f];
        sm.e.s_freqs[f] = fk;
        sm.e.s_inv_freqs[f] = rcpf(fk);
        if (f < n_t) {
            int e_glb = edge_off + base + f;
            v2i sd = kp->edge_sd[e_glb]; v4f g0 = kp->edge_g0[e_glb]; v4f g1 = kp->edge_g1[e_glb];
            int src = sd.x, dst = sd.y;
            float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w, chi = g1.x, dchi = g1.y;
            sm.e.s_dst[f] = dst; sm.e.s_r[f] = g1.z; sm.e.s_pid[f] = (int)g1.w;
            G_PTR(const float) vv = kp->ws_v;
            float dx = vv[dst*3+0] - vv[src*3+0], dy = vv[dst*3+1] - vv[src*3+1], dz = vv[dst*3+2] - vv[src*3+2];
            float r_dot = dx * ux + dy * uy + dz * uz;
            sm.e.s_e[f][0] = ux; sm.e.s_e[f][1] = uy; sm.e.s_e[f][2] = uz;
            sm.e.s_e[f][3] = (dx - r_dot * ux) * inv_r; sm.e.s_e[f][4] = (dy - r_dot * uy) * inv_r; sm.e.s_e[f][5] = (dz - r_dot * uz) * inv_r;
            sm.e.s_e[f][6] = chi; sm.e.s_e[f][7] = dchi; sm.e.s_e[f][8] = r_dot; sm.e.s_e[f][9] = dchi * r_dot;
        }
    }
    if (tid < kk8) sm.e.s_gam[tid] = pf_gamma[tid];
    __syncthreads();

    {
        int active = (e_tid < n_t);
        if (active) {
            int e_loc = base + e_tid;
            float rb_l  = kp->ws_rbf[e_loc * 16 + lane];
            float drb_l = kp->ws_drbf[e_loc * 16 + lane];
            sm.e.s_rbf[lane][e_tid]  = rb_l;
            sm.e.s_drbf[lane][e_tid] = drb_l;
            asm volatile("" ::: "memory");

            // Stage 2: Coalesced 16-lane dS/dS_dot reduction
            {
                int dst = sm.e.s_dst[e_tid];
                G_PTR(const float) dSi  = kp->ws_dS + dst * 40;
                G_PTR(const float) dSdi = kp->ws_dS_dot + dst * 40;
                float ux  = sm.e.s_e[e_tid][0], uy  = sm.e.s_e[e_tid][1], uz  = sm.e.s_e[e_tid][2];
                float udx = sm.e.s_e[e_tid][3], udy = sm.e.s_e[e_tid][4], udz = sm.e.s_e[e_tid][5];
                int m0 = lane >> 2;
                float bm0, bdm0, bm1, bdm1;
                if (m0 == 0) {
                    bm0 = ux;  bdm0 = udx;
                    bm1 = SQRT3_F * uy * uz; bdm1 = SQRT3_F * (uz * udy + uy * udz);
                } else if (m0 == 1) {
                    bm0 = uy;  bdm0 = udy;
                    bm1 = 0.5f * (2.0f * uz * uz - ux * ux - uy * uy); bdm1 = -ux * udx - uy * udy + 2.0f * uz * udz;
                } else if (m0 == 2) {
                    bm0 = uz;  bdm0 = udz;
                    bm1 = SQRT3_F * ux * uz; bdm1 = SQRT3_F * (uz * udx + ux * udz);
                } else {
                    bm0 = SQRT3_F * ux * uy; bdm0 = SQRT3_F * (uy * udx + ux * udy);
                    bm1 = 0.5f * SQRT3_F * (ux * ux - uy * uy); bdm1 = SQRT3_F * (ux * udx - uy * udy);
                }
                float s0 = dSi[8 + lane],       sd0 = dSdi[8 + lane];
                float s1 = dSi[8 + 16 + lane],  sd1 = dSdi[8 + 16 + lane];
                float cS  = s0  * bm0  + s1  * bm1;
                float cSd = sd0 * bm0  + sd1 * bm1;
                float cBd = sd0 * bdm0 + sd1 * bdm1;
                cS  += shfl_down_f(cS, 8);  cS  += shfl_down_f(cS, 4);
                cSd += shfl_down_f(cSd, 8); cSd += shfl_down_f(cSd, 4);
                cBd += shfl_down_f(cBd, 8); cBd += shfl_down_f(cBd, 4);
                if (lane < 8) {
                    float chi = sm.e.s_e[e_tid][6], dchi = sm.e.s_e[e_tid][7];
                    float r_dot = sm.e.s_e[e_tid][8], chi_dot = sm.e.s_e[e_tid][9];
                    float dp = dSi[lane], dpd = dSdi[lane];
                    if (lane < 4) {
                        dp  += chi * cS + chi_dot * cSd + chi * cBd;
                        dpd += chi * cSd;
                    }
                    float dphi_dr = dpd * r_dot;
                    float ar = chi * dp + dchi * dphi_dr;
                    float bd = chi * dphi_dr;
                    float gam = sm.e.s_gam[sm.e.s_pid[e_tid] * 8 + lane];
                    float dg_v = ar * gam, ddg_v = bd * gam;
                    sm.e.s_araw[lane][e_tid]  = ar;
                    sm.e.s_bdg[lane][e_tid]   = ar * kp->ws_go[e_loc * 8 + lane] + bd * kp->ws_dgo[e_loc * 8 + lane];
                    sm.e.s_dg[lane][e_tid]    = dg_v;
                    sm.e.s_ddg[lane][e_tid]   = ddg_v;
                    sm.e.s_dg_e[e_tid][lane]  = dg_v;
                    sm.e.s_ddg_e[e_tid][lane] = ddg_v;
                }
            }
            asm volatile("" ::: "memory");

            // Stage 3: Pass A (j = 0..15, all 16 lanes) + ZERO-IDLE Pass B (j = 16..23: lane 0..7=rg || lane 8..15=rv!)
            {
                const v4f* dge4  = reinterpret_cast<const v4f*>(sm.e.s_dg_e[e_tid]);
                const v4f* ddge4 = reinterpret_cast<const v4f*>(sm.e.s_ddg_e[e_tid]);
                v4f g0 = dge4[0], g1 = dge4[1], dg0 = ddge4[0], dg1 = ddge4[1];

                // Pass A: j = lane (0..15)
                {
                    int j = lane;
                    v2f vg = {0.0f, 0.0f}, vv = {0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 16; k += 2) {
                        v2f r0 = {sm.e.s_rbf[k][e_tid],     sm.e.s_drbf[k][e_tid]};
                        v2f r1 = {sm.e.s_rbf[k + 1][e_tid], sm.e.s_drbf[k + 1][e_tid]};
                        vg = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][j],      vg);
                        vv = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][24 + j], vv);
                        vg = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][j],      vg);
                        vv = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][24 + j], vv);
                    }
                    float rg = vg[0], drg = vg[1], rv = vv[0], drv = vv[1];
                    float s = sigmoidf(rg);
                    float rsg = rg * s;
                    float drsg = s * (1.0f + rg * (1.0f - s));
                    float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                    sm.e.s_rh[j][e_tid]  = rsg * rv;
                    sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;
                    const v4f* w1v = reinterpret_cast<const v4f*>(sm.e.s_rw1[j]);
                    v4f w1a = w1v[0], w1b = w1v[1];
                    float d_rh  = v4f_hsum(__musa_fma_f_bst4_vvv(g1,  w1b, __musa_mul_f_bst4_vv(g0,  w1a)));
                    float d_drh = v4f_hsum(__musa_fma_f_bst4_vvv(dg1, w1b, __musa_mul_f_bst4_vv(dg0, w1a)));
                    sm.e.s_drh0[e_tid][j]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                    sm.e.s_drh0[e_tid][24 + j]  = d_rh * rsg + d_drh * (drsg * drg);
                    sm.e.s_ddrh0[e_tid][j]      = d_drh * (drsg * rv);
                    sm.e.s_ddrh0[e_tid][24 + j] = d_drh * rsg;
                }

                // Pass B: j = 16..23 -> lane 0..7 computes rg (col 16..23), lane 8..15 computes rv (col 40..47)! 100% active!
                {
                    int col = (lane < 8) ? (16 + lane) : (32 + lane); // 16..23 or 40..47
                    v2f va = {0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 16; k += 2) {
                        v2f r0 = {sm.e.s_rbf[k][e_tid],     sm.e.s_drbf[k][e_tid]};
                        v2f r1 = {sm.e.s_rbf[k + 1][e_tid], sm.e.s_drbf[k + 1][e_tid]};
                        va = __musa_fma_f_bst2_vsv(r0, sm.e.s_rw0[k][col],     va);
                        va = __musa_fma_f_bst2_vsv(r1, sm.e.s_rw0[k + 1][col], va);
                    }
                    float rv  = shfl_down_f(va[0], 8);
                    float drv = shfl_down_f(va[1], 8);
                    if (lane < 8) {
                        int j = 16 + lane;
                        float rg = va[0], drg = va[1];
                        float s = sigmoidf(rg);
                        float rsg = rg * s;
                        float drsg = s * (1.0f + rg * (1.0f - s));
                        float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                        sm.e.s_rh[j][e_tid]  = rsg * rv;
                        sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;
                        const v4f* w1v = reinterpret_cast<const v4f*>(sm.e.s_rw1[j]);
                        v4f w1a = w1v[0], w1b = w1v[1];
                        float d_rh  = v4f_hsum(__musa_fma_f_bst4_vvv(g1,  w1b, __musa_mul_f_bst4_vv(g0,  w1a)));
                        float d_drh = v4f_hsum(__musa_fma_f_bst4_vvv(dg1, w1b, __musa_mul_f_bst4_vv(dg0, w1a)));
                        sm.e.s_drh0[e_tid][j]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                        sm.e.s_drh0[e_tid][24 + j]  = d_rh * rsg + d_drh * (drsg * drg);
                        sm.e.s_ddrh0[e_tid][j]      = d_drh * (drsg * rv);
                        sm.e.s_ddrh0[e_tid][24 + j] = d_drh * rsg;
                    }
                }
            }
            asm volatile("" ::: "memory");

            // Stage 4: 100% LDS.128 (v4f) via edge-major s_drh0[e_tid][0..47]! (12 LDS.128 vs 96 LDS.32!)
            const v4f* row4  = reinterpret_cast<const v4f*>(sm.e.s_rw0[lane]);
            const v4f* h_e4  = reinterpret_cast<const v4f*>(sm.e.s_drh0[e_tid]);
            const v4f* dh_e4 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[e_tid]);
            v4f vdr = {0.0f, 0.0f, 0.0f, 0.0f}, vddr = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int j4 = 0; j4 < 12; ++j4) {
                v4f w = row4[j4];
                vdr  = __musa_fma_f_bst4_vvv(h_e4[j4],  w, vdr);
                vddr = __musa_fma_f_bst4_vvv(dh_e4[j4], w, vddr);
            }
            float dr = v4f_hsum(vdr), ddr = v4f_hsum(vddr);
            float r_e = sm.e.s_r[e_tid];
            float sw = rb_l * r_e;
            float cw = (drb_l * r_e + rb_l) * sm.e.s_inv_freqs[lane];
            sm.e.s_gfreq[lane][e_tid] = dr * cw - ddr * (sm.e.s_freqs[lane] * sw);
        } else {
            if (lane == 0) sm.e.s_pid[e_tid] = -1;
            if (lane < 8) {
                sm.e.s_araw[lane][e_tid] = 0.0f; sm.e.s_bdg[lane][e_tid] = 0.0f;
                sm.e.s_dg[lane][e_tid] = 0.0f;   sm.e.s_ddg[lane][e_tid] = 0.0f;
            }
            sm.e.s_rbf[lane][e_tid]   = 0.0f;
            sm.e.s_drbf[lane][e_tid]  = 0.0f;
            sm.e.s_gfreq[lane][e_tid] = 0.0f;
            sm.e.s_rh[lane][e_tid] = 0.0f; sm.e.s_drh[lane][e_tid] = 0.0f;
            if (lane < 8) { sm.e.s_rh[16+lane][e_tid] = 0.0f; sm.e.s_drh[16+lane][e_tid] = 0.0f; }
            sm.e.s_drh0[e_tid][lane] = 0.0f; sm.e.s_drh0[e_tid][16+lane] = 0.0f; sm.e.s_drh0[e_tid][32+lane] = 0.0f;
            sm.e.s_ddrh0[e_tid][lane] = 0.0f; sm.e.s_ddrh0[e_tid][16+lane] = 0.0f; sm.e.s_ddrh0[e_tid][32+lane] = 0.0f;
        }
        __syncthreads();

        // Stage 5: CONCURRENT 192-thr LDS.128 bst4_svv Stage 5a || 64-thr Stage 5c+5d, then 192-thr Stage 5b!
        G_PTR(float) gs = kp->G_stripe + (bid & 15) * 976;
        if (tid < 192) {
            // Stage 5a: 16 rows x 12 v4f cols = 192 threads, 100% LDS.128!
            int r5  = div3_u512(tid >> 2); // tid / 12 in 0..15
            int c4  = tid - r5 * 12;       // 0..11
            const float* rbr  = sm.e.s_rbf[r5];
            const float* drbr = sm.e.s_drbf[r5];
            v4f vt0 = {0,0,0,0}, vt1 = {0,0,0,0};
            #pragma clang loop unroll(disable)
            for (int e = 0; e < 16; e += 2) {
                const v4f* h0 = reinterpret_cast<const v4f*>(sm.e.s_drh0[e]);
                const v4f* d0 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[e]);
                const v4f* h1 = reinterpret_cast<const v4f*>(sm.e.s_drh0[e + 1]);
                const v4f* d1 = reinterpret_cast<const v4f*>(sm.e.s_ddrh0[e + 1]);
                vt0 = __musa_fma_f_bst4_svv(rbr[e],      h0[c4], vt0);
                vt0 = __musa_fma_f_bst4_svv(drbr[e],     d0[c4], vt0);
                vt1 = __musa_fma_f_bst4_svv(rbr[e + 1],  h1[c4], vt1);
                vt1 = __musa_fma_f_bst4_svv(drbr[e + 1], d1[c4], vt1);
            }
            v4f vt = __musa_add_f_bst4_vv(vt0, vt1);
            int w0_base = 16 + r5 * 48 + (c4 << 2);
            atomicAdd_g(&gs[w0_base + 0], vt[0]);
            atomicAdd_g(&gs[w0_base + 1], vt[1]);
            atomicAdd_g(&gs[w0_base + 2], vt[2]);
            atomicAdd_g(&gs[w0_base + 3], vt[3]);

            // Stage 5b: rad_w1 (24 x 8 = 192 threads!)
            int w1_r = tid >> 3, w1_c = tid & 7;
            const v4f* rh4  = reinterpret_cast<const v4f*>(sm.e.s_rh[w1_r]);
            const v4f* drh4 = reinterpret_cast<const v4f*>(sm.e.s_drh[w1_r]);
            const v4f* dg4  = reinterpret_cast<const v4f*>(sm.e.s_dg[w1_c]);
            const v4f* ddg4 = reinterpret_cast<const v4f*>(sm.e.s_ddg[w1_c]);
            v4f vw1 = {0,0,0,0};
            #pragma clang loop unroll(disable)
            for (int k4 = 0; k4 < 4; ++k4) {
                vw1 = __musa_fma_f_bst4_vvv(rh4[k4],  dg4[k4],  vw1);
                vw1 = __musa_fma_f_bst4_vvv(drh4[k4], ddg4[k4], vw1);
            }
            atomicAdd_g(&gs[784 + tid], v4f_hsum(vw1));
        } else {
            // Threads 192..255 run 5c (freqs, 16 thr) + 5d (grad_gam/bet, up to 128 elems -> 2 elems/thr for K=4, 1..2 for K=3) IN PARALLEL with 5a+5b!
            int lt = tid - 192; // 0..63
            if (lt < 16) {
                const v4f* gf4 = reinterpret_cast<const v4f*>(sm.e.s_gfreq[lt]);
                v4f gs4 = __musa_add_f_bst4_vv(__musa_add_f_bst4_vv(gf4[0], gf4[1]),
                                               __musa_add_f_bst4_vv(gf4[2], gf4[3]));
                atomicAdd_g(&gs[lt], v4f_hsum(gs4));
            }
            G_PTR(float) gs_gb = kp->G_stripe + 15616 + (bid & 7) * 256;
            for (int s0_5d = lt; s0_5d < kk8; s0_5d += 64) {
                int p = s0_5d >> 3, c = s0_5d & 7;
                const v4f* bdg4 = reinterpret_cast<const v4f*>(sm.e.s_bdg[c]);
                const v4f* ar4  = reinterpret_cast<const v4f*>(sm.e.s_araw[c]);
                v4f vgg = {0,0,0,0}, vgb = {0,0,0,0};
                #pragma clang loop unroll(disable)
                for (int k4 = 0; k4 < 4; ++k4) {
                    int e0 = k4 << 2;
                    v4f vm = { (sm.e.s_pid[e0+0]==p)?1.0f:0.0f, (sm.e.s_pid[e0+1]==p)?1.0f:0.0f,
                               (sm.e.s_pid[e0+2]==p)?1.0f:0.0f, (sm.e.s_pid[e0+3]==p)?1.0f:0.0f };
                    vgg = __musa_fma_f_bst4_vvv(vm, bdg4[k4], vgg);
                    vgb = __musa_fma_f_bst4_vvv(vm, ar4[k4],  vgb);
                }
                float ggv = v4f_hsum(vgg), gbv = v4f_hsum(vgb);
                if (ggv != 0.0f) atomicAdd_g(&gs_gb[s0_5d],       ggv);
                if (gbv != 0.0f) atomicAdd_g(&gs_gb[128 + s0_5d], gbv);
            }
        }
    }
}


// ============================================================================
// Wave 49A: MP31 Hardware TF32 Tensor Core (m16n16k16) K6b + K7!
// ============================================================================

static __device__ __forceinline__ float oz_i2f(int u) { union { int i; float f; } x; x.i = u; return x.f; }
static __device__ __forceinline__ int   oz_f2i(float f) { union { int i; float f; } x; x.f = f; return x.i; }

static __device__ __forceinline__ int f32_to_tf32_bits(int u) {
    unsigned uu = (unsigned)u;
    unsigned exp = (uu >> 23) & 0xFFu;
    if (exp == 0xFFu || exp == 0u) return u;
    unsigned r = (uu + 0x0FFFu + ((uu >> 13) & 1u)) & 0xFFFFE000u;
    return (int)r;
}

// Low-register Ozaki-3 FP32-exact (~22-bit mantissa, rel err ~ 1e-6!) m16n16k16 MMA in registers!
// Does ZERO extra SMEM or global loads! Uses only 8 extra temp regs (`tmp[8]`).
static __device__ __forceinline__ void tfmma_m16n16k16_oz3_lowreg(
    float d[8], int fa[8], int fb[8], const int shape
) {
    int tmp[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int bh = f32_to_tf32_bits(fb[k]);
        tmp[k] = oz_f2i(oz_i2f(fb[k]) - oz_i2f(bh));
        fb[k]  = bh;
    }
    __musa_tfmma_m16n16k16_mma((int*)d, fa, fb,  (const int*)d, 0, 0, 0, 0, 0, shape);
    __musa_tfmma_m16n16k16_mma((int*)d, fa, tmp, (const int*)d, 0, 0, 0, 0, 0, shape);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int ah = f32_to_tf32_bits(fa[k]);
        fa[k] = oz_f2i(oz_i2f(fa[k]) - oz_i2f(ah));
    }
    __musa_tfmma_m16n16k16_mma((int*)d, fa, fb,  (const int*)d, 0, 0, 0, 0, 0, shape);
}

template<typename SmemF>
static __device__ __forceinline__ void run_k6b_block_tfmma(
    SmemF& smf,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    float* __restrict__ G,
    const K6bAdamPtrs* __restrict__ ap,
    float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int gbid, int tid, int N, int split_n
) {
    int sn  = (split_n == 1) ? 0 : (gbid / 53);
    int bid = gbid - sn * 53;
    int n_beg = (split_n == 1) ? 0 : ((N * sn) / split_n);
    int n_end = (split_n == 1) ? N : ((N * (sn + 1)) / split_n);
    if (n_beg >= n_end) return;

    if (bid < 51) {
        const float *A, *Ad, *B, *Bd;
        int R, C = 96, g_base, wt_base, wt_stride, tile_r, tile_c;
        if (bid < 15) {
            A = ws_x0; Ad = ws_x0_dot; B = ws_dz0; Bd = ws_dz0_dot;
            R = 70; g_base = OFF_FW0; wt_base = OFF_WT0; wt_stride = 72;
            int q = div3_u512(bid); tile_r = q * 16; tile_c = (bid - q * 3) * 32;
        } else if (bid < 33) {
            int b1 = bid - 15;
            A = ws_h0; Ad = ws_h0_dot; B = ws_dz1; Bd = ws_dz1_dot;
            R = 96; g_base = OFF_FW1; wt_base = OFF_WT1; wt_stride = 96;
            int q = div3_u512(b1); tile_r = q * 16; tile_c = (b1 - q * 3) * 32;
        } else {
            int b2 = bid - 33;
            A = ws_h1; Ad = ws_h1_dot; B = ws_dz2; Bd = ws_dz2_dot;
            R = 96; g_base = OFF_FW2; wt_base = OFF_WT2; wt_stride = 96;
            int q = div3_u512(b2); tile_r = q * 16; tile_c = (b2 - q * 3) * 32;
        }

        // 2-way split-K (32 atoms/iter) x 2 N-halves (0..15, 16..31) = 4 warps active,
        // OR 4-way split-K (64 atoms/iter!) -> needs 96 x 64 floats = 24 KB!
        // Let's use 2-way split-K (KT=32, 96x36 = 13.8 KB <= 23.9 KB!) x 2 N-halves x 2 (primal + dot) = ALL 8 WARPS ACTIVE!!
        //   wid 0: K=[0..15],  N=[0..15],  A  @ B^T
        //   wid 1: K=[0..15],  N=[16..31], A  @ B^T
        //   wid 2: K=[0..15],  N=[0..15],  Ad @ Bd^T
        //   wid 3: K=[0..15],  N=[16..31], Ad @ Bd^T
        //   wid 4: K=[16..31], N=[0..15],  A  @ B^T
        //   wid 5: K=[16..31], N=[16..31], A  @ B^T
        //   wid 6: K=[16..31], N=[0..15],  Ad @ Bd^T
        //   wid 7: K=[16..31], N=[16..31], Ad @ Bd^T
        // ZERO wasted warps! Every warp holds ONE 16x16 accumulator d[8] across the ENTIRE N loop!!
        int lr = tid >> 4, lc = tid & 15;
        int gr = tile_r + lr, gc0 = tile_c + lc, gc1 = gc0 + 16, ar = tile_r + lc;
        int wid = tid >> 5, lane = tid & 31;
        int k_half = wid >> 2;        // 0 or 1 (offset 0 or 16 in K=32)
        int is_dot = (wid >> 1) & 1;  // 0 (A,B) or 1 (Ad,Bd)
        int n_half = wid & 1;         // 0 (B[0..15]) or 1 (B[16..31])

        float d[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = 0.0f;

        unsigned off_r = (lane >> 2) * 36 + (lane & 3);

        #pragma clang loop unroll(disable)
        for (int n0 = n_beg; n0 < n_end; n0 += 32) {
            int nt = n_end - n0;
            if (nt > 32) nt = 32;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int kk = p * 16 + lr;
                int ni = n0 + kk;
                if (kk < nt) {
                    smf.t32.s_A[lc][kk]     = (ar < R) ? A[ni * R + ar]  : 0.0f;
                    smf.t32.s_Ad[lc][kk]    = (ar < R) ? Ad[ni * R + ar] : 0.0f;
                    smf.t32.s_B[lc][kk]     = B[ni * C + gc0];
                    smf.t32.s_Bd[lc][kk]    = Bd[ni * C + gc0];
                    smf.t32.s_B[lc+16][kk]  = B[ni * C + gc1];
                    smf.t32.s_Bd[lc+16][kk] = Bd[ni * C + gc1];
                } else {
                    smf.t32.s_A[lc][kk] = 0.0f; smf.t32.s_Ad[lc][kk] = 0.0f;
                    smf.t32.s_B[lc][kk] = 0.0f; smf.t32.s_Bd[lc][kk] = 0.0f;
                    smf.t32.s_B[lc+16][kk] = 0.0f; smf.t32.s_Bd[lc+16][kk] = 0.0f;
                }
            }
            __syncthreads();
            int a[8], b[8];
            const float* pA = is_dot ? &smf.t32.s_Ad[0][k_half * 16] : &smf.t32.s_A[0][k_half * 16];
            const float* pB = is_dot ? &smf.t32.s_Bd[n_half * 16][k_half * 16] : &smf.t32.s_B[n_half * 16][k_half * 16];
            __musa_tfmma_m16n16k16_ld_a_32_x8(a, 0, (const int*)pA, off_r, 4, 36 * 8);
            __musa_tfmma_m16n16k16_ld_a_32_x8(b, 0, (const int*)pB, off_r, 4, 36 * 8);
            // shape = 1: RC (A @ B^T)!
            __musa_tfmma_m16n16k16_mma((int*)d, a, b, (const int*)d, 0, 0, 0, 0, 0, 1);
            __syncthreads();
        }

        // Store all 8 warps' 16x16 partial tiles into smf.red[4][16][32] (8 KB) and sum 4-way!
        int red_slot = (k_half << 1) | is_dot; // 0..3
        unsigned off_s = (lane >> 3) * 32 + (lane & 7);
        __musa_fmma_m16n16k16_st_c_32_x8((int*)&smf.red[red_slot][0][n_half * 16], off_s, 8, 32 * 4, (const int*)d, 0);
        __syncthreads();

        float a0 = (smf.red[0][lr][lc]    + smf.red[1][lr][lc])    + (smf.red[2][lr][lc]    + smf.red[3][lr][lc]);
        float a1 = (smf.red[0][lr][lc+16] + smf.red[1][lr][lc+16]) + (smf.red[2][lr][lc+16] + smf.red[3][lr][lc+16]);
        __syncthreads(); // before aliasing smf.s_wt!

        if (do_fused_adam) {
            if (gr < R) {
                float wn0, wn1;
                k6b_adam_dual_store_ret(ap, g_base + gr * C + gc0, a0, g_base + gr * C + gc1, a1,
                                        step_size, inv_sqrt_bc2, wn0, wn1);
                smf.s_wt[lc][lr]    = wn0;
                smf.s_wt[lc+16][lr] = wn1;
            }
            __syncthreads();
            if (ar < R) {
                float t0 = smf.s_wt[lr][lc], t1 = smf.s_wt[lr + 16][lc];
                ap->WT[wt_base + (tile_c + lr) * wt_stride + ar]      = t0;
                ap->WT[wt_base + (tile_c + lr + 16) * wt_stride + ar] = t1;
            }
        } else if (gr < R) {
            if (split_n == 1) { G[g_base + gr * C + gc0] += a0; G[g_base + gr * C + gc1] += a1; }
            else { atomicAdd_g(&G[g_base + gr * C + gc0], a0); atomicAdd_g(&G[g_base + gr * C + gc1], a1); }
        }
    } else {
        int s = (bid - 51) * 256 + tid;
        if (s >= 385) return;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int g_off = 0;
        if (s < 288) {
            const float* src_dz = (s < 96) ? ws_dz0 : ((s < 192) ? ws_dz1 : ws_dz2);
            int c = (s < 96) ? s : ((s < 192) ? (s - 96) : (s - 192));
            g_off = (s < 96) ? (OFF_FB0 + c) : ((s < 192) ? (OFF_FB1 + c) : (OFF_FB2 + c));
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += src_dz[(i + 0) * 96 + c]; acc1 += src_dz[(i + 1) * 96 + c];
                acc2 += src_dz[(i + 2) * 96 + c]; acc3 += src_dz[(i + 3) * 96 + c];
            }
            for (; i < n_end; ++i) acc0 += src_dz[i * 96 + c];
        } else if (s < 384) {
            int r = s - 288; g_off = OFF_FW3 + r;
            float alpha = ws_alpha[0];
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += ws_h2[(i + 0) * 96 + r] * alpha + ws_h2_dot[(i + 0) * 96 + r];
                acc1 += ws_h2[(i + 1) * 96 + r] * alpha + ws_h2_dot[(i + 1) * 96 + r];
                acc2 += ws_h2[(i + 2) * 96 + r] * alpha + ws_h2_dot[(i + 2) * 96 + r];
                acc3 += ws_h2[(i + 3) * 96 + r] * alpha + ws_h2_dot[(i + 3) * 96 + r];
            }
            for (; i < n_end; ++i) acc0 += ws_h2[i * 96 + r] * alpha + ws_h2_dot[i * 96 + r];
        } else {
            if (sn > 0) return;
            g_off = OFF_FB3;
            acc0 = ws_alpha[0] * (float)N;
        }
        float tot = (acc0 + acc1) + (acc2 + acc3);
        if (do_fused_adam) k6b_adam_store(ap, g_off, tot, step_size, inv_sqrt_bc2, -1);
        else if (split_n == 1) G[g_off] += tot;
        else atomicAdd_g(&G[g_off], tot);
    }
}


template<typename SmemF, int OZ3 = 0>
static __device__ __forceinline__ void run_k6b_block_tfmma_cr(
    SmemF& smf,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    float* __restrict__ G,
    const K6bAdamPtrs* __restrict__ ap,
    float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int gbid, int tid, int N, int split_n
) {
    int sn  = (split_n == 1) ? 0 : (gbid / 53);
    int bid = gbid - sn * 53;
    int n_beg = (split_n == 1) ? 0 : ((N * sn) / split_n);
    int n_end = (split_n == 1) ? N : ((N * (sn + 1)) / split_n);
    if (n_beg >= n_end) return;

    if (bid < 51) {
        const float *A, *Ad, *B, *Bd;
        int tile_rc; // pack (tile_r << 8) | tile_c into ONE register!!
        if (bid < 15) {
            A = ws_x0; Ad = ws_x0_dot; B = ws_dz0; Bd = ws_dz0_dot;
            int q = div3_u512(bid); tile_rc = ((q * 16) << 8) | ((bid - q * 3) * 32);
        } else if (bid < 33) {
            int b1 = bid - 15;
            A = ws_h0; Ad = ws_h0_dot; B = ws_dz1; Bd = ws_dz1_dot;
            int q = div3_u512(b1); tile_rc = ((q * 16) << 8) | ((b1 - q * 3) * 32);
        } else {
            int b2 = bid - 33;
            A = ws_h1; Ad = ws_h1_dot; B = ws_dz2; Bd = ws_dz2_dot;
            int q = div3_u512(b2); tile_rc = ((q * 16) << 8) | ((b2 - q * 3) * 32);
        }

        float d[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = 0.0f;

        #pragma clang loop unroll(disable)
        for (int n0 = n_beg; n0 < n_end; n0 += 32) {
            int nt = n_end - n0;
            if (nt > 32) nt = 32;
            {
                int b_row = tid >> 3, b_c4 = tid & 7;
                if (b_row < nt) {
                    int offB = (n0 + b_row) * 96 + (tile_rc & 255) + (b_c4 << 2);
                    reinterpret_cast<float4*>(smf.cr32.s_B[b_row])[b_c4]  = *reinterpret_cast<const float4*>(B  + offB);
                    reinterpret_cast<float4*>(smf.cr32.s_Bd[b_row])[b_c4] = *reinterpret_cast<const float4*>(Bd + offB);
                } else {
                    float4 z4 = {0,0,0,0};
                    reinterpret_cast<float4*>(smf.cr32.s_B[b_row])[b_c4]  = z4;
                    reinterpret_cast<float4*>(smf.cr32.s_Bd[b_row])[b_c4] = z4;
                }
            }
            if (bid >= 15) {
                if (tid < 128) {
                    int a_row = tid >> 2, a_c4 = tid & 3;
                    if (a_row < nt) {
                        int offA = (n0 + a_row) * 96 + (tile_rc >> 8) + (a_c4 << 2);
                        reinterpret_cast<float4*>(smf.cr32.s_A[a_row])[a_c4]  = *reinterpret_cast<const float4*>(A  + offA);
                        reinterpret_cast<float4*>(smf.cr32.s_Ad[a_row])[a_c4] = *reinterpret_cast<const float4*>(Ad + offA);
                    } else {
                        float4 z4 = {0,0,0,0};
                        reinterpret_cast<float4*>(smf.cr32.s_A[a_row])[a_c4]  = z4;
                        reinterpret_cast<float4*>(smf.cr32.s_Ad[a_row])[a_c4] = z4;
                    }
                }
            } else {
                // R == 70: 256 threads x 2 passes = 512 elements = 32 x 16, zero float4 register blowup!
                int ar0 = tid >> 4, ac0 = tid & 15;
                int gac = (tile_rc >> 8) + ac0;
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 2; ++p) {
                    int ar = ar0 + (p << 4);
                    bool ok = (ar < nt) && (gac < 70);
                    smf.cr32.s_A[ar][ac0]  = ok ? A[(n0 + ar) * 70 + gac]  : 0.0f;
                    smf.cr32.s_Ad[ar][ac0] = ok ? Ad[(n0 + ar) * 70 + gac] : 0.0f;
                }
            }
            __syncthreads();
            {
                int wid = tid >> 5, lane = tid & 31;
                int k_half = wid >> 2, is_dot = (wid >> 1) & 1, n_half = wid & 1;
                unsigned off_a = (lane >> 3) * 20 + (lane & 7);
                unsigned off_b = (lane >> 3) * 36 + (lane & 7);
                int a[8], b[8];
                const float* pA = is_dot ? &smf.cr32.s_Ad[k_half * 16][0] : &smf.cr32.s_A[k_half * 16][0];
                const float* pB = is_dot ? &smf.cr32.s_Bd[k_half * 16][n_half * 16] : &smf.cr32.s_B[k_half * 16][n_half * 16];
                __musa_matrix_load_fragC(a, 0, (const int*)pA, off_a, 8, 20 * 4, 2, 4);
                __musa_matrix_load_fragC(b, 0, (const int*)pB, off_b, 8, 36 * 4, 2, 4);
                if constexpr (OZ3 == 1) tfmma_m16n16k16_oz3_lowreg(d, a, b, 2);
                else __musa_tfmma_m16n16k16_mma((int*)d, a, b, (const int*)d, 0, 0, 0, 0, 0, 2);
            }
            __syncthreads();
        }
        int wid = tid >> 5, lane = tid & 31;
        int k_half = wid >> 2, is_dot = (wid >> 1) & 1, n_half = wid & 1;

        int red_slot = (k_half << 1) | is_dot;
        unsigned off_s = (lane >> 3) * 32 + (lane & 7);
        __musa_fmma_m16n16k16_st_c_32_x8((int*)&smf.red[red_slot][0][n_half * 16], off_s, 8, 32 * 4, (const int*)d, 0);
        __syncthreads();

        const int C = 96; int R = (bid < 15) ? 70 : 96; int tile_r = tile_rc >> 8, tile_c = tile_rc & 255;
        int g_base    = (bid < 15) ? OFF_FW0 : ((bid < 33) ? OFF_FW1 : OFF_FW2);
        int wt_base   = (bid < 15) ? OFF_WT0 : ((bid < 33) ? OFF_WT1 : OFF_WT2);
        int wt_stride = (bid < 15) ? 72 : 96;
        int lr = tid >> 4, lc = tid & 15;
        int gr = tile_r + lr, gc0 = tile_c + lc, gc1 = gc0 + 16, ar = tile_r + lc;
        float a0 = (smf.red[0][lr][lc]    + smf.red[1][lr][lc])    + (smf.red[2][lr][lc]    + smf.red[3][lr][lc]);
        float a1 = (smf.red[0][lr][lc+16] + smf.red[1][lr][lc+16]) + (smf.red[2][lr][lc+16] + smf.red[3][lr][lc+16]);
        __syncthreads();

        if (do_fused_adam) {
            if (gr < R) {
                float wn0, wn1;
                k6b_adam_dual_store_ret(ap, g_base + gr * C + gc0, a0, g_base + gr * C + gc1, a1,
                                        step_size, inv_sqrt_bc2, wn0, wn1);
                smf.s_wt[lc][lr]    = wn0;
                smf.s_wt[lc+16][lr] = wn1;
            }
            __syncthreads();
            if (ar < R) {
                float t0 = smf.s_wt[lr][lc], t1 = smf.s_wt[lr + 16][lc];
                ap->WT[wt_base + (tile_c + lr) * wt_stride + ar]      = t0;
                ap->WT[wt_base + (tile_c + lr + 16) * wt_stride + ar] = t1;
            }
        } else if (gr < R) {
            if (split_n == 1) { G[g_base + gr * C + gc0] += a0; G[g_base + gr * C + gc1] += a1; }
            else { atomicAdd_g(&G[g_base + gr * C + gc0], a0); atomicAdd_g(&G[g_base + gr * C + gc1], a1); }
        }
    } else {
        int s = (bid - 51) * 256 + tid;
        if (s >= 385) return;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int g_off = 0;
        if (s < 288) {
            const float* src_dz = (s < 96) ? ws_dz0 : ((s < 192) ? ws_dz1 : ws_dz2);
            int c = (s < 96) ? s : ((s < 192) ? (s - 96) : (s - 192));
            g_off = (s < 96) ? (OFF_FB0 + c) : ((s < 192) ? (OFF_FB1 + c) : (OFF_FB2 + c));
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += src_dz[(i + 0) * 96 + c]; acc1 += src_dz[(i + 1) * 96 + c];
                acc2 += src_dz[(i + 2) * 96 + c]; acc3 += src_dz[(i + 3) * 96 + c];
            }
            for (; i < n_end; ++i) acc0 += src_dz[i * 96 + c];
        } else if (s < 384) {
            int r = s - 288; g_off = OFF_FW3 + r;
            float alpha = ws_alpha[0];
            int i = n_beg;
            for (; i + 3 < n_end; i += 4) {
                acc0 += ws_h2[(i + 0) * 96 + r] * alpha + ws_h2_dot[(i + 0) * 96 + r];
                acc1 += ws_h2[(i + 1) * 96 + r] * alpha + ws_h2_dot[(i + 1) * 96 + r];
                acc2 += ws_h2[(i + 2) * 96 + r] * alpha + ws_h2_dot[(i + 2) * 96 + r];
                acc3 += ws_h2[(i + 3) * 96 + r] * alpha + ws_h2_dot[(i + 3) * 96 + r];
            }
            for (; i < n_end; ++i) acc0 += ws_h2[i * 96 + r] * alpha + ws_h2_dot[i * 96 + r];
        } else {
            if (sn > 0) return;
            g_off = OFF_FB3;
            acc0 = ws_alpha[0] * (float)N;
        }
        float tot = (acc0 + acc1) + (acc2 + acc3);
        if (do_fused_adam) k6b_adam_store(ap, g_off, tot, step_size, inv_sqrt_bc2, -1);
        else if (split_n == 1) G[g_off] += tot;
        else atomicAdd_g(&G[g_off], tot);
    }
}


template<typename SmemF, int OZ3 = 0, int F16_W = 0>
static __device__ __forceinline__ void run_k6b_16x16_tfmma_cr(
    SmemF& smf,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    float* __restrict__ G,
    const K6bAdamPtrs* __restrict__ ap,
    float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int bid, int tid, int N
) {
    if (bid < 102) {
        const float *A, *Ad, *B, *Bd;
        int tile_rc;
        if (bid < 30) {
            A = ws_x0; Ad = ws_x0_dot; B = ws_dz0; Bd = ws_dz0_dot;
            int q = div3_u512(bid >> 1); tile_rc = ((q * 16) << 8) | ((bid - q * 6) * 16);
        } else if (bid < 66) {
            int b1 = bid - 30;
            A = ws_h0; Ad = ws_h0_dot; B = ws_dz1; Bd = ws_dz1_dot;
            int q = div3_u512(b1 >> 1); tile_rc = ((q * 16) << 8) | ((b1 - q * 6) * 16);
        } else {
            int b2 = bid - 66;
            A = ws_h1; Ad = ws_h1_dot; B = ws_dz2; Bd = ws_dz2_dot;
            int q = div3_u512(b2 >> 1); tile_rc = ((q * 16) << 8) | ((b2 - q * 6) * 16);
        }
        float d[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = 0.0f;

        #pragma clang loop unroll(disable)
        for (int n0 = 0; n0 < N; n0 += 64) {
            int nt = N - n0;
            if (nt > 64) nt = 64;
            int r64 = tid >> 2, c4 = tid & 3;
            if (r64 < nt) {
                int offB = (n0 + r64) * 96 + (tile_rc & 255) + (c4 << 2);
                reinterpret_cast<float4*>(smf.cr64.s_B[r64])[c4]  = *reinterpret_cast<const float4*>(B  + offB);
                reinterpret_cast<float4*>(smf.cr64.s_Bd[r64])[c4] = *reinterpret_cast<const float4*>(Bd + offB);
            } else {
                float4 z4 = {0,0,0,0};
                reinterpret_cast<float4*>(smf.cr64.s_B[r64])[c4]  = z4;
                reinterpret_cast<float4*>(smf.cr64.s_Bd[r64])[c4] = z4;
            }
            if (bid >= 30) {
                if (r64 < nt) {
                    int offA = (n0 + r64) * 96 + (tile_rc >> 8) + (c4 << 2);
                    reinterpret_cast<float4*>(smf.cr64.s_A[r64])[c4]  = *reinterpret_cast<const float4*>(A  + offA);
                    reinterpret_cast<float4*>(smf.cr64.s_Ad[r64])[c4] = *reinterpret_cast<const float4*>(Ad + offA);
                } else {
                    float4 z4 = {0,0,0,0};
                    reinterpret_cast<float4*>(smf.cr64.s_A[r64])[c4]  = z4;
                    reinterpret_cast<float4*>(smf.cr64.s_Ad[r64])[c4] = z4;
                }
            } else {
                int ar0 = tid >> 4, ac0 = tid & 15;
                int gac = (tile_rc >> 8) + ac0;
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    int ar = ar0 + (p << 4);
                    bool ok = (ar < nt) && (gac < 70);
                    smf.cr64.s_A[ar][ac0]  = ok ? A[(n0 + ar) * 70 + gac]  : 0.0f;
                    smf.cr64.s_Ad[ar][ac0] = ok ? Ad[(n0 + ar) * 70 + gac] : 0.0f;
                }
            }
            __syncthreads();
            {
                int wid = tid >> 5, lane = tid & 31;
                int kq = wid >> 1, is_dot = wid & 1;
                unsigned off = (lane >> 3) * 20 + (lane & 7);
                int a[8], b[8];
                const float* pA = is_dot ? &smf.cr64.s_Ad[kq * 16][0] : &smf.cr64.s_A[kq * 16][0];
                const float* pB = is_dot ? &smf.cr64.s_Bd[kq * 16][0] : &smf.cr64.s_B[kq * 16][0];
                __musa_matrix_load_fragC(a, 0, (const int*)pA, off, 8, 20 * 4, 2, 4);
                __musa_matrix_load_fragC(b, 0, (const int*)pB, off, 8, 20 * 4, 2, 4);
                if constexpr (OZ3 == 1) tfmma_m16n16k16_oz3_lowreg(d, a, b, 2);
                else __musa_tfmma_m16n16k16_mma((int*)d, a, b, (const int*)d, 0, 0, 0, 0, 0, 2);
            }
            __syncthreads();
        }
        {
            int wid = tid >> 5, lane = tid & 31;
            unsigned off_s = (lane >> 3) * 16 + (lane & 7);
            __musa_fmma_m16n16k16_st_c_32_x8((int*)&smf.red8[wid][0][0], off_s, 8, 16 * 4, (const int*)d, 0);
        }
        __syncthreads();
        int lr = tid >> 4, lc = tid & 15;
        float acc = ((smf.red8[0][lr][lc] + smf.red8[1][lr][lc]) + (smf.red8[2][lr][lc] + smf.red8[3][lr][lc]))
                  + ((smf.red8[4][lr][lc] + smf.red8[5][lr][lc]) + (smf.red8[6][lr][lc] + smf.red8[7][lr][lc]));
        __syncthreads();
        int R = (bid < 30) ? 70 : 96; int tile_r = tile_rc >> 8, tile_c = tile_rc & 255;
        int g_base    = (bid < 30) ? OFF_FW0 : ((bid < 66) ? OFF_FW1 : OFF_FW2);
        int wt_base   = (bid < 30) ? OFF_WT0 : ((bid < 66) ? OFF_WT1 : OFF_WT2);
        int wt_stride = (bid < 30) ? 72 : 96;
        int gr = tile_r + lr, gc = tile_c + lc, ar = tile_r + lc;
        if (do_fused_adam) {
            if constexpr (F16_W == 1) {
                int wbf_base = (bid < 30) ? OFF_WBF0 : ((bid < 66) ? OFF_WBF1 : OFF_WBF2);
                _Float16* s_wh  = reinterpret_cast<_Float16*>(smf.s_wt16);
                _Float16* s_wth = s_wh + 256;
                _Float16 h0 = (_Float16)0.0f;
                if (gr < R) {
                    float wn = k6b_adam_store_ret(ap, g_base + gr * 96 + gc, acc, step_size, inv_sqrt_bc2);
                    h0 = (_Float16)wn;
                }
                s_wh[lr * 16 + lc]  = h0;
                s_wth[lc * 16 + lr] = h0;
                __syncthreads();
                if (tid < 32) {
                    int r8 = tid >> 1, c8 = (tid & 1) << 3;
                    if (tile_r + r8 < R) {
                        reinterpret_cast<G_PTR(v8h)>(ap->W_bf16)[(wbf_base + (tile_r + r8) * 96 + tile_c + c8) >> 3] =
                            reinterpret_cast<const v8h*>(s_wh)[tid];
                    }
                } else if (tid < 64) {
                    int k = tid - 32;
                    int tc = k >> 1, r8 = (k & 1) << 3;
                    if (tile_r + r8 < wt_stride) {
                        reinterpret_cast<G_PTR(v8h)>(ap->WT_bf16)[(wt_base + (tile_c + tc) * wt_stride + tile_r + r8) >> 3] =
                            reinterpret_cast<const v8h*>(s_wth)[k];
                    }
                }
            } else {
                if (gr < R) {
                    float wn = k6b_adam_store_ret(ap, g_base + gr * 96 + gc, acc, step_size, inv_sqrt_bc2);
                    smf.s_wt16[lc][lr] = wn;
                }
                __syncthreads();
                if (ar < R) {
                    ap->WT[wt_base + (tile_c + lr) * wt_stride + ar] = smf.s_wt16[lr][lc];
                }
            }
        } else if (gr < R) {
            G[g_base + gr * 96 + gc] += acc;
        }
    } else {
        int s = (bid - 102) * 256 + tid;
        if (s >= 385) return;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int g_off = 0;
        if (s < 288) {
            const float* src_dz = (s < 96) ? ws_dz0 : ((s < 192) ? ws_dz1 : ws_dz2);
            int c = (s < 96) ? s : ((s < 192) ? (s - 96) : (s - 192));
            g_off = (s < 96) ? (OFF_FB0 + c) : ((s < 192) ? (OFF_FB1 + c) : (OFF_FB2 + c));
            int i = 0;
            for (; i + 3 < N; i += 4) {
                acc0 += src_dz[(i + 0) * 96 + c]; acc1 += src_dz[(i + 1) * 96 + c];
                acc2 += src_dz[(i + 2) * 96 + c]; acc3 += src_dz[(i + 3) * 96 + c];
            }
            for (; i < N; ++i) acc0 += src_dz[i * 96 + c];
        } else if (s < 384) {
            int r = s - 288; g_off = OFF_FW3 + r;
            float alpha = ws_alpha[0];
            int i = 0;
            for (; i + 3 < N; i += 4) {
                acc0 += ws_h2[(i + 0) * 96 + r] * alpha + ws_h2_dot[(i + 0) * 96 + r];
                acc1 += ws_h2[(i + 1) * 96 + r] * alpha + ws_h2_dot[(i + 1) * 96 + r];
                acc2 += ws_h2[(i + 2) * 96 + r] * alpha + ws_h2_dot[(i + 2) * 96 + r];
                acc3 += ws_h2[(i + 3) * 96 + r] * alpha + ws_h2_dot[(i + 3) * 96 + r];
            }
            for (; i < N; ++i) acc0 += ws_h2[i * 96 + r] * alpha + ws_h2_dot[i * 96 + r];
        } else {
            g_off = OFF_FB3;
            acc0 = ws_alpha[0] * (float)N;
        }
        float tot = (acc0 + acc1) + (acc2 + acc3);
        if (do_fused_adam) k6b_adam_store(ap, g_off, tot, step_size, inv_sqrt_bc2, -1);
        else G[g_off] += tot;
    }
}

template<int KK_CAP, int USE_TFMMA_K6B = 1, int ONLY_MODE = 0, int USE_16STR = 1, int OZ3_K6B = 0, int OZ3_K7 = 0, int F16_W = 0>
static __device__ __forceinline__ void k6b_k7_fused_1c_tfmma_impl(
    const float* __restrict__ W,
    const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    __shared__ __attribute__((aligned(16))) union {
        union {
            struct {
                __attribute__((aligned(16))) float s_A[16][20];
                __attribute__((aligned(16))) float s_Ad[16][20];
                __attribute__((aligned(16))) float s_B[32][20];
                __attribute__((aligned(16))) float s_Bd[32][20];
            } m;
            struct {
                __attribute__((aligned(16))) float s_A[16][36];
                __attribute__((aligned(16))) float s_Ad[16][36];
                __attribute__((aligned(16))) float s_B[32][36];
                __attribute__((aligned(16))) float s_Bd[32][36];
            } t32;
            struct {
                __attribute__((aligned(16))) float s_A[32][20];
                __attribute__((aligned(16))) float s_Ad[32][20];
                __attribute__((aligned(16))) float s_B[32][36];
                __attribute__((aligned(16))) float s_Bd[32][36];
            } cr32;
            struct {
                __attribute__((aligned(16))) float s_A[64][20];
                __attribute__((aligned(16))) float s_Ad[64][20];
                __attribute__((aligned(16))) float s_B[64][20];
                __attribute__((aligned(16))) float s_Bd[64][20];
            } cr64;
            struct {
                __attribute__((aligned(16))) float s_A[16][36];
                __attribute__((aligned(16))) float s_Ad[16][36];
                __attribute__((aligned(16))) float s_B[16][36];
                __attribute__((aligned(16))) float s_Bd[16][36];
            } m16;
            __attribute__((aligned(16))) float red8[8][16][16];
            __attribute__((aligned(16))) float s_wt16[16][17];
            __attribute__((aligned(16))) float red[4][16][32];
            float s_wt[32][17];
        } f;
        struct {
            __attribute__((aligned(16))) float s_rw0[16][52];      // 3328 B
            __attribute__((aligned(16))) float s_rbf_e[16][20];    // 1280 B (EDGE-MAJOR for TFMMA!)
            __attribute__((aligned(16))) float s_drbf_e[16][20];   // 1280 B
            __attribute__((aligned(16))) float s_rh[24][20];       // 1920 B
            __attribute__((aligned(16))) float s_drh[24][20];      // 1920 B
            __attribute__((aligned(16))) float s_drh0[16][52];     // 3328 B (St3 Z -> St3 bwd -> St4/St5a TFMMA!)
            __attribute__((aligned(16))) float s_ddrh0[16][52];    // 3328 B (St3 dZ -> St3 bwd -> St4/St5a TFMMA!)
            __attribute__((aligned(16))) float s_dg[8][20];        //  640 B
            __attribute__((aligned(16))) float s_ddg[8][20];       //  640 B
            __attribute__((aligned(16))) float s_rw1[24][8];       //  768 B
            float s_freqs[16];
            float s_inv_freqs[16];
            float s_gam[KK_CAP * 8];
            __attribute__((aligned(16))) float s_araw[8][20];      //  640 B
            __attribute__((aligned(16))) float s_bdg[8][20];       //  640 B
            float s_e[16][10];
            int   s_dst[16];
            int   s_pid[16];
            float s_r[16];
        } e; // ~22,608 B <= 24,576 B -> tiny=1!!
    } sm;

    int gbid = BID_X;
    int tid  = TID_X;
    int k6b_blocks = (USE_TFMMA_K6B == 3 || USE_TFMMA_K6B == 4) ? 104 : (53 * split_n);
    if (gbid < k6b_blocks) {
        if constexpr (ONLY_MODE == 1) return;
        if (step_off >= 0) {
            const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
            N = st->N; step_size = st->step_size; inv_sqrt_bc2 = st->inv_sqrt_bc2;
        }
        if constexpr (USE_TFMMA_K6B == 4) {
            run_k6b_16x16<decltype(sm.f), F16_W>(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N);
        } else if constexpr (USE_TFMMA_K6B == 3) {
            run_k6b_16x16_tfmma_cr<decltype(sm.f), OZ3_K6B, F16_W>(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N);
        } else if constexpr (USE_TFMMA_K6B == 2) {
            run_k6b_block_tfmma_cr<decltype(sm.f), OZ3_K6B>(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        } else if constexpr (USE_TFMMA_K6B == 1) {
            run_k6b_block_tfmma(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        } else {
            run_k6b_block(sm.f,
                ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
                ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
                G, ap, step_size, inv_sqrt_bc2, do_fused_adam, gbid, tid, N, split_n);
        }
        return;
    }
    if constexpr (ONLY_MODE == 2) return;

    if (step_off >= 0) {
        const PersStep __attribute__((address_space(1)))* st = kp->steps_g + (kp->g_state[0] + step_off);
        N = st->N; edge_off = st->edge_off; E = st->E; nb_k7 = st->nb_k7;
    }
    int bid = gbid - k6b_blocks;
    if (E <= 0 || bid >= nb_k7) return;
    int e_tid = tid >> 4;
    int lane  = tid & 15;
    int wid   = tid >> 5;
    unsigned wlane = (unsigned)(tid & 31);
    int kk8 = K * K * 8;
    int base = bid << 4;
    int n_t = E - base;
    if (n_t <= 0) return;
    if (n_t > 16) n_t = 16;

    // Prologue + Stage 1 (also preload rbf_e / drbf_e directly into edge-major SMEM!)
    if (tid < 192) {
        float4 v = reinterpret_cast<const float4*>(W + OFF_RAD_W0)[tid];
        int kr = div3_u512(tid >> 2);
        reinterpret_cast<float4*>(sm.e.s_rw0[kr])[tid - kr * 12] = v;
    } else if (tid < 240) {
        int o = tid - 192;
        reinterpret_cast<float4*>(sm.e.s_rw1[o >> 1])[o & 1] = reinterpret_cast<const float4*>(W + OFF_RAD_W1)[o];
    } else {
        int f = tid - 240;
        float fk = W[OFF_FREQS + f];
        sm.e.s_freqs[f] = fk;
        sm.e.s_inv_freqs[f] = rcpf(fk);
        if (f < n_t) {
            int e_glb = edge_off + base + f;
            v2i sd = kp->edge_sd[e_glb]; v4f g0 = kp->edge_g0[e_glb]; v4f g1 = kp->edge_g1[e_glb];
            int src = sd.x, dst = sd.y;
            float ux = g0.x, uy = g0.y, uz = g0.z, inv_r = g0.w, chi = g1.x, dchi = g1.y;
            sm.e.s_dst[f] = dst; sm.e.s_r[f] = g1.z; sm.e.s_pid[f] = (int)g1.w;
            G_PTR(const float) vv = kp->ws_v;
            float dx = vv[dst*3+0] - vv[src*3+0], dy = vv[dst*3+1] - vv[src*3+1], dz = vv[dst*3+2] - vv[src*3+2];
            float r_dot = dx * ux + dy * uy + dz * uz;
            sm.e.s_e[f][0] = ux; sm.e.s_e[f][1] = uy; sm.e.s_e[f][2] = uz;
            sm.e.s_e[f][3] = (dx - r_dot * ux) * inv_r; sm.e.s_e[f][4] = (dy - r_dot * uy) * inv_r; sm.e.s_e[f][5] = (dz - r_dot * uz) * inv_r;
            sm.e.s_e[f][6] = chi; sm.e.s_e[f][7] = dchi; sm.e.s_e[f][8] = r_dot; sm.e.s_e[f][9] = dchi * r_dot;
        } else {
            sm.e.s_pid[f] = -1;
            sm.e.s_r[f] = 0.0f;
        }
    }
    if (tid < kk8) sm.e.s_gam[tid] = pf_gamma[tid];
    if (e_tid < n_t) {
        int e_loc = base + e_tid;
        sm.e.s_rbf_e[e_tid][lane]  = kp->ws_rbf[e_loc * 16 + lane];
        sm.e.s_drbf_e[e_tid][lane] = kp->ws_drbf[e_loc * 16 + lane];
    } else {
        sm.e.s_rbf_e[e_tid][lane]  = 0.0f;
        sm.e.s_drbf_e[e_tid][lane] = 0.0f;
    }
    __syncthreads();

    // Stage 3a (TFMMA 6-warp Tensor Core: Z = rbf_e @ rw0, dZ = drbf_e @ rw0!)
    // CONCURRENT WITH Stage 2? No, Stage 2 needs all 256 threads; let's run Stage 3a TFMMA (takes ~1.5 us!) then Stage 2 + Stage 3b!
    if (wid < 6) {
        int is_d = (wid >= 3) ? 1 : 0;
        int col = (wid - is_d * 3) * 16;
        unsigned off_a = (wlane >> 2) * 20 + (wlane & 3);
        unsigned off_b = (wlane >> 3) * 52 + (wlane & 7);
        int fa[8], fb[8]; float fd[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) fd[k] = 0.0f;
        const float* pA = is_d ? &sm.e.s_drbf_e[0][0] : &sm.e.s_rbf_e[0][0];
        __musa_tfmma_m16n16k16_ld_a_32_x8(fa, 0, (const int*)pA, off_a, 4, 20 * 8);
        __musa_matrix_load_fragC(fb, 0, (const int*)&sm.e.s_rw0[0][col], off_b, 8, 52 * 4, 2, 4);
        if constexpr (OZ3_K7 == 1) tfmma_m16n16k16_oz3_lowreg(fd, fa, fb, 0);
        else __musa_tfmma_m16n16k16_mma((int*)fd, fa, fb, (const int*)fd, 0, 0, 0, 0, 0, 0);
        float* pDst = is_d ? &sm.e.s_ddrh0[0][col] : &sm.e.s_drh0[0][col];
        __musa_fmma_m16n16k16_st_c_32_x8((int*)pDst, off_b, 8, 52 * 4, (const int*)fd, 0);
    }
    __syncthreads();

    // Stage 2 + Stage 3b (SwiGLU + W1 Bwd using precomputed Z/dZ in s_drh0/s_ddrh0!)
    if (e_tid < n_t) {
        int e_loc = base + e_tid;
        {
            int dst = sm.e.s_dst[e_tid];
            G_PTR(const float) dSi  = kp->ws_dS + dst * 40;
            G_PTR(const float) dSdi = kp->ws_dS_dot + dst * 40;
            float ux  = sm.e.s_e[e_tid][0], uy  = sm.e.s_e[e_tid][1], uz  = sm.e.s_e[e_tid][2];
            float udx = sm.e.s_e[e_tid][3], udy = sm.e.s_e[e_tid][4], udz = sm.e.s_e[e_tid][5];
            int m0 = lane >> 2;
            float bm0, bdm0, bm1, bdm1;
            if (m0 == 0) {
                bm0 = ux; bdm0 = udx; bm1 = SQRT3_F * uy * uz; bdm1 = SQRT3_F * (uz * udy + uy * udz);
            } else if (m0 == 1) {
                bm0 = uy; bdm0 = udy; bm1 = 0.5f * (2.0f * uz * uz - ux * ux - uy * uy); bdm1 = -ux * udx - uy * udy + 2.0f * uz * udz;
            } else if (m0 == 2) {
                bm0 = uz; bdm0 = udz; bm1 = SQRT3_F * ux * uz; bdm1 = SQRT3_F * (uz * udx + ux * udz);
            } else {
                bm0 = SQRT3_F * ux * uy; bdm0 = SQRT3_F * (uy * udx + ux * udy); bm1 = 0.5f * SQRT3_F * (ux * ux - uy * uy); bdm1 = SQRT3_F * (ux * udx - uy * udy);
            }
            float s0 = dSi[8 + lane], sd0 = dSdi[8 + lane];
            float s1 = dSi[8 + 16 + lane], sd1 = dSdi[8 + 16 + lane];
            float cS  = s0  * bm0  + s1  * bm1;
            float cSd = sd0 * bm0  + sd1 * bm1;
            float cBd = sd0 * bdm0 + sd1 * bdm1;
            cS  += shfl_down_f(cS, 8);  cS  += shfl_down_f(cS, 4);
            cSd += shfl_down_f(cSd, 8); cSd += shfl_down_f(cSd, 4);
            cBd += shfl_down_f(cBd, 8); cBd += shfl_down_f(cBd, 4);
            if (lane < 8) {
                float chi = sm.e.s_e[e_tid][6], dchi = sm.e.s_e[e_tid][7];
                float r_dot = sm.e.s_e[e_tid][8], chi_dot = sm.e.s_e[e_tid][9];
                float dp = dSi[lane], dpd = dSdi[lane];
                if (lane < 4) { dp += chi * cS + chi_dot * cSd + chi * cBd; dpd += chi * cSd; }
                float dphi_dr = dpd * r_dot;
                float ar = chi * dp + dchi * dphi_dr, bd = chi * dphi_dr;
                float gam = sm.e.s_gam[sm.e.s_pid[e_tid] * 8 + lane];
                float dg_v = ar * gam, ddg_v = bd * gam;
                sm.e.s_araw[lane][e_tid]  = ar;
                sm.e.s_bdg[lane][e_tid]   = ar * kp->ws_go[e_loc * 8 + lane] + bd * kp->ws_dgo[e_loc * 8 + lane];
                sm.e.s_dg[lane][e_tid]    = dg_v;   sm.e.s_ddg[lane][e_tid]   = ddg_v;

            }
        }
        asm volatile("" ::: "memory");

        #pragma clang loop unroll(disable)
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 0 || lane < 8) {
                int j = pass * 16 + lane;
                float rg  = sm.e.s_drh0[e_tid][j],       rv  = sm.e.s_drh0[e_tid][24 + j];
                float drg = sm.e.s_ddrh0[e_tid][j],      drv = sm.e.s_ddrh0[e_tid][24 + j];
                float s = sigmoidf(rg), rsg = rg * s, drsg = s * (1.0f + rg * (1.0f - s));
                float d2rsg = s * (1.0f - s) * (2.0f + rg * (1.0f - 2.0f * s));
                sm.e.s_rh[j][e_tid]  = rsg * rv;
                sm.e.s_drh[j][e_tid] = (drsg * drg) * rv + rsg * drv;
                v4f dg0  = {sm.e.s_dg[0][e_tid],  sm.e.s_dg[1][e_tid],  sm.e.s_dg[2][e_tid],  sm.e.s_dg[3][e_tid]};
                v4f dg1  = {sm.e.s_dg[4][e_tid],  sm.e.s_dg[5][e_tid],  sm.e.s_dg[6][e_tid],  sm.e.s_dg[7][e_tid]};
                v4f ddg0 = {sm.e.s_ddg[0][e_tid], sm.e.s_ddg[1][e_tid], sm.e.s_ddg[2][e_tid], sm.e.s_ddg[3][e_tid]};
                v4f ddg1 = {sm.e.s_ddg[4][e_tid], sm.e.s_ddg[5][e_tid], sm.e.s_ddg[6][e_tid], sm.e.s_ddg[7][e_tid]};
                const v4f* w1v   = reinterpret_cast<const v4f*>(sm.e.s_rw1[j]);
                v4f w1a = w1v[0], w1b = w1v[1];
                float d_rh  = v4f_hsum(__musa_fma_f_bst4_vvv(dg1,  w1b, __musa_mul_f_bst4_vv(dg0,  w1a)));
                float d_drh = v4f_hsum(__musa_fma_f_bst4_vvv(ddg1, w1b, __musa_mul_f_bst4_vv(ddg0, w1a)));
                sm.e.s_drh0[e_tid][j]       = d_rh * (drsg * rv) + d_drh * (d2rsg * drg * rv + drsg * drv);
                sm.e.s_drh0[e_tid][24 + j]  = d_rh * rsg + d_drh * (drsg * drg);
                sm.e.s_ddrh0[e_tid][j]      = d_drh * (drsg * rv);
                sm.e.s_ddrh0[e_tid][24 + j] = d_drh * rsg;
            }
        }
    } else {
        if (lane < 8) {
            sm.e.s_araw[lane][e_tid] = 0.0f; sm.e.s_bdg[lane][e_tid] = 0.0f;
            sm.e.s_dg[lane][e_tid] = 0.0f;   sm.e.s_ddg[lane][e_tid] = 0.0f;
        }
        sm.e.s_rh[lane][e_tid] = 0.0f; sm.e.s_drh[lane][e_tid] = 0.0f;
        if (lane < 8) { sm.e.s_rh[16+lane][e_tid] = 0.0f; sm.e.s_drh[16+lane][e_tid] = 0.0f; }
        sm.e.s_drh0[e_tid][lane] = 0.0f; sm.e.s_drh0[e_tid][16+lane] = 0.0f; sm.e.s_drh0[e_tid][32+lane] = 0.0f;
        sm.e.s_ddrh0[e_tid][lane] = 0.0f; sm.e.s_ddrh0[e_tid][16+lane] = 0.0f; sm.e.s_ddrh0[e_tid][32+lane] = 0.0f;
    }
    __syncthreads();

    // CONCURRENT STAGE 4 + STAGE 5 (ALL 8 WARPS SPECIALIZED ON TENSOR CORES, ZERO SYNC!)
    G_PTR(float) gs = kp->G_stripe + (bid & 15) * 976;
    if (wid < 3) {
        // Warps 0..2: Stage 5a grad_rw0[16, 48] = rbf_e^T @ drh0 + drbf_e^T @ ddrh0 via 2x TFMMA (CR)!
        int col = wid * 16;
        unsigned off_a = (wlane >> 3) * 20 + (wlane & 7);
        unsigned off_b = (wlane >> 3) * 52 + (wlane & 7);
        int fa[8], fb[8]; float fd[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) fd[k] = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const float* pA = p ? &sm.e.s_drbf_e[0][0]  : &sm.e.s_rbf_e[0][0];
            const float* pB = p ? &sm.e.s_ddrh0[0][col] : &sm.e.s_drh0[0][col];
            __musa_matrix_load_fragC(fa, 0, (const int*)pA, off_a, 8, 20 * 4, 2, 4);
            __musa_matrix_load_fragC(fb, 0, (const int*)pB, off_b, 8, 52 * 4, 2, 4);
            if constexpr (OZ3_K7 == 1) tfmma_m16n16k16_oz3_lowreg(fd, fa, fb, 2);
            else __musa_tfmma_m16n16k16_mma((int*)fd, fa, fb, (const int*)fd, 0, 0, 0, 0, 0, 2);
        }
        // Direct register-to-global atomicAdd_g using hardware-verified (r, c) map!
        int r0 = (int)(wlane >> 3), c0 = col + (int)(wlane & 7);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r0 + (k >> 1) * 4;
            int c = c0 + ((k & 1) << 3);
            if constexpr (USE_16STR) atomicAdd_g(&gs[16 + r * 48 + c], fd[k]); else atomicAdd_g(&G[OFF_RAD_W0 + r * 48 + c], fd[k]);
        }
    } else if (wid < 5) {
        // Warps 3..4: Stage 4 dr / ddr -> grad_freqs via 3x TFMMA (RC: drh0 @ rw0^T)!
        int is_d = wid - 3; // 0 = dr, 1 = ddr
        unsigned off_ab = (wlane >> 2) * 52 + (wlane & 3);
        int fa[8], fb[8]; float fd[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) fd[k] = 0.0f;
        const float* pBase = is_d ? &sm.e.s_ddrh0[0][0] : &sm.e.s_drh0[0][0];
        #pragma clang loop unroll(disable)
        for (int k0 = 0; k0 < 48; k0 += 16) {
            __musa_tfmma_m16n16k16_ld_a_32_x8(fa, 0, (const int*)(pBase + k0),       off_ab, 4, 52 * 8);
            __musa_tfmma_m16n16k16_ld_a_32_x8(fb, 0, (const int*)&sm.e.s_rw0[0][k0], off_ab, 4, 52 * 8);
            if constexpr (OZ3_K7 == 1) tfmma_m16n16k16_oz3_lowreg(fd, fa, fb, 1);
            else __musa_tfmma_m16n16k16_mma((int*)fd, fa, fb, (const int*)fd, 0, 0, 0, 0, 0, 1);
        }
        int e0 = (int)(wlane >> 3), f0 = (int)(wlane & 7), f1 = f0 + 8;
        float s0 = 0.0f, s1 = 0.0f;
        float sc0 = is_d ? (-sm.e.s_freqs[f0]) : sm.e.s_inv_freqs[f0];
        float sc1 = is_d ? (-sm.e.s_freqs[f1]) : sm.e.s_inv_freqs[f1];
        #pragma unroll
        for (int ry = 0; ry < 4; ++ry) {
            int e = e0 + ry * 4;
            float re = sm.e.s_r[e];
            if (!is_d) {
                float cw0 = (sm.e.s_drbf_e[e][f0] * re + sm.e.s_rbf_e[e][f0]) * sc0;
                float cw1 = (sm.e.s_drbf_e[e][f1] * re + sm.e.s_rbf_e[e][f1]) * sc1;
                s0 += fd[ry * 2 + 0] * cw0;
                s1 += fd[ry * 2 + 1] * cw1;
            } else {
                s0 += fd[ry * 2 + 0] * (sm.e.s_rbf_e[e][f0] * re * sc0);
                s1 += fd[ry * 2 + 1] * (sm.e.s_rbf_e[e][f1] * re * sc1);
            }
        }
        s0 += shfl_down_f(s0, 16); s0 += shfl_down_f(s0, 8);
        s1 += shfl_down_f(s1, 16); s1 += shfl_down_f(s1, 8);
        if (wlane < 8) {
            if constexpr (USE_16STR) { atomicAdd_g(&gs[f0], s0); atomicAdd_g(&gs[f1], s1); }
            else { atomicAdd_g(&G[OFF_FREQS + f0], s0); atomicAdd_g(&G[OFF_FREQS + f1], s1); }
        }
    } else if (wid < 7) {
        // Warps 5..6: Stage 5b grad_rw1[24, 8] (192 elements = 64 thr x 3)!
        int t64 = (wid - 5) * 32 + (int)wlane;
        #pragma clang loop unroll(disable)
        for (int pass = 0; pass < 3; ++pass) {
            int idx = t64 + pass * 64;
            int w1_r = idx >> 3, w1_c = idx & 7;
            const v4f* rh4  = reinterpret_cast<const v4f*>(sm.e.s_rh[w1_r]);
            const v4f* drh4 = reinterpret_cast<const v4f*>(sm.e.s_drh[w1_r]);
            const v4f* dg4  = reinterpret_cast<const v4f*>(sm.e.s_dg[w1_c]);
            const v4f* ddg4 = reinterpret_cast<const v4f*>(sm.e.s_ddg[w1_c]);
            v4f vw1 = {0,0,0,0};
            #pragma clang loop unroll(disable)
            for (int k4 = 0; k4 < 4; ++k4) {
                vw1 = __musa_fma_f_bst4_vvv(rh4[k4],  dg4[k4],  vw1);
                vw1 = __musa_fma_f_bst4_vvv(drh4[k4], ddg4[k4], vw1);
            }
            if constexpr (USE_16STR) atomicAdd_g(&gs[784 + idx], v4f_hsum(vw1)); else atomicAdd_g(&G[OFF_RAD_W1 + idx], v4f_hsum(vw1));
        }
    } else {
        // Warp 7: Stage 5d grad_gam & grad_bet (kk8 <= 128 = 32 thr x 4)!
        G_PTR(float) gs_gb = kp->G_stripe + 15616 + (bid & 7) * 256;
        #pragma clang loop unroll(disable)
        for (int pass = 0; pass < 4; ++pass) {
            int s0 = (int)wlane + (pass << 5);
            if (s0 < kk8) {
                int p = s0 >> 3, c = s0 & 7;
                const v4f* bdg4 = reinterpret_cast<const v4f*>(sm.e.s_bdg[c]);
                const v4f* ar4  = reinterpret_cast<const v4f*>(sm.e.s_araw[c]);
                v4f vgg = {0,0,0,0}, vgb = {0,0,0,0};
                #pragma clang loop unroll(disable)
                for (int k4 = 0; k4 < 4; ++k4) {
                    int e0 = k4 << 2;
                    v4f vm = { (sm.e.s_pid[e0+0]==p)?1.0f:0.0f, (sm.e.s_pid[e0+1]==p)?1.0f:0.0f,
                               (sm.e.s_pid[e0+2]==p)?1.0f:0.0f, (sm.e.s_pid[e0+3]==p)?1.0f:0.0f };
                    vgg = __musa_fma_f_bst4_vvv(vm, bdg4[k4], vgg);
                    vgb = __musa_fma_f_bst4_vvv(vm, ar4[k4],  vgb);
                }
                float ggv = v4f_hsum(vgg), gbv = v4f_hsum(vgb);
                if constexpr (USE_16STR) {
                    if (ggv != 0.0f) atomicAdd_g(&gs_gb[s0],       ggv);
                    if (gbv != 0.0f) atomicAdd_g(&gs_gb[128 + s0], gbv);
                } else {
                    if (ggv != 0.0f) atomicAdd_g(&grad_gam[s0], ggv);
                    if (gbv != 0.0f) atomicAdd_g(&grad_bet[s0], gbv);
                }
            }
        }
    }
}

#define MK_TF67(NM, UK, OM) \
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void NM( \
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d, \
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d, \
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp, \
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa, \
    int N, int sn, int eo, int E, int K, int nb, int so) { \
    k6b_k7_fused_1c_tfmma_impl<16, UK, OM>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so); }

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfmma_both(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 1, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfmma_cr(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfmma_k7(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfmma_onlyk7(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfmma_onlyk6b(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 2>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_fast_1c_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_1c_impl<16, 0, 0>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_fast_1c_str_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_1c_impl<16, 1, 0>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_fast16_1c_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_1c_impl<16, 0, 1>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_fast16_1c_str_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_1c_impl<16, 1, 1>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_1c_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_1c_impl<16>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_fast_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_impl<16>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ void k6b_k7_fused_fast_k8(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_fast_impl<KK_MAX>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k6b_k7_fused_k4(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_impl<16>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

extern "C" __global__ void k6b_k7_fused_k8(
    const float* __restrict__ W, const float* __restrict__ pf_gamma,
    const float* __restrict__ ws_x0, const float* __restrict__ ws_x0_dot,
    const float* __restrict__ ws_h0, const float* __restrict__ ws_h0_dot,
    const float* __restrict__ ws_h1, const float* __restrict__ ws_h1_dot,
    const float* __restrict__ ws_h2, const float* __restrict__ ws_h2_dot,
    const float* __restrict__ ws_dz0, const float* __restrict__ ws_dz0_dot,
    const float* __restrict__ ws_dz1, const float* __restrict__ ws_dz1_dot,
    const float* __restrict__ ws_dz2, const float* __restrict__ ws_dz2_dot,
    const float* __restrict__ ws_alpha,
    const K67Ptrs* __restrict__ kp,
    float* __restrict__ G, float* __restrict__ grad_gam, float* __restrict__ grad_bet,
    const K6bAdamPtrs* __restrict__ ap, float step_size, float inv_sqrt_bc2, int do_fused_adam,
    int N, int split_n, int edge_off, int E, int K, int nb_k7,
    int step_off
) {
    k6b_k7_fused_impl<KK_MAX>(
        W, pf_gamma, ws_x0, ws_x0_dot, ws_h0, ws_h0_dot, ws_h1, ws_h1_dot, ws_h2, ws_h2_dot,
        ws_dz0, ws_dz0_dot, ws_dz1, ws_dz1_dot, ws_dz2, ws_dz2_dot, ws_alpha,
        kp, G, grad_gam, grad_bet, ap, step_size, inv_sqrt_bc2, do_fused_adam,
        N, split_n, edge_off, E, K, nb_k7, step_off);
}

// ============================================================================
// K8 SUPER-FUSED v10b: 1024-Thread Packed-K8Ptrs Zero-Spill Overlapped PairFiLM + Next-K1 + 1-Pass Small Adam!
//   When skip_fn_adam == 1: Launch ONLY 2 blocks x 1024 threads!
//     Block 0: Overlapped PairFiLM Bwd + Adam(PF_W0, PF_W1, T) + 4x-Parallel Next-Step K1 (4 syncs, 0 B spill!)
//     Block 1: 1-pass 1024-thread Small Adam (1016 params, 1 sqrt/div per thread!) + next ws_F zero!
//   When skip_fn_adam == 0: Launch 9 blocks x 1024 threads (full fallback including FW0..FB3 + WT)!
// ============================================================================
template<int KK_CAP>
static __device__ __forceinline__ void k8_pfb_adam_nextpf_impl(
    const K8Ptrs* __restrict__ p8,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float eps,
    int K,
    int do_adam,
    int do_zero_grad,
    int do_next_pf,
    int skip_fn_adam,
    int next_N3,
    int step_off
) {
    #define K8_W         (p8->W)
    #define K8_WT        (p8->WT)
    #define K8_G         (p8->G)
    #define K8_M         (p8->M)
    #define K8_V         (p8->V)
    #define K8_PF_G      (p8->pf_g)
    #define K8_PF_V      (p8->pf_v)
    #define K8_PF_H      (p8->pf_h)
    #define K8_PF_TH_GAM (p8->pf_th_gam)
    #define K8_PF_TH_BET (p8->pf_th_bet)
    #define K8_PF_GAMMA  (p8->pf_gamma)
    #define K8_PF_BETA   (p8->pf_beta)
    #define K8_GRAD_GAM  (p8->grad_gam)
    #define K8_GRAD_BET  (p8->grad_bet)
    #define K8_WS_F      (p8->ws_F)

    int bid = BID_X;
    int tid = TID_X; // 0..1023
    if (step_off >= 0) {
        int sidx = p8->g_state[0] + step_off;
        int n_tot = p8->g_state[1];
        const PersStep __attribute__((address_space(1)))* st = p8->steps_g + sidx;
        step_size = st->step_size;
        inv_sqrt_bc2 = st->inv_sqrt_bc2;
        do_next_pf = (sidx + 1 < n_tot) ? 1 : 0;
        next_N3 = st->next_N3;
    }

    if (bid > 0) {
        if (bid == 1 && K8_WS_F != nullptr && next_N3 > 0) {
            for (int k = tid; k < next_N3; k += 1024) K8_WS_F[k] = 0.0f;
        }
        if (!do_adam) return;
        float b1c = 1.0f - beta1, b2c = 1.0f - beta2;

        if (skip_fn_adam) {
            // 1-PASS 1024-thread Small Adam: 1016 params <= 1024 threads (EXACTLY 1 sqrt/div per thread!)
            if (tid < 1016) {
                int i = (tid < 976) ? (OFF_FREQS + tid) : (OFF_AL1 + (tid - 976));
                float g = K8_G[i];
                if (do_zero_grad) K8_G[i] = 0.0f;
                float m = beta1 * K8_M[i] + b1c * g;
                float v = beta2 * K8_V[i] + b2c * g * g;
                K8_M[i] = m; K8_V[i] = v;
                K8_W[i] = K8_W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
            return;
        }

        // Full fallback path (9 blocks x 1024 thr)
        G_PTR(v4f) W4 = reinterpret_cast<G_PTR(v4f)>(K8_W);
        G_PTR(v4f) G4 = reinterpret_cast<G_PTR(v4f)>(K8_G);
        G_PTR(v4f) M4 = reinterpret_cast<G_PTR(v4f)>(K8_M);
        G_PTR(v4f) V4 = reinterpret_cast<G_PTR(v4f)>(K8_V);
        int i4 = (bid - 1) * 1024 + tid;
        if (i4 > 7230) return;
        if (i4 == 7230) {
            int i = OFF_FB3;
            float g = K8_G[i];
            if (do_zero_grad) K8_G[i] = 0.0f;
            float m = beta1 * K8_M[i] + b1c * g;
            float v = beta2 * K8_V[i] + b2c * g * g;
            K8_M[i] = m; K8_V[i] = v;
            K8_W[i] = K8_W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            return;
        }
        int i = i4 << 2;
        if (i < OFF_FREQS) return;
        if (i >= OFF_PF_W0 && i < OFF_AL1) return;

        v4f g = G4[i4];
        if (do_zero_grad) { v4f z = {0.0f, 0.0f, 0.0f, 0.0f}; G4[i4] = z; }
        v4f m = M4[i4], v = V4[i4], w = W4[i4];
        m.x = beta1*m.x + b1c*g.x; v.x = beta2*v.x + b2c*g.x*g.x; w.x -= step_size * (m.x * rcpf(sqrtf(v.x)*inv_sqrt_bc2 + eps));
        m.y = beta1*m.y + b1c*g.y; v.y = beta2*v.y + b2c*g.y*g.y; w.y -= step_size * (m.y * rcpf(sqrtf(v.y)*inv_sqrt_bc2 + eps));
        m.z = beta1*m.z + b1c*g.z; v.z = beta2*v.z + b2c*g.z*g.z; w.z -= step_size * (m.z * rcpf(sqrtf(v.z)*inv_sqrt_bc2 + eps));
        m.w = beta1*m.w + b1c*g.w; v.w = beta2*v.w + b2c*g.w*g.w; w.w -= step_size * (m.w * rcpf(sqrtf(v.w)*inv_sqrt_bc2 + eps));
        M4[i4] = m; V4[i4] = v; W4[i4] = w;

        if (i >= OFF_FW0 && i < OFF_FB0) {
            int k4 = (i - OFF_FW0) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT0 + (c0 + 0) * 72 + r] = w.x; K8_WT[OFF_WT0 + (c0 + 1) * 72 + r] = w.y;
            K8_WT[OFF_WT0 + (c0 + 2) * 72 + r] = w.z; K8_WT[OFF_WT0 + (c0 + 3) * 72 + r] = w.w;
            #if USE_BF16_MLP
            unsigned short b0 = f32_to_bf16_rn(w.x), b1 = f32_to_bf16_rn(w.y), b2 = f32_to_bf16_rn(w.z), b3 = f32_to_bf16_rn(w.w);
            p8->W_bf16[OFF_WBF0 + r * 96 + c0 + 0] = b0; p8->W_bf16[OFF_WBF0 + r * 96 + c0 + 1] = b1;
            p8->W_bf16[OFF_WBF0 + r * 96 + c0 + 2] = b2; p8->W_bf16[OFF_WBF0 + r * 96 + c0 + 3] = b3;
            p8->WT_bf16[OFF_WT0 + (c0 + 0) * 72 + r] = b0; p8->WT_bf16[OFF_WT0 + (c0 + 1) * 72 + r] = b1;
            p8->WT_bf16[OFF_WT0 + (c0 + 2) * 72 + r] = b2; p8->WT_bf16[OFF_WT0 + (c0 + 3) * 72 + r] = b3;
            #endif
        } else if (i >= OFF_FW1 && i < OFF_FB1) {
            int k4 = (i - OFF_FW1) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT1 + (c0 + 0) * 96 + r] = w.x; K8_WT[OFF_WT1 + (c0 + 1) * 96 + r] = w.y;
            K8_WT[OFF_WT1 + (c0 + 2) * 96 + r] = w.z; K8_WT[OFF_WT1 + (c0 + 3) * 96 + r] = w.w;
            #if USE_BF16_MLP
            unsigned short b0 = f32_to_bf16_rn(w.x), b1 = f32_to_bf16_rn(w.y), b2 = f32_to_bf16_rn(w.z), b3 = f32_to_bf16_rn(w.w);
            p8->W_bf16[OFF_WBF1 + r * 96 + c0 + 0] = b0; p8->W_bf16[OFF_WBF1 + r * 96 + c0 + 1] = b1;
            p8->W_bf16[OFF_WBF1 + r * 96 + c0 + 2] = b2; p8->W_bf16[OFF_WBF1 + r * 96 + c0 + 3] = b3;
            p8->WT_bf16[OFF_WT1 + (c0 + 0) * 96 + r] = b0; p8->WT_bf16[OFF_WT1 + (c0 + 1) * 96 + r] = b1;
            p8->WT_bf16[OFF_WT1 + (c0 + 2) * 96 + r] = b2; p8->WT_bf16[OFF_WT1 + (c0 + 3) * 96 + r] = b3;
            #endif
        } else if (i >= OFF_FW2 && i < OFF_FB2) {
            int k4 = (i - OFF_FW2) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT2 + (c0 + 0) * 96 + r] = w.x; K8_WT[OFF_WT2 + (c0 + 1) * 96 + r] = w.y;
            K8_WT[OFF_WT2 + (c0 + 2) * 96 + r] = w.z; K8_WT[OFF_WT2 + (c0 + 3) * 96 + r] = w.w;
            #if USE_BF16_MLP
            unsigned short b0 = f32_to_bf16_rn(w.x), b1 = f32_to_bf16_rn(w.y), b2 = f32_to_bf16_rn(w.z), b3 = f32_to_bf16_rn(w.w);
            p8->W_bf16[OFF_WBF2 + r * 96 + c0 + 0] = b0; p8->W_bf16[OFF_WBF2 + r * 96 + c0 + 1] = b1;
            p8->W_bf16[OFF_WBF2 + r * 96 + c0 + 2] = b2; p8->W_bf16[OFF_WBF2 + r * 96 + c0 + 3] = b3;
            p8->WT_bf16[OFF_WT2 + (c0 + 0) * 96 + r] = b0; p8->WT_bf16[OFF_WT2 + (c0 + 1) * 96 + r] = b1;
            p8->WT_bf16[OFF_WT2 + (c0 + 2) * 96 + r] = b2; p8->WT_bf16[OFF_WT2 + (c0 + 3) * 96 + r] = b3;
            #endif
        }
        return;
    }

    // ---- Block 0: 1024-Thread Zero-Spill Overlapped PairFiLM Bwd + Adam + 4x-Parallel Next-K1 (4 syncs!) ----
    __shared__ __attribute__((aligned(16))) float s_pfw0[1536];
    __shared__ __attribute__((aligned(16))) float s_pfw1[768];
    __shared__ __attribute__((aligned(16))) float s_pfw1_new[768];
    __shared__ float s_T[K_MAX * 8];
    __shared__ float s_T_new[K_MAX * 8];
    __shared__ float s_pfh[KK_CAP * 48];
    __shared__ __attribute__((aligned(16))) float s_dpfout[KK_CAP * 16];
    __shared__ __attribute__((aligned(16))) float s_dpf0[KK_CAP * 96];
    __shared__ float s_dz_pf[KK_CAP * 16];
    __shared__ float s_gbet[KK_CAP * 8];
    __shared__ float s_sumA[K_MAX * 96];
    __shared__ float s_sumB[K_MAX * 96];

    int kk = K * K;
    int kk8 = kk * 8;
    int kk16 = kk * 16;
    int kk48 = kk * 48;
    float b1c = 1.0f - beta1, b2c = 1.0f - beta2;

    s_pfw0[tid] = K8_W[OFF_PF_W0 + tid];
    if (tid < 512) s_pfw0[tid + 1024] = K8_W[OFF_PF_W0 + tid + 1024];
    if (tid < 768) s_pfw1[tid] = K8_W[OFF_PF_W1 + tid];
    if (tid < K * 8) s_T[tid] = K8_W[OFF_T + tid];
    #pragma clang loop unroll(disable)
    for (int idx = tid; idx < kk48; idx += 1024) s_pfh[idx] = K8_PF_H[idx];
    if (tid < kk8) {
        int p = tid >> 3, c = tid & 7;
        float tg = K8_PF_TH_GAM[tid], tb = K8_PF_TH_BET[tid];
        float gg = K8_GRAD_GAM[tid], gb = K8_GRAD_BET[tid];
        s_gbet[tid] = gb;
        s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
        s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
        K8_GRAD_GAM[tid] = 0.0f;
        K8_GRAD_BET[tid] = 0.0f;
    }
    __syncthreads();

    // Stage A (OVERLAPPED!): tid 0..767 = ALL 768 PF_W1 Adams, tid 768..1023 = float4 dot4 s_dpf0!
    if (tid < 768) {
        int j = tid >> 4, c = tid & 15;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < kk; ++p) acc += s_pfh[p * 48 + j] * s_dpfout[p * 16 + c];
        int gi = OFF_PF_W1 + tid;
        float g = K8_G[gi] + acc;
        if (do_adam) {
            K8_G[gi] = do_zero_grad ? 0.0f : g;
            float m = beta1 * K8_M[gi] + b1c * g;
            float v = beta2 * K8_V[gi] + b2c * g * g;
            K8_M[gi] = m; K8_V[gi] = v;
            float wn = s_pfw1[tid] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            K8_W[gi] = wn; s_pfw1_new[tid] = wn;
        } else { K8_G[gi] = g; s_pfw1_new[tid] = s_pfw1[tid]; }
    } else {
        #pragma clang loop unroll(disable)
        for (int idx = tid - 768; idx < kk48; idx += 256) {
            int p = div3_u512(idx >> 4), j = idx - p * 48;
            const float4* po4 = reinterpret_cast<const float4*>(s_dpfout + p * 16);
            const float4* w14 = reinterpret_cast<const float4*>(s_pfw1 + j * 16);
            float dph = (dot4(po4[0], w14[0]) + dot4(po4[1], w14[1]))
                      + (dot4(po4[2], w14[2]) + dot4(po4[3], w14[3]));
            s_dpf0[p * 96 + j]      = dph * K8_PF_G[idx];
            s_dpf0[p * 96 + 48 + j] = dph * K8_PF_V[idx];
        }
    }
    __syncthreads();

    // Stage B (OVERLAPPED!): 4x-parallel unrolled float4 s_dz_pf + concurrent s_sumA/s_sumB!
    if (K <= 3) {
        if (tid < kk16 * 4) {
            int id = tid >> 2, g = tid & 3;
            int p = id >> 4, i = id & 15;
            const float4* d0p4 = reinterpret_cast<const float4*>(s_dpf0 + p * 96);
            const float4* w0p4 = reinterpret_cast<const float4*>(s_pfw0 + i * 96);
            int j4 = g * 6;
            float acc = (dot4(d0p4[j4+0], w0p4[j4+0]) + dot4(d0p4[j4+1], w0p4[j4+1]))
                      + (dot4(d0p4[j4+2], w0p4[j4+2]) + dot4(d0p4[j4+3], w0p4[j4+3]))
                      + (dot4(d0p4[j4+4], w0p4[j4+4]) + dot4(d0p4[j4+5], w0p4[j4+5]));
            acc = swap4_reduce(acc);
            if (g == 0) s_dz_pf[id] = acc;
        } else if (tid >= 576 && tid < 576 + K * 96) {
            int idx = tid - 576;
            int a = div3_u512(idx >> 5), j = idx - a * 96;
            float sa = 0.0f, sb = 0.0f;
            #pragma clang loop unroll(disable)
            for (int b = 0; b < K; ++b) {
                sa += s_dpf0[(a * K + b) * 96 + j];
                sb += s_dpf0[(b * K + a) * 96 + j];
            }
            s_sumA[idx] = sa;
            s_sumB[idx] = sb;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int id = tid; id < kk16; id += 1024) {
            int p = id >> 4, i = id & 15;
            const float4* d0p4 = reinterpret_cast<const float4*>(s_dpf0 + p * 96);
            const float4* w0p4 = reinterpret_cast<const float4*>(s_pfw0 + i * 96);
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (int j4 = 0; j4 < 24; ++j4) acc += dot4(d0p4[j4], w0p4[j4]);
            s_dz_pf[id] = acc;
        }
        #pragma clang loop unroll(disable)
        for (int idx = tid; idx < K * 96; idx += 1024) {
            int a = idx / 96, j = idx - a * 96;
            float sa = 0.0f, sb = 0.0f;
            #pragma clang loop unroll(disable)
            for (int b = 0; b < K; ++b) {
                sa += s_dpf0[(a * K + b) * 96 + j];
                sb += s_dpf0[(b * K + a) * 96 + j];
            }
            s_sumA[idx] = sa;
            s_sumB[idx] = sb;
        }
    }
    __syncthreads();

    // Stage C (OVERLAPPED!): tid 0..511 pipelined dual PF_W0 Adam || tid 512..1023 PF_W0 + T Adam!
    if (tid < 512) {
        int i_raw0 = div3_u512(tid >> 5), j_w0 = tid - i_raw0 * 96;
        int idx1 = tid + 1024;
        int i_raw1 = div3_u512(idx1 >> 5), j_w1 = idx1 - i_raw1 * 96;
        int i_w1 = i_raw1 - 8;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int a = 0; a < K; ++a) {
            acc0 += s_T[a * 8 + i_raw0] * s_sumA[a * 96 + j_w0];
            acc1 += s_T[a * 8 + i_w1]   * s_sumB[a * 96 + j_w1];
        }
        int gi0 = OFF_PF_W0 + tid, gi1 = OFF_PF_W0 + idx1;
        float g0 = K8_G[gi0] + acc0;
        float g1 = K8_G[gi1] + acc1;
        if (do_adam) {
            float m0 = K8_M[gi0], v0 = K8_V[gi0];
            float m1 = K8_M[gi1], v1 = K8_V[gi1];
            K8_G[gi0] = do_zero_grad ? 0.0f : g0;
            K8_G[gi1] = do_zero_grad ? 0.0f : g1;
            m0 = beta1 * m0 + b1c * g0; v0 = beta2 * v0 + b2c * g0 * g0;
            m1 = beta1 * m1 + b1c * g1; v1 = beta2 * v1 + b2c * g1 * g1;
            K8_M[gi0] = m0; K8_V[gi0] = v0;
            K8_M[gi1] = m1; K8_V[gi1] = v1;
            float wn0 = s_pfw0[tid]  - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
            float wn1 = s_pfw0[idx1] - step_size * (m1 * rcpf(sqrtf(v1) * inv_sqrt_bc2 + eps));
            K8_W[gi0] = wn0; s_pfw0[tid]  = wn0;
            K8_W[gi1] = wn1; s_pfw0[idx1] = wn1;
        } else { K8_G[gi0] = g0; K8_G[gi1] = g1; }
    } else {
        int i_raw = div3_u512(tid >> 5), j_w0 = tid - i_raw * 96;
        int is_b = (i_raw >= 8) ? 1 : 0;
        int i_w0 = is_b ? (i_raw - 8) : i_raw;
        const float* sAB = is_b ? s_sumB : s_sumA;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (int a = 0; a < K; ++a) acc += s_T[a * 8 + i_w0] * sAB[a * 96 + j_w0];
        int gi = OFF_PF_W0 + tid;
        float g = K8_G[gi] + acc;
        if (do_adam) {
            K8_G[gi] = do_zero_grad ? 0.0f : g;
            float m = beta1 * K8_M[gi] + b1c * g;
            float v = beta2 * K8_V[gi] + b2c * g * g;
            K8_M[gi] = m; K8_V[gi] = v;
            float wn = s_pfw0[tid] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            K8_W[gi] = wn; s_pfw0[tid] = wn;
        } else { K8_G[gi] = g; }

        if (tid < 512 + K * 8) {
            int t = tid - 512;
            int elem = t >> 3, c = t & 7;
            float acct = 0.0f;
            #pragma clang loop unroll(disable)
            for (int other = 0; other < K; ++other) {
                int p_a = elem * K + other;
                int p_b = other * K + elem;
                acct += s_dz_pf[p_a * 16 + c]     + s_gbet[p_a * 8 + c];
                acct += s_dz_pf[p_b * 16 + 8 + c] + s_gbet[p_b * 8 + c];
            }
            int git = OFF_T + t;
            float gt = K8_G[git] + acct;
            if (do_adam) {
                K8_G[git] = do_zero_grad ? 0.0f : gt;
                float m = beta1 * K8_M[git] + b1c * gt;
                float v = beta2 * K8_V[git] + b2c * gt * gt;
                K8_M[git] = m; K8_V[git] = v;
                float wn = s_T[t] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
                K8_W[git] = wn; s_T_new[t] = wn;
            } else { K8_G[git] = gt; s_T_new[t] = s_T[t]; }
        } else if (tid < 512 + OFF_FREQS && do_adam && do_zero_grad) {
            K8_G[tid - 512] = 0.0f;
        }
    }

    if (!do_next_pf) return;
    __syncthreads();

    // Stage D: Next K1 Layer 1 (1 pass for all K<=4, unrolled c=0..7!)
    #pragma clang loop unroll(disable)
    for (int idx = tid; idx < kk48; idx += 1024) {
        int p = div3_u512(idx >> 4), j = idx - p * 48;
        int a, b;
        if (K == 2)      { a = p >> 1; b = p & 1; }
        else if (K == 3) { a = (p * 11) >> 5; b = p - a * 3; }
        else             { a = p / K; b = p - a * K; }
        float gv = 0.0f, vv = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float za = s_T_new[a * 8 + c], zb = s_T_new[b * 8 + c];
            gv += za * s_pfw0[c * 96 + j]       + zb * s_pfw0[(8 + c) * 96 + j];
            vv += za * s_pfw0[c * 96 + 48 + j]  + zb * s_pfw0[(8 + c) * 96 + 48 + j];
        }
        float s = sigmoidf(gv), sg = gv * s, hj = sg * vv;
        K8_PF_G[idx] = (s * (1.0f + gv * (1.0f - s))) * vv; K8_PF_V[idx] = sg; K8_PF_H[idx] = hj; s_pfh[idx] = hj;
    }
    __syncthreads();

    // Stage E: 4x-Parallel Next K1 Layer 2 via swap4_reduce (12 FMAs/thr instead of 48!)
    if (K <= 4) {
        if (tid < kk16 * 4) {
            int id = tid >> 2, g = tid & 3;
            int p = id >> 4, oc = id & 15;
            const float* hp = s_pfh + p * 48;
            int hi0 = g * 12;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (int hi = hi0; hi < hi0 + 12; hi += 4) {
                acc += (hp[hi+0] * s_pfw1_new[(hi+0)*16+oc] + hp[hi+1] * s_pfw1_new[(hi+1)*16+oc])
                     + (hp[hi+2] * s_pfw1_new[(hi+2)*16+oc] + hp[hi+3] * s_pfw1_new[(hi+3)*16+oc]);
            }
            acc = swap4_reduce(acc);
            if (g == 0) {
                int a, b;
                if (K == 2)      { a = p >> 1; b = p & 1; }
                else if (K == 3) { a = (p * 11) >> 5; b = p - a * 3; }
                else             { a = p >> 2; b = p & 3; }
                float th = __musa_tanh_f(0.1f * acc);
                if (oc < 8) {
                    K8_PF_TH_GAM[p * 8 + oc] = th;
                    K8_PF_GAMMA[p * 8 + oc]  = 1.0f + th;
                } else {
                    int c = oc - 8;
                    K8_PF_TH_BET[p * 8 + c] = th;
                    K8_PF_BETA[p * 8 + c]   = s_T_new[a * 8 + c] + s_T_new[b * 8 + c] + th;
                }
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int id = tid; id < kk16; id += 1024) {
            int p = id >> 4, oc = id & 15;
            int a = p / K, b = p - a * K;
            const float* hp = s_pfh + p * 48;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (int hi = 0; hi < 48; hi += 4) {
                acc += (hp[hi+0] * s_pfw1_new[(hi+0)*16+oc] + hp[hi+1] * s_pfw1_new[(hi+1)*16+oc])
                     + (hp[hi+2] * s_pfw1_new[(hi+2)*16+oc] + hp[hi+3] * s_pfw1_new[(hi+3)*16+oc]);
            }
            float th = __musa_tanh_f(0.1f * acc);
            if (oc < 8) {
                K8_PF_TH_GAM[p * 8 + oc] = th;
                K8_PF_GAMMA[p * 8 + oc]  = 1.0f + th;
            } else {
                int c = oc - 8;
                K8_PF_TH_BET[p * 8 + c] = th;
                K8_PF_BETA[p * 8 + c]   = s_T_new[a * 8 + c] + s_T_new[b * 8 + c] + th;
            }
        }
    }
    #undef K8_W
    #undef K8_WT
    #undef K8_G
    #undef K8_M
    #undef K8_V
    #undef K8_PF_G
    #undef K8_PF_V
    #undef K8_PF_H
    #undef K8_PF_TH_GAM
    #undef K8_PF_TH_BET
    #undef K8_PF_GAMMA
    #undef K8_PF_BETA
    #undef K8_GRAD_GAM
    #undef K8_GRAD_BET
    #undef K8_WS_F
}

// ============================================================================
// K8 SUPER-FUSED v11b (K <= 4): Multi-Block x 1024-Thread ZERO-Next-K1 3-Sync Kernel!
//   FAST_SKIP_FN=1, USE_16STR=0 (4 blocks): B0 PairFiLM + B1 PF_W1 + B2 Small Adam + B3 zero ws_F!
//   FAST_SKIP_FN=1, USE_16STR=1 (6 blocks): B0 PairFiLM + B1 PF_W1 + B2..4 3-way 16-stripe Small Adam + B5 zero ws_F!
//   FAST_SKIP_FN=0 (10 blocks): full fallback (skip_fn_adam==0 / do_adam==0 / single_step_debug)!
// ============================================================================
template<int USE_16STR, int FAST_SKIP_FN>
static __device__ __forceinline__ void k8_pfb_adam_nextpf_k4_impl(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    #define K8_W         (p8->W)
    #define K8_WT        (p8->WT)
    #define K8_G         (p8->G)
    #define K8_M         (p8->M)
    #define K8_V         (p8->V)
    #define K8_PF_G      (p8->pf_g)
    #define K8_PF_V      (p8->pf_v)
    #define K8_PF_H      (p8->pf_h)
    #define K8_PF_TH_GAM (p8->pf_th_gam)
    #define K8_PF_TH_BET (p8->pf_th_bet)
    #define K8_GRAD_GAM  (p8->grad_gam)
    #define K8_GRAD_BET  (p8->grad_bet)
    #define K8_GS        (p8->G_stripe)
    #define K8_WS_F      (p8->ws_F)

    int bid = BID_X;
    int tid = TID_X; // 0..1023
    if (step_off >= 0) {
        int sidx = p8->g_state[0] + step_off;
        const PersStep __attribute__((address_space(1)))* st = p8->steps_g + sidx;
        step_size = st->step_size;
        inv_sqrt_bc2 = st->inv_sqrt_bc2;
        next_N3 = st->next_N3;
    }

    float b1c = 1.0f - beta1, b2c = 1.0f - beta2;

    if (bid >= 2) {
        if (FAST_SKIP_FN) {
            int zero_bid = USE_16STR ? 5 : 3;
            if (bid == zero_bid) {
                if (K8_WS_F != nullptr && next_N3 > 0) {
                    for (int k = tid; k < next_N3; k += 1024) K8_WS_F[k] = 0.0f;
                }
                return;
            }
            if (!do_adam) return;
            if (USE_16STR) {
                // 3 blocks (bid=2,3,4) x 352 params each = 3x L2 BW -> <1.5 us hidden behind B0!
                int p_idx = (bid - 2) * 352 + tid;
                if (tid < 352 && p_idx < 1016) {
                    int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                    float g;
                    if (p_idx < 976) {
                        G_PTR(float) gs = K8_GS + p_idx;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < 16; r += 4) {
                            s0 += gs[(r+0)*976]; s1 += gs[(r+1)*976]; s2 += gs[(r+2)*976]; s3 += gs[(r+3)*976];
                            if (do_zero_grad) { gs[(r+0)*976]=0; gs[(r+1)*976]=0; gs[(r+2)*976]=0; gs[(r+3)*976]=0; }
                        }
                        g = (s0 + s1) + (s2 + s3);
                        if (!do_zero_grad) K8_G[i] = g;
                    } else {
                        g = K8_G[i];
                        if (do_zero_grad) K8_G[i] = 0.0f;
                    }
                    float m = beta1 * K8_M[i] + b1c * g;
                    float v = beta2 * K8_V[i] + b2c * g * g;
                    K8_M[i] = m; K8_V[i] = v;
                    K8_W[i] = K8_W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
                }
            } else {
                if (bid == 2 && tid < 1016) {
                    int i = (tid < 976) ? (OFF_FREQS + tid) : (OFF_AL1 + (tid - 976));
                    float g = K8_G[i];
                    if (do_zero_grad) K8_G[i] = 0.0f;
                    float m = beta1 * K8_M[i] + b1c * g;
                    float v = beta2 * K8_V[i] + b2c * g * g;
                    K8_M[i] = m; K8_V[i] = v;
                    K8_W[i] = K8_W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
                }
            }
            return;
        }

        // Full fallback path (FAST_SKIP_FN == 0: 10 blocks x 1024 thr)
        if (bid == 2 && K8_WS_F != nullptr && next_N3 > 0) {
            for (int k = tid; k < next_N3; k += 1024) K8_WS_F[k] = 0.0f;
        }
        if (!do_adam) {
            if (USE_16STR && bid == 2 && tid < 976) {
                G_PTR(float) gs = K8_GS + tid;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 16; r += 4) {
                    s0 += gs[(r+0)*976]; s1 += gs[(r+1)*976]; s2 += gs[(r+2)*976]; s3 += gs[(r+3)*976];
                    gs[(r+0)*976] = 0.0f; gs[(r+1)*976] = 0.0f; gs[(r+2)*976] = 0.0f; gs[(r+3)*976] = 0.0f;
                }
                K8_G[OFF_FREQS + tid] += (s0 + s1) + (s2 + s3);
            }
            return;
        }
        G_PTR(v4f) W4 = reinterpret_cast<G_PTR(v4f)>(K8_W);
        G_PTR(v4f) G4 = reinterpret_cast<G_PTR(v4f)>(K8_G);
        G_PTR(v4f) M4 = reinterpret_cast<G_PTR(v4f)>(K8_M);
        G_PTR(v4f) V4 = reinterpret_cast<G_PTR(v4f)>(K8_V);
        int i4 = (bid - 2) * 1024 + tid;
        if (i4 > 7230) return;
        if (i4 == 7230) {
            int i = OFF_FB3;
            float g = K8_G[i];
            if (do_zero_grad) K8_G[i] = 0.0f;
            float m = beta1 * K8_M[i] + b1c * g;
            float v = beta2 * K8_V[i] + b2c * g * g;
            K8_M[i] = m; K8_V[i] = v;
            K8_W[i] = K8_W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            return;
        }
        int i = i4 << 2;
        if (i < OFF_FREQS) return;
        if (i >= OFF_PF_W0 && i < OFF_AL1) return;

        v4f g = G4[i4];
        if (USE_16STR && i >= OFF_FREQS && i < OFF_PF_W0) {
            int base_s = i - OFF_FREQS;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int r = 0; r < 16; ++r) {
                G_PTR(float) gs = K8_GS + r * 976 + base_s;
                a0 += gs[0]; a1 += gs[1]; a2 += gs[2]; a3 += gs[3];
                if (do_zero_grad) { gs[0] = 0.0f; gs[1] = 0.0f; gs[2] = 0.0f; gs[3] = 0.0f; }
            }
            g.x += a0; g.y += a1; g.z += a2; g.w += a3;
        }
        if (do_zero_grad) { v4f z = {0.0f, 0.0f, 0.0f, 0.0f}; G4[i4] = z; }
        else if (USE_16STR && i >= OFF_FREQS && i < OFF_PF_W0) { G4[i4] = g; }
        v4f m = M4[i4], v = V4[i4], w = W4[i4];
        m.x = beta1*m.x + b1c*g.x; v.x = beta2*v.x + b2c*g.x*g.x; w.x -= step_size * (m.x * rcpf(sqrtf(v.x)*inv_sqrt_bc2 + eps));
        m.y = beta1*m.y + b1c*g.y; v.y = beta2*v.y + b2c*g.y*g.y; w.y -= step_size * (m.y * rcpf(sqrtf(v.y)*inv_sqrt_bc2 + eps));
        m.z = beta1*m.z + b1c*g.z; v.z = beta2*v.z + b2c*g.z*g.z; w.z -= step_size * (m.z * rcpf(sqrtf(v.z)*inv_sqrt_bc2 + eps));
        m.w = beta1*m.w + b1c*g.w; v.w = beta2*v.w + b2c*g.w*g.w; w.w -= step_size * (m.w * rcpf(sqrtf(v.w)*inv_sqrt_bc2 + eps));
        M4[i4] = m; V4[i4] = v; W4[i4] = w;

        if (i >= OFF_FW0 && i < OFF_FB0) {
            int k4 = (i - OFF_FW0) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT0 + (c0 + 0) * 72 + r] = w.x; K8_WT[OFF_WT0 + (c0 + 1) * 72 + r] = w.y;
            K8_WT[OFF_WT0 + (c0 + 2) * 72 + r] = w.z; K8_WT[OFF_WT0 + (c0 + 3) * 72 + r] = w.w;
        } else if (i >= OFF_FW1 && i < OFF_FB1) {
            int k4 = (i - OFF_FW1) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT1 + (c0 + 0) * 96 + r] = w.x; K8_WT[OFF_WT1 + (c0 + 1) * 96 + r] = w.y;
            K8_WT[OFF_WT1 + (c0 + 2) * 96 + r] = w.z; K8_WT[OFF_WT1 + (c0 + 3) * 96 + r] = w.w;
        } else if (i >= OFF_FW2 && i < OFF_FB2) {
            int k4 = (i - OFF_FW2) >> 2;
            int r = k4 / 24, c0 = (k4 - r * 24) << 2;
            K8_WT[OFF_WT2 + (c0 + 0) * 96 + r] = w.x; K8_WT[OFF_WT2 + (c0 + 1) * 96 + r] = w.y;
            K8_WT[OFF_WT2 + (c0 + 2) * 96 + r] = w.z; K8_WT[OFF_WT2 + (c0 + 3) * 96 + r] = w.w;
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) union {
        struct {
            __attribute__((aligned(16))) float s_pfw0[1536];
            __attribute__((aligned(16))) float s_pfw1[768];
            float s_T[32];
            __attribute__((aligned(16))) float s_dpfout[16 * 16];
            __attribute__((aligned(16))) float s_dpf0[16 * 96];
            float s_dz_pf[16 * 16];
            float s_gbet[16 * 8];
            float s_sumA[4 * 96];
            float s_sumB[4 * 96];
        } b0;
        struct {
            float s_pfh[16 * 48];
            float s_dpfout[16 * 16];
        } b1;
    } sm;

    int kk = K * K;
    int kk8 = kk * 8;
    int kk16 = kk * 16;
    int kk48 = kk * 48;

    auto read_gg_gb = [&](int o, float& gg, float& gb) {
        if (USE_16STR) {
            G_PTR(float) gs_g = K8_GS + 15616 + o;
            G_PTR(float) gs_b = K8_GS + 15616 + 128 + o;
            float sg0 = 0.0f, sg1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                sg0 += gs_g[(r+0)*256]; sg1 += gs_g[(r+1)*256];
                sb0 += gs_b[(r+0)*256]; sb1 += gs_b[(r+1)*256];
            }
            gg = sg0 + sg1;
            gb = sb0 + sb1;
        } else {
            gg = K8_GRAD_GAM[o];
            gb = K8_GRAD_BET[o];
        }
    };

    // ---- Block 1 (1024 thr, 1 sync): 1-pass ALL 768 PF_W1 Adams! ----
    if (bid == 1) {
        if (tid < kk48) sm.b1.s_pfh[tid] = K8_PF_H[tid];
        if (tid < kk8) {
            int p = tid >> 3, c = tid & 7;
            float tg = K8_PF_TH_GAM[tid], tb = K8_PF_TH_BET[tid], gg, gb;
            read_gg_gb(tid, gg, gb);
            sm.b1.s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
            sm.b1.s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
        }
        __syncthreads();

        if (tid < 768) {
            int j0 = tid >> 4, c0 = tid & 15;
            float acc0 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < kk; ++p) acc0 += sm.b1.s_pfh[p * 48 + j0] * sm.b1.s_dpfout[p * 16 + c0];
            int gi0 = OFF_PF_W1 + tid;
            float g0 = K8_G[gi0] + acc0;
            if (do_adam) {
                float m0 = K8_M[gi0], v0 = K8_V[gi0], w0 = K8_W[gi0];
                K8_G[gi0] = do_zero_grad ? 0.0f : g0;
                m0 = beta1 * m0 + b1c * g0; v0 = beta2 * v0 + b2c * g0 * g0;
                K8_M[gi0] = m0; K8_V[gi0] = v0;
                K8_W[gi0] = w0 - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
            } else { K8_G[gi0] = g0; }
        }
        return;
    }

    // ---- Block 0 (1024 thr, 3 syncs): 1-wave prologue + PairFiLM Bwd + 1.5x PF_W0 + T Adam! ----
    if (tid < 384) {
        reinterpret_cast<v4f*>(sm.b0.s_pfw0)[tid] = reinterpret_cast<G_PTR(const v4f)>(K8_W + OFF_PF_W0)[tid];
    } else if (tid < 576) {
        int o = tid - 384;
        reinterpret_cast<v4f*>(sm.b0.s_pfw1)[o] = reinterpret_cast<G_PTR(const v4f)>(K8_W + OFF_PF_W1)[o];
    } else if (tid < 576 + K * 8) {
        int o = tid - 576;
        sm.b0.s_T[o] = K8_W[OFF_T + o];
    } else if (tid >= 608 && tid < 608 + kk8) {
        int o = tid - 608;
        int p = o >> 3, c = o & 7;
        float tg = K8_PF_TH_GAM[o], tb = K8_PF_TH_BET[o], gg, gb;
        read_gg_gb(o, gg, gb);
        sm.b0.s_gbet[o] = gb;
        sm.b0.s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
        sm.b0.s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
    }
    __syncthreads();

    // Stage 1: 1-pass s_dpf0 (for ALL K<=4: kk48 <= 768 <= 1024!)
    if (tid < kk48) {
        int p = div3_u512(tid >> 4), j = tid - p * 48;
        const float4* po4 = reinterpret_cast<const float4*>(sm.b0.s_dpfout + p * 16);
        const float4* w14 = reinterpret_cast<const float4*>(sm.b0.s_pfw1 + j * 16);
        float dph = (dot4(po4[0], w14[0]) + dot4(po4[1], w14[1]))
                  + (dot4(po4[2], w14[2]) + dot4(po4[3], w14[3]));
        sm.b0.s_dpf0[p * 96 + j]      = dph * K8_PF_G[tid];
        sm.b0.s_dpf0[p * 96 + 48 + j] = dph * K8_PF_V[tid];
    }
    __syncthreads();

    // Stage 2: 4-way swap4_reduce s_dz_pf + 1-pass concurrent s_sumA/s_sumB!
    if (K == 2) {
        if (tid < 256) {
            int id = tid >> 2, g = tid & 3;
            int p = id >> 4, i = id & 15;
            const float4* d0p4 = reinterpret_cast<const float4*>(sm.b0.s_dpf0 + p * 96);
            const float4* w0p4 = reinterpret_cast<const float4*>(sm.b0.s_pfw0 + i * 96);
            int j4 = g * 6;
            float acc = (dot4(d0p4[j4+0], w0p4[j4+0]) + dot4(d0p4[j4+1], w0p4[j4+1]))
                      + (dot4(d0p4[j4+2], w0p4[j4+2]) + dot4(d0p4[j4+3], w0p4[j4+3]))
                      + (dot4(d0p4[j4+4], w0p4[j4+4]) + dot4(d0p4[j4+5], w0p4[j4+5]));
            acc = swap4_reduce(acc);
            if (g == 0) sm.b0.s_dz_pf[id] = acc;
        } else if (tid < 448) {
            int idx = tid - 256;
            int a = (idx >= 96) ? 1 : 0, j = idx - a * 96;
            sm.b0.s_sumA[idx] = sm.b0.s_dpf0[(a * 2 + 0) * 96 + j] + sm.b0.s_dpf0[(a * 2 + 1) * 96 + j];
            sm.b0.s_sumB[idx] = sm.b0.s_dpf0[(0 * 2 + a) * 96 + j] + sm.b0.s_dpf0[(1 * 2 + a) * 96 + j];
        }
    } else if (K == 3) {
        if (tid < 576) {
            int id = tid >> 2, g = tid & 3;
            int p = id >> 4, i = id & 15;
            const float4* d0p4 = reinterpret_cast<const float4*>(sm.b0.s_dpf0 + p * 96);
            const float4* w0p4 = reinterpret_cast<const float4*>(sm.b0.s_pfw0 + i * 96);
            int j4 = g * 6;
            float acc = (dot4(d0p4[j4+0], w0p4[j4+0]) + dot4(d0p4[j4+1], w0p4[j4+1]))
                      + (dot4(d0p4[j4+2], w0p4[j4+2]) + dot4(d0p4[j4+3], w0p4[j4+3]))
                      + (dot4(d0p4[j4+4], w0p4[j4+4]) + dot4(d0p4[j4+5], w0p4[j4+5]));
            acc = swap4_reduce(acc);
            if (g == 0) sm.b0.s_dz_pf[id] = acc;
        } else if (tid < 864) {
            int idx = tid - 576;
            int a = div3_u512(idx >> 5), j = idx - a * 96;
            sm.b0.s_sumA[idx] = sm.b0.s_dpf0[(a*3+0)*96+j] + sm.b0.s_dpf0[(a*3+1)*96+j] + sm.b0.s_dpf0[(a*3+2)*96+j];
            sm.b0.s_sumB[idx] = sm.b0.s_dpf0[(0*3+a)*96+j] + sm.b0.s_dpf0[(1*3+a)*96+j] + sm.b0.s_dpf0[(2*3+a)*96+j];
        }
    } else {
        if (tid < kk16) {
            int p = tid >> 4, i = tid & 15;
            const float4* d0p4 = reinterpret_cast<const float4*>(sm.b0.s_dpf0 + p * 96);
            const float4* w0p4 = reinterpret_cast<const float4*>(sm.b0.s_pfw0 + i * 96);
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (int j4 = 0; j4 < 24; ++j4) acc += dot4(d0p4[j4], w0p4[j4]);
            sm.b0.s_dz_pf[tid] = acc;
        } else if (tid >= 256 && tid < 256 + K * 96) {
            int idx = tid - 256;
            int a = idx / 96, j = idx - a * 96;
            float sa = 0.0f, sb = 0.0f;
            for (int b = 0; b < K; ++b) {
                sa += sm.b0.s_dpf0[(a * K + b) * 96 + j];
                sb += sm.b0.s_dpf0[(b * K + a) * 96 + j];
            }
            sm.b0.s_sumA[idx] = sa; sm.b0.s_sumB[idx] = sb;
        }
    }
    __syncthreads();

    // Stage 3: 1.5x PF_W0 Adam (tid 0..511 dual + tid 512..1023 single + T Adam!)
    if (tid < 512) {
        int i_raw0 = div3_u512(tid >> 5), j_w0 = tid - i_raw0 * 96;
        int idx1 = tid + 1024;
        int i_raw1 = div3_u512(idx1 >> 5), j_w1 = idx1 - i_raw1 * 96;
        int i_w1 = i_raw1 - 8;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int a = 0; a < K; ++a) {
            acc0 += sm.b0.s_T[a * 8 + i_raw0] * sm.b0.s_sumA[a * 96 + j_w0];
            acc1 += sm.b0.s_T[a * 8 + i_w1]   * sm.b0.s_sumB[a * 96 + j_w1];
        }
        int gi0 = OFF_PF_W0 + tid, gi1 = OFF_PF_W0 + idx1;
        float g0 = K8_G[gi0] + acc0, g1 = K8_G[gi1] + acc1;
        if (do_adam) {
            float m0 = K8_M[gi0], v0 = K8_V[gi0], m1 = K8_M[gi1], v1 = K8_V[gi1];
            K8_G[gi0] = do_zero_grad ? 0.0f : g0;
            K8_G[gi1] = do_zero_grad ? 0.0f : g1;
            m0 = beta1 * m0 + b1c * g0; v0 = beta2 * v0 + b2c * g0 * g0;
            m1 = beta1 * m1 + b1c * g1; v1 = beta2 * v1 + b2c * g1 * g1;
            K8_M[gi0] = m0; K8_V[gi0] = v0;
            K8_M[gi1] = m1; K8_V[gi1] = v1;
            K8_W[gi0] = sm.b0.s_pfw0[tid]  - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
            K8_W[gi1] = sm.b0.s_pfw0[idx1] - step_size * (m1 * rcpf(sqrtf(v1) * inv_sqrt_bc2 + eps));
        } else { K8_G[gi0] = g0; K8_G[gi1] = g1; }
    } else {
        int i_raw = div3_u512(tid >> 5), j_w0 = tid - i_raw * 96;
        int is_b = (i_raw >= 8) ? 1 : 0;
        int i_w0 = is_b ? (i_raw - 8) : i_raw;
        const float* sAB = is_b ? sm.b0.s_sumB : sm.b0.s_sumA;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (int a = 0; a < K; ++a) acc += sm.b0.s_T[a * 8 + i_w0] * sAB[a * 96 + j_w0];
        int gi = OFF_PF_W0 + tid;
        float g = K8_G[gi] + acc;
        if (do_adam) {
            float m = K8_M[gi], v = K8_V[gi];
            K8_G[gi] = do_zero_grad ? 0.0f : g;
            m = beta1 * m + b1c * g; v = beta2 * v + b2c * g * g;
            K8_M[gi] = m; K8_V[gi] = v;
            K8_W[gi] = sm.b0.s_pfw0[tid] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
        } else { K8_G[gi] = g; }

        if (tid < 512 + K * 8) {
            int t = tid - 512, elem = t >> 3, c = t & 7;
            float acct = 0.0f;
            #pragma clang loop unroll(disable)
            for (int other = 0; other < K; ++other) {
                int p_a = elem * K + other, p_b = other * K + elem;
                acct += sm.b0.s_dz_pf[p_a * 16 + c]     + sm.b0.s_gbet[p_a * 8 + c];
                acct += sm.b0.s_dz_pf[p_b * 16 + 8 + c] + sm.b0.s_gbet[p_b * 8 + c];
            }
            int git = OFF_T + t;
            float gt = K8_G[git] + acct;
            if (do_adam) {
                K8_G[git] = do_zero_grad ? 0.0f : gt;
                float m = beta1 * K8_M[git] + b1c * gt;
                float v = beta2 * K8_V[git] + b2c * gt * gt;
                K8_M[git] = m; K8_V[git] = v;
                K8_W[git] = sm.b0.s_T[t] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            } else { K8_G[git] = gt; }
        } else if (tid < 512 + OFF_FREQS && do_adam && do_zero_grad) {
            K8_G[tid - 512] = 0.0f;
        }
    }
    #undef K8_W
    #undef K8_WT
    #undef K8_G
    #undef K8_M
    #undef K8_V
    #undef K8_PF_G
    #undef K8_PF_V
    #undef K8_PF_H
    #undef K8_PF_TH_GAM
    #undef K8_PF_TH_BET
    #undef K8_GRAD_GAM
    #undef K8_GRAD_BET
    #undef K8_GS
    #undef K8_WS_F
}

// ============================================================================
// K8 SPLIT-768 v11c (K <= 4, FAST_SKIP_FN=1): 768 thr/blk, 1-PASS EVERY BLOCK!
//   B0: PF_W0[0..767] (2 syncs!) | B1: PF_W0[768..1535] (2 syncs!) | B2: PF_W1 (1 sync!)
//   B3: T Adam (3 syncs!) | B4..5 (nostr) or B4..7 (16str): rad+ro Adam | B6/B8: zero ws_F!
// ============================================================================
template<int USE_16STR>
static __device__ __forceinline__ void k8_split384_fast_impl(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int next_N3, int step_off
) {
    int bid = BID_X;
    int tid = TID_X; // 0..383 (12 warps -> 2x faster __syncthreads()!)
    if (step_off >= 0) {
        int sidx = p8->g_state[0] + step_off;
        const PersStep __attribute__((address_space(1)))* st = p8->steps_g + sidx;
        step_size = st->step_size;
        inv_sqrt_bc2 = st->inv_sqrt_bc2;
        next_N3 = st->next_N3;
    }
    float b1c = 1.0f - beta1, b2c = 1.0f - beta2;

    if (bid >= 7) {
        int zero_bid = USE_16STR ? 11 : 10;
        if (bid == zero_bid) {
            if (p8->ws_F != nullptr && next_N3 > 0) {
                for (int k = tid; k < next_N3; k += 384) p8->ws_F[k] = 0.0f;
            }
            return;
        }
        if (!do_adam) return;
        if (USE_16STR) {
            int p_idx = (bid - 7) * 256 + tid;
            if (tid < 256 && p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g;
                if (p_idx < 976) {
                    G_PTR(float) gs = p8->G_stripe + p_idx;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 16; r += 4) {
                        s0 += gs[(r+0)*976]; s1 += gs[(r+1)*976]; s2 += gs[(r+2)*976]; s3 += gs[(r+3)*976];
                        if (do_zero_grad) { gs[(r+0)*976]=0; gs[(r+1)*976]=0; gs[(r+2)*976]=0; gs[(r+3)*976]=0; }
                    }
                    g = (s0 + s1) + (s2 + s3);
                    if (!do_zero_grad) p8->G[i] = g;
                } else {
                    g = p8->G[i];
                    if (do_zero_grad) p8->G[i] = 0.0f;
                }
                float m = beta1 * p8->M[i] + b1c * g;
                float v = beta2 * p8->V[i] + b2c * g * g;
                p8->M[i] = m; p8->V[i] = v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        } else {
            int p_idx = (bid - 7) * 384 + tid;
            if (p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g = p8->G[i];
                if (do_zero_grad) p8->G[i] = 0.0f;
                float m = beta1 * p8->M[i] + b1c * g;
                float v = beta2 * p8->V[i] + b2c * g * g;
                p8->M[i] = m; p8->V[i] = v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) union {
        struct {
            __attribute__((aligned(16))) float s_pfw1[768];
            __attribute__((aligned(16))) float s_dpfout[16 * 16];
            __attribute__((aligned(16))) float s_dpf0[16 * 96];
            float s_T[32];
        } w0;
        struct {
            float s_pfh[16 * 48];
            float s_dpfout[16 * 16];
        } w1;
        struct {
            __attribute__((aligned(16))) float s_pfw0[1536];
            __attribute__((aligned(16))) float s_pfw1[768];
            __attribute__((aligned(16))) float s_dpfout[16 * 16];
            __attribute__((aligned(16))) float s_dpf0[16 * 96];
            float s_gbet[16 * 8];
            float s_T[32];
        } t;
    } sm;

    int kk = K * K, kk8 = kk * 8, kk48 = kk * 48;

    auto read_gg_gb = [&](int o, float& gg, float& gb) {
        if (USE_16STR) {
            G_PTR(float) gs_g = p8->G_stripe + 15616 + o;
            G_PTR(float) gs_b = p8->G_stripe + 15616 + 128 + o;
            float sg0 = 0.0f, sg1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                sg0 += gs_g[(r+0)*256]; sg1 += gs_g[(r+1)*256];
                sb0 += gs_b[(r+0)*256]; sb1 += gs_b[(r+1)*256];
            }
            gg = sg0 + sg1; gb = sb0 + sb1;
        } else {
            gg = p8->grad_gam[o]; gb = p8->grad_bet[o];
        }
    };

    // Blocks 4..5: PF_W1 (2 x 384 = 768, 1 sync!)
    if (bid == 4 || bid == 5) {
        for (int idx = tid; idx < kk48; idx += 384) sm.w1.s_pfh[idx] = p8->pf_h[idx];
        if (tid < kk8) {
            int p = tid >> 3, c = tid & 7;
            float tg = p8->pf_th_gam[tid], tb = p8->pf_th_bet[tid], gg, gb;
            read_gg_gb(tid, gg, gb);
            sm.w1.s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
            sm.w1.s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
        }
        __syncthreads();
        int idx_w1 = (bid - 4) * 384 + tid;
        int j0 = idx_w1 >> 4, c0 = idx_w1 & 15;
        float acc0 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < kk; ++p) acc0 += sm.w1.s_pfh[p * 48 + j0] * sm.w1.s_dpfout[p * 16 + c0];
        int gi0 = OFF_PF_W1 + idx_w1;
        float g0 = p8->G[gi0] + acc0;
        if (do_adam) {
            float m0 = p8->M[gi0], v0 = p8->V[gi0], w0 = p8->W[gi0];
            p8->G[gi0] = do_zero_grad ? 0.0f : g0;
            m0 = beta1 * m0 + b1c * g0; v0 = beta2 * v0 + b2c * g0 * g0;
            p8->M[gi0] = m0; p8->V[gi0] = v0;
            p8->W[gi0] = w0 - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
        } else { p8->G[gi0] = g0; }
        return;
    }

    // Blocks 0..3: PF_W0 (4 x 384 = 1536, 2 syncs!)
    if (bid <= 3) {
        G_PTR(const float) pf_w1_src = p8->W + (28928 + 1536);
        G_PTR(const float) pf_t_src  = p8->W + (28928 + 2304);
        if (tid < 192) {
            reinterpret_cast<v4f*>(sm.w0.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src)[tid];
        } else if (tid < 192 + K * 8) {
            int o = tid - 192; sm.w0.s_T[o] = pf_t_src[o];
        } else if (tid >= 224 && tid < 224 + kk8) {
            int o = tid - 224, p = o >> 3, c = o & 7;
            float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
            read_gg_gb(o, gg, gb);
            sm.w0.s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
            sm.w0.s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
        }
        __syncthreads();
        for (int idx = tid; idx < kk48; idx += 384) {
            int p = div3_u512(idx >> 4), j = idx - p * 48;
            const v4f* po4 = reinterpret_cast<const v4f*>(sm.w0.s_dpfout + p * 16);
            const v4f* w14 = reinterpret_cast<const v4f*>(sm.w0.s_pfw1 + j * 16);
            v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
            vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd);
            vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd);
            vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
            float dph = v4f_hsum(vd);
            sm.w0.s_dpf0[p * 96 + j]      = dph * p8->pf_g[idx];
            sm.w0.s_dpf0[p * 96 + 48 + j] = dph * p8->pf_v[idx];
        }
        __syncthreads();
        int idx_w0 = (bid & 1) * 384 + tid;
        int i_w = div3_u512(idx_w0 >> 5), j_w = idx_w0 - i_w * 96;
        float acc = 0.0f;
        if (bid <= 1) {
            #pragma clang loop unroll(disable)
            for (int a = 0; a < K; ++a) {
                float sa = 0.0f;
                for (int b = 0; b < K; ++b) sa += sm.w0.s_dpf0[(a * K + b) * 96 + j_w];
                acc += sm.w0.s_T[a * 8 + i_w] * sa;
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int a = 0; a < K; ++a) {
                float sb = 0.0f;
                for (int b = 0; b < K; ++b) sb += sm.w0.s_dpf0[(b * K + a) * 96 + j_w];
                acc += sm.w0.s_T[a * 8 + i_w] * sb;
            }
        }
        int gi = OFF_PF_W0 + bid * 384 + tid;
        float g = p8->G[gi] + acc;
        if (do_adam) {
            float m = p8->M[gi], v = p8->V[gi], w = p8->W[gi];
            p8->G[gi] = do_zero_grad ? 0.0f : g;
            m = beta1 * m + b1c * g; v = beta2 * v + b2c * g * g;
            p8->M[gi] = m; p8->V[gi] = v;
            p8->W[gi] = w - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
        } else { p8->G[gi] = g; }
        return;
    }

    // Block 6: 2-SYNC ZERO-s_dz_pf T Adam via linearity + swap8_reduce (ALL K<=4)!
    G_PTR(const float) pf_w0_src6 = p8->W + 28928;
    G_PTR(const float) pf_w1_src6 = p8->W + (28928 + 1536);
    G_PTR(const float) pf_t_src6  = p8->W + (28928 + 2304);
    reinterpret_cast<v4f*>(sm.t.s_pfw0)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w0_src6)[tid];
    if (tid < 192) {
        reinterpret_cast<v4f*>(sm.t.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src6)[tid];
    } else if (tid < 192 + K * 8) {
        int o = tid - 192; sm.t.s_T[o] = pf_t_src6[o];
    } else if (tid >= 224 && tid < 224 + kk8) {
        int o = tid - 224, p = o >> 3, c = o & 7;
        float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
        read_gg_gb(o, gg, gb);
        sm.t.s_gbet[o] = gb;
        sm.t.s_dpfout[p * 16 + c]     = 0.1f * gg * (1.0f - tg * tg);
        sm.t.s_dpfout[p * 16 + 8 + c] = 0.1f * gb * (1.0f - tb * tb);
    }
    __syncthreads();
    for (int idx = tid; idx < kk48; idx += 384) {
        int p = div3_u512(idx >> 4), j = idx - p * 48;
        const v4f* po4 = reinterpret_cast<const v4f*>(sm.t.s_dpfout + p * 16);
        const v4f* w14 = reinterpret_cast<const v4f*>(sm.t.s_pfw1 + j * 16);
        v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
        vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd);
        vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd);
        vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
        float dph = v4f_hsum(vd);
        sm.t.s_dpf0[p * 96 + j]      = dph * p8->pf_g[idx];
        sm.t.s_dpf0[p * 96 + 48 + j] = dph * p8->pf_v[idx];
    }
    __syncthreads();
    if (tid < K * 64) {
        int tc = tid >> 3, g = tid & 7;
        int elem = tc >> 3, c = tc & 7;
        int j4_0 = g * 3;
        v4f sa0 = {0,0,0,0}, sa1 = {0,0,0,0}, sa2 = {0,0,0,0};
        v4f sb0 = {0,0,0,0}, sb1 = {0,0,0,0}, sb2 = {0,0,0,0};
        #pragma clang loop unroll(disable)
        for (int other = 0; other < K; ++other) {
            const v4f* pa4 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (elem * K + other) * 96);
            const v4f* pb4 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (other * K + elem) * 96);
            sa0 = __musa_add_f_bst4_vv(sa0, pa4[j4_0 + 0]);
            sa1 = __musa_add_f_bst4_vv(sa1, pa4[j4_0 + 1]);
            sa2 = __musa_add_f_bst4_vv(sa2, pa4[j4_0 + 2]);
            sb0 = __musa_add_f_bst4_vv(sb0, pb4[j4_0 + 0]);
            sb1 = __musa_add_f_bst4_vv(sb1, pb4[j4_0 + 1]);
            sb2 = __musa_add_f_bst4_vv(sb2, pb4[j4_0 + 2]);
        }
        const v4f* wa4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0 + c * 96);
        const v4f* wb4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0 + (8 + c) * 96);
        v4f va = __musa_mul_f_bst4_vv(sa0, wa4[j4_0 + 0]);
        va = __musa_fma_f_bst4_vvv(sa1, wa4[j4_0 + 1], va);
        va = __musa_fma_f_bst4_vvv(sa2, wa4[j4_0 + 2], va);
        va = __musa_fma_f_bst4_vvv(sb0, wb4[j4_0 + 0], va);
        va = __musa_fma_f_bst4_vvv(sb1, wb4[j4_0 + 1], va);
        va = __musa_fma_f_bst4_vvv(sb2, wb4[j4_0 + 2], va);
        float acct = swap8_reduce(v4f_hsum(va));
        if (g == 0) {
            for (int other = 0; other < K; ++other) {
                acct += sm.t.s_gbet[(elem * K + other) * 8 + c] + sm.t.s_gbet[(other * K + elem) * 8 + c];
            }
            int git = OFF_T + tc;
            float gt = p8->G[git] + acct;
            if (do_adam) {
                p8->G[git] = do_zero_grad ? 0.0f : gt;
                float m = beta1 * p8->M[git] + b1c * gt;
                float v = beta2 * p8->V[git] + b2c * gt * gt;
                p8->M[git] = m; p8->V[git] = v;
                p8->W[git] = sm.t.s_T[tc] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            } else { p8->G[git] = gt; }
        }
    } else if (tid >= 256 && tid < 256 + OFF_FREQS && do_adam && do_zero_grad) {
        int o = tid - 256;
        if (o >= K * 8) p8->G[o] = 0.0f;
    }
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_pfb_adam_nextpf_k4(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    k8_split384_fast_impl<0>(p8, step_size, inv_sqrt_bc2, beta1, beta2, eps,
        K, do_adam, do_zero_grad, next_N3, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_pfb_adam_nextpf_k4_str(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    k8_split384_fast_impl<1>(p8, step_size, inv_sqrt_bc2, beta1, beta2, eps,
        K, do_adam, do_zero_grad, next_N3, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_pfb_adam_nextpf_k4_full(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    k8_pfb_adam_nextpf_k4_impl<0, 0>(p8, step_size, inv_sqrt_bc2, beta1, beta2, eps,
        K, do_adam, do_zero_grad, do_next_pf, skip_fn_adam, next_N3, step_off);
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_pfb_adam_nextpf_k4_str_full(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    k8_pfb_adam_nextpf_k4_impl<1, 0>(p8, step_size, inv_sqrt_bc2, beta1, beta2, eps,
        K, do_adam, do_zero_grad, do_next_pf, skip_fn_adam, next_N3, step_off);
}

extern "C" __global__ void k8_pfb_adam_nextpf_k8(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int K, int do_adam, int do_zero_grad, int do_next_pf, int skip_fn_adam,
    int next_N3, int step_off
) {
    k8_pfb_adam_nextpf_impl<KK_MAX>(p8, step_size, inv_sqrt_bc2, beta1, beta2, eps,
        K, do_adam, do_zero_grad, do_next_pf, skip_fn_adam, next_N3, step_off);
}


// ============================================================================
// Wave 18 K8 Specialized Kernels:
// - k8_k2_256_ns (15 blks x 256 thr) / k8_k2_256_str16 (27 blks x 256 thr): 61 regs, 0 B local, occ=7
// - k8_k3_448_ns (12 blks x 448 thr) / k8_k3_448_str16 (24 blks x 448 thr): 70 regs, 0 B local, occ=3
// Used when skip_fn_adam == 1 && do_next_pf == 0; handles do_adam == 0 & do_zero_grad == 0/1 exactly!
// ============================================================================
template<int USE_16STR>
static __device__ __forceinline__ void k8_k2_256_spec_impl(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int do_adam, int do_zero_grad, int next_N3, int step_off
) {
    int bid = BID_X, tid = TID_X;
    if (step_off >= 0) {
        int sidx = p8->g_state[0] + step_off;
        const PersStep __attribute__((address_space(1)))* st = p8->steps_g + sidx;
        step_size = st->step_size; inv_sqrt_bc2 = st->inv_sqrt_bc2; next_N3 = st->next_N3;
    }
    float b1c = 1.0f - beta1, b2c = 1.0f - beta2;
    if (bid >= 10) {
        int zero_bid = USE_16STR ? 26 : 14;
        if (bid == zero_bid) {
            if (p8->ws_F != nullptr && next_N3 > 0) {
                int n4 = next_N3 >> 2; v4f z = {0.0f, 0.0f, 0.0f, 0.0f};
                G_PTR(v4f) f4 = reinterpret_cast<G_PTR(v4f)>(p8->ws_F);
                for (int k = tid; k < n4; k += 256) f4[k] = z;
                for (int k = (n4 << 2) + tid; k < next_N3; k += 256) p8->ws_F[k] = 0.0f;
            }
            return;
        }
        if constexpr (USE_16STR) {
            int p_idx = (bid - 10) * 64 + tid;
            if (tid < 64 && p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g;
                if (p_idx < 976) {
                    G_PTR(float) gs = p8->G_stripe + p_idx;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 16; r += 4) {
                        s0 += gs[(r+0)*976]; s1 += gs[(r+1)*976]; s2 += gs[(r+2)*976]; s3 += gs[(r+3)*976];
                        if (do_adam && do_zero_grad) { gs[(r+0)*976]=0.0f; gs[(r+1)*976]=0.0f; gs[(r+2)*976]=0.0f; gs[(r+3)*976]=0.0f; }
                    }
                    g = (s0 + s1) + (s2 + s3);
                    if (!do_adam) {
                        p8->G[i] += g;
                        for (int r = 0; r < 16; ++r) gs[r*976] = 0.0f;
                        return;
                    }
                    if (!do_zero_grad) p8->G[i] = g;
                } else {
                    if (!do_adam) return;
                    g = p8->G[i];
                    if (do_zero_grad) p8->G[i] = 0.0f;
                }
                float m = beta1 * p8->M[i] + b1c * g, v = beta2 * p8->V[i] + b2c * g * g;
                p8->M[i] = m; p8->V[i] = v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        } else {
            if (!do_adam) return;
            int p_idx = (bid - 10) * 256 + tid;
            if (p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g = p8->G[i];
                if (do_zero_grad) p8->G[i] = 0.0f;
                float m = beta1 * p8->M[i] + b1c * g, v = beta2 * p8->V[i] + b2c * g * g;
                p8->M[i] = m; p8->V[i] = v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        }
        return;
    }
    __shared__ __attribute__((aligned(16))) union {
        struct { __attribute__((aligned(16))) float s_pfw1[768]; __attribute__((aligned(16))) float s_dpfout[64]; __attribute__((aligned(16))) float s_dpf0[384]; float s_T[16]; } w0;
        struct { float s_pfh[192]; float s_dpfout[64]; } w1;
        struct { __attribute__((aligned(16))) float s_pfw0[1536]; __attribute__((aligned(16))) float s_pfw1[768]; __attribute__((aligned(16))) float s_dpfout[64]; __attribute__((aligned(16))) float s_dpf0[384]; float s_gbet[32]; float s_T[16]; } t;
    } sm;
    auto read_gg_gb = [&](int o, float& gg, float& gb) {
        if constexpr (USE_16STR) {
            G_PTR(float) gs_g = p8->G_stripe + 15616 + o;
            G_PTR(float) gs_b = p8->G_stripe + 15616 + 128 + o;
            float sg0 = 0.0f, sg1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                sg0 += gs_g[(r+0)*256]; sg1 += gs_g[(r+1)*256];
                sb0 += gs_b[(r+0)*256]; sb1 += gs_b[(r+1)*256];
            }
            gg = sg0 + sg1; gb = sb0 + sb1;
        } else { gg = p8->grad_gam[o]; gb = p8->grad_bet[o]; }
    };
    if (bid >= 6 && bid <= 8) {
        if (tid < 192) sm.w1.s_pfh[tid] = p8->pf_h[tid];
        if (tid < 32) {
            int p = tid >> 3, c = tid & 7; float tg = p8->pf_th_gam[tid], tb = p8->pf_th_bet[tid], gg, gb;
            read_gg_gb(tid, gg, gb);
            sm.w1.s_dpfout[p*16+c] = 0.1f*gg*(1.0f-tg*tg); sm.w1.s_dpfout[p*16+8+c] = 0.1f*gb*(1.0f-tb*tb);
        }
        __syncthreads();
        int idx_w1 = (bid - 6) * 256 + tid, j0 = idx_w1 >> 4, c0 = idx_w1 & 15;
        float acc0 = sm.w1.s_pfh[0*48+j0]*sm.w1.s_dpfout[0*16+c0] + sm.w1.s_pfh[1*48+j0]*sm.w1.s_dpfout[1*16+c0]
                   + sm.w1.s_pfh[2*48+j0]*sm.w1.s_dpfout[2*16+c0] + sm.w1.s_pfh[3*48+j0]*sm.w1.s_dpfout[3*16+c0];
        int gi0 = OFF_PF_W1 + idx_w1; float g0 = p8->G[gi0] + acc0;
        if (do_adam) {
            float m0 = p8->M[gi0], v0 = p8->V[gi0], w0 = p8->W[gi0];
            p8->G[gi0] = do_zero_grad ? 0.0f : g0;
            m0 = beta1*m0+b1c*g0; v0 = beta2*v0+b2c*g0*g0; p8->M[gi0]=m0; p8->V[gi0]=v0;
            p8->W[gi0] = w0 - step_size * (m0 * rcpf(sqrtf(v0) * inv_sqrt_bc2 + eps));
        } else p8->G[gi0] = g0;
        return;
    }
    if (bid <= 5) {
        G_PTR(const float) pf_w1_src = p8->W + (28928 + 1536);
        G_PTR(const float) pf_t_src  = p8->W + (28928 + 2304);
        if (tid < 192) reinterpret_cast<v4f*>(sm.w0.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src)[tid];
        else if (tid < 208) sm.w0.s_T[tid - 192] = pf_t_src[tid - 192];
        else if (tid >= 224) {
            int o = tid - 224, p = o >> 3, c = o & 7; float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
            read_gg_gb(o, gg, gb);
            sm.w0.s_dpfout[p*16+c] = 0.1f*gg*(1.0f-tg*tg); sm.w0.s_dpfout[p*16+8+c] = 0.1f*gb*(1.0f-tb*tb);
        }
        __syncthreads();
        if (tid < 192) {
            int p = div3_u512(tid >> 4), j = tid - p * 48;
            const v4f* po4 = reinterpret_cast<const v4f*>(sm.w0.s_dpfout + p * 16);
            const v4f* w14 = reinterpret_cast<const v4f*>(sm.w0.s_pfw1 + j * 16);
            v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
            vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd); vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd); vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
            float dph = v4f_hsum(vd);
            sm.w0.s_dpf0[p*96+j] = dph * p8->pf_g[tid]; sm.w0.s_dpf0[p*96+48+j] = dph * p8->pf_v[tid];
        }
        __syncthreads();
        int idx_all = bid * 256 + tid, i_raw = div3_u512(idx_all >> 5), j_w = idx_all - i_raw * 96;
        int is_b = (i_raw >= 8) ? 1 : 0, i_w = is_b ? (i_raw - 8) : i_raw;
        float acc = !is_b
            ? (sm.w0.s_T[i_w]*(sm.w0.s_dpf0[j_w]+sm.w0.s_dpf0[96+j_w]) + sm.w0.s_T[8+i_w]*(sm.w0.s_dpf0[192+j_w]+sm.w0.s_dpf0[288+j_w]))
            : (sm.w0.s_T[i_w]*(sm.w0.s_dpf0[j_w]+sm.w0.s_dpf0[192+j_w]) + sm.w0.s_T[8+i_w]*(sm.w0.s_dpf0[96+j_w]+sm.w0.s_dpf0[288+j_w]));
        int gi = OFF_PF_W0 + idx_all; float g = p8->G[gi] + acc;
        if (do_adam) {
            float m = p8->M[gi], v = p8->V[gi], w = p8->W[gi]; p8->G[gi] = do_zero_grad ? 0.0f : g;
            m = beta1*m+b1c*g; v = beta2*v+b2c*g*g; p8->M[gi]=m; p8->V[gi]=v;
            p8->W[gi] = w - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
        } else p8->G[gi] = g;
        return;
    }
    G_PTR(const float) pf_w0_src6 = p8->W + 28928;
    G_PTR(const float) pf_w1_src6 = p8->W + (28928 + 1536);
    G_PTR(const float) pf_t_src6  = p8->W + (28928 + 2304);
    reinterpret_cast<v4f*>(sm.t.s_pfw0)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w0_src6)[tid];
    if (tid < 128) reinterpret_cast<v4f*>(sm.t.s_pfw0)[256 + tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w0_src6)[256 + tid];
    if (tid < 192) reinterpret_cast<v4f*>(sm.t.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src6)[tid];
    else if (tid < 208) sm.t.s_T[tid - 192] = pf_t_src6[tid - 192];
    else if (tid >= 224) {
        int o = tid - 224, p = o >> 3, c = o & 7; float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
        read_gg_gb(o, gg, gb); sm.t.s_gbet[o] = gb;
        sm.t.s_dpfout[p*16+c] = 0.1f*gg*(1.0f-tg*tg); sm.t.s_dpfout[p*16+8+c] = 0.1f*gb*(1.0f-tb*tb);
    }
    __syncthreads();
    if (tid < 192) {
        int p = div3_u512(tid >> 4), j = tid - p * 48;
        const v4f* po4 = reinterpret_cast<const v4f*>(sm.t.s_dpfout + p * 16);
        const v4f* w14 = reinterpret_cast<const v4f*>(sm.t.s_pfw1 + j * 16);
        v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
        vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd); vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd); vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
        float dph = v4f_hsum(vd);
        sm.t.s_dpf0[p*96+j] = dph * p8->pf_g[tid]; sm.t.s_dpf0[p*96+48+j] = dph * p8->pf_v[tid];
    }
    __syncthreads();
    if (tid < 128) {
        int tc = tid >> 3, g = tid & 7, elem = tc >> 3, c = tc & 7, j4_0 = g * 3;
        const v4f* pa0 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (elem*2+0)*96);
        const v4f* pa1 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (elem*2+1)*96);
        const v4f* pb0 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (0*2+elem)*96);
        const v4f* pb1 = reinterpret_cast<const v4f*>(sm.t.s_dpf0 + (1*2+elem)*96);
        const v4f* wa4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0 + c*96);
        const v4f* wb4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0 + (8+c)*96);
        v4f va = __musa_mul_f_bst4_vv(__musa_add_f_bst4_vv(pa0[j4_0+0], pa1[j4_0+0]), wa4[j4_0+0]);
        va = __musa_fma_f_bst4_vvv(__musa_add_f_bst4_vv(pa0[j4_0+1], pa1[j4_0+1]), wa4[j4_0+1], va);
        va = __musa_fma_f_bst4_vvv(__musa_add_f_bst4_vv(pa0[j4_0+2], pa1[j4_0+2]), wa4[j4_0+2], va);
        va = __musa_fma_f_bst4_vvv(__musa_add_f_bst4_vv(pb0[j4_0+0], pb1[j4_0+0]), wb4[j4_0+0], va);
        va = __musa_fma_f_bst4_vvv(__musa_add_f_bst4_vv(pb0[j4_0+1], pb1[j4_0+1]), wb4[j4_0+1], va);
        va = __musa_fma_f_bst4_vvv(__musa_add_f_bst4_vv(pb0[j4_0+2], pb1[j4_0+2]), wb4[j4_0+2], va);
        float acct = swap8_reduce(v4f_hsum(va));
        if (g == 0) {
            acct += sm.t.s_gbet[(elem*2+0)*8+c]+sm.t.s_gbet[(0*2+elem)*8+c]+sm.t.s_gbet[(elem*2+1)*8+c]+sm.t.s_gbet[(1*2+elem)*8+c];
            int git = OFF_T + tc; float gt = p8->G[git] + acct;
            if (do_adam) {
                p8->G[git] = do_zero_grad ? 0.0f : gt;
                float m = beta1*p8->M[git]+b1c*gt, v = beta2*p8->V[git]+b2c*gt*gt; p8->M[git]=m; p8->V[git]=v;
                p8->W[git] = sm.t.s_T[tc] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            } else p8->G[git] = gt;
        }
    } else if (tid >= 128 && tid < 128 + OFF_FREQS && do_adam && do_zero_grad) {
        int o = tid - 128; if (o >= 16) p8->G[o] = 0.0f;
    }
}

template<int USE_16STR>
static __device__ __forceinline__ void k8_k3_448_spec_impl(
    const K8Ptrs* __restrict__ p8,
    float step_size, float inv_sqrt_bc2, float beta1, float beta2, float eps,
    int do_adam, int do_zero_grad, int next_N3, int step_off
) {
    int bid = BID_X, tid = TID_X;
    if (step_off >= 0) {
        int sidx = p8->g_state[0] + step_off;
        const PersStep __attribute__((address_space(1)))* st = p8->steps_g + sidx;
        step_size = st->step_size; inv_sqrt_bc2 = st->inv_sqrt_bc2; next_N3 = st->next_N3;
    }
    float b1c = 1.0f - beta1, b2c = 1.0f - beta2;
    if (bid >= 7) {
        int zero_bid = USE_16STR ? 23 : 11;
        if (bid == zero_bid) {
            if (p8->ws_F != nullptr && next_N3 > 0) {
                int n4 = next_N3 >> 2; v4f z = {0.0f, 0.0f, 0.0f, 0.0f};
                G_PTR(v4f) f4 = reinterpret_cast<G_PTR(v4f)>(p8->ws_F);
                for (int k = tid; k < n4; k += 448) f4[k] = z;
                for (int k = (n4 << 2) + tid; k < next_N3; k += 448) p8->ws_F[k] = 0.0f;
            }
            return;
        }
        if constexpr (USE_16STR) {
            int p_idx = (bid - 7) * 64 + tid;
            if (tid < 64 && p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g;
                if (p_idx < 976) {
                    G_PTR(float) gs = p8->G_stripe + p_idx;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 16; r += 4) {
                        s0 += gs[(r+0)*976]; s1 += gs[(r+1)*976]; s2 += gs[(r+2)*976]; s3 += gs[(r+3)*976];
                        if (do_adam && do_zero_grad) { gs[(r+0)*976]=0.0f; gs[(r+1)*976]=0.0f; gs[(r+2)*976]=0.0f; gs[(r+3)*976]=0.0f; }
                    }
                    g = (s0 + s1) + (s2 + s3);
                    if (!do_adam) {
                        p8->G[i] += g;
                        for (int r = 0; r < 16; ++r) gs[r*976] = 0.0f;
                        return;
                    }
                    if (!do_zero_grad) p8->G[i] = g;
                } else {
                    if (!do_adam) return;
                    g = p8->G[i];
                    if (do_zero_grad) p8->G[i] = 0.0f;
                }
                float m = beta1*p8->M[i]+b1c*g, v = beta2*p8->V[i]+b2c*g*g; p8->M[i]=m; p8->V[i]=v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        } else {
            if (!do_adam) return;
            int p_idx = (bid - 7) * 256 + tid;
            if (tid < 256 && p_idx < 1016) {
                int i = (p_idx < 976) ? (OFF_FREQS + p_idx) : (OFF_AL1 + (p_idx - 976));
                float g = p8->G[i];
                if (do_zero_grad) p8->G[i] = 0.0f;
                float m = beta1*p8->M[i]+b1c*g, v = beta2*p8->V[i]+b2c*g*g; p8->M[i]=m; p8->V[i]=v;
                p8->W[i] = p8->W[i] - step_size * (m * rcpf(sqrtf(v) * inv_sqrt_bc2 + eps));
            }
        }
        return;
    }
    __shared__ __attribute__((aligned(16))) union {
        struct { __attribute__((aligned(16))) float s_pfw1[768]; __attribute__((aligned(16))) float s_dpfout[144]; __attribute__((aligned(16))) float s_dpf0[864]; float s_T[24]; } w0;
        struct { float s_pfh[432]; float s_dpfout[144]; } w1;
        struct { __attribute__((aligned(16))) float s_pfw0[1536]; __attribute__((aligned(16))) float s_pfw1[768]; __attribute__((aligned(16))) float s_dpfout[144]; __attribute__((aligned(16))) float s_dpf0[864]; float s_gbet[72]; float s_T[24]; } t;
    } sm;
    auto read_gg_gb = [&](int o, float& gg, float& gb) {
        if constexpr (USE_16STR) {
            G_PTR(float) gs_g = p8->G_stripe + 15616 + o;
            G_PTR(float) gs_b = p8->G_stripe + 15616 + 128 + o;
            float sg0 = 0.0f, sg1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                sg0 += gs_g[(r+0)*256]; sg1 += gs_g[(r+1)*256];
                sb0 += gs_b[(r+0)*256]; sb1 += gs_b[(r+1)*256];
            }
            gg = sg0 + sg1; gb = sb0 + sb1;
        } else { gg = p8->grad_gam[o]; gb = p8->grad_bet[o]; }
    };
    if (bid == 4 || bid == 5) {
        if (tid < 432) sm.w1.s_pfh[tid] = p8->pf_h[tid];
        if (tid < 72) {
            int p = tid >> 3, c = tid & 7; float tg = p8->pf_th_gam[tid], tb = p8->pf_th_bet[tid], gg, gb;
            read_gg_gb(tid, gg, gb);
            sm.w1.s_dpfout[p*16+c] = 0.1f*gg*(1.0f-tg*tg); sm.w1.s_dpfout[p*16+8+c] = 0.1f*gb*(1.0f-tb*tb);
        }
        __syncthreads();
        if (tid < 384) {
            int idx_w1 = (bid - 4)*384 + tid, j0 = idx_w1 >> 4, c0 = idx_w1 & 15; float acc0 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 9; ++p) acc0 += sm.w1.s_pfh[p*48+j0]*sm.w1.s_dpfout[p*16+c0];
            int gi0 = OFF_PF_W1 + idx_w1; float g0 = p8->G[gi0] + acc0;
            if (do_adam) {
                float m0=p8->M[gi0], v0=p8->V[gi0], w0=p8->W[gi0]; p8->G[gi0]=do_zero_grad?0.0f:g0;
                m0=beta1*m0+b1c*g0; v0=beta2*v0+b2c*g0*g0; p8->M[gi0]=m0; p8->V[gi0]=v0;
                p8->W[gi0]=w0-step_size*(m0*rcpf(sqrtf(v0)*inv_sqrt_bc2+eps));
            } else p8->G[gi0]=g0;
        }
        return;
    }
    if (bid <= 3) {
        G_PTR(const float) pf_w1_src = p8->W+(28928+1536);
        G_PTR(const float) pf_t_src  = p8->W+(28928+2304);
        if (tid < 192) reinterpret_cast<v4f*>(sm.w0.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src)[tid];
        else if (tid < 216) sm.w0.s_T[tid-192] = pf_t_src[tid-192];
        else if (tid >= 224 && tid < 296) {
            int o = tid-224, p = o>>3, c = o&7; float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
            read_gg_gb(o, gg, gb);
            sm.w0.s_dpfout[p*16+c]=0.1f*gg*(1.0f-tg*tg); sm.w0.s_dpfout[p*16+8+c]=0.1f*gb*(1.0f-tb*tb);
        }
        __syncthreads();
        if (tid < 432) {
            int p = div3_u512(tid>>4), j = tid - p*48;
            const v4f* po4 = reinterpret_cast<const v4f*>(sm.w0.s_dpfout + p*16);
            const v4f* w14 = reinterpret_cast<const v4f*>(sm.w0.s_pfw1 + j*16);
            v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
            vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd); vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd); vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
            float dph = v4f_hsum(vd);
            sm.w0.s_dpf0[p*96+j] = dph*p8->pf_g[tid]; sm.w0.s_dpf0[p*96+48+j] = dph*p8->pf_v[tid];
        }
        __syncthreads();
        if (tid < 384) {
            int idx_w0 = (bid&1)*384 + tid, i_w = div3_u512(idx_w0>>5), j_w = idx_w0 - i_w*96;
            float acc;
            if (bid <= 1) {
                acc = sm.w0.s_T[i_w]*(sm.w0.s_dpf0[j_w]+sm.w0.s_dpf0[96+j_w]+sm.w0.s_dpf0[192+j_w])
                    + sm.w0.s_T[8+i_w]*(sm.w0.s_dpf0[288+j_w]+sm.w0.s_dpf0[384+j_w]+sm.w0.s_dpf0[480+j_w])
                    + sm.w0.s_T[16+i_w]*(sm.w0.s_dpf0[576+j_w]+sm.w0.s_dpf0[672+j_w]+sm.w0.s_dpf0[768+j_w]);
            } else {
                acc = sm.w0.s_T[i_w]*(sm.w0.s_dpf0[j_w]+sm.w0.s_dpf0[288+j_w]+sm.w0.s_dpf0[576+j_w])
                    + sm.w0.s_T[8+i_w]*(sm.w0.s_dpf0[96+j_w]+sm.w0.s_dpf0[384+j_w]+sm.w0.s_dpf0[672+j_w])
                    + sm.w0.s_T[16+i_w]*(sm.w0.s_dpf0[192+j_w]+sm.w0.s_dpf0[480+j_w]+sm.w0.s_dpf0[768+j_w]);
            }
            int gi = OFF_PF_W0 + bid*384 + tid; float g = p8->G[gi] + acc;
            if (do_adam) {
                float m=p8->M[gi], v=p8->V[gi], w=p8->W[gi]; p8->G[gi]=do_zero_grad?0.0f:g;
                m=beta1*m+b1c*g; v=beta2*v+b2c*g*g; p8->M[gi]=m; p8->V[gi]=v;
                p8->W[gi]=w-step_size*(m*rcpf(sqrtf(v)*inv_sqrt_bc2+eps));
            } else p8->G[gi]=g;
        }
        return;
    }
    G_PTR(const float) pf_w0_src6 = p8->W+28928;
    G_PTR(const float) pf_w1_src6 = p8->W+(28928+1536);
    G_PTR(const float) pf_t_src6  = p8->W+(28928+2304);
    if (tid < 384) reinterpret_cast<v4f*>(sm.t.s_pfw0)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w0_src6)[tid];
    if (tid < 192) reinterpret_cast<v4f*>(sm.t.s_pfw1)[tid] = reinterpret_cast<G_PTR(const v4f)>(pf_w1_src6)[tid];
    else if (tid < 216) sm.t.s_T[tid-192] = pf_t_src6[tid-192];
    else if (tid >= 376) {
        int o = tid-376, p = o>>3, c = o&7; float tg = p8->pf_th_gam[o], tb = p8->pf_th_bet[o], gg, gb;
        read_gg_gb(o, gg, gb); sm.t.s_gbet[o] = gb;
        sm.t.s_dpfout[p*16+c]=0.1f*gg*(1.0f-tg*tg); sm.t.s_dpfout[p*16+8+c]=0.1f*gb*(1.0f-tb*tb);
    }
    __syncthreads();
    if (tid < 432) {
        int p = div3_u512(tid>>4), j = tid - p*48;
        const v4f* po4 = reinterpret_cast<const v4f*>(sm.t.s_dpfout + p*16);
        const v4f* w14 = reinterpret_cast<const v4f*>(sm.t.s_pfw1 + j*16);
        v4f vd = __musa_mul_f_bst4_vv(po4[0], w14[0]);
        vd = __musa_fma_f_bst4_vvv(po4[1], w14[1], vd); vd = __musa_fma_f_bst4_vvv(po4[2], w14[2], vd); vd = __musa_fma_f_bst4_vvv(po4[3], w14[3], vd);
        float dph = v4f_hsum(vd);
        sm.t.s_dpf0[p*96+j] = dph*p8->pf_g[tid]; sm.t.s_dpf0[p*96+48+j] = dph*p8->pf_v[tid];
    }
    __syncthreads();
    if (tid < 192) {
        int tc = tid>>3, g = tid&7, elem = tc>>3, c = tc&7, j4_0 = g*3;
        const v4f* pa0 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(elem*3+0)*96);
        const v4f* pa1 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(elem*3+1)*96);
        const v4f* pa2 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(elem*3+2)*96);
        const v4f* pb0 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(0*3+elem)*96);
        const v4f* pb1 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(1*3+elem)*96);
        const v4f* pb2 = reinterpret_cast<const v4f*>(sm.t.s_dpf0+(2*3+elem)*96);
        const v4f* wa4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0+c*96);
        const v4f* wb4 = reinterpret_cast<const v4f*>(sm.t.s_pfw0+(8+c)*96);
        v4f sa0=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pa0[j4_0+0],pa1[j4_0+0]),pa2[j4_0+0]);
        v4f sa1=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pa0[j4_0+1],pa1[j4_0+1]),pa2[j4_0+1]);
        v4f sa2=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pa0[j4_0+2],pa1[j4_0+2]),pa2[j4_0+2]);
        v4f sb0=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pb0[j4_0+0],pb1[j4_0+0]),pb2[j4_0+0]);
        v4f sb1=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pb0[j4_0+1],pb1[j4_0+1]),pb2[j4_0+1]);
        v4f sb2=__musa_add_f_bst4_vv(__musa_add_f_bst4_vv(pb0[j4_0+2],pb1[j4_0+2]),pb2[j4_0+2]);
        v4f va=__musa_mul_f_bst4_vv(sa0,wa4[j4_0+0]);
        va=__musa_fma_f_bst4_vvv(sa1,wa4[j4_0+1],va); va=__musa_fma_f_bst4_vvv(sa2,wa4[j4_0+2],va);
        va=__musa_fma_f_bst4_vvv(sb0,wb4[j4_0+0],va); va=__musa_fma_f_bst4_vvv(sb1,wb4[j4_0+1],va); va=__musa_fma_f_bst4_vvv(sb2,wb4[j4_0+2],va);
        float acct = swap8_reduce(v4f_hsum(va));
        if (g == 0) {
            acct += sm.t.s_gbet[(elem*3+0)*8+c]+sm.t.s_gbet[(0*3+elem)*8+c]
                  + sm.t.s_gbet[(elem*3+1)*8+c]+sm.t.s_gbet[(1*3+elem)*8+c]
                  + sm.t.s_gbet[(elem*3+2)*8+c]+sm.t.s_gbet[(2*3+elem)*8+c];
            int git = OFF_T + tc; float gt = p8->G[git] + acct;
            if (do_adam) {
                p8->G[git]=do_zero_grad?0.0f:gt;
                float m=beta1*p8->M[git]+b1c*gt, v=beta2*p8->V[git]+b2c*gt*gt; p8->M[git]=m; p8->V[git]=v;
                p8->W[git]=sm.t.s_T[tc]-step_size*(m*rcpf(sqrtf(v)*inv_sqrt_bc2+eps));
            } else p8->G[git]=gt;
        }
    } else if (tid >= 192 && tid < 192 + OFF_FREQS && do_adam && do_zero_grad) {
        int o = tid-192; if (o >= 24) p8->G[o] = 0.0f;
    }
}

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_k2_256_ns(
    const K8Ptrs* __restrict__ p8, float ss, float ib2, float b1, float b2, float eps,
    int K, int da, int dz, int dnp, int sfa, int nN3, int soff
) { k8_k2_256_spec_impl<0>(p8, ss, ib2, b1, b2, eps, da, dz, nN3, soff); }

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_k2_256_str16(
    const K8Ptrs* __restrict__ p8, float ss, float ib2, float b1, float b2, float eps,
    int K, int da, int dz, int dnp, int sfa, int nN3, int soff
) { k8_k2_256_spec_impl<1>(p8, ss, ib2, b1, b2, eps, da, dz, nN3, soff); }

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_k3_448_ns(
    const K8Ptrs* __restrict__ p8, float ss, float ib2, float b1, float b2, float eps,
    int K, int da, int dz, int dnp, int sfa, int nN3, int soff
) { k8_k3_448_spec_impl<0>(p8, ss, ib2, b1, b2, eps, da, dz, nN3, soff); }

extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k8_k3_448_str16(
    const K8Ptrs* __restrict__ p8, float ss, float ib2, float b1, float b2, float eps,
    int K, int da, int dz, int dnp, int sfa, int nN3, int soff
) { k8_k3_448_spec_impl<1>(p8, ss, ib2, b1, b2, eps, da, dz, nN3, soff); }


extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_k6b_tfk7(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 0, 1, 1, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_both(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 0, 1, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_16_ns(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 0, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_16_s16(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 1, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_onlyk7(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 1, 1, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_oz3_onlyk6b(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 2, 1, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}


extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfk7_f16_s16(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 4, 0, 1, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfk7_f16_ns(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 4, 0, 0, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfcr_16_s16(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 1, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfcr_16_ns(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 0, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfcr_53_ns(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 2, 0, 0, 0, 0>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}


extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_f1c_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_fast_1c_impl<16, 0, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_f1cs_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_fast_1c_impl<16, 1, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_f16_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_fast_1c_impl<16, 0, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_f16s_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_fast_1c_impl<16, 1, 1, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_impl<16, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfcr_16_s16_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 1, 0, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfcr_16_ns_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 3, 0, 0, 0, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfk7_f16_s16_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 4, 0, 1, 0, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k67_1c_tfk7_f16_ns_h(
    const float* W, const float* pg, const float* x0, const float* x0d, const float* h0, const float* h0d,
    const float* h1, const float* h1d, const float* h2, const float* h2d, const float* dz0, const float* dz0d,
    const float* dz1, const float* dz1d, const float* dz2, const float* dz2d, const float* al, const K67Ptrs* kp,
    float* G, float* gg, float* gb, const K6bAdamPtrs* ap, float ss, float ib2, int dfa,
    int N, int sn, int eo, int E, int K, int nb, int so) {
    k6b_k7_fused_1c_tfmma_impl<16, 4, 0, 0, 0, 0, 1>(W, pg, x0, x0d, h0, h0d, h1, h1d, h2, h2d, dz0, dz0d, dz1, dz1d, dz2, dz2d, al, kp, G, gg, gb, ap, ss, ib2, dfa, N, sn, eo, E, K, nb, so);
}
extern "C" __global__ __attribute__((mtgpu_tiny_offset)) void k_sync_wt_from_w(
    const float* __restrict__ W, float* __restrict__ WT
) {
    int idx = BID_X * 256 + TID_X;
    if (idx < 6720) {
        int r = idx / 96, c = idx - r * 96;
        WT[OFF_WT0 + c * 72 + r] = W[OFF_FW0 + idx];
    } else if (idx < 6720 + 9216) {
        int k = idx - 6720, r = k / 96, c = k - r * 96;
        WT[OFF_WT1 + c * 96 + r] = W[OFF_FW1 + k];
    } else if (idx < 6720 + 18432) {
        int k = idx - (6720 + 9216), r = k / 96, c = k - r * 96;
        WT[OFF_WT2 + c * 96 + r] = W[OFF_FW2 + k];
    }
}
