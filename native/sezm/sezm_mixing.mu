struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})

extern "C" __global__ void mix_add_2d_vec4_f32(
    const float* __restrict__ C,
    const float* __restrict__ W,
    float* __restrict__ D,
    int batch, long M, long N4,
    long ldc4, long ldw4, long ldd4,
    long sc4, long sw4, long sd4) {
    const int c4 = (int)(blockIdx.y % ((N4 + 31) / 32)) * 32 + threadIdx.x;
    const int b = (int)(blockIdx.y / ((N4 + 31) / 32));
    const long r = (long)blockIdx.x * 8 + threadIdx.y;
    if (b >= batch || r >= M || c4 >= N4) return;
    const float4 c_val = reinterpret_cast<const float4*>(C + (long)b * sc4 * 4 + r * ldc4 * 4)[c4];
    const float4 w_val = reinterpret_cast<const float4*>(W + (long)b * sw4 * 4 + r * ldw4 * 4)[c4];
    float4 d_val;
    d_val.x = c_val.x + w_val.x;
    d_val.y = c_val.y + w_val.y;
    d_val.z = c_val.z + w_val.z;
    d_val.w = c_val.w + w_val.w;
    reinterpret_cast<float4*>(D + (long)b * sd4 * 4 + r * ldd4 * 4)[c4] = d_val;
}
// Copy a strided batched MxN float matrix. Consecutive lanes copy consecutive
// columns so each row is coalesced even when the source and destination have
// different leading dimensions.
extern "C" __global__ void mix_copy_2d_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    int batch, long M, long N, long lds, long ldd, long ss, long sd) {
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  const long total = (long)batch * M * N;
  if (tid >= total) return;
  const long c = tid % N;
  const long r = (tid / N) % M;
  const long b = tid / (M * N);
  dst[b * sd + r * ldd + c] = src[b * ss + r * lds + c];
}

static __device__ __forceinline__ float __expf(float x) { return expf(x); }
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
}
template <typename scalar_t> struct acc_type { using type = float; };
template <> struct acc_type<double> { using type = double; };

struct musa_bf16_t {
    unsigned short x;
    __device__ __forceinline__ musa_bf16_t() = default;
    __device__ __forceinline__ musa_bf16_t(float v) {
        union { float f; unsigned int u; } cv;
        cv.f = v;
        unsigned int lsb = (cv.u >> 16) & 1u;
        cv.u += 0x7fffu + lsb;
        x = (unsigned short)(cv.u >> 16);
    }
    __device__ __forceinline__ operator float() const {
        union { unsigned int u; float f; } cv;
        cv.u = ((unsigned int)x) << 16;
        return cv.f;
    }
};
template <> struct acc_type<musa_bf16_t> { using type = float; };

__device__ __forceinline__ float bf16_lo_f32(unsigned int w) {
    union { unsigned int u; float f; } cv;
    cv.u = (w & 0xffffu) << 16;
    return cv.f;
}
__device__ __forceinline__ float bf16_hi_f32(unsigned int w) {
    union { unsigned int u; float f; } cv;
    cv.u = w & 0xffff0000u;
    return cv.f;
}
__device__ __forceinline__ unsigned int f32x2_to_bf16x2(float lo, float hi) {
    union { float f; unsigned int u; } c0, c1;
    c0.f = lo;
    c1.f = hi;
    c0.u += 0x7fffu + ((c0.u >> 16) & 1u);
    c1.u += 0x7fffu + ((c1.u >> 16) & 1u);
    return (c0.u >> 16) | (c1.u & 0xffff0000u);
}

// Pointwise math in the accumulator type ``acc_type<scalar_t>``: float for the
// float and bfloat16 storage types, double for the optional float64 build.
template <typename acc_t>
__device__ __forceinline__ acc_t exp_a(acc_t x) {
  return exp(x);
}
template <>
__device__ __forceinline__ float exp_a<float>(float x) {
  return __expf(x);
}

template <typename acc_t>
__device__ __forceinline__ acc_t sigmoid_a(acc_t x) {
  return acc_t(1) / (acc_t(1) + exp_a(-x));
}

template <typename acc_t>
__device__ __forceinline__ acc_t silu_grad_a(acc_t s, acc_t sig) {
  return sig * (acc_t(1) + s * (acc_t(1) - sig));
}

template <typename acc_t>
__device__ __forceinline__ acc_t silu_grad2_a(acc_t s, acc_t sig) {
  return sig * (acc_t(1) - sig) * (acc_t(2) + s * (acc_t(1) - acc_t(2) * sig));
}

// ---------------------------------------------------------------------------
// Forward gate: u_next = u + act(z). The gate projection arrives as logits;
// the consumer evaluates the sigmoid while the value is resident in a
// register, avoiding a separate gate-sized sigmoid surface. Thread site
// (f, e, slot, c); slot 0 covers the scalar rows, slot 1..L the gate groups
// (three rows each).
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void mixing_gate_fwd_kernel(const scalar_t* __restrict__ u,
                                       const scalar_t* __restrict__ z,
                                       const scalar_t* __restrict__ gate_logit,
                                       scalar_t* __restrict__ u_next,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe_total = total / ((long)(lmax + 1) * cf);
  const long fe = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (fe >= fe_total) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * (long)row_w;
  const long q_base = fe * (long)(lmax * cf);
  for (int c = lane; c < cf; c += 32) {
    const acc_t zs = (acc_t)z[base + c];
    u_next[base + c] = (scalar_t)((acc_t)u[base + c] + zs * sigmoid_a(zs));
    for (int g = 0; g < lmax; ++g) {
      const acc_t sg = sigmoid_a((acc_t)gate_logit[q_base + g * cf + c]);
      const long r0 = base + (long)(1 + g) * cf + c;
      const long rn = base + (long)(lmax + 1 + g) * cf + c;
      const long rp = base + (long)(2 * lmax + 1 + g) * cf + c;
      u_next[r0] = (scalar_t)((acc_t)u[r0] + (acc_t)z[r0] * sg);
      u_next[rn] = (scalar_t)((acc_t)u[rn] + (acc_t)z[rn] * sg);
      u_next[rp] = (scalar_t)((acc_t)u[rp] + (acc_t)z[rp] * sg);
    }
  }
}

// ---------------------------------------------------------------------------
// Final identity layer: out[e, f, :] = (u + z_id) * alpha[e, f], streaming
// straight into the edge-major output layout.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void mixing_final_kernel(
    const scalar_t* __restrict__ u,
    const scalar_t* __restrict__ z_id,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    scalar_t* __restrict__ out,
    long total,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  (void)total;
  using acc_t = typename acc_type<scalar_t>::type;
  if constexpr (sizeof(scalar_t) == 2) {
    if ((row_w & 7) == 0 && (row_w >> 3) <= 64) {
      const int row_w8 = row_w >> 3;
      const int sub_row = threadIdx.x >> 6;
      const int r8 = threadIdx.x & 63;
      const long brow = (long)blockIdx.x * 4 + sub_row;
      if (brow < n_edge * (long)n_focus && r8 < row_w8) {
        const long be = (n_focus == 1) ? brow : (brow / n_focus);
        const int bf = (n_focus == 1) ? 0 : (int)(brow - be * n_focus);
        const long bfm = ((long)bf * n_edge + be) * row_w;
        const long bem = brow * (long)row_w;
        const acc_t ba = apply_alpha ? (acc_t)alpha[brow] : acc_t(1);
        const uint4 uv = reinterpret_cast<const uint4*>(u + bfm)[r8];
        const uint4 zv = reinterpret_cast<const uint4*>(z_id + bfm)[r8];
        uint4 ov;
        ov.x = f32x2_to_bf16x2((bf16_lo_f32(uv.x) + bf16_lo_f32(zv.x)) * ba,
                               (bf16_hi_f32(uv.x) + bf16_hi_f32(zv.x)) * ba);
        ov.y = f32x2_to_bf16x2((bf16_lo_f32(uv.y) + bf16_lo_f32(zv.y)) * ba,
                               (bf16_hi_f32(uv.y) + bf16_hi_f32(zv.y)) * ba);
        ov.z = f32x2_to_bf16x2((bf16_lo_f32(uv.z) + bf16_lo_f32(zv.z)) * ba,
                               (bf16_hi_f32(uv.z) + bf16_hi_f32(zv.z)) * ba);
        ov.w = f32x2_to_bf16x2((bf16_lo_f32(uv.w) + bf16_lo_f32(zv.w)) * ba,
                               (bf16_hi_f32(uv.w) + bf16_hi_f32(zv.w)) * ba);
        reinterpret_cast<uint4*>(out + bem)[r8] = ov;
      }
      return;
    }
  }
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = (n_focus == 1) ? row : (row / n_focus);
  const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
  const long fm = ((long)f * n_edge + e) * row_w;
  const long em = row * (long)row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  if constexpr (sizeof(scalar_t) == 2) {
    if ((row_w & 7) == 0) {
      const int row_w8 = row_w >> 3;
      const uint4* __restrict__ u8 = reinterpret_cast<const uint4*>(u + fm);
      const uint4* __restrict__ z8 = reinterpret_cast<const uint4*>(z_id + fm);
      uint4* __restrict__ o8 = reinterpret_cast<uint4*>(out + em);
      for (int r8 = threadIdx.x; r8 < row_w8; r8 += blockDim.x) {
        const uint4 uv = u8[r8];
        const uint4 zv = z8[r8];
        uint4 ov;
        ov.x = f32x2_to_bf16x2((bf16_lo_f32(uv.x) + bf16_lo_f32(zv.x)) * a,
                               (bf16_hi_f32(uv.x) + bf16_hi_f32(zv.x)) * a);
        ov.y = f32x2_to_bf16x2((bf16_lo_f32(uv.y) + bf16_lo_f32(zv.y)) * a,
                               (bf16_hi_f32(uv.y) + bf16_hi_f32(zv.y)) * a);
        ov.z = f32x2_to_bf16x2((bf16_lo_f32(uv.z) + bf16_lo_f32(zv.z)) * a,
                               (bf16_hi_f32(uv.z) + bf16_hi_f32(zv.z)) * a);
        ov.w = f32x2_to_bf16x2((bf16_lo_f32(uv.w) + bf16_lo_f32(zv.w)) * a,
                               (bf16_hi_f32(uv.w) + bf16_hi_f32(zv.w)) * a);
        o8[r8] = ov;
      }
      return;
    }
  }
  if constexpr (sizeof(scalar_t) == 4) {
    if ((row_w & 3) == 0) {
      const int row_w4 = row_w >> 2;
      const float4* __restrict__ u4 = reinterpret_cast<const float4*>(u + fm);
      const float4* __restrict__ z4 = reinterpret_cast<const float4*>(z_id + fm);
      float4* __restrict__ o4 = reinterpret_cast<float4*>(out + em);
      for (int r4 = threadIdx.x; r4 < row_w4; r4 += blockDim.x) {
        const float4 uv = u4[r4];
        const float4 zv = z4[r4];
        float4 ov;
        ov.x = (uv.x + zv.x) * a;
        ov.y = (uv.y + zv.y) * a;
        ov.z = (uv.z + zv.z) * a;
        ov.w = (uv.w + zv.w) * a;
        o4[r4] = ov;
      }
      return;
    }
  }
  for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
    acc_t v = (acc_t)u[fm + r] + (acc_t)z_id[fm + r];
    if (apply_alpha) {
      v *= a;
    }
    out[em + r] = (scalar_t)v;
  }
}

// ---------------------------------------------------------------------------
// Backward gate: pre-activation gradient, gate-logit gradient and the
// recovered layer input, in one pass. The contraction of the logit gradient
// back onto the scalar rows is the caller's batched matmul. The recovered
// input u_prev = u_next - act(z) carries the forward's accumulated rounding;
// the bottom layer, whose exact input is the operator operand, does not
// consume it (see the host loop).
// ---------------------------------------------------------------------------
template <typename scalar_t, bool preserve_gate_logit>
__device__ __forceinline__ void mixing_gate_bwd_kernel(scalar_t* __restrict__ g,
                                       const scalar_t* __restrict__ z,
                                       scalar_t* __restrict__ gate_logit,
                                       const scalar_t* __restrict__ u_next,
                                       const scalar_t* __restrict__ grad_u_up,
                                       const scalar_t* __restrict__ grad_z_up,
                                       scalar_t* __restrict__ gz,
                                       scalar_t* __restrict__ glogit,
                                       scalar_t* __restrict__ u_prev,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe_total = total / ((long)(lmax + 1) * cf);
  const long fe = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (fe >= fe_total) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * (long)row_w;
  const long q_base = fe * (long)(lmax * cf);
  for (int c = lane; c < cf; c += 32) {
    const acc_t zs = (acc_t)z[base + c];
    acc_t gs = (acc_t)g[base + c];
    if (grad_u_up != nullptr) {
      const scalar_t merged = (scalar_t)(gs + (acc_t)grad_u_up[base + c]);
      g[base + c] = merged;
      gs = (acc_t)merged;
    }
    const acc_t s0 = sigmoid_a(zs);
    scalar_t gzs = (scalar_t)(gs * silu_grad_a(zs, s0));
    if (grad_z_up != nullptr) {
      gzs = (scalar_t)((acc_t)gzs + (acc_t)grad_z_up[base + c]);
    }
    gz[base + c] = gzs;
    if (u_prev != nullptr) {
      u_prev[base + c] = (scalar_t)((acc_t)u_next[base + c] - zs * s0);
    }
    for (int gi = 0; gi < lmax; ++gi) {
      const long q_idx = q_base + gi * cf + c;
      const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
      const long r0 = base + (long)(1 + gi) * cf + c;
      const long rn = base + (long)(lmax + 1 + gi) * cf + c;
      const long rp = base + (long)(2 * lmax + 1 + gi) * cf + c;
      acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
      if (grad_u_up != nullptr) {
        const scalar_t merged0 = (scalar_t)(g0 + (acc_t)grad_u_up[r0]);
        const scalar_t mergedn = (scalar_t)(gn + (acc_t)grad_u_up[rn]);
        const scalar_t mergedp = (scalar_t)(gp + (acc_t)grad_u_up[rp]);
        g[r0] = merged0;
        g[rn] = mergedn;
        g[rp] = mergedp;
        g0 = (acc_t)merged0;
        gn = (acc_t)mergedn;
        gp = (acc_t)mergedp;
      }
      const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
      scalar_t gz0 = (scalar_t)(g0 * sg);
      scalar_t gzn = (scalar_t)(gn * sg);
      scalar_t gzp = (scalar_t)(gp * sg);
      if (grad_z_up != nullptr) {
        gz0 = (scalar_t)((acc_t)gz0 + (acc_t)grad_z_up[r0]);
        gzn = (scalar_t)((acc_t)gzn + (acc_t)grad_z_up[rn]);
        gzp = (scalar_t)((acc_t)gzp + (acc_t)grad_z_up[rp]);
      }
      gz[r0] = gz0;
      gz[rn] = gzn;
      gz[rp] = gzp;
      if (u_prev != nullptr) {
        u_prev[r0] = (scalar_t)((acc_t)u_next[r0] - z0 * sg);
        u_prev[rn] = (scalar_t)((acc_t)u_next[rn] - zn * sg);
        u_prev[rp] = (scalar_t)((acc_t)u_next[rp] - zp * sg);
      }
      const acc_t grad_sig = g0 * z0 + gn * zn + gp * zp;
      const scalar_t grad_logit = (scalar_t)(grad_sig * sg * (acc_t(1) - sg));
      if constexpr (preserve_gate_logit) {
        glogit[q_idx] = grad_logit;
      } else {
        gate_logit[q_idx] = grad_logit;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Second order of one gated layer, pointwise part. The layer's first-order
// backward is linear in the incoming gradient; this kernel evaluates the
// adjoint of that map at the replayed linearization point. The effective
// gate-logit cotangent already carries the scalar route (hq + hz_s G, a
// caller-side matmul), and the trailing contraction dz_s += dq G^T is
// likewise the caller's. The adjoint head update dg = J^T(hz) + h runs in
// place on the head buffer: one thread owns one element.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void mixing_2nd_gate_kernel(const scalar_t* __restrict__ hz,
                                       scalar_t* __restrict__ hq_eff,
                                       const scalar_t* __restrict__ g,
                                       const scalar_t* __restrict__ z,
                                       const scalar_t* __restrict__ gate_logit,
                                       scalar_t* __restrict__ grad_gz_up,
                                       scalar_t* __restrict__ head,
                                       scalar_t* __restrict__ dz,
                                       scalar_t* __restrict__ dq,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe_total = total / ((long)(lmax + 1) * cf);
  const long fe = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (fe >= fe_total) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * (long)row_w;
  const long q_base = fe * (long)(lmax * cf);
  for (int c = lane; c < cf; c += 32) {
    const acc_t zs = (acc_t)z[base + c];
    const acc_t gs = (acc_t)g[base + c];
    const acc_t hzs = (acc_t)hz[base + c];
    const acc_t s0 = sigmoid_a(zs);
    if (grad_gz_up != nullptr) {
      grad_gz_up[base + c] = hz[base + c];
    }
    head[base + c] =
        (scalar_t)((acc_t)head[base + c] + hzs * silu_grad_a(zs, s0));
    dz[base + c] = (scalar_t)(hzs * gs * silu_grad2_a(zs, s0));
    for (int gi = 0; gi < lmax; ++gi) {
      const long q_idx = q_base + gi * cf + c;
      const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
      const acc_t d_sig = sg * (acc_t(1) - sg);
      const acc_t dd_sig = d_sig * (acc_t(1) - acc_t(2) * sg);
      const acc_t hq = (acc_t)hq_eff[q_idx];
      const acc_t w = hq * d_sig;

      const long r0 = base + (long)(1 + gi) * cf + c;
      const long rn = base + (long)(lmax + 1 + gi) * cf + c;
      const long rp = base + (long)(2 * lmax + 1 + gi) * cf + c;
      const acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
      const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
      const acc_t h0 = (acc_t)hz[r0], hn = (acc_t)hz[rn], hp = (acc_t)hz[rp];

      if (grad_gz_up != nullptr) {
        grad_gz_up[r0] = hz[r0];
        grad_gz_up[rn] = hz[rn];
        grad_gz_up[rp] = hz[rp];
      }

      const acc_t sum_gz = g0 * z0 + gn * zn + gp * zp;
      const acc_t sum_hg = h0 * g0 + hn * gn + hp * gp;
      hq_eff[q_idx] = (scalar_t)((sum_gz * sg) * (acc_t(1) - sg));
      dq[q_idx] = (scalar_t)(sum_hg * d_sig + hq * sum_gz * dd_sig);

      head[r0] = (scalar_t)((acc_t)head[r0] + h0 * sg + w * z0);
      head[rn] = (scalar_t)((acc_t)head[rn] + hn * sg + w * zn);
      head[rp] = (scalar_t)((acc_t)head[rp] + hp * sg + w * zp);
      dz[r0] = (scalar_t)(w * g0);
      dz[rn] = (scalar_t)(w * gn);
      dz[rp] = (scalar_t)(w * gp);
    }
  }
}

// ---------------------------------------------------------------------------
// Head of the second-order adjoint at the final identity layer, fused: one
// block owns one (edge, focus) row, completes h_gbar = h + h W (the GEMM
// half arrives precomputed), stores the edge-major cotangent of the raw
// output gradient (scaled by the competition weight when it was applied),
// emits the head curvature on the stored output, and reduces the competition-
// weight cotangent sum_r h_gbar * grad_out in the same pass.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void mixing_2nd_final_kernel(
    const scalar_t* __restrict__ h,
    scalar_t* __restrict__ final_buf,
    const scalar_t* __restrict__ grad_out,
    const scalar_t* __restrict__ x_local,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    const scalar_t* __restrict__ gg_scale,
    scalar_t* __restrict__ grad_grad_out,
    scalar_t* __restrict__ grad_x_local_out,
    typename acc_type<scalar_t>::type* __restrict__ grad_alpha_in,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  using acc_t = typename acc_type<scalar_t>::type;
  if constexpr (sizeof(scalar_t) == 4) {
    if ((row_w & 3) == 0 && (row_w >> 2) <= 64) {
      const int row_w4 = row_w >> 2;
      const int sub_row = threadIdx.x >> 6;
      const int r4 = threadIdx.x & 63;
      const long row = (long)blockIdx.x * 4 + sub_row;
      acc_t acc = acc_t(0);
      if (row < n_edge * (long)n_focus) {
        const long e = (n_focus == 1) ? row : (row / n_focus);
        const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
        const long fm = ((long)f * n_edge + e) * row_w;
        const long em = row * (long)row_w;
        const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
        const acc_t scale = gg_scale != nullptr ? (acc_t)gg_scale[row] : acc_t(0);
        if (r4 < row_w4) {
          const float4 hv = reinterpret_cast<const float4*>(h + fm)[r4];
          const float4 fv = reinterpret_cast<const float4*>(final_buf + fm)[r4];
          const float4 gov = reinterpret_cast<const float4*>(grad_out + em)[r4];
          const float4 xlv = reinterpret_cast<const float4*>(x_local + em)[r4];
          float4 hb, out_fb, out_ggo;
          hb.x = hv.x + fv.x; hb.y = hv.y + fv.y; hb.z = hv.z + fv.z; hb.w = hv.w + fv.w;
          acc = hb.x * gov.x + hb.y * gov.y + hb.z * gov.z + hb.w * gov.w;
          out_fb.x = gov.x * a; out_fb.y = gov.y * a; out_fb.z = gov.z * a; out_fb.w = gov.w * a;
          reinterpret_cast<float4*>(final_buf + fm)[r4] = out_fb;
          out_ggo.x = hb.x * a + scale * xlv.x;
          out_ggo.y = hb.y * a + scale * xlv.y;
          out_ggo.z = hb.z * a + scale * xlv.z;
          out_ggo.w = hb.w * a + scale * xlv.w;
          reinterpret_cast<float4*>(grad_grad_out + em)[r4] = out_ggo;
          if (grad_x_local_out != nullptr) {
            float4 out_gxl;
            out_gxl.x = scale * gov.x; out_gxl.y = scale * gov.y;
            out_gxl.z = scale * gov.z; out_gxl.w = scale * gov.w;
            reinterpret_cast<float4*>(grad_x_local_out + em)[r4] = out_gxl;
          }
        }
      }
      if (!apply_alpha) return;
      __shared__ acc_t warp_sums[8];
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
      }
      if ((threadIdx.x & 31) == 0) {
        warp_sums[threadIdx.x >> 5] = acc;
      }
      __syncthreads();
      if (r4 == 0 && row < n_edge * (long)n_focus) {
        grad_alpha_in[row] = warp_sums[sub_row * 2] + warp_sums[sub_row * 2 + 1];
      }
      return;
    }
  }
  if constexpr (sizeof(scalar_t) == 2) {
    if ((row_w & 7) == 0 && (row_w >> 3) <= 64) {
      const int row_w8 = row_w >> 3;
      const int sub_row = threadIdx.x >> 6;
      const int r8 = threadIdx.x & 63;
      const long row = (long)blockIdx.x * 4 + sub_row;
      acc_t acc = acc_t(0);
      if (row < n_edge * (long)n_focus) {
        const long e = (n_focus == 1) ? row : (row / n_focus);
        const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
        const long fm = ((long)f * n_edge + e) * row_w;
        const long em = row * (long)row_w;
        const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
        const acc_t scale = gg_scale != nullptr ? (acc_t)gg_scale[row] : acc_t(0);
        if (r8 < row_w8) {
          const uint4 hv = reinterpret_cast<const uint4*>(h + fm)[r8];
          const uint4 fv = reinterpret_cast<const uint4*>(final_buf + fm)[r8];
          const uint4 gov = reinterpret_cast<const uint4*>(grad_out + em)[r8];
          const uint4 xlv = reinterpret_cast<const uint4*>(x_local + em)[r8];
          uint4 out_fb, out_ggo;
          #define M2F_PAIR(PX, OUT_FB_F, OUT_GGO_F, OUT_GXL_F) do { \
            float h0 = bf16_lo_f32(hv.PX) + bf16_lo_f32(fv.PX); \
            float h1 = bf16_hi_f32(hv.PX) + bf16_hi_f32(fv.PX); \
            float g0 = bf16_lo_f32(gov.PX), g1 = bf16_hi_f32(gov.PX); \
            acc += h0 * g0 + h1 * g1; \
            OUT_FB_F = f32x2_to_bf16x2(g0 * a, g1 * a); \
            OUT_GGO_F = f32x2_to_bf16x2(h0 * a + scale * bf16_lo_f32(xlv.PX), \
                                        h1 * a + scale * bf16_hi_f32(xlv.PX)); \
            if (grad_x_local_out != nullptr) { \
              OUT_GXL_F = f32x2_to_bf16x2(scale * g0, scale * g1); \
            } \
          } while (0)
          uint4 out_gxl;
          M2F_PAIR(x, out_fb.x, out_ggo.x, out_gxl.x);
          M2F_PAIR(y, out_fb.y, out_ggo.y, out_gxl.y);
          M2F_PAIR(z, out_fb.z, out_ggo.z, out_gxl.z);
          M2F_PAIR(w, out_fb.w, out_ggo.w, out_gxl.w);
          #undef M2F_PAIR
          reinterpret_cast<uint4*>(final_buf + fm)[r8] = out_fb;
          reinterpret_cast<uint4*>(grad_grad_out + em)[r8] = out_ggo;
          if (grad_x_local_out != nullptr) {
            reinterpret_cast<uint4*>(grad_x_local_out + em)[r8] = out_gxl;
          }
        }
      }
      if (!apply_alpha) return;
      __shared__ acc_t warp_sums[8];
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
      }
      if ((threadIdx.x & 31) == 0) {
        warp_sums[threadIdx.x >> 5] = acc;
      }
      __syncthreads();
      if (r8 == 0 && row < n_edge * (long)n_focus) {
        grad_alpha_in[row] = warp_sums[sub_row * 2] + warp_sums[sub_row * 2 + 1];
      }
      return;
    }
  }
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = (n_focus == 1) ? row : (row / n_focus);
  const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
  const long fm = ((long)f * n_edge + e) * row_w;
  const long em = row * (long)row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  const acc_t scale = gg_scale != nullptr ? (acc_t)gg_scale[row] : acc_t(0);
  acc_t acc = acc_t(0);
  if constexpr (sizeof(scalar_t) == 4) {
    if ((row_w & 3) == 0) {
      const int row_w4 = row_w >> 2;
      const float4* __restrict__ h4 = reinterpret_cast<const float4*>(h + fm);
      float4* __restrict__ fb4 = reinterpret_cast<float4*>(final_buf + fm);
      const float4* __restrict__ go4 = reinterpret_cast<const float4*>(grad_out + em);
      const float4* __restrict__ xl4 = reinterpret_cast<const float4*>(x_local + em);
      float4* __restrict__ ggo4 = reinterpret_cast<float4*>(grad_grad_out + em);
      float4* __restrict__ gxl4 = grad_x_local_out != nullptr ? reinterpret_cast<float4*>(grad_x_local_out + em) : nullptr;
      for (int r4 = threadIdx.x; r4 < row_w4; r4 += blockDim.x) {
        const float4 hv = h4[r4];
        const float4 fv = fb4[r4];
        const float4 gov = go4[r4];
        const float4 xlv = xl4[r4];
        float4 hb, out_fb, out_ggo;
        hb.x = hv.x + fv.x; hb.y = hv.y + fv.y; hb.z = hv.z + fv.z; hb.w = hv.w + fv.w;
        acc += hb.x * gov.x + hb.y * gov.y + hb.z * gov.z + hb.w * gov.w;
        out_fb.x = gov.x * a; out_fb.y = gov.y * a; out_fb.z = gov.z * a; out_fb.w = gov.w * a;
        fb4[r4] = out_fb;
        out_ggo.x = hb.x * a + scale * xlv.x;
        out_ggo.y = hb.y * a + scale * xlv.y;
        out_ggo.z = hb.z * a + scale * xlv.z;
        out_ggo.w = hb.w * a + scale * xlv.w;
        ggo4[r4] = out_ggo;
        if (gxl4 != nullptr) {
          float4 out_gxl;
          out_gxl.x = scale * gov.x; out_gxl.y = scale * gov.y;
          out_gxl.z = scale * gov.z; out_gxl.w = scale * gov.w;
          gxl4[r4] = out_gxl;
        }
      }
    } else {
      for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
        const acc_t hb = (acc_t)h[fm + r] + (acc_t)final_buf[fm + r];
        const acc_t go = (acc_t)grad_out[em + r];
        acc += hb * go;
        final_buf[fm + r] = (scalar_t)(go * a);
        const acc_t init = (acc_t)(scalar_t)(scale * (acc_t)x_local[em + r]);
        grad_grad_out[em + r] = (scalar_t)(hb * a + init);
        if (grad_x_local_out != nullptr) {
          grad_x_local_out[em + r] = (scalar_t)(scale * go);
        }
      }
    }
  } else {
    if constexpr (sizeof(scalar_t) == 2) {
      if ((row_w & 7) == 0) {
        const int row_w8 = row_w >> 3;
        const uint4* __restrict__ h8 = reinterpret_cast<const uint4*>(h + fm);
        uint4* __restrict__ fb8 = reinterpret_cast<uint4*>(final_buf + fm);
        const uint4* __restrict__ go8 = reinterpret_cast<const uint4*>(grad_out + em);
        const uint4* __restrict__ xl8 = reinterpret_cast<const uint4*>(x_local + em);
        uint4* __restrict__ ggo8 = reinterpret_cast<uint4*>(grad_grad_out + em);
        uint4* __restrict__ gxl8 = grad_x_local_out != nullptr ? reinterpret_cast<uint4*>(grad_x_local_out + em) : nullptr;
        for (int r8 = threadIdx.x; r8 < row_w8; r8 += blockDim.x) {
          const uint4 hv = h8[r8];
          const uint4 fv = fb8[r8];
          const uint4 gov = go8[r8];
          const uint4 xlv = xl8[r8];
          uint4 out_fb, out_ggo, out_gxl;
          #define M2F_LPAIR(PX, OUT_FB_F, OUT_GGO_F, OUT_GXL_F) do { \
            float h0 = bf16_lo_f32(hv.PX) + bf16_lo_f32(fv.PX); \
            float h1 = bf16_hi_f32(hv.PX) + bf16_hi_f32(fv.PX); \
            float g0 = bf16_lo_f32(gov.PX), g1 = bf16_hi_f32(gov.PX); \
            acc += h0 * g0 + h1 * g1; \
            OUT_FB_F = f32x2_to_bf16x2(g0 * a, g1 * a); \
            OUT_GGO_F = f32x2_to_bf16x2(h0 * a + scale * bf16_lo_f32(xlv.PX), \
                                        h1 * a + scale * bf16_hi_f32(xlv.PX)); \
            if (gxl8 != nullptr) { \
              OUT_GXL_F = f32x2_to_bf16x2(scale * g0, scale * g1); \
            } \
          } while (0)
          M2F_LPAIR(x, out_fb.x, out_ggo.x, out_gxl.x);
          M2F_LPAIR(y, out_fb.y, out_ggo.y, out_gxl.y);
          M2F_LPAIR(z, out_fb.z, out_ggo.z, out_gxl.z);
          M2F_LPAIR(w, out_fb.w, out_ggo.w, out_gxl.w);
          #undef M2F_LPAIR
          fb8[r8] = out_fb;
          ggo8[r8] = out_ggo;
          if (gxl8 != nullptr) {
            gxl8[r8] = out_gxl;
          }
        }
      } else {
        for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
          const acc_t hb = (acc_t)h[fm + r] + (acc_t)final_buf[fm + r];
          const acc_t go = (acc_t)grad_out[em + r];
          acc += hb * go;
          final_buf[fm + r] = (scalar_t)(go * a);
          const acc_t init = (acc_t)(scalar_t)(scale * (acc_t)x_local[em + r]);
          grad_grad_out[em + r] = (scalar_t)(hb * a + init);
          if (grad_x_local_out != nullptr) {
            grad_x_local_out[em + r] = (scalar_t)(scale * go);
          }
        }
      }
    } else {
      for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
        const acc_t hb = (acc_t)h[fm + r] + (acc_t)final_buf[fm + r];
        const acc_t go = (acc_t)grad_out[em + r];
        acc += hb * go;
        final_buf[fm + r] = (scalar_t)(go * a);
        const acc_t init = (acc_t)(scalar_t)(scale * (acc_t)x_local[em + r]);
        grad_grad_out[em + r] = (scalar_t)(hb * a + init);
        if (grad_x_local_out != nullptr) {
          grad_x_local_out[em + r] = (scalar_t)(scale * go);
        }
      }
    }
  }
  if (!apply_alpha) {
    return;
  }
  __shared__ acc_t warp_sums[32];
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = acc;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    acc = (threadIdx.x < (int)((blockDim.x + 31) >> 5)) ? warp_sums[threadIdx.x]
                                                        : acc_t(0);
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (threadIdx.x == 0) {
      grad_alpha_in[row] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// Entry-side gradient of the final store: g_edge = grad_out * alpha in the
// focus-major layout. One block owns one (edge, focus) row and simultaneously
// reduces grad_alpha = sum_r grad_out * x_local / alpha. Label smoothing keeps
// the competition weight strictly positive, so the division recovers the
// unscaled output exactly while grad_out and alpha are read only once.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void mixing_entry_bwd_kernel(
    const scalar_t* __restrict__ grad_out,
    const scalar_t* __restrict__ x_local,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    scalar_t* __restrict__ g_focus,
    typename acc_type<scalar_t>::type* __restrict__ grad_alpha,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  using acc_t = typename acc_type<scalar_t>::type;
  if constexpr (sizeof(scalar_t) == 2) {
    if ((row_w & 7) == 0 && (row_w >> 3) <= 64) {
      const int row_w8 = row_w >> 3;
      const int sub_row = threadIdx.x >> 6;
      const int r8 = threadIdx.x & 63;
      const long row = (long)blockIdx.x * 4 + sub_row;
      acc_t acc = acc_t(0);
      if (row < n_edge * (long)n_focus && r8 < row_w8) {
        const long e = (n_focus == 1) ? row : (row / n_focus);
        const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
        const long em = row * (long)row_w;
        const long fm = ((long)f * n_edge + e) * row_w;
        const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
        const uint4 gov = reinterpret_cast<const uint4*>(grad_out + em)[r8];
        uint4 gfv;
        float g0x = bf16_lo_f32(gov.x), g1x = bf16_hi_f32(gov.x);
        float g0y = bf16_lo_f32(gov.y), g1y = bf16_hi_f32(gov.y);
        float g0z = bf16_lo_f32(gov.z), g1z = bf16_hi_f32(gov.z);
        float g0w = bf16_lo_f32(gov.w), g1w = bf16_hi_f32(gov.w);
        gfv.x = f32x2_to_bf16x2(g0x * a, g1x * a);
        gfv.y = f32x2_to_bf16x2(g0y * a, g1y * a);
        gfv.z = f32x2_to_bf16x2(g0z * a, g1z * a);
        gfv.w = f32x2_to_bf16x2(g0w * a, g1w * a);
        reinterpret_cast<uint4*>(g_focus + fm)[r8] = gfv;
        if (apply_alpha) {
          const uint4 xlv = reinterpret_cast<const uint4*>(x_local + em)[r8];
          acc = g0x * bf16_lo_f32(xlv.x) + g1x * bf16_hi_f32(xlv.x)
              + g0y * bf16_lo_f32(xlv.y) + g1y * bf16_hi_f32(xlv.y)
              + g0z * bf16_lo_f32(xlv.z) + g1z * bf16_hi_f32(xlv.z)
              + g0w * bf16_lo_f32(xlv.w) + g1w * bf16_hi_f32(xlv.w);
        }
      }
      if (!apply_alpha) return;
      __shared__ acc_t warp_sums[8];
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
      }
      if ((threadIdx.x & 31) == 0) {
        warp_sums[threadIdx.x >> 5] = acc;
      }
      __syncthreads();
      if (r8 == 0 && row < n_edge * (long)n_focus) {
        const acc_t a = (acc_t)alpha[row];
        grad_alpha[row] = (warp_sums[sub_row * 2] + warp_sums[sub_row * 2 + 1]) / a;
      }
      return;
    }
  }
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = (n_focus == 1) ? row : (row / n_focus);
  const int f = (n_focus == 1) ? 0 : (int)(row - e * n_focus);
  const long em = row * (long)row_w;
  const long fm = ((long)f * n_edge + e) * row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  acc_t acc = acc_t(0);
  if constexpr (sizeof(scalar_t) == 4) {
    if ((row_w & 3) == 0) {
      const int row_w4 = row_w >> 2;
      const float4* __restrict__ go4 = reinterpret_cast<const float4*>(grad_out + em);
      const float4* __restrict__ xl4 = reinterpret_cast<const float4*>(x_local + em);
      float4* __restrict__ gf4 = reinterpret_cast<float4*>(g_focus + fm);
      for (int r4 = threadIdx.x; r4 < row_w4; r4 += blockDim.x) {
        const float4 gov = go4[r4];
        float4 gfv;
        gfv.x = gov.x * a; gfv.y = gov.y * a; gfv.z = gov.z * a; gfv.w = gov.w * a;
        gf4[r4] = gfv;
        if (apply_alpha) {
          const float4 xlv = xl4[r4];
          acc += gov.x * xlv.x + gov.y * xlv.y + gov.z * xlv.z + gov.w * xlv.w;
        }
      }
    } else {
      for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
        const acc_t go = (acc_t)grad_out[em + r];
        g_focus[fm + r] = (scalar_t)(go * a);
        if (apply_alpha) {
          acc += go * (acc_t)x_local[em + r];
        }
      }
    }
  } else {
    if constexpr (sizeof(scalar_t) == 2) {
      if ((row_w & 7) == 0) {
        const int row_w8 = row_w >> 3;
        const uint4* __restrict__ go8 = reinterpret_cast<const uint4*>(grad_out + em);
        const uint4* __restrict__ xl8 = reinterpret_cast<const uint4*>(x_local + em);
        uint4* __restrict__ gf8 = reinterpret_cast<uint4*>(g_focus + fm);
        for (int r8 = threadIdx.x; r8 < row_w8; r8 += blockDim.x) {
          const uint4 gov = go8[r8];
          uint4 gfv;
          float g0x = bf16_lo_f32(gov.x), g1x = bf16_hi_f32(gov.x);
          float g0y = bf16_lo_f32(gov.y), g1y = bf16_hi_f32(gov.y);
          float g0z = bf16_lo_f32(gov.z), g1z = bf16_hi_f32(gov.z);
          float g0w = bf16_lo_f32(gov.w), g1w = bf16_hi_f32(gov.w);
          gfv.x = f32x2_to_bf16x2(g0x * a, g1x * a);
          gfv.y = f32x2_to_bf16x2(g0y * a, g1y * a);
          gfv.z = f32x2_to_bf16x2(g0z * a, g1z * a);
          gfv.w = f32x2_to_bf16x2(g0w * a, g1w * a);
          gf8[r8] = gfv;
          if (apply_alpha) {
            const uint4 xlv = xl8[r8];
            acc += g0x * bf16_lo_f32(xlv.x) + g1x * bf16_hi_f32(xlv.x)
                 + g0y * bf16_lo_f32(xlv.y) + g1y * bf16_hi_f32(xlv.y)
                 + g0z * bf16_lo_f32(xlv.z) + g1z * bf16_hi_f32(xlv.z)
                 + g0w * bf16_lo_f32(xlv.w) + g1w * bf16_hi_f32(xlv.w);
          }
        }
      } else {
        for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
          const acc_t go = (acc_t)grad_out[em + r];
          g_focus[fm + r] = (scalar_t)(go * a);
          if (apply_alpha) {
            acc += go * (acc_t)x_local[em + r];
          }
        }
      }
    } else {
      for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
        const acc_t go = (acc_t)grad_out[em + r];
        g_focus[fm + r] = (scalar_t)(go * a);
        if (apply_alpha) {
          acc += go * (acc_t)x_local[em + r];
        }
      }
    }
  }
  if (!apply_alpha) {
    return;
  }
  __shared__ acc_t warp_sums[32];
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = acc;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    acc = (threadIdx.x < (int)((blockDim.x + 31) >> 5)) ? warp_sums[threadIdx.x]
                                                        : acc_t(0);
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (threadIdx.x == 0) {
      grad_alpha[row] = acc / a;
    }
  }
}

extern "C" __global__ void mixing_gate_fwd_f32(
    const float* __restrict__ u,
    const float* __restrict__ z,
    const float* __restrict__ gate_logit,
    float* __restrict__ u_next,
    long total,
    int lmax,
    int cf) {
    mixing_gate_fwd_kernel<float>(u, z, gate_logit, u_next, total, lmax, cf);
}

extern "C" __global__ void mixing_final_f32(
    const float* __restrict__ u,
    const float* __restrict__ z_id,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    long total,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_final_kernel<float>(u, z_id, alpha, out, total, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_gate_bwd_f32_p1(
    float* __restrict__ g,
    const float* __restrict__ z,
    float* __restrict__ gate_logit,
    const float* __restrict__ u_next,
    const float* __restrict__ grad_u_up,
    const float* __restrict__ grad_z_up,
    float* __restrict__ gz,
    float* __restrict__ glogit,
    float* __restrict__ u_prev,
    long total,
    int lmax,
    int cf) {
    mixing_gate_bwd_kernel<float, true>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, total, lmax, cf);
}

extern "C" __global__ void mixing_gate_bwd_f32_p0(
    float* __restrict__ g,
    const float* __restrict__ z,
    float* __restrict__ gate_logit,
    const float* __restrict__ u_next,
    const float* __restrict__ grad_u_up,
    const float* __restrict__ grad_z_up,
    float* __restrict__ gz,
    float* __restrict__ glogit,
    float* __restrict__ u_prev,
    long total,
    int lmax,
    int cf) {
    mixing_gate_bwd_kernel<float, false>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, total, lmax, cf);
}

extern "C" __global__ void mixing_2nd_gate_f32(
    const float* __restrict__ hz,
    float* __restrict__ hq_eff,
    const float* __restrict__ g,
    const float* __restrict__ z,
    const float* __restrict__ gate_logit,
    float* __restrict__ grad_gz_up,
    float* __restrict__ head,
    float* __restrict__ dz,
    float* __restrict__ dq,
    long total,
    int lmax,
    int cf) {
    mixing_2nd_gate_kernel<float>(hz, hq_eff, g, z, gate_logit, grad_gz_up, head, dz, dq, total, lmax, cf);
}

extern "C" __global__ void mixing_2nd_final_f32(
    const float* __restrict__ h,
    float* __restrict__ final_buf,
    const float* __restrict__ grad_out,
    const float* __restrict__ x_local,
    const float* __restrict__ alpha,
    const float* __restrict__ gg_scale,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_x_local_out,
    float* __restrict__ grad_alpha_in,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_2nd_final_kernel<float>(h, final_buf, grad_out, x_local, alpha, gg_scale, grad_grad_out, grad_x_local_out, grad_alpha_in, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_entry_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ x_local,
    const float* __restrict__ alpha,
    float* __restrict__ g_focus,
    float* __restrict__ grad_alpha,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_entry_bwd_kernel<float>(grad_out, x_local, alpha, g_focus, grad_alpha, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_gate_fwd_bf16(
    const musa_bf16_t* __restrict__ u,
    const musa_bf16_t* __restrict__ z,
    const musa_bf16_t* __restrict__ gate_logit,
    musa_bf16_t* __restrict__ u_next,
    long total,
    int lmax,
    int cf) {
    mixing_gate_fwd_kernel<musa_bf16_t>(u, z, gate_logit, u_next, total, lmax, cf);
}

extern "C" __global__ void mixing_final_bf16(
    const musa_bf16_t* __restrict__ u,
    const musa_bf16_t* __restrict__ z_id,
    const float* __restrict__ alpha,
    musa_bf16_t* __restrict__ out,
    long total,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_final_kernel<musa_bf16_t>(u, z_id, alpha, out, total, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_gate_bwd_bf16_p1(
    musa_bf16_t* __restrict__ g,
    const musa_bf16_t* __restrict__ z,
    musa_bf16_t* __restrict__ gate_logit,
    const musa_bf16_t* __restrict__ u_next,
    const musa_bf16_t* __restrict__ grad_u_up,
    const musa_bf16_t* __restrict__ grad_z_up,
    musa_bf16_t* __restrict__ gz,
    musa_bf16_t* __restrict__ glogit,
    musa_bf16_t* __restrict__ u_prev,
    long total,
    int lmax,
    int cf) {
    mixing_gate_bwd_kernel<musa_bf16_t, true>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, total, lmax, cf);
}

extern "C" __global__ void mixing_gate_bwd_bf16_p0(
    musa_bf16_t* __restrict__ g,
    const musa_bf16_t* __restrict__ z,
    musa_bf16_t* __restrict__ gate_logit,
    const musa_bf16_t* __restrict__ u_next,
    const musa_bf16_t* __restrict__ grad_u_up,
    const musa_bf16_t* __restrict__ grad_z_up,
    musa_bf16_t* __restrict__ gz,
    musa_bf16_t* __restrict__ glogit,
    musa_bf16_t* __restrict__ u_prev,
    long total,
    int lmax,
    int cf) {
    mixing_gate_bwd_kernel<musa_bf16_t, false>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, total, lmax, cf);
}

extern "C" __global__ void mixing_2nd_gate_bf16(
    const musa_bf16_t* __restrict__ hz,
    musa_bf16_t* __restrict__ hq_eff,
    const musa_bf16_t* __restrict__ g,
    const musa_bf16_t* __restrict__ z,
    const musa_bf16_t* __restrict__ gate_logit,
    musa_bf16_t* __restrict__ grad_gz_up,
    musa_bf16_t* __restrict__ head,
    musa_bf16_t* __restrict__ dz,
    musa_bf16_t* __restrict__ dq,
    long total,
    int lmax,
    int cf) {
    mixing_2nd_gate_kernel<musa_bf16_t>(hz, hq_eff, g, z, gate_logit, grad_gz_up, head, dz, dq, total, lmax, cf);
}

extern "C" __global__ void mixing_2nd_final_bf16(
    const musa_bf16_t* __restrict__ h,
    musa_bf16_t* __restrict__ final_buf,
    const musa_bf16_t* __restrict__ grad_out,
    const musa_bf16_t* __restrict__ x_local,
    const float* __restrict__ alpha,
    const musa_bf16_t* __restrict__ gg_scale,
    musa_bf16_t* __restrict__ grad_grad_out,
    musa_bf16_t* __restrict__ grad_x_local_out,
    float* __restrict__ grad_alpha_in,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_2nd_final_kernel<musa_bf16_t>(h, final_buf, grad_out, x_local, alpha, gg_scale, grad_grad_out, grad_x_local_out, grad_alpha_in, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_entry_bwd_bf16(
    const musa_bf16_t* __restrict__ grad_out,
    const musa_bf16_t* __restrict__ x_local,
    const float* __restrict__ alpha,
    musa_bf16_t* __restrict__ g_focus,
    float* __restrict__ grad_alpha,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
    mixing_entry_bwd_kernel<musa_bf16_t>(grad_out, x_local, alpha, g_focus, grad_alpha, n_edge, n_focus, row_w, apply_alpha);
}

extern "C" __global__ void mixing_final_f1_noalpha_f32(
    const float* __restrict__ u,
    const float* __restrict__ z_id,
    float* __restrict__ out,
    long total4) {
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total4) return;
  const float4 a = reinterpret_cast<const float4*>(u)[tid];
  const float4 b = reinterpret_cast<const float4*>(z_id)[tid];
  float4 r;
  r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
  reinterpret_cast<float4*>(out)[tid] = r;
}

extern "C" __global__ void mixing_final_f1_noalpha_bf16(
    const musa_bf16_t* __restrict__ u,
    const musa_bf16_t* __restrict__ z_id,
    musa_bf16_t* __restrict__ out,
    long total8) {
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total8) return;
  const uint4 uv = reinterpret_cast<const uint4*>(u)[tid];
  const uint4 zv = reinterpret_cast<const uint4*>(z_id)[tid];
  uint4 ov;
  ov.x = f32x2_to_bf16x2(bf16_lo_f32(uv.x) + bf16_lo_f32(zv.x),
                         bf16_hi_f32(uv.x) + bf16_hi_f32(zv.x));
  ov.y = f32x2_to_bf16x2(bf16_lo_f32(uv.y) + bf16_lo_f32(zv.y),
                         bf16_hi_f32(uv.y) + bf16_hi_f32(zv.y));
  ov.z = f32x2_to_bf16x2(bf16_lo_f32(uv.z) + bf16_lo_f32(zv.z),
                         bf16_hi_f32(uv.z) + bf16_hi_f32(zv.z));
  ov.w = f32x2_to_bf16x2(bf16_lo_f32(uv.w) + bf16_lo_f32(zv.w),
                         bf16_hi_f32(uv.w) + bf16_hi_f32(zv.w));
  reinterpret_cast<uint4*>(out)[tid] = ov;
}

template <typename scalar_t>
__device__ __forceinline__ void mixing_gate_fwd_fe_impl(
    const scalar_t* __restrict__ u,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ gate_logit,
    scalar_t* __restrict__ u_next,
    int lmax,
    int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe = (long)blockIdx.x;
  const int t = threadIdx.x;
  const int c = (cf == 32) ? (t & 31) : (t % cf);
  const int slot = (cf == 32) ? (t >> 5) : (t / cf);
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
    const acc_t zs = (acc_t)z[base + c];
    u_next[base + c] = (scalar_t)((acc_t)u[base + c] + zs * sigmoid_a(zs));
    return;
  }
  const int g = slot - 1;
  const acc_t sg = sigmoid_a((acc_t)gate_logit[fe * (long)(lmax * cf) + g * cf + c]);
  const long r0 = base + (long)(1 + g) * cf + c;
  const long rn = base + (long)(lmax + 1 + g) * cf + c;
  const long rp = base + (long)(2 * lmax + 1 + g) * cf + c;
  u_next[r0] = (scalar_t)((acc_t)u[r0] + (acc_t)z[r0] * sg);
  u_next[rn] = (scalar_t)((acc_t)u[rn] + (acc_t)z[rn] * sg);
  u_next[rp] = (scalar_t)((acc_t)u[rp] + (acc_t)z[rp] * sg);
}

extern "C" __global__ void mixing_gate_fwd_fe_f32(
    const float* __restrict__ u, const float* __restrict__ z,
    const float* __restrict__ gate_logit, float* __restrict__ u_next,
    int lmax, int cf) {
  mixing_gate_fwd_fe_impl<float>(u, z, gate_logit, u_next, lmax, cf);
}

extern "C" __global__ void mixing_gate_fwd_fe_bf16(
    const musa_bf16_t* __restrict__ u, const musa_bf16_t* __restrict__ z,
    const musa_bf16_t* __restrict__ gate_logit, musa_bf16_t* __restrict__ u_next,
    int lmax, int cf) {
  mixing_gate_fwd_fe_impl<musa_bf16_t>(u, z, gate_logit, u_next, lmax, cf);
}

template <typename scalar_t, bool preserve_gate_logit>
__device__ __forceinline__ void mixing_gate_bwd_fe_impl(
    scalar_t* __restrict__ g,
    const scalar_t* __restrict__ z,
    scalar_t* __restrict__ gate_logit,
    const scalar_t* __restrict__ u_next,
    const scalar_t* __restrict__ grad_u_up,
    const scalar_t* __restrict__ grad_z_up,
    scalar_t* __restrict__ gz,
    scalar_t* __restrict__ glogit,
    scalar_t* __restrict__ u_prev,
    int lmax,
    int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe = (long)blockIdx.x;
  const int t = threadIdx.x;
  const int c = (cf == 32) ? (t & 31) : (t % cf);
  const int slot = (cf == 32) ? (t >> 5) : (t / cf);
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
    const long idx = base + c;
    const acc_t zs = (acc_t)z[idx];
    acc_t gs = (acc_t)g[idx];
    if (grad_u_up != nullptr) {
      const scalar_t merged = (scalar_t)(gs + (acc_t)grad_u_up[idx]);
      g[idx] = merged;
      gs = (acc_t)merged;
    }
    const acc_t s0 = sigmoid_a(zs);
    scalar_t gzs = (scalar_t)(gs * silu_grad_a(zs, s0));
    if (grad_z_up != nullptr) {
      gzs = (scalar_t)((acc_t)gzs + (acc_t)grad_z_up[idx]);
    }
    gz[idx] = gzs;
    if (u_prev != nullptr) {
      u_prev[idx] = (scalar_t)((acc_t)u_next[idx] - zs * s0);
    }
    return;
  }
  const int gi = slot - 1;
  const long q_idx = fe * (long)(lmax * cf) + gi * cf + c;
  const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
  const long r0 = base + (long)(1 + gi) * cf + c;
  const long rn = base + (long)(lmax + 1 + gi) * cf + c;
  const long rp = base + (long)(2 * lmax + 1 + gi) * cf + c;
  acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
  if (grad_u_up != nullptr) {
    const scalar_t m0 = (scalar_t)(g0 + (acc_t)grad_u_up[r0]);
    const scalar_t mn = (scalar_t)(gn + (acc_t)grad_u_up[rn]);
    const scalar_t mp = (scalar_t)(gp + (acc_t)grad_u_up[rp]);
    g[r0] = m0; g[rn] = mn; g[rp] = mp;
    g0 = (acc_t)m0; gn = (acc_t)mn; gp = (acc_t)mp;
  }
  const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
  scalar_t gz0 = (scalar_t)(g0 * sg), gzn = (scalar_t)(gn * sg), gzp = (scalar_t)(gp * sg);
  if (grad_z_up != nullptr) {
    gz0 = (scalar_t)((acc_t)gz0 + (acc_t)grad_z_up[r0]);
    gzn = (scalar_t)((acc_t)gzn + (acc_t)grad_z_up[rn]);
    gzp = (scalar_t)((acc_t)gzp + (acc_t)grad_z_up[rp]);
  }
  gz[r0] = gz0; gz[rn] = gzn; gz[rp] = gzp;
  if (u_prev != nullptr) {
    u_prev[r0] = (scalar_t)((acc_t)u_next[r0] - z0 * sg);
    u_prev[rn] = (scalar_t)((acc_t)u_next[rn] - zn * sg);
    u_prev[rp] = (scalar_t)((acc_t)u_next[rp] - zp * sg);
  }
  const scalar_t grad_logit = (scalar_t)(((g0 * z0 + gn * zn + gp * zp) * sg) * (acc_t(1) - sg));
  if constexpr (preserve_gate_logit) {
    glogit[q_idx] = grad_logit;
  } else {
    gate_logit[q_idx] = grad_logit;
  }
}

extern "C" __global__ void mixing_gate_bwd_fe_f32_p0(
    float* g, const float* z, float* gate_logit, const float* u_next,
    const float* grad_u_up, const float* grad_z_up, float* gz, float* glogit, float* u_prev,
    int lmax, int cf) {
  mixing_gate_bwd_fe_impl<float, false>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, lmax, cf);
}
extern "C" __global__ void mixing_gate_bwd_fe_f32_p1(
    float* g, const float* z, float* gate_logit, const float* u_next,
    const float* grad_u_up, const float* grad_z_up, float* gz, float* glogit, float* u_prev,
    int lmax, int cf) {
  mixing_gate_bwd_fe_impl<float, true>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, lmax, cf);
}
extern "C" __global__ void mixing_gate_bwd_fe_bf16_p0(
    musa_bf16_t* g, const musa_bf16_t* z, musa_bf16_t* gate_logit, const musa_bf16_t* u_next,
    const musa_bf16_t* grad_u_up, const musa_bf16_t* grad_z_up, musa_bf16_t* gz, musa_bf16_t* glogit, musa_bf16_t* u_prev,
    int lmax, int cf) {
  mixing_gate_bwd_fe_impl<musa_bf16_t, false>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, lmax, cf);
}
extern "C" __global__ void mixing_gate_bwd_fe_bf16_p1(
    musa_bf16_t* g, const musa_bf16_t* z, musa_bf16_t* gate_logit, const musa_bf16_t* u_next,
    const musa_bf16_t* grad_u_up, const musa_bf16_t* grad_z_up, musa_bf16_t* gz, musa_bf16_t* glogit, musa_bf16_t* u_prev,
    int lmax, int cf) {
  mixing_gate_bwd_fe_impl<musa_bf16_t, true>(g, z, gate_logit, u_next, grad_u_up, grad_z_up, gz, glogit, u_prev, lmax, cf);
}

template <typename scalar_t>
__device__ __forceinline__ void mixing_2nd_gate_fe_impl(
    const scalar_t* __restrict__ hz,
    scalar_t* __restrict__ hq_eff,
    const scalar_t* __restrict__ g,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ gate_logit,
    scalar_t* __restrict__ grad_gz_up,
    scalar_t* __restrict__ head,
    scalar_t* __restrict__ dz,
    scalar_t* __restrict__ dq,
    int lmax,
    int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long fe = (long)blockIdx.x;
  const int t = threadIdx.x;
  const int c = (cf == 32) ? (t & 31) : (t % cf);
  const int slot = (cf == 32) ? (t >> 5) : (t / cf);
  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
    const long idx = base + c;
    const acc_t zs = (acc_t)z[idx];
    const acc_t gs = (acc_t)g[idx];
    const acc_t hzs = (acc_t)hz[idx];
    const acc_t s0 = sigmoid_a(zs);
    if (grad_gz_up != nullptr) grad_gz_up[idx] = hz[idx];
    head[idx] = (scalar_t)((acc_t)head[idx] + hzs * silu_grad_a(zs, s0));
    dz[idx] = (scalar_t)(hzs * gs * silu_grad2_a(zs, s0));
    return;
  }
  const int gi = slot - 1;
  const long q_idx = fe * (long)(lmax * cf) + gi * cf + c;
  const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
  const acc_t d_sig = sg * (acc_t(1) - sg);
  const acc_t dd_sig = d_sig * (acc_t(1) - acc_t(2) * sg);
  const acc_t hq = (acc_t)hq_eff[q_idx];
  const acc_t w = hq * d_sig;
  const long r0 = base + (long)(1 + gi) * cf + c;
  const long rn = base + (long)(lmax + 1 + gi) * cf + c;
  const long rp = base + (long)(2 * lmax + 1 + gi) * cf + c;
  const acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
  const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
  const acc_t h0 = (acc_t)hz[r0], hn = (acc_t)hz[rn], hp = (acc_t)hz[rp];
  if (grad_gz_up != nullptr) {
    grad_gz_up[r0] = hz[r0]; grad_gz_up[rn] = hz[rn]; grad_gz_up[rp] = hz[rp];
  }
  const acc_t sum_gz = g0 * z0 + gn * zn + gp * zp;
  const acc_t sum_hg = h0 * g0 + hn * gn + hp * gp;
  hq_eff[q_idx] = (scalar_t)((sum_gz * sg) * (acc_t(1) - sg));
  dq[q_idx] = (scalar_t)(sum_hg * d_sig + hq * sum_gz * dd_sig);
  head[r0] = (scalar_t)((acc_t)head[r0] + h0 * sg + w * z0);
  head[rn] = (scalar_t)((acc_t)head[rn] + hn * sg + w * zn);
  head[rp] = (scalar_t)((acc_t)head[rp] + hp * sg + w * zp);
  dz[r0] = (scalar_t)(w * g0); dz[rn] = (scalar_t)(w * gn); dz[rp] = (scalar_t)(w * gp);
}

extern "C" __global__ void mixing_2nd_gate_fe_f32(
    const float* __restrict__ hz, float* __restrict__ hq_eff,
    const float* __restrict__ g, const float* __restrict__ z,
    const float* __restrict__ gate_logit, float* __restrict__ grad_gz_up,
    float* __restrict__ head, float* __restrict__ dz, float* __restrict__ dq,
    int lmax, int cf) {
  mixing_2nd_gate_fe_impl<float>(hz, hq_eff, g, z, gate_logit, grad_gz_up, head, dz, dq, lmax, cf);
}

extern "C" __global__ void mixing_2nd_gate_fe_bf16(
    const musa_bf16_t* __restrict__ hz, musa_bf16_t* __restrict__ hq_eff,
    const musa_bf16_t* __restrict__ g, const musa_bf16_t* __restrict__ z,
    const musa_bf16_t* __restrict__ gate_logit, musa_bf16_t* __restrict__ grad_gz_up,
    musa_bf16_t* __restrict__ head, musa_bf16_t* __restrict__ dz, musa_bf16_t* __restrict__ dq,
    int lmax, int cf) {
  mixing_2nd_gate_fe_impl<musa_bf16_t>(hz, hq_eff, g, z, gate_logit, grad_gz_up, head, dz, dq, lmax, cf);
}


// Deterministic 2-stage batched Split-K GEMM: C = A^T * B (+ C if accumulate)
// A: (batch, K, m) stride_row=lda, stride_batch=sa
// B: (batch, K, n) stride_row=ldb, stride_batch=sb
// C: (batch, m, n) stride_row=ldc, stride_batch=sc
// part: (batch, SK, m, n) contiguous
extern "C" __global__ void gemm_tn_splitk_s1_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ part,
    int batch, long m, long n, long K,
    long lda, long ldb, long sa, long sb, int sk_count) {
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4; // 0..15, total 256 threads
    const int tiles_n = (int)((n + 15) >> 4);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int row = tm * 16 + ty;
    const int col = tn * 16 + tx;
    const int b = blockIdx.y / sk_count;
    const int sk = blockIdx.y - b * sk_count;
    if (b >= batch) return;

    const long k_per = (K + sk_count - 1) / sk_count;
    const long k0 = (long)sk * k_per;
    const long k1 = (k0 + k_per < K) ? (k0 + k_per) : K;

    const float* Ab = A + (long)b * sa;
    const float* Bb = B + (long)b * sb;
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];

    float acc = 0.0f;
    // Wait: coalesced load: ty iterates over k-slice (0..15), tx iterates over col/row (0..15)
    const int row_load = tm * 16 + tx;
    const int col_load = tn * 16 + tx;
    for (long kb = k0; kb < k1; kb += 16) {
        const long k = kb + ty;
        sA[ty][tx] = (k < k1 && row_load < m) ? Ab[k * lda + row_load] : 0.0f;
        sB[ty][tx] = (k < k1 && col_load < n) ? Bb[k * ldb + col_load] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc += sA[kk][ty] * sB[kk][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const long out_idx = (((long)b * sk_count + sk) * m + row) * n + col;
        part[out_idx] = acc;
    }
}

extern "C" __global__ void gemm_tn_splitk_s2_f32(
    const float* __restrict__ part,
    float* __restrict__ C,
    int batch, long m, long n, long ldc, long sc,
    int sk_count, int accumulate) {
    const long total = (long)batch * m * n;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    const long mn = m * n;
    const int b = (int)(idx / mn);
    const long rem = idx - (long)b * mn;
    const long row = rem / n;
    const long col = rem - row * n;

    float sum = 0.0f;
    const long b_off = (long)b * sk_count * mn + rem;
    for (int sk = 0; sk < sk_count; ++sk) {
        sum += part[b_off + (long)sk * mn];
    }
    float* c_ptr = C + (long)b * sc + row * ldc + col;
    *c_ptr = accumulate ? (*c_ptr + sum) : sum;
}

extern "C" __global__ void mix_add_2d_f32(
    const float* __restrict__ C,
    const float* __restrict__ W,
    float* __restrict__ D,
    int batch, long M, long N,
    long ldc, long ldw, long ldd,
    long sc, long sw, long sd) {
    const long total = (long)batch * M * N;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    const long mn = M * N;
    const int b = (int)(idx / mn);
    const long rem = idx - (long)b * mn;
    const long row = rem / N;
    const long col = rem - row * N;
    D[(long)b * sd + row * ldd + col] =
        C[(long)b * sc + row * ldc + col] + W[(long)b * sw + row * ldw + col];
}

// Fast float4-loaded 32x32-tile (2x2 per thread) Split-K GEMM: C = A^T * B
extern "C" __global__ void gemm_tn_splitk_vec4_s1_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ part,
    int batch, long m, long n, long K,
    long lda, long ldb, long sa, long sb, int sk_count) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int tiles_n = (int)((n + 31) >> 5);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int b = blockIdx.y / sk_count;
    const int sk = blockIdx.y - b * sk_count;
    if (b >= batch) return;

    const long k_per = (K + sk_count - 1) / sk_count;
    const long k0 = (long)sk * k_per;
    const long k1 = (k0 + k_per < K) ? (k0 + k_per) : K;

    const float* Ab = A + (long)b * sa + (long)tm * 32;
    const float* Bb = B + (long)b * sb + (long)tn * 32;
    __shared__ float sA[16][33];
    __shared__ float sB[16][33];

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    const int is_b = tid >> 7;
    const int t = tid & 127;
    const int k_off = t >> 3;
    const int c4 = t & 7;
    const int c_off = c4 << 2;

    for (long kb = k0; kb < k1; kb += 16) {
        const long k = kb + k_off;
        if (k < k1) {
            if (!is_b) {
                const float4 v = reinterpret_cast<const float4*>(Ab + k * lda)[c4];
                sA[k_off][c_off + 0] = v.x;
                sA[k_off][c_off + 1] = v.y;
                sA[k_off][c_off + 2] = v.z;
                sA[k_off][c_off + 3] = v.w;
            } else {
                const float4 v = reinterpret_cast<const float4*>(Bb + k * ldb)[c4];
                sB[k_off][c_off + 0] = v.x;
                sB[k_off][c_off + 1] = v.y;
                sB[k_off][c_off + 2] = v.z;
                sB[k_off][c_off + 3] = v.w;
            }
        } else {
            if (!is_b) {
                sA[k_off][c_off + 0] = 0.0f;
                sA[k_off][c_off + 1] = 0.0f;
                sA[k_off][c_off + 2] = 0.0f;
                sA[k_off][c_off + 3] = 0.0f;
            } else {
                sB[k_off][c_off + 0] = 0.0f;
                sB[k_off][c_off + 1] = 0.0f;
                sB[k_off][c_off + 2] = 0.0f;
                sB[k_off][c_off + 3] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sA[kk][ty];
            const float a1 = sA[kk][ty + 16];
            const float b0 = sB[kk][tx];
            const float b1 = sB[kk][tx + 16];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const int or0 = tm * 32 + ty;
    const int or1 = or0 + 16;
    const int oc0 = tn * 32 + tx;
    const int oc1 = oc0 + 16;
    const long out_base = ((long)b * sk_count + sk) * m * n;
    part[out_base + (long)or0 * n + oc0] = acc00;
    part[out_base + (long)or0 * n + oc1] = acc01;
    part[out_base + (long)or1 * n + oc0] = acc10;
    part[out_base + (long)or1 * n + oc1] = acc11;
}

// 64x64 Split-K wgrad with explicit scalar registers (zero register spill)
extern "C" __global__ void wgrad_64x64_reg_s1(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ part,
    int batch, long m, long n, long K,
    long lda, long ldb, long sa, long sb, int sk_count) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int tiles_n = (int)((n + 63) >> 6);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int b = blockIdx.y / sk_count;
    const int sk = blockIdx.y - b * sk_count;
    if (b >= batch) return;

    const long k_per = (K + sk_count - 1) / sk_count;
    const long k0 = (long)sk * k_per;
    const long k1 = (k0 + k_per < K) ? (k0 + k_per) : K;

    const int m_base = tm * 64;
    const int n_base = tn * 64;
    const float* Ab = A + (long)b * sa + m_base;
    const float* Bb = B + (long)b * sb + n_base;
    __shared__ float sA[16][65];
    __shared__ float sB[16][65];

    float c00=0, c01=0, c02=0, c03=0;
    float c10=0, c11=0, c12=0, c13=0;
    float c20=0, c21=0, c22=0, c23=0;
    float c30=0, c31=0, c32=0, c33=0;

    const int k_off = tid >> 4;
    const int c4 = tid & 15;
    const int c_off = c4 << 2;
    const bool valid_a = (m_base + c_off < m);
    const bool valid_b = (n_base + c_off < n);

    for (long kb = k0; kb < k1; kb += 16) {
        const long k = kb + k_off;
        if (k < k1 && valid_a) {
            const float4 v = reinterpret_cast<const float4*>(Ab + k * lda)[c4];
            sA[k_off][c_off + 0] = v.x; sA[k_off][c_off + 1] = v.y;
            sA[k_off][c_off + 2] = v.z; sA[k_off][c_off + 3] = v.w;
        } else {
            sA[k_off][c_off + 0] = 0.0f; sA[k_off][c_off + 1] = 0.0f;
            sA[k_off][c_off + 2] = 0.0f; sA[k_off][c_off + 3] = 0.0f;
        }
        if (k < k1 && valid_b) {
            const float4 v = reinterpret_cast<const float4*>(Bb + k * ldb)[c4];
            sB[k_off][c_off + 0] = v.x; sB[k_off][c_off + 1] = v.y;
            sB[k_off][c_off + 2] = v.z; sB[k_off][c_off + 3] = v.w;
        } else {
            sB[k_off][c_off + 0] = 0.0f; sB[k_off][c_off + 1] = 0.0f;
            sB[k_off][c_off + 2] = 0.0f; sB[k_off][c_off + 3] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sA[kk][ty], a1 = sA[kk][ty + 16], a2 = sA[kk][ty + 32], a3 = sA[kk][ty + 48];
            const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16], b2 = sB[kk][tx + 32], b3 = sB[kk][tx + 48];
            c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
            c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
            c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
            c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
        }
        __syncthreads();
    }

    const long out_base = ((long)b * sk_count + sk) * m * n;
    const int r0 = m_base + ty, col0 = n_base + tx;
    #define ST(r, c, v) if ((r) < m && (c) < n) part[out_base + (long)(r)*n + (c)] = (v)
    ST(r0,    col0, c00); ST(r0,    col0+16, c01); ST(r0,    col0+32, c02); ST(r0,    col0+48, c03);
    ST(r0+16, col0, c10); ST(r0+16, col0+16, c11); ST(r0+16, col0+32, c12); ST(r0+16, col0+48, c13);
    ST(r0+32, col0, c20); ST(r0+32, col0+16, c21); ST(r0+32, col0+32, c22); ST(r0+32, col0+48, c23);
    ST(r0+48, col0, c30); ST(r0+48, col0+16, c31); ST(r0+48, col0+32, c32); ST(r0+48, col0+48, c33);
    #undef ST
}

// Specialized 64x64 BMM (K%16==0, N%64==0, 4-aligned A & B)
template <bool trans_b, bool add>
__device__ __forceinline__ void bmm_64x64_spec_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int tiles_n = (int)(N >> 6);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int b = blockIdx.y;
    if (b >= batch) return;

    const long m_base = (long)tm * 64;
    const long n_base = (long)tn * 64;
    const float* Ab = A + (long)b * sa;
    const float* Bb = B + (long)b * sb;

    __shared__ float sA[64][17];
    __shared__ float sB[16][65];

    float c00=0, c01=0, c02=0, c03=0;
    float c10=0, c11=0, c12=0, c13=0;
    float c20=0, c21=0, c22=0, c23=0;
    float c30=0, c31=0, c32=0, c33=0;

    const int ra = tid >> 2, ca4 = tid & 3;
    const int kb_off = tid >> 4, cb4 = tid & 15;
    const bool valid_m = (m_base + ra < M);

    for (long kb = 0; kb < K; kb += 16) {
        if (valid_m) {
            const float4 va = reinterpret_cast<const float4*>(Ab + (m_base + ra) * lda + kb)[ca4];
            sA[ra][ca4*4+0] = va.x; sA[ra][ca4*4+1] = va.y; sA[ra][ca4*4+2] = va.z; sA[ra][ca4*4+3] = va.w;
        } else {
            sA[ra][ca4*4+0] = 0; sA[ra][ca4*4+1] = 0; sA[ra][ca4*4+2] = 0; sA[ra][ca4*4+3] = 0;
        }
        if constexpr (trans_b) {
            const int bn_b = tid >> 2, bk4 = tid & 3;
            const float4 vb = reinterpret_cast<const float4*>(Bb + (n_base + bn_b) * ldb + kb)[bk4];
            sB[bk4*4+0][bn_b] = vb.x; sB[bk4*4+1][bn_b] = vb.y; sB[bk4*4+2][bn_b] = vb.z; sB[bk4*4+3][bn_b] = vb.w;
        } else {
            const float4 vb = reinterpret_cast<const float4*>(Bb + (kb + kb_off) * ldb + n_base)[cb4];
            sB[kb_off][cb4*4+0] = vb.x; sB[kb_off][cb4*4+1] = vb.y; sB[kb_off][cb4*4+2] = vb.z; sB[kb_off][cb4*4+3] = vb.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sA[ty][kk], a1 = sA[ty+16][kk], a2 = sA[ty+32][kk], a3 = sA[ty+48][kk];
            const float b0 = sB[kk][tx], b1 = sB[kk][tx+16], b2 = sB[kk][tx+32], b3 = sB[kk][tx+48];
            c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
            c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
            c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
            c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
        }
        __syncthreads();
    }
    const float* Cb = C + (long)b * sc;
    float* Db = D + (long)b * sd;
    const long r0 = m_base + ty, col0 = n_base + tx;
    #define WR(r, c, v) Db[(r)*ldd + (c)] = add ? (Cb[(r)*ldc + (c)] + (v)) : (v)
    if (r0    < M) { WR(r0,    col0, c00); WR(r0,    col0+16, c01); WR(r0,    col0+32, c02); WR(r0,    col0+48, c03); }
    if (r0+16 < M) { WR(r0+16, col0, c10); WR(r0+16, col0+16, c11); WR(r0+16, col0+32, c12); WR(r0+16, col0+48, c13); }
    if (r0+32 < M) { WR(r0+32, col0, c20); WR(r0+32, col0+16, c21); WR(r0+32, col0+32, c22); WR(r0+32, col0+48, c23); }
    if (r0+48 < M) { WR(r0+48, col0, c30); WR(r0+48, col0+16, c31); WR(r0+48, col0+32, c32); WR(r0+48, col0+48, c33); }
    #undef WR
}

extern "C" __global__ void bmm_64x64_n0(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x64_spec_kernel<false, false>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x64_n1(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x64_spec_kernel<false, true>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x64_t0(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x64_spec_kernel<true, false>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x64_t1(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x64_spec_kernel<true, true>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}

// Specialized 64x32 BMM (K%16==0, N%32==0, 4-aligned A & B)
template <bool trans_b, bool add>
__device__ __forceinline__ void bmm_64x32_spec_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int tiles_n = (int)(N >> 5);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int b = blockIdx.y;
    if (b >= batch) return;

    const long m_base = (long)tm * 64;
    const long n_base = (long)tn * 32;
    const float* Ab = A + (long)b * sa;
    const float* Bb = B + (long)b * sb;

    __shared__ float sA[64][17];
    __shared__ float sB[16][33];

    float c00=0, c01=0, c10=0, c11=0, c20=0, c21=0, c30=0, c31=0;
    const int ra = tid >> 2, ca4 = tid & 3;
    const bool valid_m = (m_base + ra < M);

    for (long kb = 0; kb < K; kb += 16) {
        if (valid_m) {
            const float4 va = reinterpret_cast<const float4*>(Ab + (m_base + ra) * lda + kb)[ca4];
            sA[ra][ca4*4+0] = va.x; sA[ra][ca4*4+1] = va.y; sA[ra][ca4*4+2] = va.z; sA[ra][ca4*4+3] = va.w;
        } else {
            sA[ra][ca4*4+0] = 0; sA[ra][ca4*4+1] = 0; sA[ra][ca4*4+2] = 0; sA[ra][ca4*4+3] = 0;
        }
        if constexpr (trans_b) {
            const long bn0 = n_base + ty;
            const long bk = kb + tx;
            sB[tx][ty]      = Bb[bn0 * ldb + bk];
            sB[tx][ty + 16] = Bb[(bn0 + 16) * ldb + bk];
        } else {
            const long bk = kb + ty;
            const long bc0 = n_base + tx;
            sB[ty][tx]      = Bb[bk * ldb + bc0];
            sB[ty][tx + 16] = Bb[bk * ldb + bc0 + 16];
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sA[ty][kk], a1 = sA[ty+16][kk], a2 = sA[ty+32][kk], a3 = sA[ty+48][kk];
            const float b0 = sB[kk][tx], b1 = sB[kk][tx+16];
            c00 += a0*b0; c01 += a0*b1;
            c10 += a1*b0; c11 += a1*b1;
            c20 += a2*b0; c21 += a2*b1;
            c30 += a3*b0; c31 += a3*b1;
        }
        __syncthreads();
    }
    const float* Cb = C + (long)b * sc;
    float* Db = D + (long)b * sd;
    const long r0 = m_base + ty, col0 = n_base + tx;
    #define WR(r, c, v) Db[(r)*ldd + (c)] = add ? (Cb[(r)*ldc + (c)] + (v)) : (v)
    if (r0    < M) { WR(r0,    col0, c00); WR(r0,    col0+16, c01); }
    if (r0+16 < M) { WR(r0+16, col0, c10); WR(r0+16, col0+16, c11); }
    if (r0+32 < M) { WR(r0+32, col0, c20); WR(r0+32, col0+16, c21); }
    if (r0+48 < M) { WR(r0+48, col0, c30); WR(r0+48, col0+16, c31); }
    #undef WR
}

extern "C" __global__ void bmm_64x32_n0(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x32_spec_kernel<false, false>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x32_n1(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x32_spec_kernel<false, true>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x32_t0(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x32_spec_kernel<true, false>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}
extern "C" __global__ void bmm_64x32_t1(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C, float* __restrict__ D, int batch, long M, long N, long K, long lda, long ldb, long ldc, long ldd, long sa, long sb, long sc, long sd) {
    bmm_64x32_spec_kernel<true, true>(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd);
}

// Fused BMM + epilogue add: D = (add ? C : 0) + A @ op(B)
// BM=64, BN=32, BK=16, 256 threads (4x2 outputs per thread)
extern "C" __global__ void bmm_fused_add_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd,
    int trans_b, int add) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int tiles_n = (int)((N + 31) >> 5);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int b = blockIdx.y;
    if (b >= batch) return;

    const long m_base = (long)tm * 64;
    const long n_base = (long)tn * 32;
    const float* Ab = A + (long)b * sa;
    const float* Bb = B + (long)b * sb;

    __shared__ float sA[64][17];
    __shared__ float sB[16][33];

    float acc00 = 0.0f, acc01 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f;

    const long r0 = m_base + ty;
    const long r1 = r0 + 16;
    const long r2 = r0 + 32;
    const long r3 = r0 + 48;

    const bool vec4_a = ((K & 15) == 0) && ((lda & 3) == 0) && ((sa & 3) == 0) && ((((unsigned long long)A) & 15) == 0) && (m_base + 64 <= M);
    const int ra = tid >> 2;
    const int ca4 = tid & 3;

    for (long kb = 0; kb < K; kb += 16) {
        if (vec4_a) {
            const float4 va = reinterpret_cast<const float4*>(Ab + (m_base + ra) * lda + kb)[ca4];
            sA[ra][ca4 * 4 + 0] = va.x;
            sA[ra][ca4 * 4 + 1] = va.y;
            sA[ra][ca4 * 4 + 2] = va.z;
            sA[ra][ca4 * 4 + 3] = va.w;
        } else {
            const long k_a = kb + tx;
            if (k_a < K) {
                sA[ty][tx]      = (r0 < M) ? Ab[r0 * lda + k_a] : 0.0f;
                sA[ty + 16][tx] = (r1 < M) ? Ab[r1 * lda + k_a] : 0.0f;
                sA[ty + 32][tx] = (r2 < M) ? Ab[r2 * lda + k_a] : 0.0f;
                sA[ty + 48][tx] = (r3 < M) ? Ab[r3 * lda + k_a] : 0.0f;
            } else {
                sA[ty][tx] = 0.0f;
                sA[ty + 16][tx] = 0.0f;
                sA[ty + 32][tx] = 0.0f;
                sA[ty + 48][tx] = 0.0f;
            }
        }
        if (trans_b) {
            const long bn0 = n_base + ty;
            const long bn1 = bn0 + 16;
            const long bk = kb + tx;
            sB[tx][ty]      = (bk < K && bn0 < N) ? Bb[bn0 * ldb + bk] : 0.0f;
            sB[tx][ty + 16] = (bk < K && bn1 < N) ? Bb[bn1 * ldb + bk] : 0.0f;
        } else {
            const long bk = kb + ty;
            const long bc0 = n_base + tx;
            const long bc1 = bc0 + 16;
            sB[ty][tx]      = (bk < K && bc0 < N) ? Bb[bk * ldb + bc0] : 0.0f;
            sB[ty][tx + 16] = (bk < K && bc1 < N) ? Bb[bk * ldb + bc1] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sA[ty][kk];
            const float a1 = sA[ty + 16][kk];
            const float a2 = sA[ty + 32][kk];
            const float a3 = sA[ty + 48][kk];
            const float b0 = sB[kk][tx];
            const float b1 = sB[kk][tx + 16];
            acc00 += a0 * b0; acc01 += a0 * b1;
            acc10 += a1 * b0; acc11 += a1 * b1;
            acc20 += a2 * b0; acc21 += a2 * b1;
            acc30 += a3 * b0; acc31 += a3 * b1;
        }
        __syncthreads();
    }

    const long c0 = n_base + tx;
    const long c1 = c0 + 16;
    const float* Cb = C + (long)b * sc;
    float* Db = D + (long)b * sd;
    if (add) {
        if (r0 < M && c0 < N) Db[r0 * ldd + c0] = Cb[r0 * ldc + c0] + acc00;
        if (r0 < M && c1 < N) Db[r0 * ldd + c1] = Cb[r0 * ldc + c1] + acc01;
        if (r1 < M && c0 < N) Db[r1 * ldd + c0] = Cb[r1 * ldc + c0] + acc10;
        if (r1 < M && c1 < N) Db[r1 * ldd + c1] = Cb[r1 * ldc + c1] + acc11;
        if (r2 < M && c0 < N) Db[r2 * ldd + c0] = Cb[r2 * ldc + c0] + acc20;
        if (r2 < M && c1 < N) Db[r2 * ldd + c1] = Cb[r2 * ldc + c1] + acc21;
        if (r3 < M && c0 < N) Db[r3 * ldd + c0] = Cb[r3 * ldc + c0] + acc30;
        if (r3 < M && c1 < N) Db[r3 * ldd + c1] = Cb[r3 * ldc + c1] + acc31;
    } else {
        if (r0 < M && c0 < N) Db[r0 * ldd + c0] = acc00;
        if (r0 < M && c1 < N) Db[r0 * ldd + c1] = acc01;
        if (r1 < M && c0 < N) Db[r1 * ldd + c0] = acc10;
        if (r1 < M && c1 < N) Db[r1 * ldd + c1] = acc11;
        if (r2 < M && c0 < N) Db[r2 * ldd + c0] = acc20;
        if (r2 < M && c1 < N) Db[r2 * ldd + c1] = acc21;
        if (r3 < M && c0 < N) Db[r3 * ldd + c0] = acc30;
        if (r3 < M && c1 < N) Db[r3 * ldd + c1] = acc31;
    }
}
