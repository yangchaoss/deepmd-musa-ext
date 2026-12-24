struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})
static __device__ __forceinline__ float __expf(float x) { return expf(x); }
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
}
template <typename scalar_t> struct acc_type { using type = float; };
template <> struct acc_type<double> { using type = double; };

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
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int c = tid % cf;
  const long rest = tid / cf;
  const int slot = rest % (lmax + 1);
  const long fe = rest / (lmax + 1);

  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
    const acc_t zs = (acc_t)z[base + c];
    u_next[base + c] = (scalar_t)((acc_t)u[base + c] + zs * sigmoid_a(zs));
    return;
  }
  const int g = slot - 1;
  const acc_t sg =
      sigmoid_a((acc_t)gate_logit[fe * (long)(lmax * cf) + g * cf + c]);
  const long r0 = base + (long)(1 + g) * cf + c;
  const long rn = base + (long)(lmax + 1 + g) * cf + c;
  const long rp = base + (long)(2 * lmax + 1 + g) * cf + c;
  u_next[r0] = (scalar_t)((acc_t)u[r0] + (acc_t)z[r0] * sg);
  u_next[rn] = (scalar_t)((acc_t)u[rn] + (acc_t)z[rn] * sg);
  u_next[rp] = (scalar_t)((acc_t)u[rp] + (acc_t)z[rp] * sg);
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
  using acc_t = typename acc_type<scalar_t>::type;
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int r = tid % row_w;
  const long rest = tid / row_w;
  const long e = rest % n_edge;
  const int f = rest / n_edge;

  const long src = ((long)f * n_edge + e) * row_w + r;
  acc_t v = (acc_t)u[src] + (acc_t)z_id[src];
  if (apply_alpha) {
    v *= (acc_t)alpha[e * n_focus + f];
  }
  out[(e * n_focus + f) * (long)row_w + r] = (scalar_t)v;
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
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int c = tid % cf;
  const long rest = tid / cf;
  const int slot = rest % (lmax + 1);
  const long fe = rest / (lmax + 1);

  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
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
  // Stored in the working precision: both consumers are batched matmuls whose
  // inputs are in the working precision anyway.
  const scalar_t grad_logit = (scalar_t)(grad_sig * sg * (acc_t(1) - sg));
  if constexpr (preserve_gate_logit) {
    glogit[q_idx] = grad_logit;
  } else {
    gate_logit[q_idx] = grad_logit;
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
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int c = tid % cf;
  const long rest = tid / cf;
  const int slot = rest % (lmax + 1);
  const long fe = rest / (lmax + 1);

  const int row_w = (3 * lmax + 1) * cf;
  const long base = fe * row_w;
  if (slot == 0) {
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
    grad_gz_up[r0] = hz[r0];
    grad_gz_up[rn] = hz[rn];
    grad_gz_up[rp] = hz[rp];
  }

  const acc_t sum_gz = g0 * z0 + gn * zn + gp * zp;
  const acc_t sum_hg = h0 * g0 + hn * gn + hp * gp;
  // The first-order logit gradient is reconstructed from its retained
  // linearization points. Retaining the logits instead of this derivative
  // lets the second order reuse the first traversal's projection without
  // increasing the saved-state footprint.
  hq_eff[q_idx] = (scalar_t)((sum_gz * sg) * (acc_t(1) - sg));
  dq[q_idx] = (scalar_t)(sum_hg * d_sig + hq * sum_gz * dd_sig);

  head[r0] = (scalar_t)((acc_t)head[r0] + h0 * sg + w * z0);
  head[rn] = (scalar_t)((acc_t)head[rn] + hn * sg + w * zn);
  head[rp] = (scalar_t)((acc_t)head[rp] + hp * sg + w * zp);
  dz[r0] = (scalar_t)(w * g0);
  dz[rn] = (scalar_t)(w * gn);
  dz[rp] = (scalar_t)(w * gp);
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
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = row / n_focus;
  const int f = row % n_focus;
  const long fm = ((long)f * n_edge + e) * row_w;
  const long em = row * (long)row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  acc_t acc = acc_t(0);
  for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
    const acc_t hb = (acc_t)h[fm + r] + (acc_t)final_buf[fm + r];
    const acc_t go = (acc_t)grad_out[em + r];
    acc += hb * go;
    // The h_gbar_w surface dies after this load. Its storage becomes the
    // focus-major grad_final consumed by the following weight contractions.
    final_buf[fm + r] = (scalar_t)(go * a);
    // The competition head's curvature on the upstream gradient is a row
    // scale of x_local. The consumer evaluates it here so the wide initializer
    // surface never exists.
    const acc_t scale = gg_scale != nullptr ? (acc_t)gg_scale[row] : acc_t(0);
    const acc_t init = (acc_t)(scalar_t)(scale * (acc_t)x_local[em + r]);
    grad_grad_out[em + r] = (scalar_t)(hb * a + init);
    if (grad_x_local_out != nullptr) {
      grad_x_local_out[em + r] = (scalar_t)(scale * go);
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
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = row / n_focus;
  const int f = row % n_focus;
  const long em = row * (long)row_w;
  const long fm = ((long)f * n_edge + e) * row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  acc_t acc = acc_t(0);
  for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
    const acc_t go = (acc_t)grad_out[em + r];
    g_focus[fm + r] = (scalar_t)(go * a);
    if (apply_alpha) {
      acc += go * (acc_t)x_local[em + r];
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

