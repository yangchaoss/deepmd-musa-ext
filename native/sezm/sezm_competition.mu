struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})
static __device__ __forceinline__ float __expf(float x) { return expf(x); }
static __device__ __forceinline__ float atomicAdd(float* addr, float val) { return atomicAdd_g(addr, val); }
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
}
static __device__ __forceinline__ double __shfl_down_sync(unsigned mask, double v, unsigned delta) {
    (void)mask; union { double d; int i[2]; } u, o; u.d = v;
    o.i[0] = __musa_shfl_down_sync_i32(u.i[0], delta, 32);
    o.i[1] = __musa_shfl_down_sync_i32(u.i[1], delta, 32);
    return o.d;
}
static __device__ __forceinline__ float dpa_sqrt(float x) { return sqrtf(x); }
static __device__ __forceinline__ float dpa_exp(float x) { return expf(x); }
static __device__ __forceinline__ double dpa_rsqrt(double x) { return 1.0 / sqrtf((float)x); }
static __device__ __forceinline__ double dpa_fmax(double a, double b) { return a > b ? a : b; }

constexpr int kMaxFocus = 4;

template <typename scalar_t>
struct acc_type { using type = float; };

extern "C" __global__ void competition_fwd_f32(
    const float* __restrict__ u0,
    const float* __restrict__ w_fc,
    const float* __restrict__ bias,
    const float* __restrict__ norm_scale,
    float* __restrict__ alpha,
    long n_edge,
    int n_focus,
    int cf,
    int row_w,
    float inv_tau,
    float label_smoothing,
    bool has_bias,
    float norm_eps) {
  const long edge = blockIdx.x;
  if (edge >= n_edge) return;
  const int focus = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __shared__ float logits[kMaxFocus];
  if (focus < n_focus) {
    float logit = 0.0f;
    float sq = 0.0f;
    const float* gate = u0 + ((long)focus * n_edge + edge) * row_w;
    if (norm_scale != nullptr) {
      for (int channel = lane; channel < cf; channel += 32) {
        const float v = gate[channel];
        logit += v * norm_scale[(long)focus * cf + channel] * w_fc[channel * n_focus + focus];
        sq += v * v;
      }
    } else {
      for (int channel = lane; channel < cf; channel += 32) {
        logit += gate[channel] * w_fc[channel * n_focus + focus];
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      logit += __shfl_down_sync(0xffffffff, logit, offset);
      sq += __shfl_down_sync(0xffffffff, sq, offset);
    }
    if (lane == 0) {
      if (norm_scale != nullptr) {
        logit /= dpa_sqrt(sq / (float)cf + norm_eps);
      }
      if (has_bias) {
        logit += bias[focus];
      }
      logits[focus] = logit * inv_tau;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = logits[0];
    for (int f = 1; f < n_focus; ++f) {
      maximum = maximum > logits[f] ? maximum : logits[f];
    }
    float denominator = 0.0f;
    float weights[kMaxFocus];
    for (int f = 0; f < n_focus; ++f) {
      weights[f] = dpa_exp(logits[f] - maximum);
      denominator += weights[f];
    }
    const float smooth = label_smoothing / (float)n_focus;
    const float scale = 1.0f - label_smoothing;
    for (int f = 0; f < n_focus; ++f) {
      alpha[edge * (long)n_focus + f] = weights[f] / denominator * scale + smooth;
    }
  }
}

extern "C" __global__ void competition_bwd_f32(
    float* __restrict__ grad_u0,
    const float* __restrict__ u0,
    const float* __restrict__ w_fc,
    const float* __restrict__ norm_scale,
    const float* __restrict__ alpha,
    const float* __restrict__ grad_alpha_mix,
    const float* __restrict__ h_alpha,
    double* __restrict__ grad_logit,
    long n_edge,
    int n_focus,
    int cf,
    int row_w,
    double inv_tau,
    double label_smoothing,
    double norm_eps) {
  const long edge = blockIdx.x;
  if (edge >= n_edge) return;
  const float inv_tau_f = (float)inv_tau;
  const float ls_f = (float)label_smoothing;
  const float eps_f = (float)norm_eps;
  __shared__ float gl_shared[kMaxFocus];
  __shared__ float r_shared[kMaxFocus];
  __shared__ float s_shared[kMaxFocus];
  if (norm_scale != nullptr) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n_warps = (int)(blockDim.x >> 5);
    for (int focus = warp; focus < n_focus; focus += n_warps) {
      const float* gate = u0 + ((long)focus * n_edge + edge) * row_w;
      float dot = 0.0f;
      float sq = 0.0f;
      for (int channel = lane; channel < cf; channel += 32) {
        const float v = gate[channel];
        dot += v * norm_scale[(long)focus * cf + channel] * w_fc[channel * n_focus + focus];
        sq += v * v;
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
        sq += __shfl_down_sync(0xffffffff, sq, offset);
      }
      if (lane == 0) {
        r_shared[focus] = rsqrtf(sq / (float)cf + eps_f);
        s_shared[focus] = dot;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float p[kMaxFocus];
    float ga[kMaxFocus];
    float ga_mean = 0.0f;
    const float smooth_scale = 1.0f - ls_f;
    for (int focus = 0; focus < n_focus; ++focus) {
      const long row = edge * (long)n_focus + focus;
      const float pv = (alpha[row] - ls_f / (float)n_focus) / smooth_scale;
      p[focus] = pv > 0.0f ? pv : 0.0f;
      ga[focus] = grad_alpha_mix[row] * smooth_scale;
      if (h_alpha != nullptr) {
        ga[focus] += h_alpha[row] * smooth_scale;
      }
      ga_mean += ga[focus] * p[focus];
    }
    for (int focus = 0; focus < n_focus; ++focus) {
      const float gl = (ga[focus] - ga_mean) * p[focus] * inv_tau_f;
      gl_shared[focus] = gl;
      if (grad_logit != nullptr) {
        grad_logit[edge * (long)n_focus + focus] = (double)gl;
      }
    }
  }
  __syncthreads();
  for (int index = threadIdx.x; index < n_focus * cf; index += blockDim.x) {
    const int focus = index / cf;
    const int channel = index - focus * cf;
    const long u_index = ((long)focus * n_edge + edge) * row_w + channel;
    float jac = w_fc[channel * n_focus + focus];
    if (norm_scale != nullptr) {
      const float r = r_shared[focus];
      jac = r * norm_scale[(long)focus * cf + channel] * jac -
            r * r * r * s_shared[focus] / (float)cf * u0[u_index];
    }
    const float gate = gl_shared[focus] * jac;
    grad_u0[u_index] = grad_u0[u_index] + gate;
  }
}

extern "C" __global__ void competition_bwd2_f32(
    const float* __restrict__ u0,
    const float* __restrict__ h_gu0,
    const float* __restrict__ w_fc,
    const float* __restrict__ norm_scale,
    const float* __restrict__ alpha,
    const float* __restrict__ grad_alpha_mix,
    float* __restrict__ ggxl_scale,
    float* __restrict__ galpha_head,
    float* __restrict__ gwfc2,
    float* __restrict__ gscale2,
    float* __restrict__ gu0_head,
    float* __restrict__ grad_u0_use,
    long n_edge,
    int n_focus,
    int cf,
    int row_w,
    double inv_tau,
    double label_smoothing,
    double norm_eps) {
  const int focus = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (focus >= n_focus) return;

  __shared__ float p_s[kMaxFocus];
  __shared__ float ga_s[kMaxFocus];
  __shared__ float s_s[kMaxFocus];
  __shared__ float r_s[kMaxFocus];
  __shared__ float S_s[kMaxFocus];
  __shared__ float A1_s[kMaxFocus];
  __shared__ float A2_s[kMaxFocus];

  const bool has_norm = (norm_scale != nullptr);
  const float inv_tau_f = (float)inv_tau;
  const float ls_f = (float)label_smoothing;
  const float eps_f = (float)norm_eps;
  const float smooth_scale = 1.0f - ls_f;

  float acc_wfc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_ns[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (long edge = blockIdx.x; edge < n_edge; edge += gridDim.x) {
    const long row = edge * (long)n_focus + focus;
    const float alpha_acc = alpha[row];
    const float ga_mix = grad_alpha_mix[row];

    if (lane == 0) {
      float pv = (alpha_acc - ls_f / (float)n_focus) / smooth_scale;
      p_s[focus] = pv > 0.0f ? pv : 0.0f;
      ga_s[focus] = ga_mix * smooth_scale;
    }

    float sq = 0.0f;
    float S_acc = 0.0f;
    float A1_acc = 0.0f;
    float A2_acc = 0.0f;
    const long base = ((long)focus * n_edge + edge) * row_w;

    if (has_norm) {
      for (int c = lane; c < cf; c += 32) {
        const float gate = u0[base + c];
        const float hgg = h_gu0[base + c];
        const float q = norm_scale[(long)focus * cf + c] * w_fc[c * n_focus + focus];
        sq += gate * gate;
        S_acc += gate * q;
        A1_acc += hgg * q;
        A2_acc += hgg * gate;
      }
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
        S_acc += __shfl_down_sync(0xffffffff, S_acc, off);
        A1_acc += __shfl_down_sync(0xffffffff, A1_acc, off);
        A2_acc += __shfl_down_sync(0xffffffff, A2_acc, off);
      }
      if (lane == 0) {
        const float r = 1.0f / sqrtf(sq / (float)cf + eps_f);
        r_s[focus] = r;
        S_s[focus] = S_acc;
        A1_s[focus] = A1_acc;
        A2_s[focus] = A2_acc;
        const float r3 = r * r * r;
        s_s[focus] = r * A1_acc - (r3 * S_acc / (float)cf) * A2_acc;
      }
    } else {
      for (int c = lane; c < cf; c += 32) {
        const float hgg = h_gu0[base + c];
        A1_acc += hgg * w_fc[c * n_focus + focus];
      }
      for (int off = 16; off > 0; off >>= 1) {
        A1_acc += __shfl_down_sync(0xffffffff, A1_acc, off);
      }
      if (lane == 0) {
        s_s[focus] = A1_acc;
      }
    }
    __syncthreads();

    float A_sum = 0.0f;
    float S2_sum = 0.0f;
    for (int f = 0; f < n_focus; ++f) {
      A_sum += ga_s[f] * p_s[f];
      S2_sum += s_s[f] * p_s[f];
    }
    const float pf = p_s[focus];
    const float gaf = ga_s[focus];
    const float gl_f = pf * (gaf - A_sum) * inv_tau_f;

    if (lane == 0) {
      const float sf = s_s[focus];
      const float h_ga = pf * (sf - S2_sum) * (inv_tau_f * smooth_scale);
      ggxl_scale[row] = h_ga / alpha_acc;
      galpha_head[row] = (sf * (gaf - A_sum) - gaf * S2_sum) * (inv_tau_f / smooth_scale) - h_ga * ga_mix / alpha_acc;
    }

    if (has_norm) {
      const float r = r_s[focus];
      const float S = S_s[focus];
      const float A1 = A1_s[focus];
      const float A2 = A2_s[focus];
      const float r3 = r * r * r;
      const float inv_cf = 1.0f / (float)cf;
      const float rS_cf = r3 * S * inv_cf;
      const float c1 = -r3 * inv_cf;
      const float c2 = 3.0f * r3 * r * r * S * A2 * inv_cf * inv_cf;
      for (int c = lane, k = 0; c < cf; c += 32, ++k) {
        const float gate = u0[base + c];
        const float hgg = h_gu0[base + c];
        const float ns = norm_scale[(long)focus * cf + c];
        const float wfc = w_fc[c * n_focus + focus];
        const float q = ns * wfc;
        const float hh = c1 * (A1 * gate + A2 * q + S * hgg) + c2 * gate;
        if (gu0_head != nullptr) {
          gu0_head[base + c] = gl_f * hh;
        }
        if (grad_u0_use != nullptr) {
          const float jac = r * q - rS_cf * gate;
          grad_u0_use[base + c] = grad_u0_use[base + c] + gl_f * jac;
        }
        const float B = r * hgg - (r3 * A2 * inv_cf) * gate;
        const float glB = gl_f * B;
        if (k < 4) {
          acc_wfc[k] += glB * ns;
          acc_ns[k] += glB * wfc;
        } else {
          atomicAdd(&gwfc2[c * n_focus + focus], glB * ns);
          atomicAdd(&gscale2[(long)focus * cf + c], glB * wfc);
        }
      }
    } else {
      for (int c = lane, k = 0; c < cf; c += 32, ++k) {
        const float hgg = h_gu0[base + c];
        if (k < 4) {
          acc_wfc[k] += gl_f * hgg;
        } else {
          atomicAdd(&gwfc2[c * n_focus + focus], gl_f * hgg);
        }
        if (grad_u0_use != nullptr) {
          const float wfc = w_fc[c * n_focus + focus];
          grad_u0_use[base + c] = grad_u0_use[base + c] + gl_f * wfc;
        }
      }
    }
    __syncthreads();
  }

  for (int c = lane, k = 0; c < cf && k < 4; c += 32, ++k) {
    atomicAdd(&gwfc2[c * n_focus + focus], acc_wfc[k]);
    if (has_norm) {
      atomicAdd(&gscale2[(long)focus * cf + c], acc_ns[k]);
    }
  }
}
