import os
import pathlib
import re

kit_dir = os.environ.get("DP_KIT_DIR", "/dev/shm/V3-WAVE-B-F/kit")
p = pathlib.Path(os.environ.get("DP_SEZM_OUT_DIR", "/dev/shm/V3-WAVE-B-F/run/sezm_proto"))
src = pathlib.Path(f"{kit_dir}/source/op/pt/dpa4/rotate_mix_train/kernels.cuh").read_text()

shim = """struct _musa_dim3 { int x, y, z; };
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
struct musa_bf16_t { unsigned short x; };
template <typename scalar_t> struct acc_type { using type = float; };
template <> struct acc_type<double> { using type = double; };
"""

body = src.split("void launch_rotate_mix_fwd(")[0]
lines = [ln for ln in body.splitlines() if not ln.startswith("#pragma once") and not ln.startswith("#include")]
body = "\n".join(lines)
body = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", body)
body = body.replace("__global__", "__device__ __forceinline__")
# Strip trailing template<> before launch_rotate_mix_fwd if present
body = re.sub(r"template\s*<[^>]*>\s*$", "", body.rstrip())

bwd2_fast_kernels = r"""
template <typename acc_t, typename scalar_t>
__device__ __forceinline__ void warp_store_sum(acc_t v, scalar_t* dst, int lane) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, off);
  }
  if (lane == 0) {
    *dst = (scalar_t)v;
  }
}

template <typename scalar_t, int L, int RANK, int MAX_THREADS, int MIN_BLOCKS>
__device__ __forceinline__ void rotate_mix_bwd2_mix_kernel(
    const scalar_t* __restrict__ gu,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ h_gx,
    const long* __restrict__ src,
    const scalar_t* __restrict__ wig,
    const scalar_t* __restrict__ h_gwig,
    const scalar_t* __restrict__ kc,
    const scalar_t* __restrict__ h_gkc,
    const scalar_t* __restrict__ cb,
    scalar_t* __restrict__ gkc,
    scalar_t* __restrict__ pcb,
    long n_edge,
    long x_sn,
    long x_sd,
    long h_sn,
    long h_sd,
    int cf,
    int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  constexpr int KC_SLOTS = RANK > 0 ? (NS0 * NS0 + L * L) * RANK : 1;
  constexpr bool W8 = (MAX_THREADS == 32);
  constexpr int MAX_WARPS = (MAX_THREADS + 31) / 32;
  __shared__ acc_t part_kc[W8 ? 1 : KC_SLOTS * MAX_WARPS];

  const long edge = W8 ? ((long)blockIdx.x * 8 + (threadIdx.x >> 5)) : (long)blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = W8 ? (int)(threadIdx.x & 31) : (int)threadIdx.x;
  const bool active = c < c_wide;
  const int n_warps = W8 ? 1 : (int)((blockDim.x + 31) >> 5);
  const long row_w = (long)RED * cf;
  const long s = src[edge];
  const scalar_t* db = wig + edge * NW;
  const scalar_t* dbh = h_gwig != nullptr ? h_gwig + edge * NW : nullptr;
  const scalar_t* xb = x + s * x_sn + (active ? c : 0);

  acc_t cbv[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    cbv[t] = active ? (acc_t)cb[t * (long)c_wide + c] : acc_t(0);
  }

  const scalar_t* gub =
      gu + (long)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);
  acc_t gy[RED];
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    gy[r] = active ? (acc_t)gub[r * cf] : acc_t(0);
  }

  const scalar_t* kb = RANK == 0 ? kc + edge * (long)NS0 * c_wide
                                 : kc + edge * (long)(NS0 * NS0 + L * L) * RANK;
  const scalar_t* khb =
      h_gkc == nullptr
          ? nullptr
          : (RANK == 0 ? h_gkc + edge * (long)NS0 * c_wide
                       : h_gkc + edge * (long)(NS0 * NS0 + L * L) * RANK);

  acc_t pcb_acc[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    pcb_acc[t] = acc_t(0);
  }

  if (RANK > 0 && khb != nullptr) {
    acc_t xr[DIM];
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = active ? (acc_t)xb[r * x_sd] : acc_t(0);
    }
    acc_t xl_x[RED];
    rotate_lane<scalar_t, L>(xr, db, xl_x);
#pragma unroll
    for (int l = 0; l <= L; ++l) {
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          pcb_acc[t] += ((acc_t)khb[(l * NS0 + o) * RANK + t] * gy[o]) * xl_x[l];
        }
      }
      if (l >= 1) {
#pragma unroll
        for (int o = 0; o < L; ++o) {
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            const acc_t h =
                (acc_t)khb[(NS0 * NS0 + (l - 1) * L + o) * RANK + t];
            pcb_acc[t] += h * (gy[NS0 + o] * xl_x[NS0 + l - 1] +
                               gy[NS0 + L + o] * xl_x[NS0 + L + l - 1]);
          }
        }
      }
    }
  }

  acc_t xl_s[RED];
  {
    acc_t xr[DIM];
    if (dbh != nullptr) {
#pragma unroll
      for (int r = 0; r < DIM; ++r) {
        xr[r] = active ? (acc_t)xb[r * x_sd] : acc_t(0);
      }
      rotate_lane<scalar_t, L>(xr, dbh, xl_s);
    } else {
#pragma unroll
      for (int r = 0; r < RED; ++r) {
        xl_s[r] = acc_t(0);
      }
    }
    const scalar_t* hxb = h_gx + s * h_sn + (active ? c : 0);
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = active ? (acc_t)hxb[r * h_sd] : acc_t(0);
    }
    acc_t xl_h[RED];
    rotate_lane<scalar_t, L>(xr, db, xl_h);
#pragma unroll
    for (int r = 0; r < RED; ++r) {
      xl_s[r] += xl_h[r];
    }
  }

  if (RANK == 0) {
    if (active) {
      scalar_t* gkb = gkc + edge * (long)NS0 * c_wide + c;
      gkb[0] = (scalar_t)(gy[0] * xl_s[0]);
#pragma unroll
      for (int d = 1; d < NS0; ++d) {
        gkb[d * (long)c_wide] =
            (scalar_t)(gy[d] * xl_s[d] + gy[NS0 + d - 1] * xl_s[NS0 + d - 1] +
                       gy[NS0 + L + d - 1] * xl_s[NS0 + L + d - 1]);
      }
    }
  } else {
    scalar_t* gkb_w8 = gkc + edge * (long)(NS0 * NS0 + L * L) * RANK;
#pragma unroll
    for (int i = 0; i < NS0; ++i) {
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
        const acc_t prod = gy[o] * xl_s[i];
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          const int slot = (i * NS0 + o) * RANK + t;
          if constexpr (W8) {
            warp_store_sum(prod * cbv[t], gkb_w8 + slot, c);
          } else {
            warp_partial_sum(prod * cbv[t], slot, n_warps, part_kc);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < L; ++i) {
#pragma unroll
      for (int o = 0; o < L; ++o) {
        const acc_t prod =
            gy[NS0 + o] * xl_s[NS0 + i] + gy[NS0 + L + o] * xl_s[NS0 + L + i];
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          const int slot = (NS0 * NS0 + i * L + o) * RANK + t;
          if constexpr (W8) {
            warp_store_sum(prod * cbv[t], gkb_w8 + slot, c);
          } else {
            warp_partial_sum(prod * cbv[t], slot, n_warps, part_kc);
          }
        }
      }
    }
  }

  if (RANK > 0) {
#pragma unroll
    for (int l = 0; l <= L; ++l) {
      acc_t raw0[RANK > 0 ? RANK : 1];
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        raw0[t] = acc_t(0);
      }
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          raw0[t] += (acc_t)kb[(l * NS0 + o) * RANK + t] * gy[o];
        }
      }
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        pcb_acc[t] += raw0[t] * xl_s[l];
      }
      if (l >= 1) {
        acc_t rawm[RANK > 0 ? RANK : 1];
        acc_t rawp[RANK > 0 ? RANK : 1];
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          rawm[t] = acc_t(0);
          rawp[t] = acc_t(0);
        }
#pragma unroll
        for (int o = 0; o < L; ++o) {
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            const acc_t k = (acc_t)kb[(NS0 * NS0 + (l - 1) * L + o) * RANK + t];
            rawm[t] += k * gy[NS0 + o];
            rawp[t] += k * gy[NS0 + L + o];
          }
        }
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          pcb_acc[t] +=
              rawm[t] * xl_s[NS0 + l - 1] + rawp[t] * xl_s[NS0 + L + l - 1];
        }
      }
    }
    if (active) {
      scalar_t* pcb_out = pcb + edge * (long)RANK * c_wide + c;
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        pcb_out[t * (long)c_wide] = (scalar_t)pcb_acc[t];
      }
    }
    if constexpr (!W8) {
      __syncthreads();
      scalar_t* gkb = gkc + edge * (long)(NS0 * NS0 + L * L) * RANK;
      for (int s2 = threadIdx.x; s2 < KC_SLOTS; s2 += blockDim.x) {
        gkb[s2] = (scalar_t)finish_partial_sum(part_kc, s2, n_warps);
      }
    }
  }
}

template <typename scalar_t, int L, int RANK, int MAX_THREADS, int MIN_BLOCKS>
__device__ __forceinline__ void rotate_mix_bwd2_rot_kernel(
    const scalar_t* __restrict__ gu,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ h_gx,
    const long* __restrict__ src,
    const scalar_t* __restrict__ wig,
    const scalar_t* __restrict__ h_gwig,
    const scalar_t* __restrict__ kc,
    const scalar_t* __restrict__ h_gkc,
    const scalar_t* __restrict__ cb,
    scalar_t* __restrict__ gxe,
    scalar_t* __restrict__ gw,
    long n_edge,
    long x_sn,
    long x_sd,
    long h_sn,
    long h_sd,
    int cf,
    int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  constexpr int WIG_SLOTS = NW;
  constexpr bool W8 = (MAX_THREADS == 32);
  constexpr int MAX_WARPS = (MAX_THREADS + 31) / 32;
  __shared__ acc_t part_wig[W8 ? 1 : WIG_SLOTS * MAX_WARPS];

  const long edge = W8 ? ((long)blockIdx.x * 8 + (threadIdx.x >> 5)) : (long)blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = W8 ? (int)(threadIdx.x & 31) : (int)threadIdx.x;
  const bool active = c < c_wide;
  const int n_warps = W8 ? 1 : (int)((blockDim.x + 31) >> 5);
  const long row_w = (long)RED * cf;
  const long s = src[edge];
  const scalar_t* db = wig + edge * NW;
  const scalar_t* dbh = h_gwig != nullptr ? h_gwig + edge * NW : nullptr;
  const scalar_t* xb = x + s * x_sn + (active ? c : 0);
  const scalar_t* hxb = h_gx + s * h_sn + (active ? c : 0);

  acc_t cbv[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    cbv[t] = active ? (acc_t)cb[t * (long)c_wide + c] : acc_t(0);
  }

  const scalar_t* gub =
      gu + (long)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);
  acc_t gy[RED];
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    gy[r] = active ? (acc_t)gub[r * cf] : acc_t(0);
  }

  scalar_t* gdb = gw + edge * NW;
  scalar_t* gxb = gxe != nullptr
                      ? gxe + edge * (long)DIM * c_wide + (active ? c : 0)
                      : nullptr;
  const scalar_t* kb = RANK == 0 ? kc + edge * (long)NS0 * c_wide
                                 : kc + edge * (long)(NS0 * NS0 + L * L) * RANK;
  const scalar_t* khb =
      h_gkc == nullptr
          ? nullptr
          : (RANK == 0 ? h_gkc + edge * (long)NS0 * c_wide
                       : h_gkc + edge * (long)(NS0 * NS0 + L * L) * RANK);

#pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    acc_t g0k = acc_t(0), gmk = acc_t(0), gpk = acc_t(0);
    acc_t g0h = acc_t(0), gmh = acc_t(0), gph = acc_t(0);
    if (RANK == 0) {
      const acc_t rad_l = active ? (acc_t)kb[l * (long)c_wide + c] : acc_t(0);
      g0k = gy[l] * rad_l;
      if (l >= 1) {
        gmk = gy[NS0 + l - 1] * rad_l;
        gpk = gy[NS0 + L + l - 1] * rad_l;
      }
      if (khb != nullptr) {
        const acc_t hr = active ? (acc_t)khb[l * (long)c_wide + c] : acc_t(0);
        g0h = gy[l] * hr;
        if (l >= 1) {
          gmh = gy[NS0 + l - 1] * hr;
          gph = gy[NS0 + L + l - 1] * hr;
        }
      }
    } else {
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
        acc_t keff = acc_t(0), heff = acc_t(0);
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          keff += (acc_t)kb[(l * NS0 + o) * RANK + t] * cbv[t];
        }
        g0k += keff * gy[o];
        if (khb != nullptr) {
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            heff += (acc_t)khb[(l * NS0 + o) * RANK + t] * cbv[t];
          }
          g0h += heff * gy[o];
        }
      }
      if (l >= 1) {
#pragma unroll
        for (int o = 0; o < L; ++o) {
          acc_t keff = acc_t(0), heff = acc_t(0);
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            keff += (acc_t)kb[(NS0 * NS0 + (l - 1) * L + o) * RANK + t] * cbv[t];
          }
          gmk += keff * gy[NS0 + o];
          gpk += keff * gy[NS0 + L + o];
          if (khb != nullptr) {
#pragma unroll
            for (int t = 0; t < RANK; ++t) {
              heff += (acc_t)khb[(NS0 * NS0 + (l - 1) * L + o) * RANK + t] * cbv[t];
            }
            gmh += heff * gy[NS0 + o];
            gph += heff * gy[NS0 + L + o];
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 2 * l + 1; ++j) {
      const int col = base + j;
      const acc_t xv = active ? (acc_t)xb[col * x_sd] : acc_t(0);
      const acc_t hv = active ? (acc_t)hxb[col * h_sd] : acc_t(0);
      if constexpr (W8) {
        warp_store_sum(g0k * hv + g0h * xv, gdb + base + j, c);
      } else {
        warp_partial_sum(g0k * hv + g0h * xv, base + j, n_warps, part_wig);
      }
      acc_t gx_row = acc_t(0);
      if (dbh != nullptr) {
        gx_row += (acc_t)dbh[base + j] * g0k;
      }
      if (khb != nullptr) {
        gx_row += (acc_t)db[base + j] * g0h;
      }
      if (l >= 1) {
        const int minus = DIM + base - 1 + j;
        const int plus = 2 * DIM + base - 2 + j;
        if constexpr (W8) {
          warp_store_sum(gmk * hv + gmh * xv, gdb + minus, c);
          warp_store_sum(gpk * hv + gph * xv, gdb + plus, c);
        } else {
          warp_partial_sum(gmk * hv + gmh * xv, minus, n_warps, part_wig);
          warp_partial_sum(gpk * hv + gph * xv, plus, n_warps, part_wig);
        }
        if (dbh != nullptr) {
          gx_row += (acc_t)dbh[minus] * gmk + (acc_t)dbh[plus] * gpk;
        }
        if (khb != nullptr) {
          gx_row += (acc_t)db[minus] * gmh + (acc_t)db[plus] * gph;
        }
      }
      if (gxb != nullptr && active) {
        gxb[col * (long)c_wide] = (scalar_t)gx_row;
      }
    }
  }

  if constexpr (!W8) {
    __syncthreads();
    for (int s2 = threadIdx.x; s2 < WIG_SLOTS; s2 += blockDim.x) {
      gdb[s2] = (scalar_t)finish_partial_sum(part_wig, s2, n_warps);
    }
  }
}

template <int L>
__device__ __forceinline__ void rmbwd_w8_r1_kernel(
    const float* __restrict__ gu, const float* __restrict__ x,
    const long* __restrict__ src, const float* __restrict__ wig,
    const float* __restrict__ kc, const float* __restrict__ cb,
    float* __restrict__ gxe, float* __restrict__ gw,
    float* __restrict__ gkc, float* __restrict__ pcb,
    long n_edge, long x_sn, long x_sd, int cf, int c_wide) {
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  constexpr int KC_SLOTS = NS0 * NS0 + L * L;
  const long edge = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (edge >= n_edge) return;
  const int c = threadIdx.x & 31;
  const bool active = c < c_wide;
  const long row_w = (long)RED * cf;
  const long s = src[edge];
  const float* xb = x + s * x_sn + (active ? c : 0);
  const float* db = wig + edge * NW;
  float xl[RED];
  {
    float xr[DIM];
    #pragma unroll
    for (int r = 0; r < DIM; ++r) xr[r] = active ? xb[r * x_sd] : 0.0f;
    #pragma unroll
    for (int l = 0; l <= L; ++l) {
      const int base = l * l;
      float a0 = 0.0f, am = 0.0f, ap = 0.0f;
      #pragma unroll
      for (int j = 0; j < 2 * l + 1; ++j) {
        const float xv = xr[base + j];
        a0 += db[base + j] * xv;
        if (l >= 1) {
          am += db[DIM + base - 1 + j] * xv;
          ap += db[2 * DIM + base - 2 + j] * xv;
        }
      }
      xl[l] = a0;
      if (l >= 1) { xl[NS0 + l - 1] = am; xl[NS0 + L + l - 1] = ap; }
    }
  }
  const float cbv = active ? cb[c] : 0.0f;
  const float* gub = gu + (long)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);
  float gy[RED];
  #pragma unroll
  for (int r = 0; r < RED; ++r) gy[r] = active ? gub[r * cf] : 0.0f;
  float* gkb = gkc + edge * (long)KC_SLOTS;
  #pragma unroll
  for (int i = 0; i < NS0; ++i) {
    #pragma unroll
    for (int o = 0; o < NS0; ++o) {
      warp_store_sum(gy[o] * xl[i] * cbv, gkb + i * NS0 + o, c);
    }
  }
  #pragma unroll
  for (int i = 0; i < L; ++i) {
    #pragma unroll
    for (int o = 0; o < L; ++o) {
      warp_store_sum((gy[NS0 + o] * xl[NS0 + i] + gy[NS0 + L + o] * xl[NS0 + L + i]) * cbv,
                     gkb + NS0 * NS0 + i * L + o, c);
    }
  }
  float* gdb = gw + edge * NW;
  float* gxb = gxe + edge * (long)DIM * c_wide + (active ? c : 0);
  const float* kb = kc + edge * (long)KC_SLOTS;
  float pcb_acc = 0.0f;
  #pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    float g0 = 0.0f, gm = 0.0f, gp = 0.0f;
    float raw0 = 0.0f;
    #pragma unroll
    for (int o = 0; o < NS0; ++o) {
      const float k = kb[l * NS0 + o];
      raw0 += k * gy[o];
      g0 += k * cbv * gy[o];
    }
    pcb_acc += raw0 * xl[l];
    if (l >= 1) {
      float rawm = 0.0f, rawp = 0.0f;
      #pragma unroll
      for (int o = 0; o < L; ++o) {
        const float k = kb[NS0 * NS0 + (l - 1) * L + o];
        rawm += k * gy[NS0 + o];
        rawp += k * gy[NS0 + L + o];
        gm += k * cbv * gy[NS0 + o];
        gp += k * cbv * gy[NS0 + L + o];
      }
      pcb_acc += rawm * xl[NS0 + l - 1] + rawp * xl[NS0 + L + l - 1];
    }
    #pragma unroll
    for (int j = 0; j < 2 * l + 1; ++j) {
      const int col = base + j;
      const float xv = active ? xb[col * x_sd] : 0.0f;
      float gx_row = db[base + j] * g0;
      warp_store_sum(g0 * xv, gdb + base + j, c);
      if (l >= 1) {
        const int minus = DIM + base - 1 + j;
        const int plus = 2 * DIM + base - 2 + j;
        gx_row += db[minus] * gm + db[plus] * gp;
        warp_store_sum(gm * xv, gdb + minus, c);
        warp_store_sum(gp * xv, gdb + plus, c);
      }
      if (active) gxb[col * (long)c_wide] = gx_row;
    }
  }
  if (active) pcb[edge * (long)c_wide + c] = pcb_acc;
}
"""

body = body + "\n" + bwd2_fast_kernels + "\n}  // namespace dpa4_sezm_kernels\n"

wrappers = []
for L in range(1, 7):
    for R in range(0, 5):
        wrappers.append(
            f'extern "C" __global__ void rotate_mix_fwd_f32_l{L}_r{R}('
            'const float*x,const long*src,const float*wig,const float*kc,const float*cb,float*u,'
            'long ne,long sn,long sd,int cf,int cw){'
            f'dpa4_sezm_kernels::rotate_mix_fwd_kernel<float,{L},{R}>(x,src,wig,kc,cb,u,ne,sn,sd,cf,cw);}}'
        )
        t_list = (32, 64, 128, 256) if L <= 3 else (64, 256)
        for T in t_list:
            mb = 1 if T == 256 else 2
            wrappers.append(
                f'extern "C" __global__ void rotate_mix_fwd_pair_f32_l{L}_r{R}_t{T}('
                'const float*x,const float*hgx,const long*src,const float*wig,const float*hgw,'
                'const float*kc,const float*hgk,const float*cb,float*u,float*hu,'
                'long ne,long sn,long sd,long hn,long hd,int cf,int cw){'
                f'dpa4_sezm_kernels::rotate_mix_fwd_pair_kernel<float,{L},{R},{T},{mb}>(x,hgx,src,wig,hgw,kc,hgk,cb,u,hu,ne,sn,sd,hn,hd,cf,cw);}}'
            )
            wrappers.append(
                f'extern "C" __global__ void rotate_mix_bwd_f32_l{L}_r{R}_t{T}('
                'const float*gu,const float*x,const long*src,const float*wig,const float*kc,const float*cb,'
                'float*gxe,float*gw,float*gkc,float*pcb,long ne,long sn,long sd,int cf,int cw){'
                f'dpa4_sezm_kernels::rotate_mix_bwd_kernel<float,{L},{R},{T},{mb}>(gu,x,src,wig,kc,cb,gxe,gw,gkc,pcb,ne,sn,sd,cf,cw);}}'
            )
        for T in ((32, 64, 128, 256) if L <= 3 else (64, 128, 256)):
            mb = 1 if T == 256 else 2
            wrappers.append(
                f'extern "C" __global__ void rotate_mix_bwd2_mix_f32_l{L}_r{R}_t{T}('
                'const float*gu,const float*x,const float*hgx,const long*src,const float*wig,const float*hgw,'
                'const float*kc,const float*hgk,const float*cb,float*gkc,float*pcb,'
                'long ne,long sn,long sd,long hn,long hd,int cf,int cw){'
                f'dpa4_sezm_kernels::rotate_mix_bwd2_mix_kernel<float,{L},{R},{T},{mb}>(gu,x,hgx,src,wig,hgw,kc,hgk,cb,gkc,pcb,ne,sn,sd,hn,hd,cf,cw);}}'
            )
            wrappers.append(
                f'extern "C" __global__ void rotate_mix_bwd2_rot_f32_l{L}_r{R}_t{T}('
                'const float*gu,const float*x,const float*hgx,const long*src,const float*wig,const float*hgw,'
                'const float*kc,const float*hgk,const float*cb,float*gxe,float*gw,'
                'long ne,long sn,long sd,long hn,long hd,int cf,int cw){'
                f'dpa4_sezm_kernels::rotate_mix_bwd2_rot_kernel<float,{L},{R},{T},{mb}>(gu,x,hgx,src,wig,hgw,kc,hgk,cb,gxe,gw,ne,sn,sd,hn,hd,cf,cw);}}'
            )

wrappers.append(
    'extern "C" __global__ void segment_sum_f32('
    'const float*r,const long*o,const long*rp,float*out,long ns,long feat){'
    'dpa4_sezm_kernels::segment_sum_kernel<float>(r,o,rp,out,ns,feat);}'
)
for L in (1, 2, 3):
    wrappers.append(
        f'extern "C" __global__ void rotate_mix_bwd_w8_f32_l{L}_r1('
        'const float*gu,const float*x,const long*src,const float*wig,const float*kc,const float*cb,'
        'float*gxe,float*gw,float*gkc,float*pcb,long ne,long sn,long sd,int cf,int cw){'
        f'dpa4_sezm_kernels::rmbwd_w8_r1_kernel<{L}>(gu,x,src,wig,kc,cb,gxe,gw,gkc,pcb,ne,sn,sd,cf,cw);}}'
    )

(p / "sezm_rotate_mix.mu").write_text(shim + "\n" + body + "\n" + "\n".join(wrappers) + "\n")
print("Wrote sezm_rotate_mix.mu with", len(wrappers), "wrappers")
