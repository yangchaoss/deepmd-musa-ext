#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

std::once_flag g_once;
MUmodule g_mod = nullptr;
std::mutex g_mu;
std::unordered_map<std::string, MUfunction> g_fns;

void init() {
    if (sezm_load_mubin(&g_mod, "sezm_rotate_mix.mubin", (void*)&init) != MUSA_SUCCESS) {
        g_mod = nullptr;
    }
}

MUfunction get_fn(const std::string& name) {
    std::call_once(g_once, init);
    if (!g_mod) return nullptr;
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_fns.find(name);
    if (it != g_fns.end()) return it->second;
    MUfunction f = nullptr;
    if (muModuleGetFunction(&f, g_mod, name.c_str()) != MUSA_SUCCESS) return nullptr;
    g_fns.emplace(name, f);
    return f;
}

int pick_threads(int lmax, int c_wide) {
    if (lmax <= 3 && c_wide <= 32) return 32;
    if (c_wide <= 64) return 64;
    if (lmax <= 3 && c_wide <= 128) return 128;
    return 256;
}

int pick_fwd_threads(int c_wide) {
    int t = 32;
    while (t < c_wide && t < 256) t <<= 1;
    return t;
}

}  // namespace

extern "C" int rm_fwd_f32(
    int lmax, int rank,
    uintptr_t x, uintptr_t src, uintptr_t wig, uintptr_t kc, uintptr_t cb, uintptr_t u,
    long ne, long sn, long sd, int cf, int cw, uintptr_t stream) {
    char name[64];
    std::snprintf(name, sizeof(name), "rotate_mix_fwd_f32_l%d_r%d", lmax, rank);
    MUfunction f = get_fn(name);
    if (!f) return -1;
    void* args[] = {&x, &src, &wig, &kc, &cb, &u, &ne, &sn, &sd, &cf, &cw};
    unsigned block = (unsigned)pick_fwd_threads(cw);
    return (int)muLaunchKernel(f, (unsigned)ne, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int rm_fwd_pair_f32(
    int lmax, int rank,
    uintptr_t x, uintptr_t hgx, uintptr_t src, uintptr_t wig, uintptr_t hgw,
    uintptr_t kc, uintptr_t hgk, uintptr_t cb, uintptr_t u, uintptr_t hu,
    long ne, long sn, long sd, long hn, long hd, int cf, int cw, uintptr_t stream) {
    int T = pick_threads(lmax, cw);
    char name[64];
    std::snprintf(name, sizeof(name), "rotate_mix_fwd_pair_f32_l%d_r%d_t%d", lmax, rank, T);
    MUfunction f = get_fn(name);
    if (!f) return -1;
    void* args[] = {&x, &hgx, &src, &wig, &hgw, &kc, &hgk, &cb, &u, &hu, &ne, &sn, &sd, &hn, &hd, &cf, &cw};
    return (int)muLaunchKernel(f, (unsigned)ne, 1, 1, (unsigned)T, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int rm_bwd_f32(
    int lmax, int rank,
    uintptr_t gu, uintptr_t x, uintptr_t src, uintptr_t wig, uintptr_t kc, uintptr_t cb,
    uintptr_t gxe, uintptr_t gw, uintptr_t gkc, uintptr_t pcb,
    long ne, long sn, long sd, int cf, int cw, uintptr_t stream) {
    int T = pick_threads(lmax, cw);
    if (T == 32 && rank == 1 && lmax >= 1 && lmax <= 3) {
        char w8_name[64];
        std::snprintf(w8_name, sizeof(w8_name), "rotate_mix_bwd_w8_f32_l%d_r1", lmax);
        MUfunction f8 = get_fn(w8_name);
        if (f8) {
            void* args[] = {&gu, &x, &src, &wig, &kc, &cb, &gxe, &gw, &gkc, &pcb, &ne, &sn, &sd, &cf, &cw};
            return (int)muLaunchKernel(f8, (unsigned)((ne + 7) / 8), 1, 1, 256, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
        }
    }
    char name[64];
    std::snprintf(name, sizeof(name), "rotate_mix_bwd_f32_l%d_r%d_t%d", lmax, rank, T);
    MUfunction f = get_fn(name);
    if (!f) return -1;
    void* args[] = {&gu, &x, &src, &wig, &kc, &cb, &gxe, &gw, &gkc, &pcb, &ne, &sn, &sd, &cf, &cw};
    return (int)muLaunchKernel(f, (unsigned)ne, 1, 1, (unsigned)T, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int rm_bwd2_f32(
    int lmax, int rank,
    uintptr_t gu, uintptr_t x, uintptr_t hgx, uintptr_t src, uintptr_t wig, uintptr_t hgw,
    uintptr_t kc, uintptr_t hgk, uintptr_t cb,
    uintptr_t gxe, uintptr_t gw, uintptr_t gkc, uintptr_t pcb,
    long ne, long sn, long sd, long hn, long hd, int cf, int cw, uintptr_t stream) {
    int T = pick_threads(lmax, cw);
    char mix_name[64], rot_name[64];
    std::snprintf(mix_name, sizeof(mix_name), "rotate_mix_bwd2_mix_f32_l%d_r%d_t%d", lmax, rank, T);
    std::snprintf(rot_name, sizeof(rot_name), "rotate_mix_bwd2_rot_f32_l%d_r%d_t%d", lmax, rank, T);
    MUfunction f_mix = get_fn(mix_name);
    MUfunction f_rot = get_fn(rot_name);
    if (!f_mix || !f_rot) return -1;
    unsigned grid = (T == 32) ? (unsigned)((ne + 7) / 8) : (unsigned)ne;
    unsigned block = (T == 32) ? 256u : (unsigned)T;
    void* mix_args[] = {&gu, &x, &hgx, &src, &wig, &hgw, &kc, &hgk, &cb, &gkc, &pcb, &ne, &sn, &sd, &hn, &hd, &cf, &cw};
    int rc = (int)muLaunchKernel(f_mix, grid, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), mix_args, nullptr);
    if (rc != 0) return rc;
    void* rot_args[] = {&gu, &x, &hgx, &src, &wig, &hgw, &kc, &hgk, &cb, &gxe, &gw, &ne, &sn, &sd, &hn, &hd, &cf, &cw};
    return (int)muLaunchKernel(f_rot, grid, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), rot_args, nullptr);
}

extern "C" int rm_segment_sum_f32(
    uintptr_t r, uintptr_t o, uintptr_t rp, uintptr_t out,
    long ns, long feat, uintptr_t stream) {
    MUfunction f = get_fn("segment_sum_f32");
    if (!f) return -1;
    unsigned b = 256;
    unsigned g = (unsigned)((feat + b - 1) / b);
    void* args[] = {&r, &o, &rp, &out, &ns, &feat};
    return (int)muLaunchKernel(f, (unsigned)ns, g, 1, b, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

// Legacy L=2, RANK=1 aliases for test_rotate_mix.py
extern "C" int rm_fwd_f32_l2_r1(uintptr_t x, uintptr_t src, uintptr_t wig, uintptr_t kc, uintptr_t cb, uintptr_t u, long ne, long sn, long sd, int cf, int cw, uintptr_t s) {
    return rm_fwd_f32(2, 1, x, src, wig, kc, cb, u, ne, sn, sd, cf, cw, s);
}
extern "C" int rm_fwd_pair_f32_l2_r1(uintptr_t x, uintptr_t hgx, uintptr_t src, uintptr_t wig, uintptr_t hgw, uintptr_t kc, uintptr_t hgk, uintptr_t cb, uintptr_t u, uintptr_t hu, long ne, long sn, long sd, long hn, long hd, int cf, int cw, uintptr_t s) {
    return rm_fwd_pair_f32(2, 1, x, hgx, src, wig, hgw, kc, hgk, cb, u, hu, ne, sn, sd, hn, hd, cf, cw, s);
}
extern "C" int rm_bwd_f32_l2_r1(uintptr_t gu, uintptr_t x, uintptr_t src, uintptr_t wig, uintptr_t kc, uintptr_t cb, uintptr_t gxe, uintptr_t gw, uintptr_t gkc, uintptr_t pcb, long ne, long sn, long sd, int cf, int cw, uintptr_t s) {
    return rm_bwd_f32(2, 1, gu, x, src, wig, kc, cb, gxe, gw, gkc, pcb, ne, sn, sd, cf, cw, s);
}
extern "C" int rm_bwd2_f32_l2_r1(uintptr_t gu, uintptr_t x, uintptr_t hgx, uintptr_t src, uintptr_t wig, uintptr_t hgw, uintptr_t kc, uintptr_t hgk, uintptr_t cb, uintptr_t gxe, uintptr_t gw, uintptr_t gkc, uintptr_t pcb, long ne, long sn, long sd, long hn, long hd, int cf, int cw, uintptr_t s) {
    return rm_bwd2_f32(2, 1, gu, x, hgx, src, wig, hgw, kc, hgk, cb, gxe, gw, gkc, pcb, ne, sn, sd, hn, hd, cf, cw, s);
}
