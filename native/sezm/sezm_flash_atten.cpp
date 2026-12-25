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
    if (sezm_load_mubin(&g_mod, "sezm_flash_atten.mubin", (void*)&init) != MUSA_SUCCESS) {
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

unsigned pick_block(int c_wide) {
    unsigned b = 32;
    while ((int)b < c_wide && b < 256) b <<= 1;
    return b;
}
}  // namespace

extern "C" int flash_fwd_f32_launch(
    int lmax, uintptr_t xl, uintptr_t runs, uintptr_t resc, uintptr_t alpha,
    uintptr_t order, uintptr_t row_ptr, uintptr_t out,
    long N, int F, int Cf, int H, long xs0, long xs1, long xs2, uintptr_t stream) {
    char name[64]; std::snprintf(name, sizeof(name), "flash_fwd_f32_l%d", lmax);
    MUfunction fn = get_fn(name); if (!fn) return -1;
    void* args[] = {&xl, &runs, &resc, &alpha, &order, &row_ptr, &out, &N, &F, &Cf, &H, &xs0, &xs1, &xs2};
    return (int)muLaunchKernel(fn, (unsigned)N, 1, 1, pick_block(F * Cf), 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int flash_bwd_f32_launch(
    int lmax, uintptr_t gp, uintptr_t xl, uintptr_t runs, uintptr_t resc, uintptr_t alpha,
    uintptr_t dst, uintptr_t gxl, uintptr_t gruns, uintptr_t galpha,
    long E, int F, int Cf, int H, long xs0, long xs1, long xs2, uintptr_t stream) {
    char name[64]; std::snprintf(name, sizeof(name), "flash_bwd_f32_l%d", lmax);
    MUfunction fn = get_fn(name); if (!fn) return -1;
    void* args[] = {&gp, &xl, &runs, &resc, &alpha, &dst, &gxl, &gruns, &galpha, &E, &F, &Cf, &H, &xs0, &xs1, &xs2};
    unsigned gx = (F * Cf <= 32) ? (unsigned)((E + 7) / 8) : (unsigned)E;
    unsigned bx = (F * Cf <= 32) ? 256u : pick_block(F * Cf);
    return (int)muLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int flash_2nd_gather_f32_launch(
    int lmax, uintptr_t xl, uintptr_t hx, uintptr_t runs, uintptr_t hruns, uintptr_t resc,
    uintptr_t alpha, uintptr_t halpha, uintptr_t order, uintptr_t row_ptr, uintptr_t out,
    long N, int F, int Cf, int H, long xs0, long xs1, long xs2, uintptr_t stream) {
    char name[64]; std::snprintf(name, sizeof(name), "flash_2nd_gather_f32_l%d", lmax);
    MUfunction fn = get_fn(name); if (!fn) return -1;
    void* args[] = {&xl, &hx, &runs, &hruns, &resc, &alpha, &halpha, &order, &row_ptr, &out, &N, &F, &Cf, &H, &xs0, &xs1, &xs2};
    unsigned gx = (F * Cf <= 32) ? (unsigned)((N + 7) / 8) : (unsigned)N;
    unsigned bx = (F * Cf <= 32) ? 256u : pick_block(F * Cf);
    return (int)muLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int flash_2nd_edge_f32_launch(
    int lmax, uintptr_t gp, uintptr_t xl, uintptr_t hx, uintptr_t runs, uintptr_t hruns, uintptr_t resc,
    uintptr_t alpha, uintptr_t halpha, uintptr_t dst, uintptr_t dx, uintptr_t druns, uintptr_t dalpha,
    long E, int F, int Cf, int H, long xs0, long xs1, long xs2, uintptr_t stream) {
    char name[64]; std::snprintf(name, sizeof(name), "flash_2nd_edge_f32_l%d", lmax);
    MUfunction fn = get_fn(name); if (!fn) return -1;
    void* args[] = {&gp, &xl, &hx, &runs, &hruns, &resc, &alpha, &halpha, &dst, &dx, &druns, &dalpha, &E, &F, &Cf, &H, &xs0, &xs1, &xs2};
    unsigned gx = (F * Cf <= 32) ? (unsigned)((E + 7) / 8) : (unsigned)E;
    unsigned bx = (F * Cf <= 32) ? 256u : pick_block(F * Cf);
    return (int)muLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}
