#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <mutex>

namespace {
std::once_flag g_once;
MUmodule g_mod = nullptr;
MUfunction g_fwd = nullptr, g_bwd = nullptr;

void init() {
    if (sezm_load_mubin(&g_mod, "sezm_norm.mubin", (void*)&init) != MUSA_SUCCESS) {
        g_mod = nullptr;
        return;
    }
    muModuleGetFunction(&g_fwd, g_mod, "equiv_rmsnorm_fwd_f32");
    muModuleGetFunction(&g_bwd, g_mod, "equiv_rmsnorm_bwd_f32");
}
}  // namespace

extern "C" int equiv_rmsnorm_fwd_f32_launch(
    uintptr_t x, uintptr_t scale, uintptr_t bias,
    uintptr_t y, uintptr_t inv_rms_out, uintptr_t mean0_out,
    long N, int F, int C, int lmax, float eps, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_fwd) return -1;
    void* args[] = {&x, &scale, &bias, &y, &inv_rms_out, &mean0_out, &N, &F, &C, &lmax, &eps};
    unsigned grid = (unsigned)(N * (long)F);
    return (int)muLaunchKernel(g_fwd, grid, 1, 1, 64, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int equiv_rmsnorm_bwd_f32_launch(
    uintptr_t dy, uintptr_t x, uintptr_t scale,
    uintptr_t inv_rms_in, uintptr_t mean0_in,
    uintptr_t dx, uintptr_t dscale, uintptr_t dbias,
    long N, int F, int C, int lmax, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_bwd) return -1;
    MUstream s = reinterpret_cast<MUstream>(stream);
    muMemsetD32Async(static_cast<MUdeviceptr>(dscale), 0, (size_t)(lmax + 1) * (size_t)F * (size_t)C, s);
    muMemsetD32Async(static_cast<MUdeviceptr>(dbias), 0, (size_t)F * (size_t)C, s);
    void* args[] = {&dy, &x, &scale, &inv_rms_in, &mean0_in, &dx, &dscale, &dbias, &N, &F, &C, &lmax};
    unsigned grid = (unsigned)(N * (long)F);
    return (int)muLaunchKernel(g_bwd, grid, 1, 1, 64, 1, 1, 0, s, args, nullptr);
}
