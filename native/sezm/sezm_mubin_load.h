#pragma once

#include <musa.h>
#include <dlfcn.h>
#include <cstdlib>
#include <string>

inline MUresult sezm_load_mubin(MUmodule* mod, const char* filename, const void* sym) {
    const char* env_dir = std::getenv("DP_SEZM_LIB_DIR");
    if (env_dir && env_dir[0]) {
        std::string p = std::string(env_dir) + "/" + filename;
        if (muModuleLoad(mod, p.c_str()) == MUSA_SUCCESS) {
            return MUSA_SUCCESS;
        }
    }
    Dl_info info{};
    if (dladdr(sym, &info) && info.dli_fname) {
        std::string s(info.dli_fname);
        auto pos = s.rfind('/');
        if (pos != std::string::npos) {
            std::string p = s.substr(0, pos + 1) + filename;
            if (muModuleLoad(mod, p.c_str()) == MUSA_SUCCESS) {
                return MUSA_SUCCESS;
            }
        }
    }
    return muModuleLoad(mod, filename);
}
