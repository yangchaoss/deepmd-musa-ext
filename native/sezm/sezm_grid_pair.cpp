#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <cstdio>
#include <string>
#include <mutex>
#include <unordered_map>

namespace {
std::once_flag mod_once;
MUmodule mod = nullptr;
std::mutex fn_mu;
std::unordered_map<std::string, MUfunction> fns;
void init() { sezm_load_mubin(&mod, "sezm_grid_pair.mubin", (void*)&init); }
MUfunction get(const char* name) {
 std::call_once(mod_once, init); if (!mod) return nullptr;
 std::lock_guard<std::mutex> l(fn_mu); auto it=fns.find(name); if(it!=fns.end()) return it->second;
 MUfunction f=nullptr; if(muModuleGetFunction(&f,mod,name)!=MUSA_SUCCESS) return nullptr; fns[name]=f; return f;
}
constexpr int slice_len(int p,int g){return ((p+g-1)/g+3)&~3;}
constexpr int group_for(int p,int arrays){int g=1;while(g<32 && slice_len(p,g)*arrays>150)g*=2;return g;}
constexpr int block_rows(int p,int g){int row=g*slice_len(p,g)*2*(int)sizeof(float),r=64;while(r>1&&r*row>24*1024)r>>=1;return r;}
template<int P,int ARRAYS> constexpr int channels_per_warp(){return 32/group_for(P,ARRAYS);}
template<int P,int ARRAYS> constexpr int shared_bytes(){int g=group_for(P,ARRAYS);return block_rows(P,g)*g*slice_len(P,g)*8;}
template<int P> int fwd(uintptr_t l,uintptr_t r,uintptr_t t,uintptr_t f,uintptr_t o,int n,int c,int g,uintptr_t stream){MUfunction fn=get(("grid_pair_fwd_p"+std::to_string(P)).c_str()); if(!fn)return -1; int cpw=channels_per_warp<P,3>(); unsigned grid=(n*(c/cpw)+3)/4; void* a[]={&l,&r,&t,&f,&o,&n,&c,&g};return (int)muLaunchKernel(fn,grid,1,1,128,1,1,shared_bytes<P,3>(),(MUstream)stream,a,nullptr);}
template<int P> int bwd(uintptr_t go,uintptr_t l,uintptr_t r,uintptr_t t,uintptr_t f,uintptr_t gl,uintptr_t gr,int n,int c,int g,uintptr_t stream){MUfunction fn=get(("grid_pair_bwd_p"+std::to_string(P)).c_str()); if(!fn)return -1; int cpw=channels_per_warp<P,5>(); unsigned grid=(n*(c/cpw)+3)/4; void* a[]={&go,&l,&r,&t,&f,&gl,&gr,&n,&c,&g};return (int)muLaunchKernel(fn,grid,1,1,128,1,1,shared_bytes<P,5>(),(MUstream)stream,a,nullptr);}
#define CASE(P) case P: return fwd<P>(l,r,t,f,o,n,c,g,s)
#define BCASE(P) case P: return bwd<P>(go,l,r,t,f,gl,gr,n,c,g,s)
}
extern "C" int sezm_grid_pair_fwd(int p,uintptr_t l,uintptr_t r,uintptr_t t,uintptr_t f,uintptr_t o,int n,int c,int g,uintptr_t s){switch(p){CASE(9);CASE(12);CASE(27);CASE(48);CASE(75);CASE(108);CASE(147);default:return -2;}}
extern "C" int sezm_grid_pair_bwd(int p,uintptr_t go,uintptr_t l,uintptr_t r,uintptr_t t,uintptr_t f,uintptr_t gl,uintptr_t gr,int n,int c,int g,uintptr_t s){switch(p){BCASE(9);BCASE(12);BCASE(27);BCASE(48);BCASE(75);BCASE(108);BCASE(147);default:return -2;}}
