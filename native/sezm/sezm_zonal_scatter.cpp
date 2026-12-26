#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <string>
#include <mutex>
#include <unordered_map>
namespace {
std::once_flag once; MUmodule mod=nullptr; std::mutex mu; std::unordered_map<std::string,MUfunction> fs;
void init(){sezm_load_mubin(&mod,"sezm_zonal_scatter.mubin",(void*)&init);}
MUfunction fn(const char*n){std::call_once(once,init); if(!mod)return nullptr; std::lock_guard<std::mutex> g(mu); auto i=fs.find(n); if(i!=fs.end())return i->second; MUfunction f=nullptr;if(muModuleGetFunction(&f,mod,n)!=MUSA_SUCCESS)return nullptr;fs[n]=f;return f;}
template<int L> int fwd(uintptr_t z,uintptr_t r,uintptr_t o,uintptr_t p,uintptr_t s,uintptr_t y,int n,int c,int q,uintptr_t st){auto f=fn(("zonal_scatter_fwd_l"+std::to_string(L)).c_str());if(!f)return -1;void*a[]={&z,&r,&o,&p,&s,&y,&n,&c,&q};return (int)muLaunchKernel(f,(n+3)/4,1,1,128,1,1,0,(MUstream)st,a,nullptr);}
template<int L> int bwd(uintptr_t go,uintptr_t z,uintptr_t r,uintptr_t d,uintptr_t s,uintptr_t gz,uintptr_t gr,long e,int c,int q,uintptr_t st){auto f=fn(("zonal_scatter_bwd_l"+std::to_string(L)).c_str());if(!f)return -1;void*a[]={&go,&z,&r,&d,&s,&gz,&gr,&e,&c,&q};return (int)muLaunchKernel(f,(e+3)/4,1,1,128,1,1,0,(MUstream)st,a,nullptr);}
}
#define C(P) case P:return fwd<P>(z,r,o,p,s,y,n,c,q,st)
#define D(P) case P:return bwd<P>(go,z,r,d,s,gz,gr,e,c,q,st)
extern "C" int sezm_zonal_scatter_fwd(int lmax,uintptr_t z,uintptr_t r,uintptr_t o,uintptr_t p,uintptr_t s,uintptr_t y,int n,int c,int q,uintptr_t st){switch(lmax){C(1);C(2);C(3);C(4);C(5);C(6);default:return -2;}}
extern "C" int sezm_zonal_scatter_bwd(int lmax,uintptr_t go,uintptr_t z,uintptr_t r,uintptr_t d,uintptr_t s,uintptr_t gz,uintptr_t gr,long e,int c,int q,uintptr_t st){switch(lmax){D(1);D(2);D(3);D(4);D(5);D(6);default:return -2;}}
