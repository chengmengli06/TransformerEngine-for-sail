"""One tile schedule for FC1/FC2 using unchanged pinned DeepGEMM FP32 math."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import hashlib
import torch
BASE_SHA='f6ab1561d9a9eace3ed3f90a45d9682220fa83f05271a80e683b1e6c1ec1deeb'
INFO={};CALLS=Counter()

SOURCE=r'''#define BF16_HGRTC
#include <deep_gemm/impls/bf16_grouped_wgrad.cuh>
using K=moe_gemm::WgradKernel<256,256,64,3,2,false>;
extern "C" __global__ __launch_bounds__(K::kThreads,1) void paired_wgrad_kernel(moe_gemm::WgradParams a,moe_gemm::WgradParams b){
 extern __shared__ char smem[];
 const int warp_id=__shfl_sync(0xffffffff,threadIdx.x/32,0),lane=threadIdx.x%32;
 const int warp_row=warp_id/K::kWarpsN,warp_col=warp_id%K::kWarpsN;
 const int atiles=(a.Mo/256)*(a.No/256),btiles=(b.Mo/256)*(b.No/256);
 const int first=a.G*atiles,total=first+b.G*btiles;
 for(int task=blockIdx.x;task<total;task+=gridDim.x){
  const moe_gemm::WgradParams& p=task<first?a:b;
  const int t=task<first?task:task-first,tpe=task<first?atiles:btiles;
  const int e=t/tpe,r=t-e*tpe,nblocks=p.No/256;
  const int m0=(r/nblocks)*256,n0=(r%nblocks)*256;
  const int row0=__ldg(p.row_off+e),rows=__ldg(p.row_off+e+1)-row0,kt=(rows+63)/64;
  float acc[K::kMM][K::kMN][8];
  K::mainloop(p,smem,p.dY+(int64_t)row0*p.Mo,p.X+(int64_t)row0*p.No,rows,m0,n0,0,kt,warp_id,warp_row,warp_col,acc,K::tile_ptr(p,e,m0,n0),p.No);
  if(kt>0)K::store_staged(p,smem,e,m0,n0,warp_id,warp_row,warp_col,lane,acc);
 }
}
extern "C" void launch(void* dz,void* x,void* gy,void* h,void* rows,void* d1,void* d2,int g,int sms,void* stream,int& return_code){
 moe_gemm::WgradParams a{(const moe_gemm::bf16w*)dz,(const moe_gemm::bf16w*)x,nullptr,(void*const*)d1,(const int*)rows,g,1024,2048,nullptr,nullptr,nullptr,nullptr,nullptr,0};
 moe_gemm::WgradParams b{(const moe_gemm::bf16w*)gy,(const moe_gemm::bf16w*)h,nullptr,(void*const*)d2,(const int*)rows,g,2048,512,nullptr,nullptr,nullptr,nullptr,nullptr,0};
 static bool configured=false;
 if(!configured){return_code=hggcFuncSetAttribute(paired_wgrad_kernel,hggcFuncAttributeMaxDynamicSharedMemorySize,K::kSmem);if(return_code)return;configured=true;}
 paired_wgrad_kernel<<<sms,K::kThreads,K::kSmem,(hggcStream_t)stream>>>(a,b);
 return_code=hggcGetLastError();
}
'''

@lru_cache(None)
def kernel():
    import deep_gemm
    from deep_gemm.jit import compiler
    header=Path(deep_gemm.__file__).parent/'include/deep_gemm/impls/bf16_grouped_wgrad.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest()==BASE_SHA,'Unqualified native wgrad header'
    code=SOURCE

    INFO.update(base_header_sha256=BASE_SHA,scheduler_sha256=hashlib.sha256(code.encode()).hexdigest(),block_m=256,block_n=256,block_k=64,stages=3,accumulate='FP32',native_math_unchanged=True)
    args=(('dz',torch.bfloat16),('x',torch.bfloat16),('gy',torch.bfloat16),('h',torch.bfloat16),('rows',torch.int32),('d1',torch.int64),('d2',torch.int64),('g',int),('sms',int),('stream',torch.cuda.Stream))
    previous=compiler.get_jit_include_dir()
    try:
        compiler.set_jit_include_dir('actlize_v1.0.0')
        return compiler.build('mega_paired_fp32_wgrad',args,code)
    finally:compiler._jit_include_dir=previous

def accumulate(dz,x,gy,h,rows,d1,d2):
    import deep_gemm as dg
    from .wgrad_grid_limit import launch_sms
    features=(1024,2048,2048,512);inputs=(dz,x,gy,h)
    if any(not a.is_cuda or a.device!=x.device or a.dtype!=torch.bfloat16 or not a.is_contiguous() or a.ndim!=2 or a.shape!=(x.shape[0],width) for a,width in zip(inputs,features)):
        raise ValueError('Expected aligned BF16 actual-shape expert inputs')
    if any(not a.is_cuda or a.device!=x.device or not a.is_contiguous() or a.ndim!=1 or a.dtype!=dtype for a,dtype in ((rows,torch.int32),(d1,torch.int64),(d2,torch.int64))) or d1.numel()!=d2.numel() or rows.numel()!=d1.numel()+1 or d1.numel()==0:
        raise ValueError('Invalid expert-row metadata or FP32 gradient-pointer tables')
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        compiled=kernel();native_sms=dg.get_num_sms();sms=launch_sms(native_sms)
        INFO.update(launch_sms=sms,native_sms=native_sms)
        result=compiled(dz,x,gy,h,rows,d1,d2,d1.numel(),sms,torch.cuda.current_stream())
    if result:raise RuntimeError(f'Paired native weight gradient launch failed: {result}')
    CALLS['paired']+=1
