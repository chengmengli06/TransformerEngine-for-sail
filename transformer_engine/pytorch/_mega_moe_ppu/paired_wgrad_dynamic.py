"""Native FP32 paired wgrad with GPU work stealing for late-arriving CTAs."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import hashlib
import torch
from .paired_wgrad import SOURCE,BASE_SHA
SCHEDULES={};INFO={};CALLS=Counter()

def schedule(device):
    key=(device,torch.cuda.current_stream(device).cuda_stream)
    if key not in SCHEDULES:SCHEDULES[key]=torch.zeros(2,device=device,dtype=torch.int32)
    return SCHEDULES[key]

@lru_cache(None)
def kernel():
    import deep_gemm
    from deep_gemm.jit import compiler
    header=Path(deep_gemm.__file__).parent/'include/deep_gemm/impls/bf16_grouped_wgrad.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest()==BASE_SHA
    code=SOURCE.replace('moe_gemm::WgradParams a,moe_gemm::WgradParams b){','moe_gemm::WgradParams a,moe_gemm::WgradParams b,int* schedule){')
    code=code.replace(' for(int task=blockIdx.x;task<total;task+=gridDim.x){',''' int& ticket=*reinterpret_cast<int*>(smem+K::kSchedOff);
 if(threadIdx.x==0)ticket=atomicAdd(schedule,1);
 __syncthreads();int task=ticket;
 while(task<total){''')
    old='  if(kt>0)K::store_staged(p,smem,e,m0,n0,warp_id,warp_row,warp_col,lane,acc);'
    assert code.count(old)==1
    code=code.replace(old,old+'''
  __syncthreads();
  if(threadIdx.x==0)ticket=atomicAdd(schedule,1);
  __syncthreads();task=ticket;''')
    code=code.replace(' }\n}\nextern "C" void launch',''' }
 if(threadIdx.x==0 && atomicAdd(schedule+1,1)==int(gridDim.x)-1){atomicExch(schedule,0);atomicExch(schedule+1,0);}
}
extern "C" void launch''')
    code=code.replace('void* d2,int g,int sms','void* d2,void* schedule,int g,int sms').replace('>>>(a,b);','>>>(a,b,(int*)schedule);')
    INFO.update(base_header_sha256=BASE_SHA,scheduler_sha256=hashlib.sha256(code.encode()).hexdigest(),block_m=256,block_n=256,block_k=64,stages=3,accumulate='FP32',native_math_unchanged=True,scheduling='GPU atomic tile queue, reset by final CTA')
    args=(('dz',torch.bfloat16),('x',torch.bfloat16),('gy',torch.bfloat16),('h',torch.bfloat16),('rows',torch.int32),('d1',torch.int64),('d2',torch.int64),('schedule',torch.int32),('g',int),('sms',int),('stream',torch.cuda.Stream))
    previous=compiler.get_jit_include_dir()
    try:
        compiler.set_jit_include_dir('actlize_v1.0.0')
        return compiler.build('mega_paired_fp32_wgrad_dynamic',args,code)
    finally:compiler._jit_include_dir=previous

def accumulate(dz,x,gy,h,rows,d1,d2):
    import deep_gemm as dg
    from .wgrad_grid_limit import launch_sms
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        compiled=kernel();native_sms=dg.get_num_sms();sms=launch_sms(native_sms)
        INFO.update(launch_sms=sms,native_sms=native_sms)
        result=compiled(dz,x,gy,h,rows,d1,d2,schedule(x.device),d1.numel(),sms,torch.cuda.current_stream())
    if result:raise RuntimeError(f'Dynamic paired wgrad failed: {result}')
    CALLS['paired']+=1
