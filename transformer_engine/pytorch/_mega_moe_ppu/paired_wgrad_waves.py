"""Shorter CTA lifetimes through more grid waves, unchanged native FP32 math."""
from functools import lru_cache
from pathlib import Path
import hashlib,os
from collections import Counter
import torch
from .paired_wgrad import SOURCE,BASE_SHA
CONFIGS={};INFO={};CALLS=Counter()

@lru_cache(None)
def kernel(waves):
    if waves not in (0,2,4):raise ValueError('Supported grid waves: 0 (one tile per CTA), 2, 4')
    import deep_gemm
    from deep_gemm.jit import compiler
    header=Path(deep_gemm.__file__).parent/'include/deep_gemm/impls/bf16_grouped_wgrad.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest()==BASE_SHA
    old='paired_wgrad_kernel<<<sms,K::kThreads'
    assert SOURCE.count(old)==1
    grid='48*g' if waves==0 else f'(sms*{waves}<48*g?sms*{waves}:48*g)'
    code=SOURCE.replace(old,f'paired_wgrad_kernel<<<{grid},K::kThreads')
    CONFIGS[waves]=dict(base_header_sha256=BASE_SHA,scheduler_sha256=hashlib.sha256(code.encode()).hexdigest(),grid_waves=waves,one_resident_CTA_per_SM=True,native_math_unchanged=True,accumulate='FP32')
    args=(('dz',torch.bfloat16),('x',torch.bfloat16),('gy',torch.bfloat16),('h',torch.bfloat16),('rows',torch.int32),('d1',torch.int64),('d2',torch.int64),('g',int),('sms',int),('stream',torch.cuda.Stream))
    previous=compiler.get_jit_include_dir()
    try:
        compiler.set_jit_include_dir('actlize_v1.0.0')
        return compiler.build('mega_paired_wgrad_grid_waves_'+str(waves),args,code)
    finally:compiler._jit_include_dir=previous

def accumulate(dz,x,gy,h,rows,d1,d2,waves=None):
    import deep_gemm as dg
    if waves is None:waves=int(os.environ.get('MEGA_MOE_PAIR_WGRAD_GRID_WAVES','2'))
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        result=kernel(waves)(dz,x,gy,h,rows,d1,d2,d1.numel(),dg.get_num_sms(),torch.cuda.current_stream())
    if result:raise RuntimeError(f'Grid-wave paired weight gradient failed: {result}')
    INFO.clear();INFO.update(CONFIGS[waves]);CALLS['paired']+=1
