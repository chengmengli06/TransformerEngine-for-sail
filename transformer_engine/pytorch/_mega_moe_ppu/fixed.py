"""Experimental fixed-envelope EP transport with device-only expert counts.

Capacity is an explicit qualification constraint, never a token drop policy.
All forward/input/parameter/probability gradients retain native BF16/FP32 types.
"""
import os
import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from .fixed_routing import extension,pack,unpack


def poison_tail(x,rows):
    if os.environ.get('MEGA_MOE_POISON_FIXED_TAIL')=='1':
        x.masked_fill_((torch.arange(x.shape[0],device=x.device)>=rows[-1])[:,None],float('nan'))
    return x

def exchange(x,group):
    y=torch.empty_like(x)
    dist.all_to_all_single(y,x,group=group)
    return y


def table(weights):
    return torch.tensor([w.data_ptr() for w in weights],device='cpu',dtype=torch.int64).to(weights.device,non_blocking=True)


def gemm(x,w,rows,tiles,pointers,transpose=False):
    import deep_gemm as dg
    n,k=(w.shape[2],w.shape[1]) if transpose else w.shape[1:]
    out=torch.empty((x.shape[0],n),device=x.device,dtype=x.dtype)
    from .occupancy import gemm_config
    config=gemm_config(n,k,transpose,os.environ.get('MEGA_MOE_GEMM_PRESET','default'))
    if (n, k, transpose) == (1024, 2048, False) and os.environ.get("MEGA_MOE_FC1_CONTINUOUS") == "1":
        config["cont"] = True
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.m_grouped_bf16_nt_cute_free(x,w[0],out,rows,tiles,Wtab=pointers,trans_b=transpose,**config)
    return out


def wgrad(dy,x,rows,experts):
    import deep_gemm as dg
    out=torch.empty((experts,dy.shape[1],x.shape[1]),device=x.device,dtype=torch.float32)
    ptr=table(out)
    bm=next((s for s in (256,128,64) if dy.shape[1]%s==0),64)
    bn=next((s for s in (256,128,64) if x.shape[1]%s==0),64)
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.k_grouped_bf16_wgrad(dy,x,out,rows,Dtab=ptr,accumulate=False,block_m=bm,block_n=bn)
    return out
