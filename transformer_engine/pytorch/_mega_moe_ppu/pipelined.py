"""Three-stage communication/expert pipeline over a fixed peer envelope."""
from functools import lru_cache
import os
import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from .fixed_routing import pack,unpack,extension
from .fixed import gemm,table,poison_tail

@lru_cache(None)
def comm_stream(device):return torch.cuda.Stream(device=device)

def enqueue(output,input,group,stream,ready=None):
    with torch.cuda.stream(stream):
        if ready is not None:stream.wait_event(ready)
        dist.all_to_all_single(output,input,group=group)
        done=torch.cuda.Event();done.record(stream)
    return done

def expert_wgrad(dy,x,rows,out,pointers,accumulate):
    import deep_gemm as dg
    from .occupancy import wgrad_config
    config=wgrad_config(dy.shape[1],x.shape[1],os.environ.get('MEGA_MOE_WGRAD_PRESET','default'))
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.k_grouped_bf16_wgrad(dy,x,out,rows,Dtab=pointers,accumulate=accumulate,**config)
