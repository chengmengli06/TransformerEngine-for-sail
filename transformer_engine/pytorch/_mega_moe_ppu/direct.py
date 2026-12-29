"""Fixed-message experts using original BF16 Parameters and FP32 main_grad."""
from functools import lru_cache

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from .fixed import exchange,gemm,poison_tail
from .fixed_routing import pack,unpack,extension


@lru_cache(maxsize=512)
def _stable_pointer_table(device, stream, addresses):
    # The stream is part of the key so consumers share ordering with the
    # first upload. The addresses, rather than tensor identity, detect
    # replaced parameter and main-gradient storage.
    return torch.tensor(addresses, device="cpu", dtype=torch.int64).to(device, non_blocking=True)


def pointers(values, cache=False):
    device = values[0].device
    if cache:
        addresses = tuple(value.data_ptr() for value in values)
        return _stable_pointer_table(device, torch.cuda.current_stream(device).cuda_stream, addresses)
    return torch.tensor([x.data_ptr() for x in values], device="cpu", dtype=torch.int64).to(device, non_blocking=True)


def direct_wgrad(dy,x,rows,weights):
    import deep_gemm as dg
    grads=[p.main_grad for p in weights]
    assert all(g.dtype==torch.float32 and g.is_contiguous() and g.shape==p.shape for p,g in zip(weights,grads))
    descriptor=grads[0].unsqueeze(0).expand(len(grads),*grads[0].shape)
    bm=next((s for s in (256,128,64) if dy.shape[1]%s==0),64)
    bn=next((s for s in (256,128,64) if x.shape[1]%s==0),64)
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        dg.k_grouped_bf16_wgrad(dy,x,descriptor,rows,Dtab=pointers(grads),accumulate=True,block_m=bm,block_n=bn)
