"""Native PPU CUDA route gather/reduction and their exact autograd adjoints."""
from functools import lru_cache
import os
from pathlib import Path

import torch

ROUTE_THREADS = int(os.environ.get("MEGA_MOE_ROUTE_THREADS", "128"))
from torch.autograd.function import once_differentiable


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    ppu = torch.cuda.get_device_name().startswith(('ZW-M890', 'PPU-ZW'))
    flags = ['-O3', '--expt-relaxed-constexpr'] + (['-no-simt'] if ppu else [])
    path = os.environ.get('MEGA_MOE_EXT_DIR')
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)
    return load(name='mega_moe_cuda_routes',
        sources=[str(Path(__file__).parent/'csrc/routing.cu')],
        extra_cuda_cflags=flags, build_directory=path,
        verbose=os.environ.get('MEGA_MOE_BUILD_VERBOSE', '0') == '1')


class CudaRouteGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inverse, topk):
        ctx.tokens, ctx.topk = x.shape[0], topk
        ctx.save_for_backward(inverse)
        return extension().route_gather(x.contiguous(), order, topk)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        inverse, = ctx.saved_tensors
        return extension().route_sum(gradient.contiguous(), inverse, ctx.tokens, ctx.topk, ROUTE_THREADS), None, None, None


class CudaRouteCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, order, inverse, tokens, topk):
        ctx.save_for_backward(order)
        ctx.topk = topk
        return extension().route_sum(y.contiguous(), inverse, tokens, topk, ROUTE_THREADS)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        order, = ctx.saved_tensors
        return extension().route_gather(gradient.contiguous(), order, ctx.topk), None, None, None, None


class CudaPackRoute(torch.autograd.Function):
    """Pack an exactly-eight-true Boolean router mask without another top-k."""
    @staticmethod
    def forward(ctx, probabilities, mapping):
        packed, indices = extension().route_pack(probabilities.contiguous(), mapping.contiguous())
        ctx.save_for_backward(indices)
        ctx.mark_non_differentiable(indices)
        return packed, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, unused):
        indices, = ctx.saved_tensors
        return extension().route_pack_backward(gradient.contiguous(), indices), None
