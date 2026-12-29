"""Opt-in BF16 weighted SwiGLU backward and forward recomputation in one pass."""
from functools import lru_cache
from pathlib import Path
import torch



@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    ppu = torch.cuda.get_device_name().startswith(('ZW-M890', 'PPU-ZW'))
    return load(name='mega_moe_fused_pointwise_cuda',
                sources=[str(Path(__file__).parent / 'csrc/fused_pointwise.cu')],
                extra_cuda_cflags=['-O3', '--use_fast_math'] + (['-no-simt'] if ppu else []),
                verbose=False)


def backward_recompute(dh, z, p):
    return extension().backward_recompute(dh, z, p)
