"""Scatter terminal blockscale FP8 GEMMs into the existing PCCL return wire."""

from functools import lru_cache

import torch


@lru_cache(None)
def kernel(n, k, experts, config, dense_payload=False):
    from . import grouped_gemm as compiler

    _, bm, bn, bk, wm, wn, stages, smem = config
    header_bytes = 0 if dense_payload else 16
    source = f"""
#define NVTE_MOE_WIRE_HEADER_BYTES {header_bytes}
#include <deep_gemm/impls/fp8_gemm.cuh>
using Gemm=deep_gemm::Fp8Gemm<{n},{k},{bm},{bn},{bk},{wm},{wn},{smem[2]},{smem[1]},
                            {experts},{stages},GemmType::GroupedNoPad>;
extern "C" void launch(void* a,void* sa,void* b,void* sb,void* wire,void* inverse,
    void* counts,int m,int sms,void* stream,int& return_code){{
 Gemm::run(reinterpret_cast<__ppu_bfloat16*>(static_cast<char*>(wire)+{header_bytes}),
           static_cast<__hg_fp8_e4m3*>(a),static_cast<__hg_fp8_e4m3*>(b),
           static_cast<float*>(sa),static_cast<float*>(sb),static_cast<int*>(counts),
           m,m/{experts},static_cast<hggcStream_t>(stream),
           sms,{smem[0]},static_cast<int*>(inverse));
 return_code=hggcGetLastError();
}}
"""
    args = (
        ("a", torch.float8_e4m3fn), ("sa", torch.float32),
        ("b", torch.float8_e4m3fn), ("sb", torch.float32),
        ("wire", torch.uint8), ("inverse", torch.int32),
        ("counts", torch.int32),
        ("m", int), ("sms", int), ("stream", torch.cuda.Stream),
    )
    return compiler.build(f"mega_scatter_gemm_fp8_{n}_{k}_{experts}_{bm}_{bn}_{stages}", args, source)


def return_wire(activations, weight, rows, mapping, probability, inverse=None, output=None, prepare_header=True,
                expanded_output=False, reserve_sms=0, dense_payload=False, grid=None, config=None):
    from .grouped_gemm import get_num_sms, ceil_div, column_scales, fp8_config
    from .blockscale_fp8 import fc2_config
    from .fused_return import extension

    a, sa = activations
    b, sb = weight
    m, k = a.shape
    experts, n, _ = b.shape
    layout = extension()
    if dense_payload and prepare_header:
        raise ValueError("Headerless scatter requires a prepared inverse and output")
    row_bytes = n * 2 + (0 if dense_payload else 16)
    if not prepare_header:
        expected_rows = output.size(0) if expanded_output and output is not None else mapping.numel()
        if (inverse is None or output is None or output.shape != (expected_rows, row_bytes)
                or expected_rows < mapping.numel() or output.dtype != torch.uint8 or output.device != mapping.device or not output.is_contiguous()
                or inverse.shape != mapping.shape or inverse.dtype != torch.int32
                or inverse.device != mapping.device or not inverse.is_contiguous()):
            raise ValueError("A prepared FP8 return requires its inverse and registered output")
        wire = output
    elif inverse is None:
        wire, inverse, ok = layout.prepare(mapping, probability, rows, n, output)
        torch._assert_async(ok.bool(), "Invalid FP8 scatter permutation")
    else:
        wire = layout.prepare_cached(mapping, probability, output)
    if m:
        if config is None:
            config = fc2_config(m, experts, n, k)
            if config is None:
                config = fp8_config(m, experts, n, k)
        sms = config[0]
        if grid is not None:
            if not 0 < grid <= 4 * get_num_sms():
                raise ValueError("FP8 scatter launch count is outside the supported tuning range")
            sms = grid
        if not 0 <= reserve_sms < sms:
            raise ValueError(f"Invalid FP8 scatter SM reservation of {reserve_sms} for {sms} SMs")
        sms -= reserve_sms
        launch = kernel(n, k, experts, (*config[:-1], tuple(config[-1])), dense_payload)
        launch(a, column_scales(sa), b, sb, wire, inverse, rows.diff(), m, sms,
               torch.cuda.current_stream(a.device))
    return wire, inverse
