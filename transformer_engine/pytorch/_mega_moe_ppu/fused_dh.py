"""Train Qwen experts with the native dH mainloop and a SwiGLU adjoint epilogue."""

from functools import lru_cache

import torch


@lru_cache(None)
def kernel():
    from . import grouped_gemm as compiler

    source = r"""
#define BF16_HGRTC
#define NVTE_MOE_SWIGLU_GRAD
#include <deep_gemm/impls/bf16_grouped_cute_free.cuh>
"""+r'''
using Kernel = moe_gemm::GroupedKernel<256,256,64,64,64,3,true,true,true,false,true>;
using BF = moe_gemm::bf16;

extern "C" __global__ __launch_bounds__(Kernel::kThreads,1)
void grouped_dh_swiglu_kernel(moe_gemm::GroupedParams p) {
 extern __shared__ char smem[];
 Kernel::run(p,smem);
}
__global__ void partial_swiglu_dp_sum(const float* partial, const int* rows, int experts, float* dp) {
 const int row = blockIdx.x * 16 + threadIdx.x / 8, lane = threadIdx.x % 8;
 const bool valid = row < rows[experts];
 float sum = valid ? partial[int64_t(row) * 8 + lane] : 0.f;
 for (int mask = 4; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu,sum,mask,8);
 if (valid && !lane) dp[row] = sum;
}
extern "C" void launch(void* x, void* table, void* rows, void* tiles,
 void* z, void* prob, void* dz, void* h, void* partial, void* dp, int g, int capacity,
 int sms, void* stream, int& return_code) {
 static bool configured = false;
 if (!configured) {
   return_code = hggcFuncSetAttribute(grouped_dh_swiglu_kernel,
       hggcFuncAttributeMaxDynamicSharedMemorySize,Kernel::kSmem);
   if (return_code) return;
   configured = true;
 }
 const auto queue = (hggcStream_t)stream;
 moe_gemm::GroupedParams p{(const BF*)x,nullptr,(const BF* const*)table,(BF*)dz,
     (const int*)rows,(const int*)tiles,g,512,2048,(const BF*)z,(const float*)prob,
     (BF*)h,(float*)partial,0};
 grouped_dh_swiglu_kernel<<<sms, Kernel::kThreads, Kernel::kSmem, queue>>>(p);
 partial_swiglu_dp_sum<<<(capacity + 15) / 16, 128, 0, queue>>>(
     (const float*)partial,(const int*)rows,g,(float*)dp);
 return_code = hggcGetLastError();
}
'''
    args = (
        ("x", torch.bfloat16), ("table", torch.int64), ("rows", torch.int32), ("tiles", torch.int32),
        ("z", torch.bfloat16), ("prob", torch.float32), ("dz", torch.bfloat16), ("h", torch.bfloat16),
        ("partial", torch.float32), ("dp", torch.float32), ("g", int), ("capacity", int),
        ("sms", int), ("stream", torch.cuda.Stream),
    )
    return compiler.build("mega_grouped_dh_swiglu", args, source)


def dh_swiglu(gy, table, rows, tiles, z, probability):
    from .grouped_gemm import get_num_sms

    capacity = gy.size(0)
    dz = torch.empty_like(z)
    h = torch.empty((capacity, 512), dtype=gy.dtype, device=gy.device)
    partial = torch.empty((capacity, 8), dtype=torch.float32, device=gy.device)
    dp = torch.empty_like(probability)
    if capacity:
        with torch.cuda.device(gy.device):
            code = kernel()(gy, table, rows, tiles, z, probability, dz, h, partial, dp,
                            table.numel(), capacity, get_num_sms(), torch.cuda.current_stream())
        if code:
            raise RuntimeError(f"Fused dH/SwiGLU launch failed with status {code}")
    return dz, dp, h
