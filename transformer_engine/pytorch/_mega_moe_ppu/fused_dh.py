"""Train Qwen experts with the native dH mainloop and a SwiGLU adjoint epilogue."""

from functools import lru_cache
from pathlib import Path

import torch

from .scatter_codegen import BASE_SHA


def render(header):
    import hashlib

    if hashlib.sha256(header.encode()).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected installed DeepGEMM BF16 grouped header")
    header = header.replace(
        "  int stagger;  // cycles",
        """  const bf16* gate_up;
  const float* probability;
  bf16* h;
  float* partial_dp;
  int stagger;  // cycles""",
        1,
    )
    start = header.index("  static __device__ __forceinline__ void store(char* stage")
    end = header.index("\n};", start)
    epilogue = header[start:end]
    epilogue = epilogue.replace(
        "float const (&acc)[kMmasM][kMmasN][8]) {",
        """float const (&acc)[kMmasM][kMmasN][8],
                                               const bf16* z, const float* p, bf16* h, float* dp) {""",
    )
    old = "*reinterpret_cast<uint4*>(D + int64_t(row_base + r) * ldd + col0 + rd_vec * 8) = v;"
    assert epilogue.count(old) == 1
    # All lanes reconverge before the partial reduction, including lanes
    # belonging to padded rows in the final tile of an expert.
    assert epilogue.count("        if (row_base + r < max_row)\n") == 1
    epilogue = epilogue.replace("        if (row_base + r < max_row)\n", r'''        const int row = row_base + r, col = col0 + rd_vec * 8;
        const bool valid = row < max_row;
        float dot = 0.f;
        if (valid)
''')
    epilogue = epilogue.replace(old, r'''{
          const uint4 a = *reinterpret_cast<const uint4*>(z + int64_t(row) * 1024 + col);
          const uint4 b = *reinterpret_cast<const uint4*>(z + int64_t(row) * 1024 + 512 + col);
          const bf16* av = reinterpret_cast<const bf16*>(&a);
          const bf16* bv = reinterpret_cast<const bf16*>(&b);
          const bf16* dv = reinterpret_cast<const bf16*>(&v);
          uint4 gate, up, hidden;
          auto* gv = reinterpret_cast<bf16*>(&gate);
          auto* uv = reinterpret_cast<bf16*>(&up);
          auto* hv = reinterpret_cast<bf16*>(&hidden);
          const float scale = p[row];
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float x = float(av[i]), u = float(bv[i]), d = float(dv[i]);
            const float sig = __fdividef(1.f, 1.f + __expf(-x));
            const float silu = x * sig, act = silu * u, grad = d * scale;
            dot += act * d;
            gv[i] = bf16(grad * u * sig * (1.f + x * (1.f - sig)));
            uv[i] = bf16(grad * silu);
            hv[i] = bf16(act * scale);
          }
          *reinterpret_cast<uint4*>(D + int64_t(row) * 1024 + col) = gate;
          *reinterpret_cast<uint4*>(D + int64_t(row) * 1024 + 512 + col) = up;
          *reinterpret_cast<uint4*>(h + int64_t(row) * 512 + col) = hidden;
        }
        for (int mask = 4; mask > 0; mask >>= 1)
          dot += __shfl_xor_sync(0xffffffffu, dot, mask, 8);
        if (valid && rd_vec == 0) dp[int64_t(row) * 8 + col0 / 64] = dot;''')
    header = header[:start] + epilogue + header[end:]
    old = "lane, p.D + int64_t(tile.row0) * p.N, p.N, tile.rows, accum);"
    start = header.index("} else if constexpr (EpiMode == 1) {")
    end = header.index("} else {", start)
    fragment = header[start:end]
    assert fragment.count(old) == 1
    fragment = fragment.replace(old, """lane, p.D + int64_t(tile.row0) * 1024, p.N, tile.rows, accum,
                    p.gate_up + int64_t(tile.row0) * 1024, p.probability + tile.row0,
                    p.h + int64_t(tile.row0) * 512, p.partial_dp + int64_t(tile.row0) * 8);""")
    return header[:start] + fragment + header[end:]


@lru_cache(None)
def kernel():
    import deep_gemm as dg
    from deep_gemm.jit import compiler

    include = Path(dg.__file__).parent / "include/deep_gemm/impls/bf16_grouped_cute_free.cuh"
    source = "#define BF16_HGRTC\n" + render(include.read_text()) + r'''
using Kernel = moe_gemm::GroupedKernel<256,256,64,64,64,3,true,true,1,true,false,true>;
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
    previous = compiler.get_jit_include_dir()
    try:
        compiler.set_jit_include_dir("actlize_v1.0.0")
        return compiler.build("mega_grouped_dh_swiglu", args, source)
    finally:
        compiler._jit_include_dir = previous


def dh_swiglu(gy, table, rows, tiles, z, probability):
    import deep_gemm as dg

    capacity = gy.size(0)
    dz = torch.empty_like(z)
    h = torch.empty((capacity, 512), dtype=gy.dtype, device=gy.device)
    partial = torch.empty((capacity, 8), dtype=torch.float32, device=gy.device)
    dp = torch.empty_like(probability)
    if capacity:
        with torch.cuda.device(gy.device):
            code = kernel()(gy, table, rows, tiles, z, probability, dz, h, partial, dp,
                            table.numel(), capacity, dg.get_num_sms(), torch.cuda.current_stream())
        if code:
            raise RuntimeError(f"Fused dH/SwiGLU launch failed with status {code}")
    return dz, dp, h
