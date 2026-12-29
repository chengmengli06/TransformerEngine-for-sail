#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
using BF = at::BFloat16;
struct alignas(16) Pack { BF v[8]; };

// Match TurboX vector width, FP32 operation order, and XOR probability reduction.
// Each warp handles one row. No output aliases the saved gate/up input.
__global__ void bwd_recompute(const BF* z, const BF* dh, const float* p,
                             BF* dz, float* dp, BF* h, int rows, int f) {
    int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    float ds = 0.f, sc = p[r];
    for (int c = lane * 8; c < f; c += 256) {
        Pack a = *reinterpret_cast<const Pack*>(z + (int64_t)r*2*f+c);
        Pack b = *reinterpret_cast<const Pack*>(z + (int64_t)r*2*f+f+c);
        Pack g = *reinterpret_cast<const Pack*>(dh + (int64_t)r*f+c);
        Pack ga, gb, hv;
#pragma unroll
        for (int j=0; j<8; ++j) {
            float x=float(a.v[j]), u=float(b.v[j]), d=float(g.v[j]);
            float sig=1.f/(1.f+__expf(-x)), silu=x*sig;
            float activation=silu*u;
            ds += activation*d;
            float grad=d*sc;
            ga.v[j]=BF(grad*u*sig*(1.f+x*(1.f-sig)));
            gb.v[j]=BF(grad*silu);
            hv.v[j]=BF(activation*sc);
        }
        *reinterpret_cast<Pack*>(dz+(int64_t)r*2*f+c)=ga;
        *reinterpret_cast<Pack*>(dz+(int64_t)r*2*f+f+c)=gb;
        *reinterpret_cast<Pack*>(h+(int64_t)r*f+c)=hv;
    }
    for (int off=16; off>0; off>>=1) ds += __shfl_xor_sync(0xffffffffu,ds,off);
    if (lane==0) dp[r]=ds;
}

std::vector<torch::Tensor> backward_recompute(torch::Tensor dh, torch::Tensor z, torch::Tensor p) {
    TORCH_CHECK(z.is_cuda() && z.is_contiguous() && z.scalar_type()==torch::kBFloat16
        && z.dim()==2 && z.size(1)>0 && z.size(1)%16==0 && z.size(1)<=4096,
        "Expected contiguous CUDA BF16 [rows,2F], F divisible by 8 and <=2048");
    TORCH_CHECK(dh.device()==z.device() && dh.is_contiguous() && dh.scalar_type()==z.scalar_type()
        && dh.dim()==2 && dh.size(0)==z.size(0) && dh.size(1)*2==z.size(1), "Invalid activation gradient");
    TORCH_CHECK(p.device()==z.device() && p.is_contiguous() && p.scalar_type()==torch::kFloat32
        && p.dim()==1 && p.numel()==z.size(0), "Invalid FP32 routing weights");
    const char* exact=getenv("SG_EXACT");
    TORCH_CHECK(!exact || exact[0]!='1', "Fused recomputation requires native SG_EXACT=0 math");
    c10::cuda::CUDAGuard guard(z.device());
    auto dz=torch::empty_like(z), dp=torch::empty_like(p), h=torch::empty_like(dh);
    if (z.size(0)) bwd_recompute<<<(z.size(0)+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
        z.data_ptr<BF>(),dh.data_ptr<BF>(),p.data_ptr<float>(),dz.data_ptr<BF>(),dp.data_ptr<float>(),h.data_ptr<BF>(),z.size(0),dh.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dz,dp,h};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("backward_recompute", &backward_recompute);
}
