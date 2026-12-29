#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
using BF=at::BFloat16;
template<bool BroadcastInput = false, bool AddResidual = false>
__global__ void multiply(const BF* x,const BF* g,BF* y,int64_t n,int h,const BF* residual){
 int64_t i=((int64_t)blockIdx.x*blockDim.x+threadIdx.x)*8;if(i>=n)return;
 const int64_t offset = BroadcastInput ? i % h : i;
 uint4 v=*reinterpret_cast<const uint4*>(x+offset);BF* b=(BF*)&v;float score=float(g[i/h]);
 uint4 other;
 if constexpr (AddResidual) other=*reinterpret_cast<const uint4*>(residual+i);
 const BF* extra=reinterpret_cast<const BF*>(&other);
 #pragma unroll
 for(int j=0;j<8;++j) {
     b[j]=BF(float(b[j])*score);
     if constexpr (AddResidual) b[j]=BF(float(extra[j])+float(b[j]));
 }
 *reinterpret_cast<uint4*>(y+i)=v;
}
__global__ void adjoint(const BF* x,const BF* g,const BF* dy,BF* dx,BF* dg,int rows,int h){
 int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(row>=rows)return;
 float score=float(g[row]),total=0.f;
 for(int c=lane*8;c<h;c+=256){
  int64_t i=(int64_t)row*h+c;uint4 xx=*reinterpret_cast<const uint4*>(x+i),yy=*reinterpret_cast<const uint4*>(dy+i),zz;
  BF* xb=(BF*)&xx;BF* yb=(BF*)&yy;BF* zb=(BF*)&zz;
  #pragma unroll
  for(int j=0;j<8;++j){zb[j]=BF(float(yb[j])*score);total+=float(BF(float(yb[j])*float(xb[j])));}
  *reinterpret_cast<uint4*>(dx+i)=zz;
 }
 #pragma unroll
 for(int offset=16;offset>0;offset/=2)total+=__shfl_down_sync(0xffffffff,total,offset);
 if(lane==0)dg[row]=BF(total);
}
void check(torch::Tensor x,torch::Tensor g){
 TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kBFloat16 && x.dim()>=2 && x.size(-1)%8==0,"Expected contiguous BF16 x with aligned channels");
 TORCH_CHECK(g.device()==x.device() && g.is_contiguous() && g.scalar_type()==x.scalar_type() && g.numel()*x.size(-1)==x.numel(),"Expected one BF16 gate score per row");
}
torch::Tensor forward(torch::Tensor x,torch::Tensor g){
 check(x,g);c10::cuda::CUDAGuard guard(x.device());auto out=torch::empty_like(x);int64_t n=x.numel();
 if(n)multiply<><<<(n+1023)/1024,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<BF>(),g.data_ptr<BF>(),out.data_ptr<BF>(),n,x.size(-1),nullptr);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
std::vector<torch::Tensor> backward(torch::Tensor x,torch::Tensor g,torch::Tensor dy){
 check(x,g);TORCH_CHECK(dy.sizes()==x.sizes() && dy.is_contiguous() && dy.dtype()==x.dtype() && dy.device()==x.device(),"Mismatched shared gate gradient");
 c10::cuda::CUDAGuard guard(x.device());auto dx=torch::empty_like(x),dg=torch::empty_like(g);
 if(g.numel())adjoint<<<(g.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<BF>(),g.data_ptr<BF>(),dy.data_ptr<BF>(),dx.data_ptr<BF>(),dg.data_ptr<BF>(),g.numel(),x.size(-1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {dx,dg};
}
torch::Tensor projection_input_grad(torch::Tensor weight, torch::Tensor gradient, std::optional<torch::Tensor> residual) {
    TORCH_CHECK(weight.is_cuda() && gradient.device() == weight.device() &&
                weight.scalar_type() == torch::kBFloat16 && gradient.scalar_type() == torch::kBFloat16 &&
                weight.is_contiguous() && gradient.is_contiguous() &&
                reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                weight.dim() == 2 && weight.size(0) == 1 && weight.size(1) % 8 == 0 &&
                gradient.dim() == 2 && gradient.size(1) == 1, "Invalid shared gate input-gradient operands");
    c10::cuda::CUDAGuard guard(weight.device());
    auto output = torch::empty({gradient.size(0), weight.size(1)}, weight.options());
    const int64_t count = output.numel();
    if (residual) {
        TORCH_CHECK(residual->sizes() == output.sizes() && residual->device() == output.device()
                    && residual->scalar_type() == output.scalar_type() && residual->is_contiguous()
                    && reinterpret_cast<uintptr_t>(residual->data_ptr()) % 16 == 0,
                    "Invalid shared gate input-gradient residual");
    }
    if (count) {
        const int blocks = (count + 1023) / 1024;
        const auto stream = at::cuda::getCurrentCUDAStream();
        if (residual) {
            multiply<true, true><<<blocks, 128, 0, stream>>>(
                weight.data_ptr<BF>(), gradient.data_ptr<BF>(), output.data_ptr<BF>(),
                count, weight.size(1), residual->data_ptr<BF>());
        } else {
            multiply<true><<<blocks, 128, 0, stream>>>(
                weight.data_ptr<BF>(), gradient.data_ptr<BF>(), output.data_ptr<BF>(),
                count, weight.size(1), nullptr);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);m.def("backward",&backward);m.def("projection_input_grad",&projection_input_grad,pybind11::arg("weight"),pybind11::arg("gradient"),pybind11::arg("residual")=std::nullopt);}
