#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <optional>
using BF=at::BFloat16;
__global__ void layout(const int* map,const float* p,const int* rows,int experts,int* inverse,int* ok,uint8_t* wire,int capacity,int stride){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=capacity)return;
 int s=map[r],live=rows[experts];int* head=(int*)(wire+(int64_t)r*stride);
 bool valid=s>=0 && s<live && live<=capacity;
 head[0]=valid?0:-1;((float*)head)[1]=valid?p[s]:0.f;head[2]=head[3]=0;
 if(s!=-1 && !valid)atomicExch(ok,0);
 if(valid && atomicCAS(inverse+s,-1,r)!=-1)atomicExch(ok,0);
}
__global__ void validate(const int* inverse,const int* rows,int experts,int* ok,int capacity){
 int r=blockIdx.x*blockDim.x+threadIdx.x;int live=rows[experts];
 if(r==0 && (live<0 || live>capacity))atomicExch(ok,0);
 if(r<capacity && r<live && inverse[r]<0)atomicExch(ok,0);
}
void check(torch::Tensor x,torch::ScalarType dtype){TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==dtype,"Invalid fused-return CUDA tensor");}
__global__ void cached_header(const int* map,const float* p,uint8_t* wire,int n,int stride){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
 int s=map[r];int* head=(int*)(wire+(int64_t)r*stride);
 head[0]=s>=0?0:-1;((float*)head)[1]=s>=0?p[s]:0.f;head[2]=head[3]=0;
}
// The forward prepare already validated the map. Write headers and the
// inverse directly in peer-major two-packet order for a single collective.
__global__ void coalesced_header(const int* map,const float* p,uint8_t* wire,int* inverse,
                                 int n,int stride,int part,int per_peer){
 int r=blockIdx.x*blockDim.x+threadIdx.x;
 if(r>=n)return;
 const int slot=(2*(r/per_peer)+part)*per_peer+r%per_peer,s=map[r];
 auto* head=reinterpret_cast<int*>(wire+int64_t(slot)*stride);
 head[0]=s>=0?0:-1;
 reinterpret_cast<float*>(head)[1]=s>=0?p[s]:0.f;
 head[2]=head[3]=0;
 if(s>=0)inverse[s]=slot;
}

torch::Tensor prepare_coalesced(torch::Tensor mapping,torch::Tensor probability,
                                torch::Tensor wire,int64_t part,int64_t per_peer){
 check(mapping,torch::kInt32);check(probability,torch::kFloat32);check(wire,torch::kUInt8);
 const int n=mapping.numel(),stride=4112;
 TORCH_CHECK(mapping.dim()==1 && probability.dim()==1 && probability.numel()==n &&
   mapping.device()==probability.device() && wire.device()==mapping.device() &&
   wire.dim()==2 && wire.size(0)==int64_t{2}*n && wire.size(1)==stride &&
   part>=0 && part<2 && per_peer>0 && n%per_peer==0,"Invalid coalesced return layout");
 c10::cuda::CUDAGuard guard(mapping.device());
 auto inverse=torch::empty_like(mapping);
 if(n)coalesced_header<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
   mapping.data_ptr<int>(),probability.data_ptr<float>(),wire.data_ptr<uint8_t>(),
   inverse.data_ptr<int>(),n,stride,part,per_peer);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return inverse;
}
torch::Tensor return_buffer(torch::Tensor mapping, int64_t stride, std::optional<torch::Tensor> output) {
    if (!output) {
        return torch::empty({mapping.numel(), stride}, mapping.options().dtype(torch::kUInt8));
    }
    auto wire = *output;
    check(wire, torch::kUInt8);
    TORCH_CHECK(wire.dim() == 2 && wire.size(0) == mapping.numel() && wire.size(1) == stride &&
                wire.device() == mapping.device(), "Wrong registered return buffer");
    return wire;
}

torch::Tensor prepare_cached(torch::Tensor mapping,torch::Tensor probability,std::optional<torch::Tensor> output){
 check(mapping,torch::kInt32);check(probability,torch::kFloat32);
 TORCH_CHECK(mapping.dim()==1 && probability.dim()==1 && mapping.numel()==probability.numel()
   && mapping.device()==probability.device(),"Invalid cached return header");
 c10::cuda::CUDAGuard guard(mapping.device());int n=mapping.numel(),stride=4112;
 auto wire=return_buffer(mapping,stride,output);
 if(n)cached_header<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(mapping.data_ptr<int>(),probability.data_ptr<float>(),wire.data_ptr<uint8_t>(),n,stride);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return wire;
}
std::vector<torch::Tensor> prepare(torch::Tensor mapping,torch::Tensor probability,torch::Tensor rows,int64_t hidden,std::optional<torch::Tensor> output){
 check(mapping,torch::kInt32);check(probability,torch::kFloat32);check(rows,torch::kInt32);
 TORCH_CHECK(mapping.dim()==1 && rows.numel()>=2 && probability.numel()==mapping.numel() && hidden==2048 && probability.device()==mapping.device() && rows.device()==mapping.device(),"Invalid scatter layout dimensions");
 c10::cuda::CUDAGuard guard(mapping.device());int n=mapping.numel(),stride=hidden*2+16,e=rows.numel()-1;
 auto wire=return_buffer(mapping,stride,output),inverse=torch::full_like(mapping,-1),ok=torch::ones({},mapping.options());
 auto stream=at::cuda::getCurrentCUDAStream();
 if(n){layout<<<(n+255)/256,256,0,stream>>>(mapping.data_ptr<int>(),probability.data_ptr<float>(),rows.data_ptr<int>(),e,inverse.data_ptr<int>(),ok.data_ptr<int>(),wire.data_ptr<uint8_t>(),n,stride);
 }
 validate<<<std::max(1,(n+255)/256),256,0,stream>>>(inverse.data_ptr<int>(),rows.data_ptr<int>(),e,ok.data_ptr<int>(),n);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {wire,inverse,ok};
}

__global__ void row_tiles(const int* rows,int* tiles,int experts,int block_m){
 if(threadIdx.x==0){int total=0;tiles[0]=0;for(int e=0;e<experts;++e){total+=(rows[e+1]-rows[e]+block_m-1)/block_m;tiles[e+1]=total;}}
}
torch::Tensor retile(torch::Tensor rows,int64_t block_m){
 check(rows,torch::kInt32);TORCH_CHECK(rows.dim()==1 && rows.numel()>=2 && (block_m==128 || block_m==256),"Invalid scatter row-tile metadata");
 c10::cuda::CUDAGuard guard(rows.device());auto tiles=torch::empty_like(rows);
 row_tiles<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(rows.data_ptr<int>(),tiles.data_ptr<int>(),rows.numel()-1,block_m);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return tiles;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("prepare",&prepare,pybind11::arg("mapping"),pybind11::arg("probability"),pybind11::arg("rows"),pybind11::arg("hidden"),pybind11::arg("output")=std::nullopt);m.def("prepare_coalesced",&prepare_coalesced);m.def("prepare_cached",&prepare_cached,pybind11::arg("mapping"),pybind11::arg("probability"),pybind11::arg("output")=std::nullopt);m.def("retile",&retile);}
