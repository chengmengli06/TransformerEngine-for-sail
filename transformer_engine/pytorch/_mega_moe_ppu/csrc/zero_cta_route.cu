#include <cstring>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <optional>
#include <type_traits>
using BF=at::BFloat16;
__global__ void send_plan(const int64_t* ids,int* pos,int* count,int* ok,int routes,int experts,int peers,int cap,int chunks,bool interleaved){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=routes)return;int64_t e=ids[r];
 if(e<0 || e>=experts*peers){pos[r]=-1;atomicExch(ok,0);return;}
 int peer=e/experts,slot=atomicAdd(count+peer,1);int cc=cap/chunks;pos[r]=slot<cap?((interleaved?slot%chunks:slot/cc)*(peers*cc)+peer*cc+(interleaved?slot/chunks:slot%cc)):-1;if(slot>=cap)atomicExch(ok,0);
}
// Reserve one contiguous slice per block/key instead of one global atomic
// per route. Local ordering remains intentionally unordered, as in send_plan.
__global__ void send_plan_block(const int64_t* ids,int* pos,int* count,int* ok,int routes,int experts,int peers,int cap,int chunks,bool interleaved){
 extern __shared__ int scratch[];int* base=scratch+peers;
 for(int e=threadIdx.x;e<peers;e+=blockDim.x)scratch[e]=0;
 __syncthreads();int r=blockIdx.x*blockDim.x+threadIdx.x;
 int64_t e=r<routes?ids[r]:-1;bool valid=r<routes && e>=0 && e<(int64_t)experts*peers;
 int peer=valid?e/experts:0,local=-1;
 if(r<routes){pos[r]=-1;if(!valid)atomicExch(ok,0);}
 if(valid)local=atomicAdd(scratch+peer,1);
 __syncthreads();
 for(int e=threadIdx.x;e<peers;e+=blockDim.x)base[e]=scratch[e]?atomicAdd(count+e,scratch[e]):0;
 __syncthreads();
 if(valid){int slot=base[peer]+local,cc=cap/chunks;if(slot<cap)pos[r]=(interleaved?slot%chunks:slot/cc)*(peers*cc)+peer*cc+(interleaved?slot/chunks:slot%cc);else atomicExch(ok,0);}
}
__global__ void init_header(uint8_t* buf,int rows,int stride){int r=blockIdx.x*blockDim.x+threadIdx.x;if(r<rows){int* h=(int*)(buf+(int64_t)r*stride);h[0]=-1;h[1]=0;h[2]=0;h[3]=0;}}
__global__ void send_pack(const BF* x,const float* p,const int64_t* ids,const int* pos,uint8_t* out,int routes,int topk,int hidden,int stride,int experts){
 int r=blockIdx.x,s=pos[r];if(s<0)return;uint8_t* row=out+(int64_t)s*stride;
 if(threadIdx.x==0){((int*)row)[0]=ids[r]%experts;((float*)row)[1]=p[r];}
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)*reinterpret_cast<uint4*>(row+16+c*2)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
__global__ void recv_count(const uint8_t* in,int* count,int* order,int rows,int stride,int experts,int* ok){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;int e=*(const int*)(in+(int64_t)r*stride);
 order[r]=-1;if(e==-1)return;if(e<0 || e>=experts){atomicExch(ok,0);return;}order[r]=atomicAdd(count+e,1);
}
__global__ void recv_count_block(const uint8_t* in,int* count,int* order,int rows,int stride,int experts,int* ok){
 extern __shared__ int scratch[];int* base=scratch+experts;
 for(int e=threadIdx.x;e<experts;e+=blockDim.x)scratch[e]=0;
 __syncthreads();int r=blockIdx.x*blockDim.x+threadIdx.x;
 int e=r<rows?*(const int*)(in+(int64_t)r*stride):-1;bool valid=e>=0 && e<experts;int local=-1;
 if(r<rows){order[r]=-1;if(e!=-1 && !valid)atomicExch(ok,0);}
 if(valid)local=atomicAdd(scratch+e,1);
 __syncthreads();
 for(int k=threadIdx.x;k<experts;k+=blockDim.x)base[k]=scratch[k]?atomicAdd(count+k,scratch[k]):0;
 __syncthreads();if(valid)order[r]=base[e]+local;
}
__global__ void recv_prefix(const int* count,int* rows,int* tiles,int experts){if(threadIdx.x==0){int a=0,b=0;rows[0]=tiles[0]=0;for(int e=0;e<experts;e++){a+=count[e];b+=(count[e]+255)/256;rows[e+1]=a;tiles[e+1]=b;}}}
__global__ void recv_pack(const uint8_t* in,int* mapping,const int* rows,BF* x,float* p,int hidden,int stride){
 int r=blockIdx.x;const uint8_t* row=in+(int64_t)r*stride;int local=mapping[r];if(local<0)return;int dst=rows[*(const int*)row]+local;
 if(threadIdx.x==0)p[dst]=((const float*)row)[1];
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)*reinterpret_cast<uint4*>(x+(int64_t)dst*hidden+c)=*reinterpret_cast<const uint4*>(row+16+c*2);
 // All threads need the original local index until they finish calculating dst.
 __syncthreads();if(threadIdx.x==0)mapping[r]=dst;
}
__global__ void return_pack(const BF* x,const float* p,const int* mapping,uint8_t* out,int hidden,int stride){
 int r=blockIdx.x,s=mapping[r];uint8_t* row=out+(int64_t)r*stride;
 if(threadIdx.x==0){((int*)row)[0]=s>=0?0:-1;((float*)row)[1]=s>=0?p[s]:0.f;}
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8){uint4 v={0,0,0,0};if(s>=0)v=*reinterpret_cast<const uint4*>(x+(int64_t)s*hidden+c);*reinterpret_cast<uint4*>(row+16+c*2)=v;}
}
__global__ void mapped_gather(const BF* x,const int* map,BF* out,int hidden,int topk){
 int r=blockIdx.x,s=map[r];if(s<0)return;
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
__global__ void recv_gradient(const BF* input,const int* map,BF* out,int hidden){
 int r=blockIdx.x,s=map[r];if(s<0)return;
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(input+(int64_t)r*hidden+c);
}
__device__ int return_slot(int index,int per_peer,int peers){
 if(index<0||per_peer==0)return index;
 const int packet=index/per_peer;
 return ((packet%peers)*2+packet/peers)*per_peer+index%per_peer;
}
__device__ __forceinline__ uint4 sum_routed_column(
    const uint8_t* in,const int* pos,int topk,int stride,int column,int per_peer,int peers,int header){
 float sum[8]={0.f};
 for(int k=0;k<topk;k++){
  const int slot=return_slot(pos[k],per_peer,peers);
  if(slot>=0){
   const auto* row=reinterpret_cast<const BF*>(in+int64_t(slot)*stride+header);
   const uint4 value=*reinterpret_cast<const uint4*>(row+column);
   const auto* elements=reinterpret_cast<const BF*>(&value);
   #pragma unroll
   for(int j=0;j<8;j++)sum[j]+=float(elements[j]);
  }
 }
 uint4 result;
 auto* elements=reinterpret_cast<BF*>(&result);
 #pragma unroll
 for(int j=0;j<8;j++)elements[j]=BF(sum[j]);
 return result;
}

__global__ void sum_return(const uint8_t* in,const int* pos,BF* out,float* dp,int tokens,int topk,int hidden,int stride,int per_peer,int peers){
 int t=blockIdx.x;
 for(int s=threadIdx.x;dp && s<topk;s+=blockDim.x){int slot=return_slot(pos[t*topk+s],per_peer,peers);dp[t*topk+s]=slot<0?0.f:((const float*)(in+(int64_t)slot*stride))[1];}
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)
  *reinterpret_cast<uint4*>(out+int64_t(t)*hidden+c)=sum_routed_column(in,pos+t*topk,topk,stride,c,per_peer,peers,stride-hidden*2);
}

__global__ void sum_return_shared(const uint8_t* in,const int* pos,const BF* shared,
                                  BF* out,int topk,int hidden,int stride){
 const int token=blockIdx.x;
 for(int column=threadIdx.x*8;column<hidden;column+=blockDim.x*8){
  const auto offset=int64_t(token)*hidden+column;
  uint4 routed=sum_routed_column(in,pos+token*topk,topk,stride,column,0,0,stride-hidden*2);
  const uint4 extra=*reinterpret_cast<const uint4*>(shared+offset);
  auto* elements=reinterpret_cast<BF*>(&routed);
  const auto* shared_elements=reinterpret_cast<const BF*>(&extra);
  // Match the two-operation BF16 rounding: routed sum, then shared add.
  #pragma unroll
  for(int j=0;j<8;j++)elements[j]=BF(float(elements[j])+float(shared_elements[j]));
  *reinterpret_cast<uint4*>(out+offset)=routed;
 }
}
// Specialize the Qwen combine for 2048 hidden channels and ordered top-8.
template <bool Shared, int Threads>
__global__ __launch_bounds__(Threads, 4) void sum_return_top8(
    const uint8_t* in, const int* positions, const BF* shared, BF* out, float* dp) {
 const int token = blockIdx.x, lane = threadIdx.x % 32;
 constexpr int stride = 4112;
 const int slot = lane < 8 ? positions[token * 8 + lane] : -1;
 if constexpr (!Shared) {
  if (dp && threadIdx.x < 8)
   dp[token * 8 + lane] = slot < 0 ? 0.f : reinterpret_cast<const float*>(in + int64_t(slot) * stride)[1];
 }
 #pragma unroll
 for (int column = threadIdx.x * 8; column < 2048; column += Threads * 8) {
  float totals[8] = {};
  #pragma unroll
  for (int route = 0; route < 8; ++route) {
   const int source = __shfl_sync(0xffffffffu, slot, route);
   if (source >= 0) {
    const auto* row = in + int64_t(source) * stride + 16 + column * sizeof(BF);
    const uint4 packed = *reinterpret_cast<const uint4*>(row);
    const auto* values = reinterpret_cast<const BF*>(&packed);
    #pragma unroll
    for (int j = 0; j < 8; ++j) totals[j] += float(values[j]);
   }
  }
  const int64_t offset = int64_t(token) * 2048 + column;
  uint4 result;
  auto* values = reinterpret_cast<BF*>(&result);
  if constexpr (Shared) {
   const uint4 extra = *reinterpret_cast<const uint4*>(shared + offset);
   const auto* shared_values = reinterpret_cast<const BF*>(&extra);
   #pragma unroll
   for (int j = 0; j < 8; ++j) values[j] = BF(float(BF(totals[j])) + float(shared_values[j]));
  } else {
   #pragma unroll
   for (int j = 0; j < 8; ++j) values[j] = BF(totals[j]);
  }
  *reinterpret_cast<uint4*>(out + offset) = result;
 }
}

template <bool Shared>
bool launch_combine_top8(const torch::Tensor& input, const torch::Tensor& positions,
    const BF* shared, BF* out, float* dp, int hidden, int per_peer) {
 const char* requested = std::getenv("MEGA_MOE_COMBINE_THREADS");
 if (!requested || hidden != 2048 || input.size(1) != 4112 || positions.size(1) != 8 || per_peer != 0) return false;
 const uint8_t* in = input.data_ptr<uint8_t>();
 const int* pos = positions.data_ptr<int>();
 const auto stream = at::cuda::getCurrentCUDAStream();
 const int tokens = positions.size(0);
 if (std::strcmp(requested, "64") == 0)
  sum_return_top8<Shared, 64><<<tokens, 64, 0, stream>>>(in, pos, shared, out, dp);
 else if (std::strcmp(requested, "128") == 0)
  sum_return_top8<Shared, 128><<<tokens, 128, 0, stream>>>(in, pos, shared, out, dp);
 else if (std::strcmp(requested, "256") == 0)
  sum_return_top8<Shared, 256><<<tokens, 256, 0, stream>>>(in, pos, shared, out, dp);
 else TORCH_CHECK(false, "Expected MEGA_MOE_COMBINE_THREADS=64, 128 or 256");
 return true;
}

__global__ void send_pack_warp(const BF* x,const float* p,const int64_t* ids,const int* pos,uint8_t* out,int routes,int topk,int hidden,int stride,int experts,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=pos[r];if(s<0)return;uint8_t* row=out+(int64_t)s*stride;
 if(lane==0){((int*)row)[0]=ids[r]%experts;((float*)row)[1]=p[r];}
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(row+16+c*2)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
// Reserve a route and copy its token in the same warp, avoiding a global
// position-buffer round trip and the separate planning launch.
__global__ void plan_pack_warp(const BF* x,const float* p,const int64_t* ids,int* pos,int* count,int* ok,uint8_t* out,int routes,int topk,int hidden,int stride,int experts,int peers,int cap,int chunks,bool interleaved){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=routes)return;
 int s=-1,expert=0;
 if(lane==0){
   int64_t e=ids[r];
   if(e<0 || e>=(int64_t)experts*peers)atomicExch(ok,0);
   else {expert=e%experts;int peer=e/experts,slot=atomicAdd(count+peer,1),cc=cap/chunks;
     if(slot<cap)s=(interleaved?slot%chunks:slot/cc)*(peers*cc)+peer*cc+(interleaved?slot/chunks:slot%cc);
     else atomicExch(ok,0);
   }
   pos[r]=s;
 }
 s=__shfl_sync(0xffffffffu,s,0);if(s<0)return;
 uint8_t* row=out+(int64_t)s*stride;
 if(lane==0){((int*)row)[0]=expert;((float*)row)[1]=p[r];}
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(row+16+c*2)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
__global__ void recv_pack_warp(const uint8_t* in,int* mapping,const int* rows,BF* x,float* p,int hidden,int stride,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;const uint8_t* row=in+(int64_t)r*stride;int local=mapping[r];if(local<0)return;int dst=rows[*(const int*)row]+local;
 if(lane==0)p[dst]=((const float*)row)[1];
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(x+(int64_t)dst*hidden+c)=*reinterpret_cast<const uint4*>(row+16+c*2);
 // All threads need the original local index until they finish calculating dst.
 __syncwarp();if(lane==0)mapping[r]=dst;
}
__global__ void return_pack_warp(const BF* x,const float* p,const int* mapping,uint8_t* out,int hidden,int stride,int capacity_rows,bool registered_output){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=mapping[r];uint8_t* row=out+(int64_t)r*stride;
 if(lane==0){((int*)row)[0]=s>=0?0:-1;((float*)row)[1]=s>=0?p[s]:0.f;}
 if(registered_output&&s<0)return;
 for(int c=lane*8;c<hidden;c+=256){uint4 v={0,0,0,0};if(s>=0)v=*reinterpret_cast<const uint4*>(x+(int64_t)s*hidden+c);*reinterpret_cast<uint4*>(row+16+c*2)=v;}
}
__global__ void mapped_gather_warp(const BF* x,const int* map,BF* out,int hidden,int topk,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=map[r];if(s<0)return;
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
__global__ void recv_gradient_warp(const BF* input,const int* map,BF* out,int hidden,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=map[r];if(s<0)return;
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(input+(int64_t)r*hidden+c);
}
void tensor(torch::Tensor x,torch::ScalarType dtype){TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==dtype,"Invalid CUDA contiguous tensor dtype");}
std::vector<torch::Tensor> pack(torch::Tensor x,torch::Tensor ids,torch::Tensor p,int64_t experts,int64_t peers,int64_t cap,int64_t chunks,bool histogram,bool interleaved){
 tensor(x,torch::kBFloat16);tensor(ids,torch::kInt64);tensor(p,torch::kFloat32);TORCH_CHECK(x.dim()==2 && ids.dim()==2 && ids.size(0)==x.size(0) && ids.numel()==p.numel() && x.size(1)%8==0 && experts>0 && peers>0 && cap>0 && chunks>0 && cap%chunks==0 && ids.device()==x.device() && p.device()==x.device(),"Invalid fixed routing shape");
 c10::cuda::CUDAGuard guard(x.device());auto iopt=x.options().dtype(torch::kInt32);auto pos=torch::empty(ids.sizes(),iopt),counts=torch::zeros({peers},iopt),ok=torch::ones({},iopt);int stride=x.size(1)*2+16;
 auto output=torch::empty({peers*cap,stride},x.options().dtype(torch::kUInt8));auto stream=at::cuda::getCurrentCUDAStream();
 init_header<<<(peers*cap+255)/256,256,0,stream>>>(output.data_ptr<uint8_t>(),peers*cap,stride);
 if(ids.numel()){
 const char* fused=std::getenv("MEGA_MOE_FUSED_ROUTING");
 if(fused && fused[0]=='1')plan_pack_warp<<<(ids.numel()+3)/4,128,0,stream>>>(x.data_ptr<BF>(),p.data_ptr<float>(),ids.data_ptr<int64_t>(),pos.data_ptr<int>(),counts.data_ptr<int>(),ok.data_ptr<int>(),output.data_ptr<uint8_t>(),ids.numel(),ids.size(1),x.size(1),stride,experts,peers,cap,chunks,interleaved);
 else {
 if(histogram && peers<=1024)send_plan_block<<<(ids.numel()+255)/256,256,peers*2*sizeof(int),stream>>>(ids.data_ptr<int64_t>(),pos.data_ptr<int>(),counts.data_ptr<int>(),ok.data_ptr<int>(),ids.numel(),experts,peers,cap,chunks,interleaved);
 else send_plan<<<(ids.numel()+255)/256,256,0,stream>>>(ids.data_ptr<int64_t>(),pos.data_ptr<int>(),counts.data_ptr<int>(),ok.data_ptr<int>(),ids.numel(),experts,peers,cap,chunks,interleaved);
 send_pack_warp<<<(ids.numel()+3)/4,128,0,stream>>>(x.data_ptr<BF>(),p.data_ptr<float>(),ids.data_ptr<int64_t>(),pos.data_ptr<int>(),output.data_ptr<uint8_t>(),ids.numel(),ids.size(1),x.size(1),stride,experts,ids.numel());}}
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {output,pos,ok,counts};
}
std::vector<torch::Tensor> unpack(torch::Tensor input,int64_t hidden,int64_t experts,bool histogram){
 tensor(input,torch::kUInt8);TORCH_CHECK(input.dim()==2 && hidden>0 && hidden%8==0 && input.size(1)==hidden*2+16 && experts>0,"Invalid receive shape");c10::cuda::CUDAGuard guard(input.device());int n=input.size(0);auto io=input.options().dtype(torch::kInt32),bo=input.options().dtype(torch::kBFloat16);
 auto count=torch::zeros({experts},io),map=torch::empty({n},io),rows=torch::empty({experts+1},io),tiles=torch::empty_like(rows),ok=torch::ones({},io);
 auto x=torch::empty({n,hidden},bo),p=torch::zeros({n},input.options().dtype(torch::kFloat32));auto stream=at::cuda::getCurrentCUDAStream();
 if(histogram && experts<=1024)recv_count_block<<<(n+255)/256,256,experts*2*sizeof(int),stream>>>(input.data_ptr<uint8_t>(),count.data_ptr<int>(),map.data_ptr<int>(),n,input.size(1),experts,ok.data_ptr<int>());
 else recv_count<<<(n+255)/256,256,0,stream>>>(input.data_ptr<uint8_t>(),count.data_ptr<int>(),map.data_ptr<int>(),n,input.size(1),experts,ok.data_ptr<int>());
 recv_prefix<<<1,32,0,stream>>>(count.data_ptr<int>(),rows.data_ptr<int>(),tiles.data_ptr<int>(),experts);
 recv_pack_warp<<<(n+3)/4,128,0,stream>>>(input.data_ptr<uint8_t>(),map.data_ptr<int>(),rows.data_ptr<int>(),x.data_ptr<BF>(),p.data_ptr<float>(),hidden,input.size(1),n);C10_CUDA_KERNEL_LAUNCH_CHECK();return {x,p,map,rows,tiles,ok};
}
torch::Tensor backward_pack(torch::Tensor x,torch::Tensor p,torch::Tensor map,
                                   std::optional<torch::Tensor> output){
 tensor(x,torch::kBFloat16);
 tensor(p,torch::kFloat32);
 tensor(map,torch::kInt32);
 TORCH_CHECK(x.dim()==2 && x.size(1)%8==0 && p.numel()==x.size(0) &&
     map.numel()==x.size(0) && p.device()==x.device() && map.device()==x.device(),"Invalid return tensors");
 c10::cuda::CUDAGuard guard(x.device());
 const auto stride=x.size(1)*2+16;
 auto out=output ? *output : torch::empty({map.numel(),stride},x.options().dtype(torch::kUInt8));
 tensor(out,torch::kUInt8);
 TORCH_CHECK(out.dim()==2 && out.size(0)==map.numel() && out.size(1)==stride &&
     out.device()==x.device(),"Invalid registered return buffer");
 if(map.numel())
     return_pack_warp<<<(map.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
         x.data_ptr<BF>(),p.data_ptr<float>(),map.data_ptr<int>(),out.data_ptr<uint8_t>(),
         x.size(1),stride,map.numel(),output.has_value());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}
__global__ void gather_probability_gradients(
    const uint8_t* wire, const int* positions, float* output, int routes, int row_stride) {
 const int route = blockIdx.x * blockDim.x + threadIdx.x;
 if (route >= routes) return;
 const int slot = positions[route];
 output[route] = slot < 0 ? 0.f :
     reinterpret_cast<const float*>(wire + int64_t(slot) * row_stride)[row_stride == 4 ? 0 : 1];
}

torch::Tensor probability_gradients(torch::Tensor input, torch::Tensor pos) {
 tensor(input, torch::kUInt8);
 tensor(pos, torch::kInt32);
 TORCH_CHECK(pos.dim() == 2 && input.dim() == 2 && (input.size(1) == 4 || (input.size(1) >= 16 && input.size(1) % 16 == 0)) &&
             input.device() == pos.device(), "Invalid probability-gradient inputs");
 c10::cuda::CUDAGuard guard(input.device());
 auto out = torch::empty(pos.sizes(), input.options().dtype(torch::kFloat32));
 constexpr int threads = 256;
 const int routes = pos.numel();
 if (routes)
  gather_probability_gradients<<<(routes + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<uint8_t>(), pos.data_ptr<int>(), out.data_ptr<float>(), routes, input.size(1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}

std::vector<torch::Tensor> sum(torch::Tensor input, torch::Tensor pos, int64_t hidden,
    int64_t per_peer, int64_t peers, bool with_probability) {
 tensor(input, torch::kUInt8);
 tensor(pos, torch::kInt32);
 TORCH_CHECK(pos.dim() == 2 && input.dim() == 2 && hidden % 8 == 0 &&
             (input.size(1) == hidden * 2 + 16 || (!with_probability && input.size(1) == hidden * 2)) &&
             pos.device() == input.device() &&
             (per_peer == 0 || (per_peer > 0 && peers > 0 && 2 * per_peer * peers == input.size(0))),
             "Invalid sum tensors");
 c10::cuda::CUDAGuard guard(input.device());
 auto out = torch::empty({pos.size(0), hidden}, input.options().dtype(torch::kBFloat16));
 auto dp = with_probability ? torch::empty(pos.sizes(), input.options().dtype(torch::kFloat32)) : torch::Tensor();
 float* probability = with_probability ? dp.data_ptr<float>() : nullptr;
 if (pos.size(0) && !launch_combine_top8<false>(
       input, pos, nullptr, out.data_ptr<BF>(), probability, hidden, per_peer)) {
  sum_return<<<pos.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<uint8_t>(), pos.data_ptr<int>(), out.data_ptr<BF>(), probability,
      pos.size(0), pos.size(1), hidden, input.size(1), per_peer, peers);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return {out, dp};
}
torch::Tensor sum_with_shared(torch::Tensor input,torch::Tensor pos,torch::Tensor shared){
 tensor(input,torch::kUInt8);tensor(pos,torch::kInt32);tensor(shared,torch::kBFloat16);
 TORCH_CHECK(pos.dim()==2 && input.dim()==2 && shared.dim()==2 &&
   shared.size(0)==pos.size(0) && shared.size(1)>0 && shared.size(1)%8==0 &&
   (input.size(1)==shared.size(1)*2+16 || input.size(1)==shared.size(1)*2) && pos.device()==input.device() &&
   shared.device()==input.device(),"Invalid shared combine tensors");
 c10::cuda::CUDAGuard guard(input.device());
 auto out=torch::empty_like(shared);
 if(pos.size(0) && !launch_combine_top8<true>(
     input,pos,shared.data_ptr<BF>(),out.data_ptr<BF>(),nullptr,shared.size(1),0))sum_return_shared<<<pos.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>(
   input.data_ptr<uint8_t>(),pos.data_ptr<int>(),shared.data_ptr<BF>(),out.data_ptr<BF>(),
   pos.size(1),shared.size(1),input.size(1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}
template <typename Router>
__global__ void sum_return_input_gradients(const uint8_t* wire, const int* pos, const BF* shared,
    const Router* router, BF* out, int topk, int hidden, int stride) {
 const int token = blockIdx.x;
 for (int column = threadIdx.x * 8; column < hidden; column += blockDim.x * 8) {
  const int64_t offset = int64_t(token) * hidden + column;
  uint4 routed = sum_routed_column(wire, pos + token * topk, topk, stride, column, 0, 0, stride-hidden*2);
  const uint4 extra = *reinterpret_cast<const uint4*>(shared + offset);
  auto* values = reinterpret_cast<BF*>(&routed);
  const auto* shared_values = reinterpret_cast<const BF*>(&extra);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
   const BF partial = BF(float(shared_values[i]) + float(values[i]));
   values[i] = BF(float(partial) + float(BF(float(router[offset + i]))));
  }
  *reinterpret_cast<uint4*>(out + offset) = routed;
 }
}

template <int Threads, int Header, bool PairIO = false, bool DirectSelf = false, typename Router>
__global__ __launch_bounds__(Threads, 4) void sum_return_input_top8(
    const uint8_t* wire, const int* positions, const BF* shared, const Router* router, BF* output,
    const uint8_t* self_wire = nullptr, int self_start = 0, int peer_rows = 0, int chunk_rows = 0) {
 const int token = blockIdx.x, lane = threadIdx.x % 32;
 const int slot = lane < 8 ? positions[token * 8 + lane] : -1;
 #pragma unroll
 for (int column = threadIdx.x * 8; column < 2048; column += Threads * 8) {
  float totals[8] = {};
  #pragma unroll
  for (int route = 0; route < 8; ++route) {
   const int source = __shfl_sync(0xffffffffu, slot, route);
   if (source >= 0) {
    const uint8_t* packets = wire;
    if constexpr (DirectSelf) {
     const unsigned relative = source - self_start;
     if (relative < unsigned(peer_rows) || relative - unsigned(chunk_rows) < unsigned(peer_rows))
      packets = self_wire;
    }
    const auto* row = packets + int64_t(source) * (4096 + Header) + Header + column * sizeof(BF);
    if constexpr (PairIO) {
     // PR128 loads each packed BF16 vector through L2 and expands BF16 pairs.
     const float4 packed = __ldcg(reinterpret_cast<const float4*>(row));
     const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
     #pragma unroll
     for (int i = 0; i < 4; ++i) {
      const float2 value = __bfloat1622float2(pairs[i]);
      totals[2 * i] += value.x;
      totals[2 * i + 1] += value.y;
     }
    } else {
     const uint4 packed = *reinterpret_cast<const uint4*>(row);
     const auto* values = reinterpret_cast<const BF*>(&packed);
     #pragma unroll
     for (int i = 0; i < 8; ++i) totals[i] += float(values[i]);
    }
   }
  }
  const int64_t offset = int64_t(token) * 2048 + column;
  const uint4 shared_pack = *reinterpret_cast<const uint4*>(shared + offset);
  const auto* shared_values = reinterpret_cast<const BF*>(&shared_pack);
  uint4 result;
  auto* values = reinterpret_cast<BF*>(&result);
  if constexpr (std::is_same<Router, float>::value) {
   const auto* router_vectors = reinterpret_cast<const float4*>(router + offset);
   const float4 lo = router_vectors[0], hi = router_vectors[1];
   const float router_values[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
   #pragma unroll
   for (int i = 0; i < 8; ++i) {
    const BF partial = BF(float(shared_values[i]) + float(BF(totals[i])));
    values[i] = BF(float(partial) + float(BF(router_values[i])));
   }
  } else if constexpr (PairIO) {
   const uint4 router_pack = *reinterpret_cast<const uint4*>(router + offset);
   const auto* shared_values = reinterpret_cast<const __nv_bfloat162*>(&shared_pack);
   const auto* router_values = reinterpret_cast<const __nv_bfloat162*>(&router_pack);
   auto* pairs = reinterpret_cast<__nv_bfloat162*>(&result);
   #pragma unroll
   for (int i = 0; i < 4; ++i) {
    const float2 routed = __bfloat1622float2(__floats2bfloat162_rn(totals[2 * i], totals[2 * i + 1]));
    const float2 extra = __bfloat1622float2(shared_values[i]);
    const float2 partial = __bfloat1622float2(__floats2bfloat162_rn(extra.x + routed.x, extra.y + routed.y));
    const float2 router_pair = __bfloat1622float2(router_values[i]);
    pairs[i] = __floats2bfloat162_rn(partial.x + router_pair.x, partial.y + router_pair.y);
   }
  } else {
   const uint4 router_pack = *reinterpret_cast<const uint4*>(router + offset);
   const auto* router_values = reinterpret_cast<const BF*>(&router_pack);
   #pragma unroll
   for (int i = 0; i < 8; ++i) {
    const BF partial = BF(float(shared_values[i]) + float(BF(totals[i])));
    values[i] = BF(float(partial) + float(router_values[i]));
   }
  }
  *reinterpret_cast<uint4*>(output + offset) = result;
 }
}

torch::Tensor sum_with_input_gradients(torch::Tensor wire, torch::Tensor pos,
    torch::Tensor shared, torch::Tensor router, std::optional<torch::Tensor> self_wire, int rank, int peers) {
 tensor(wire, torch::kUInt8);
 tensor(pos, torch::kInt32);
 tensor(shared, torch::kBFloat16);
 const bool fp32 = router.scalar_type() == torch::kFloat32;
 tensor(router, fp32 ? torch::kFloat32 : torch::kBFloat16);
 TORCH_CHECK(pos.dim() == 2 && shared.dim() == 2 && shared.size(0) == pos.size(0) &&
             shared.size(1) > 0 && shared.size(1) % 8 == 0 &&
             router.sizes() == shared.sizes() && wire.dim() == 2 &&
             (wire.size(1) == shared.size(1) * 2 + 16 || wire.size(1) == shared.size(1) * 2) &&
             shared.device() == wire.device() && router.device() == wire.device() &&
             pos.device() == wire.device(), "Invalid fused return and input gradients");
 if (self_wire) {
  tensor(*self_wire, torch::kUInt8);
  TORCH_CHECK(self_wire->device() == wire.device() && self_wire->sizes() == wire.sizes() &&
              wire.size(1) == 4096 && pos.size(1) == 8 && peers > 1 && rank >= 0 &&
              rank < peers && wire.size(0) % (2 * peers) == 0,
              "Invalid local dX return alias");
 }

 c10::cuda::CUDAGuard guard(wire.device());
 auto result = torch::empty_like(shared);
 const auto launch = [&](const auto* router_values) {
  sum_return_input_gradients<<<pos.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      wire.data_ptr<uint8_t>(), pos.data_ptr<int>(), shared.data_ptr<BF>(),
      router_values, result.data_ptr<BF>(), pos.size(1), shared.size(1), wire.size(1));
 };
 if (pos.size(0)) {
  const char* requested = std::getenv("MEGA_MOE_FUSED_INPUT_THREADS");
  const void* router_address = fp32 ? static_cast<const void*>(router.data_ptr<float>())
                                  : static_cast<const void*>(router.data_ptr<BF>());
  const bool vectorized = requested && pos.size(1) == 8 && shared.size(1) == 2048 &&
      reinterpret_cast<uintptr_t>(router_address) % 16 == 0;
  TORCH_CHECK(!self_wire || vectorized, "Local dX alias requires vectorized return combine");
  if (vectorized) {
   const auto stream = at::cuda::getCurrentCUDAStream();
   const auto* packet = wire.data_ptr<uint8_t>();
   const auto* positions = pos.data_ptr<int>();
   const auto* shared_values = shared.data_ptr<BF>();
   auto* output = result.data_ptr<BF>();
   const auto launch_vector = [&](const auto* router_values, auto packet_header) {
    constexpr int header = decltype(packet_header)::value;
    if (std::strcmp(requested, "64") == 0)
     sum_return_input_top8<64, header><<<pos.size(0), 64, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else if (std::strcmp(requested, "128") == 0)
     sum_return_input_top8<128, header><<<pos.size(0), 128, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else if (std::strcmp(requested, "256") == 0)
     sum_return_input_top8<256, header><<<pos.size(0), 256, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else TORCH_CHECK(false, "Expected MEGA_MOE_FUSED_INPUT_THREADS=64, 128 or 256");
   };
   const auto dispatch = [&](const auto* router_values) {
    if (wire.size(1) == 4096) launch_vector(router_values, std::integral_constant<int, 0>{});
    else launch_vector(router_values, std::integral_constant<int, 16>{});
   };
   const char* pr128_io = std::getenv("MEGA_MOE_DENSE_DX_PR128_IO");
   if (self_wire) {
    const int chunk_rows = wire.size(0) / 2, peer_rows = chunk_rows / peers;
    const auto* local = self_wire->data_ptr<uint8_t>();
    const auto launch_local = [&](const auto* router_values, auto paired) {
     constexpr bool pair_io = decltype(paired)::value;
     sum_return_input_top8<128, 0, pair_io, true><<<pos.size(0), 128, 0, stream>>>(
         packet, positions, shared_values, router_values, output, local, rank * peer_rows, peer_rows, chunk_rows);
    };
    if (fp32) launch_local(router.data_ptr<float>(), std::false_type{});
    else if (pr128_io && std::strcmp(pr128_io, "1") == 0) launch_local(router.data_ptr<BF>(), std::true_type{});
    else launch_local(router.data_ptr<BF>(), std::false_type{});
   } else if (!fp32 && wire.size(1) == 4096 && std::strcmp(requested, "128") == 0 &&
              pr128_io && std::strcmp(pr128_io, "1") == 0) {
    sum_return_input_top8<128, 0, true><<<pos.size(0), 128, 0, stream>>>(
        packet, positions, shared_values, router.data_ptr<BF>(), output);
   } else if (fp32) dispatch(router.data_ptr<float>());
   else dispatch(router.data_ptr<BF>());
  } else if (fp32) {
   launch(router.data_ptr<float>());
  } else {
   launch(router.data_ptr<BF>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
 return result;
}

__device__ __forceinline__ bool same_return_group(
    int row, int source, const int* mapping, const int* offsets, int start, int end) {
 return row >= start && row < end && mapping[row] >= 0 && offsets[row] == source;
}

__global__ void prepare_grouped_return_scatter(const int* mapping, const int* offsets, int* inverse,
    int routes, int routes_per_peer, int tokens_per_peer, int packet_stride) {
 int route = blockIdx.x * blockDim.x + threadIdx.x;
 if (route >= routes || mapping[route] < 0) return;
 const int peer = route / routes_per_peer;
 const int start = peer * routes_per_peer;
 const int end = start + routes_per_peer;
 const int source = offsets[route];
 const bool singleton = !same_return_group(route - 1, source, mapping, offsets, start, end) &&
                        !same_return_group(route + 1, source, mapping, offsets, start, end);
 const int slot = singleton ? (source % packet_stride) / 1024 : tokens_per_peer + route - start;
 inverse[mapping[route]] = peer * (tokens_per_peer + routes_per_peer) + slot;
}

torch::Tensor grouped_return_inverse(torch::Tensor mapping, torch::Tensor offsets, int routes_per_peer,
    int tokens_per_peer, int packet_stride) {
 tensor(mapping, torch::kInt32);
 tensor(offsets, torch::kInt32);
 TORCH_CHECK(mapping.dim() == 1 && mapping.sizes() == offsets.sizes() &&
             mapping.device() == offsets.device() && routes_per_peer > 0 && tokens_per_peer > 0 &&
             mapping.numel() % routes_per_peer == 0 && packet_stride > 0,
             "Invalid routed-gradient scatter plan");
 c10::cuda::CUDAGuard guard(mapping.device());
 auto inverse = torch::empty_like(mapping);
 if (mapping.numel()) {
  prepare_grouped_return_scatter<<<(mapping.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      mapping.data_ptr<int>(), offsets.data_ptr<int>(), inverse.data_ptr<int>(), mapping.numel(),
      routes_per_peer, tokens_per_peer, packet_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
 return inverse;
}

// The dispatch plan reserves consecutive routes for each original token on a peer.
template<bool DirectSingleton>
__global__ void aggregate_return_tokens(
    const uint8_t* input, const int* mapping, const int* receive_offsets, uint8_t* output,
    int routes, int routes_per_peer, int tokens_per_peer, int packet_stride) {
 const int lane = threadIdx.x % 32;
 const int route = blockIdx.x * 4 + threadIdx.x / 32;
 if (route >= routes || mapping[route] < 0) return;
 const int peer = route / routes_per_peer;
 const int peer_start = peer * routes_per_peer;
 const int source = receive_offsets[route];
 if (route > peer_start && mapping[route - 1] >= 0 && receive_offsets[route - 1] == source) return;
 const int token = (source % packet_stride) / 1024;
 if (token < 0 || token >= tokens_per_peer) return;
 int count = 1;
 const int end = min(peer_start + routes_per_peer, route + 8);
 for (int row = route + 1; row < end && mapping[row] >= 0 && receive_offsets[row] == source; ++row)
  ++count;
 if constexpr (DirectSingleton) if (count == 1) return;
 const int stride = DirectSingleton ? (tokens_per_peer + routes_per_peer) : tokens_per_peer;
 const int destination_slot = peer * stride + token;
 const int source_slot = DirectSingleton ? peer * stride + tokens_per_peer + route - peer_start : route;
 auto* destination = output + int64_t(destination_slot) * 4112 + 16;
 for (int column = lane * 8; column < 2048; column += 256) {
  if (count == 1) {
   const auto* origin = input + int64_t(source_slot) * 4112 + 16 + column * sizeof(BF);
   *reinterpret_cast<uint4*>(destination + column * sizeof(BF)) = *reinterpret_cast<const uint4*>(origin);
  } else {
   float sum[8] = {};
   for (int j = 0; j < count; ++j) {
    const auto* origin = input + int64_t(source_slot + j) * 4112 + 16 + column * sizeof(BF);
    const uint4 packed = *reinterpret_cast<const uint4*>(origin);
    const auto* data = reinterpret_cast<const BF*>(&packed);
    #pragma unroll
    for (int item = 0; item < 8; ++item) sum[item] += float(data[item]);
   }
   uint4 packed;
   auto* data = reinterpret_cast<BF*>(&packed);
   #pragma unroll
   for (int item = 0; item < 8; ++item) data[item] = BF(sum[item]);
   *reinterpret_cast<uint4*>(destination + column * sizeof(BF)) = packed;
  }
 }
}

void aggregate_token_returns(torch::Tensor input, torch::Tensor mapping, torch::Tensor receive_offsets,
    torch::Tensor output, int routes_per_peer, int tokens_per_peer, int packet_stride, bool direct_singleton) {
 tensor(input, torch::kUInt8);
 tensor(output, torch::kUInt8);
 tensor(mapping, torch::kInt32);
 tensor(receive_offsets, torch::kInt32);
 TORCH_CHECK(routes_per_peer > 0 && tokens_per_peer > 0 && packet_stride > 0 &&
             input.dim() == 2 && input.size(1) == 4112 && output.dim() == 2 && output.size(1) == 4112 &&
             mapping.dim() == 1 && receive_offsets.sizes() == mapping.sizes() && mapping.numel() % routes_per_peer == 0 &&
             (direct_singleton ? input.data_ptr() == output.data_ptr() : mapping.numel() == input.size(0)) &&
             output.size(0) == mapping.numel() / routes_per_peer *
                               (direct_singleton ? routes_per_peer + tokens_per_peer : tokens_per_peer) &&
             input.device() == output.device() && mapping.device() == input.device() && receive_offsets.device() == input.device(),
             "Invalid grouped routed-gradient buffers");
 c10::cuda::CUDAGuard guard(input.device());
 if (mapping.numel()) {
  const auto launch = [&](auto direct) {
   aggregate_return_tokens<decltype(direct)::value>
       <<<(mapping.numel() + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
           input.data_ptr<uint8_t>(), mapping.data_ptr<int>(), receive_offsets.data_ptr<int>(),
           output.data_ptr<uint8_t>(), mapping.numel(), routes_per_peer, tokens_per_peer, packet_stride);
  };
  if (direct_singleton) launch(std::true_type{});
  else launch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
}

__global__ void remap_return_leaders(const int* positions, const int* token_offsets, int* grouped,
    int count, int routes_per_peer, int tokens_per_peer, int packet_stride) {
 const int index = blockIdx.x * blockDim.x + threadIdx.x;
 if (index >= count) return;
 const int offset = token_offsets[index], route = positions[index];
 grouped[index] = offset < 0 || route < 0 ? -1 :
                  route / routes_per_peer * tokens_per_peer + (offset % packet_stride) / 1024;
}

torch::Tensor remap_token_return_positions(torch::Tensor positions, torch::Tensor token_offsets,
    int routes_per_peer, int tokens_per_peer, int packet_stride) {
 tensor(positions, torch::kInt32);
 tensor(token_offsets, torch::kInt32);
 TORCH_CHECK(positions.dim() == 2 && positions.size(1) == 8 && positions.sizes() == token_offsets.sizes() &&
             positions.device() == token_offsets.device() && routes_per_peer > 0 && tokens_per_peer > 0 && packet_stride > 0,
             "Invalid original token return positions");
 c10::cuda::CUDAGuard guard(positions.device());
 auto result = torch::empty_like(positions);
 if (positions.numel()) {
  remap_return_leaders<<<(positions.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      positions.data_ptr<int>(), token_offsets.data_ptr<int>(), result.data_ptr<int>(), positions.numel(),
      routes_per_peer, tokens_per_peer, packet_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
 return result;
}

torch::Tensor gather(torch::Tensor dy,torch::Tensor pos,int64_t capacity){
 tensor(dy,torch::kBFloat16);tensor(pos,torch::kInt32);TORCH_CHECK(dy.dim()==2 && pos.dim()==2 && pos.size(0)==dy.size(0) && pos.device()==dy.device() && dy.size(1)%8==0 && capacity>0,"Invalid gather");c10::cuda::CUDAGuard guard(dy.device());auto out=torch::empty({capacity,dy.size(1)},dy.options());if(pos.numel())mapped_gather_warp<<<(pos.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<BF>(),pos.data_ptr<int>(),out.data_ptr<BF>(),dy.size(1),pos.size(1),pos.numel());C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
torch::Tensor compact(torch::Tensor dy,torch::Tensor map){
 tensor(dy,torch::kBFloat16);tensor(map,torch::kInt32);TORCH_CHECK(dy.dim()==2 && map.dim()==1 && map.numel()==dy.size(0) && map.device()==dy.device() && dy.size(1)%8==0,"Invalid gradient compact");c10::cuda::CUDAGuard guard(dy.device());auto out=torch::empty_like(dy);recv_gradient_warp<<<(map.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<BF>(),map.data_ptr<int>(),out.data_ptr<BF>(),dy.size(1),map.numel());C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
#include "compact_token_dispatch.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("pack_compact",&pack_compact,pybind11::arg("x"),pybind11::arg("ids"),pybind11::arg("p"),pybind11::arg("experts"),pybind11::arg("peers"),pybind11::arg("routes_per_peer"),pybind11::arg("tokens_per_peer"),pybind11::arg("output")=std::nullopt,pybind11::arg("save_dy_offsets")=false,pybind11::arg("chunks")=2,pybind11::arg("coalesced_dy")=false,pybind11::arg("live_only")=false,pybind11::arg("plan_only")=false,pybind11::arg("fused_host")=false,pybind11::arg("contiguous")=false,pybind11::arg("block_plan")=false,pybind11::arg("host_counts")=std::nullopt,pybind11::arg("count_stream")=0,pybind11::arg("plan_ready")=0,pybind11::arg("count_ready")=0,pybind11::arg("fp8_lanes")=0,pybind11::arg("panel_scales")=std::nullopt,pybind11::arg("omit_scales")=false);m.def("pack_live_tokens",&pack_live_tokens,pybind11::arg("x"),pybind11::arg("offsets"),pybind11::arg("counts"),pybind11::arg("wire"),pybind11::arg("tokens_per_peer"),pybind11::arg("staged_routes")=std::nullopt,pybind11::arg("fp8_lanes")=0,pybind11::arg("panel_scales")=std::nullopt,pybind11::arg("omit_scales")=false);m.def("unpack_compact",&unpack_compact,pybind11::arg("wire"),pybind11::arg("hidden"),pybind11::arg("experts"),pybind11::arg("routes_per_peer"),pybind11::arg("tokens_per_peer"),pybind11::arg("save_dy_offsets")=false,pybind11::arg("dy_chunk")=-1,pybind11::arg("live_only")=false,pybind11::arg("contiguous")=false,pybind11::arg("fp8")=false,pybind11::arg("wire_fp8")=false,pybind11::arg("dy_peer_stride")=0,pybind11::arg("materialize_bf16")=true,pybind11::arg("wire_scales")=std::nullopt,pybind11::arg("group_source_peer")=false,pybind11::arg("broadcast_scales")=false,pybind11::arg("forward_return")=std::nullopt);m.def("pack_compact_dy",&pack_compact_dy,pybind11::arg("dy"),pybind11::arg("offsets"),pybind11::arg("wire"),pybind11::arg("activation")=std::nullopt,pybind11::arg("converted")=std::nullopt,pybind11::arg("chunk")=-1);m.def("unpack_compact_dy",&unpack_compact_dy);m.def("unpack_compact_dy_fp8",&unpack_compact_dy_impl,pybind11::arg("wire"),pybind11::arg("offsets"),pybind11::arg("mapping"),pybind11::arg("hidden"),pybind11::arg("fp8"),pybind11::arg("wire_fp8")=false,pybind11::arg("materialize_bf16")=true,pybind11::arg("wire_scales")=std::nullopt,pybind11::arg("broadcast_scales")=false);m.def("pack",&pack,pybind11::arg("x"),pybind11::arg("ids"),pybind11::arg("p"),pybind11::arg("experts"),pybind11::arg("peers"),pybind11::arg("cap"),pybind11::arg("chunks")=1,pybind11::arg("histogram")=false,pybind11::arg("interleaved")=false);m.def("unpack",&unpack,pybind11::arg("input"),pybind11::arg("hidden"),pybind11::arg("experts"),pybind11::arg("histogram")=false);m.def("backward_pack",&backward_pack,pybind11::arg("x"),pybind11::arg("p"),pybind11::arg("map"),pybind11::arg("output")=std::nullopt);m.def("sum_with_shared",&sum_with_shared);m.def("sum",&sum,pybind11::arg("input"),pybind11::arg("pos"),pybind11::arg("hidden"),pybind11::arg("per_peer")=0,pybind11::arg("peers")=0,pybind11::arg("with_probability")=true);m.def("probability_gradients",&probability_gradients);m.def("sum_with_input_gradients",&sum_with_input_gradients, pybind11::arg("wire"), pybind11::arg("positions"),
      pybind11::arg("shared"), pybind11::arg("router"), pybind11::arg("self_wire") = std::nullopt,
      pybind11::arg("rank") = 0, pybind11::arg("peers") = 0);m.def("aggregate_token_returns", &aggregate_token_returns,
      pybind11::arg("input"), pybind11::arg("mapping"), pybind11::arg("receive_offsets"), pybind11::arg("output"),
      pybind11::arg("routes_per_peer"), pybind11::arg("tokens_per_peer"), pybind11::arg("packet_stride"),
      pybind11::arg("direct_singleton") = false);
m.def("grouped_return_inverse", &grouped_return_inverse);
m.def("remap_token_return_positions", &remap_token_return_positions);
m.def("gather",&gather);m.def("compact",&compact);}
