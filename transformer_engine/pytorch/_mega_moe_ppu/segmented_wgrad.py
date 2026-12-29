"""Experimental segmented-K expert wgrad, preserving native BF16 MMA/FP32 output.

Opt-in only. Reduces all routing chunks before one FP32 main_grad store per tile.
"""
from functools import lru_cache
from collections import Counter
import os
import hashlib
from pathlib import Path

INFO={}
CALLS=Counter()
BASE_SHA='f6ab1561d9a9eace3ed3f90a45d9682220fa83f05271a80e683b1e6c1ec1deeb'
SDK22_ACCUMULATING_SHA = '248eb7f1f6b2fc60ca693271058cb03c36a3c5bdcdd789b980f259da2ae62234'


def continuation_header(header):
    if hashlib.sha256(header.encode()).hexdigest()!=BASE_SHA:
        raise ValueError('Unqualified native wgrad header')
    replacements={
        'namespace moe_gemm {':'namespace moe_gemm_segmented {\nusing WgradPairLaneLayout = ::moe_gemm::WgradPairLaneLayout;\nusing ::moe_gemm::next_streamk_contributor;',
        'static __device__ __forceinline__ void mainloop(WgradParams const& p':'template <bool Continue = false>\n  static __device__ __forceinline__ void mainloop(WgradParams const& p',
        'if (KT <= 0) {':'if (KT <= 0) {\n      if constexpr (Continue) return;',
        'Mma::mma(acc[i][j], a[cur][i], b[cur][j], zero);':'if constexpr (Continue) Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);\n                else Mma::mma(acc[i][j], a[cur][i], b[cur][j], zero);',
    }
    for old,new in replacements.items():
        if header.count(old)!=1:raise ValueError('Native mainloop signature changed: '+old)
        header=header.replace(old,new)
    return header


KERNEL_SOURCE=r'''
using Native=moe_gemm::WgradKernel<256,256,64,3,2,false>;
using Seg=moe_gemm_segmented::WgradKernel<256,256,64,3,2,false>;
struct Inputs { const int64_t* table; void*const* d1; void*const* d2; int chunks,experts; };
__global__ __launch_bounds__(Native::kThreads,1) void native_reference(moe_gemm::WgradParams p){
 extern __shared__ char smem[];Native::run(p,smem);
}
__global__ __launch_bounds__(Seg::kThreads,1) void segmented_pair_kernel(Inputs in){
 extern __shared__ char smem[];
 const int warp=__shfl_sync(0xffffffff,threadIdx.x/32,0),lane=threadIdx.x%32;
 const int wr=warp/Seg::kWarpsN,wc=warp%Seg::kWarpsN;
 const int BM=Seg::kWarpsM*64,BN=Seg::kWarpsN*64;
 const int atiles=(1024/BM)*(2048/BN),btiles=(2048/BM)*(512/BN);
 const int first=in.experts*atiles,total=first+in.experts*btiles;
 for(int task=blockIdx.x;task<total;task+=gridDim.x){
  const bool fc1=task<first;const int t=fc1?task:task-first,tpe=fc1?atiles:btiles;
  const int e=t/tpe,tile=t-e*tpe,mo=fc1?1024:2048,no=fc1?2048:512;
  const int m0=(tile/(no/BN))*BM,n0=(tile%(no/BN))*BN;
  moe_gemm_segmented::WgradParams p{};
  p.G=in.experts;p.Mo=mo;p.No=no;p.Dtab=fc1?in.d1:in.d2;
  float acc[Seg::kMM][Seg::kMN][8];bool any=false;
  for(int c=0;c<in.chunks;++c){
   const int64_t* row=in.table+c*5;
   p.dY=(const moe_gemm_segmented::bf16w*)(fc1?row[0]:row[2]);
   p.X=(const moe_gemm_segmented::bf16w*)(fc1?row[1]:row[3]);p.row_off=(const int*)row[4];
   const int row0=__ldg(p.row_off+e),rows=__ldg(p.row_off+e+1)-row0,kt=(rows+63)/64;
   if(c==0)Seg::mainloop<false>(p,smem,p.dY+(int64_t)row0*mo,p.X+(int64_t)row0*no,rows,m0,n0,0,kt,warp,wr,wc,acc);
   else Seg::mainloop<true>(p,smem,p.dY+(int64_t)row0*mo,p.X+(int64_t)row0*no,rows,m0,n0,0,kt,warp,wr,wc,acc);
   any|=kt>0;
  }
  if(any)Seg::store_staged(p,smem,e,m0,n0,warp,wr,wc,lane,acc);
 }
}
'''


def kernel_source(block_m=256,block_n=256):
    if (block_m,block_n) not in ((256,256),(128,256),(256,128)):
        raise ValueError('Unsupported segmented wgrad tile')
    return KERNEL_SOURCE.replace('using Seg=moe_gemm_segmented::WgradKernel<256,256,64,3,2,false>;',
        f'using Seg=moe_gemm_segmented::WgradKernel<{block_m},{block_n},64,3,2,false>;')



def qualified_kernel_source(header, block_m, block_n):
    source = kernel_source(block_m, block_n)
    digest = hashlib.sha256(header.encode()).hexdigest()
    if digest != SDK22_ACCUMULATING_SHA:
        return continuation_header(header) + source
    # SDK2.2 natively accumulates each K segment into a caller-owned fragment.
    source = source.replace("moe_gemm_segmented::", "moe_gemm::")
    source = source.replace("float acc[Seg::kMM][Seg::kMN][8];", "float acc[Seg::kMM][Seg::kMN][8] = {};")
    source = source.replace("if(c==0)Seg::mainloop<false>", "Seg::mainloop")
    source = "\n".join(line for line in source.splitlines() if "else Seg::mainloop<true>" not in line)
    return source


@lru_cache(None)
def kernel(block_m=256,block_n=256,inline_chunks=0,fc2_only=False):
    import torch
    import deep_gemm
    from deep_gemm.jit import compiler
    header=Path(deep_gemm.__file__).parent/'include/deep_gemm/impls/bf16_grouped_wgrad.cuh'
    source='#define BF16_HGRTC\n#include <deep_gemm/impls/bf16_grouped_wgrad.cuh>\n'+qualified_kernel_source(header.read_text(),block_m,block_n)+r'''
extern "C" void launch(void* table,void* d1,void* d2,int chunks,int experts,int grid,void* stream,int& return_code){
 static bool configured=false;
 if(!configured){return_code=hggcFuncSetAttribute(segmented_pair_kernel,hggcFuncAttributeMaxDynamicSharedMemorySize,Seg::kSmem);if(return_code)return;configured=true;}
 Inputs in{(const int64_t*)table,(void*const*)d1,(void*const*)d2,chunks,experts};
 segmented_pair_kernel<<<grid,Seg::kThreads,Seg::kSmem,(hggcStream_t)stream>>>(in);
 return_code=hggcGetLastError();
}
'''
    args=(('table',torch.int64),('d1',torch.int64),('d2',torch.int64),('chunks',int),('experts',int),('grid',int),('stream',torch.cuda.Stream))
    if fc2_only:
        source = source.replace("const int first=in.experts*atiles,total=first+in.experts*btiles;",
                                "const int first=0,total=in.experts*btiles;")

    if inline_chunks:
        # Kernel arguments already preserve the live tensor addresses under
        # replay. Avoid a separate pageable host-to-device pointer upload.
        names = tuple(f"operand_{i}" for i in range(inline_chunks * 5))
        source = source.replace("const int64_t* table;", f"int64_t table[{len(names)}];")
        source = source.replace("launch(void* table,", "launch(" + ", ".join(f"void* {arg}" for arg in names) + ",")
        values = ", ".join(f"reinterpret_cast<int64_t>({name})" for name in names)
        source = source.replace("(const int64_t*)table,", "{" + values + "},")
        source = source.replace("c<in.chunks", f"c<{inline_chunks}")
        types = (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32)
        args = tuple((name, types[i % 5]) for i, name in enumerate(names)) + args[1:]
    INFO.update(base_header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),generated_source_sha256=hashlib.sha256(source.encode()).hexdigest(),block_m=block_m,block_n=block_n,accumulate='FP32 across segments')
    previous=compiler.get_jit_include_dir()
    try:
        compiler.set_jit_include_dir('actlize_v1.0.0')
        suffix = str(inline_chunks) if inline_chunks else ""
        return compiler.build("mega_segmented_fp32_wgrad" + suffix + ("_fc2" if fc2_only else ""), args, source)
    finally:compiler._jit_include_dir=previous


def accumulate(segments,d1,d2,grid=None,fc2_only=False):
    import torch
    import deep_gemm as dg
    if not 1<=len(segments)<=4:raise ValueError('Require 1..4 segments')
    device=d1.device
    for dz,x,gy,h,rows in segments:
        operands = (gy, h) if fc2_only else (dz, x, gy, h)
        expected_widths = [2048, 512] if fc2_only else [1024, 2048, 2048, 512]
        if any(a.device!=device or not a.is_contiguous() or a.dtype!=torch.bfloat16 or a.ndim!=2 for a in operands):
            raise ValueError('Expected contiguous BF16 segments on one device')
        if [a.shape[1] for a in operands] != expected_widths or len({a.shape[0] for a in operands})!=1:
            raise ValueError('Expected Qwen expert shapes')
        if rows.dtype!=torch.int32 or rows.device!=device or not rows.is_contiguous() or rows.ndim!=1 or rows.numel()!=d1.numel()+1:
            raise ValueError('Invalid row offsets')
    if d1.ndim!=1 or d2.ndim!=1 or d1.numel()<1 or device.type!='cuda' or d1.dtype!=torch.int64 or d2.dtype!=torch.int64 or d2.device!=device or d1.numel()!=d2.numel() or not d1.is_contiguous() or not d2.is_contiguous():
        raise ValueError('Invalid FP32 gradient-pointer tables')
    block_m,block_n=map(int,os.environ.get('MEGA_MOE_SEGMENTED_WGRAD_TILE','256x256').split('x'))
    kernel_source(block_m,block_n)
    grid=int(os.environ.get('MEGA_MOE_SEGMENTED_WGRAD_GRID','0')) if grid is None else grid
    if grid<0:raise ValueError('Grid must be nonnegative')
    grid=grid or dg.get_num_sms()
    inline = os.environ.get("MEGA_MOE_INLINE_WGRAD_TABLE") == "1"
    if inline:
        inputs = tuple(tensor for segment in segments for tensor in segment)
    else:
        inputs = (torch.tensor([[a.data_ptr() for a in s] for s in segments], dtype=torch.int64)
                  .to(device, non_blocking=True),)
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        result = kernel(block_m, block_n, len(segments) if inline else 0, fc2_only)(
            *inputs, d1, d2, len(segments), d1.numel(), grid, torch.cuda.current_stream(),
        )
    if result:raise RuntimeError('Segmented wgrad launch failed: '+str(result))
    CALLS['segmented']+=1
    INFO.update(chunks=len(segments),grid=grid)
