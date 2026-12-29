"""Experimental pinned-DeepGEMM scatter output; not enabled in training."""
from functools import lru_cache
from pathlib import Path
import hashlib,os,fcntl
import torch
from .scatter_codegen import render,BASE_SHA
from collections import Counter
INFO={}
CALLS=Counter()

@lru_cache(None)
def extension():
    import deep_gemm
    from torch.utils.cpp_extension import load
    include=Path(deep_gemm.__file__).parent/'include'
    original=include/'deep_gemm/impls/bf16_grouped_cute_free.cuh'
    generated=render(original.read_text())
    directory=(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "mega_moe_fused_return_generated").resolve()
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/'grouped_scatter.cuh'
    with (directory/'header.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.exists() or target.read_text()!=generated:target.write_text(generated)
    INFO.update(base_header_sha256=BASE_SHA,generated_header_sha256=hashlib.sha256(generated.encode()).hexdigest())
    layout=load(name='mega_moe_fused_return_layout_cuda',sources=[str(Path(__file__).parent/'csrc/fused_return.cu')],
        extra_cuda_cflags=['-O3','-no-simt'],verbose=False)
    return ScatterExtension(layout,target)

class ScatterExtension:
    def __init__(self,layout,header):
        self.prepare=layout.prepare
        self.prepare_cached=layout.prepare_cached
        self.prepare_coalesced=layout.prepare_coalesced
        self.retile=layout.retile
        self.header=header
        self.kernels={}

    def kernel(self,transpose,config=None,dense_payload=False):
        config=tuple(config) if config is not None else ((256,3,1,0,0) if transpose else (128,2,2,0,0))
        if len(config)==5:config=(256,)+config
        if len(config)!=6:raise ValueError('Expected BM, BN, stages, CTAs/CU, overlap, full producer')
        bm,bn,st,ctas,overlap,fullpro=config
        if bm not in (128,256) or bn not in (64,128,256) or st not in (2,3,4) or ctas not in (1,2) or overlap not in (0,1) or fullpro not in (0,1):raise ValueError('Unsupported scatter launch configuration')
        key=(transpose,config,dense_payload)
        if key in self.kernels:return self.kernels[key]
        from deep_gemm.jit import compiler
        k=1024 if transpose else 512
        header_bytes = 0 if dense_payload else 16
        stride_bf16 = 2048 + header_bytes // 2
        code=f'''#define BF16_HGRTC
#include "{self.header}"
// generated sha {INFO['generated_header_sha256']}
using Kernel=moe_gemm::GroupedKernel<{bm},{bn},64,64,64,{st},true,{'true' if overlap else 'false'},1,{'true' if fullpro else 'false'},true,{'true' if transpose else 'false'}>;
extern "C" __global__ __launch_bounds__(Kernel::kThreads,{ctas}) void scatter_kernel(moe_gemm::GroupedParams p){{extern __shared__ char smem[];Kernel::run(p,smem);}}
extern "C" void launch(void* x,void* table,void* rows,void* tiles,void* wire,void* inverse,int g,int sms,void* stream,int& return_code){{
 moe_gemm::GroupedParams p{{(const moe_gemm::bf16*)x,nullptr,(const moe_gemm::bf16*const*)table,(moe_gemm::bf16*)((char*)wire+{header_bytes}),(const int*)rows,(const int*)tiles,g,2048,{k},(const int*)inverse,{stride_bf16},0}};
 static bool configured=false;
 if(!configured){{return_code=hggcFuncSetAttribute(scatter_kernel,hggcFuncAttributeMaxDynamicSharedMemorySize,Kernel::kSmem);if(return_code)return;configured=true;}}
 scatter_kernel<<<sms*{ctas},Kernel::kThreads,Kernel::kSmem,(hggcStream_t)stream>>>(p);
 return_code=hggcGetLastError();
}}
'''
        args=(('x',torch.bfloat16),('table',torch.int64),('rows',torch.int32),('tiles',torch.int32),('wire',torch.uint8),('inverse',torch.int32),('g',int),('sms',int),('stream',torch.cuda.Stream))
        previous=compiler.get_jit_include_dir()
        try:
            compiler.set_jit_include_dir('actlize_v1.0.0')
            kernel=compiler.build(('mega_scatter_dx' if transpose else 'mega_scatter_down')+('_dense' if dense_payload else '')+'_'+'_'.join(map(str,config)),args,code)
        finally:compiler._jit_include_dir=previous
        self.kernels[key]=kernel
        return kernel

    def scatter(self,x,weight,table,rows,tiles,wire,inverse,transpose,sms,config=None,coalesced=False,dense_payload=False):
        tensors=(x,weight,table,rows,tiles,wire,inverse)
        dtypes=(torch.bfloat16,torch.bfloat16,torch.int64,torch.int32,torch.int32,torch.uint8,torch.int32)
        if any(not t.is_cuda or not t.is_contiguous() or t.dtype!=d or t.device!=x.device for t,d in zip(tensors,dtypes)):
            raise ValueError('Invalid scatter tensor dtype, layout or device')
        n,k=2048,1024 if transpose else 512
        shape=(k,n) if transpose else (n,k)
        if dense_payload and (coalesced or not transpose):
            raise ValueError("Headerless BF16 scatter requires split dX")
        wire_width = n * 2 + (0 if dense_payload else 16)
        if x.ndim!=2 or x.shape[1]!=k or tuple(weight.shape)!=shape or tuple(wire.shape)!=(x.shape[0]*(2 if coalesced else 1),wire_width) or inverse.numel()!=x.shape[0] or rows.numel()!=table.numel()+1 or tiles.numel()!=table.numel()+1 or sms<=0:
            raise ValueError('Invalid scatter GEMM dimensions')
        if os.environ.get('HGGC_WARM_UP'):raise RuntimeError('Scatter verification requires actual kernel execution')
        if not x.shape[0]:return
        with torch.cuda.device(x.device):
            actual_tiles=self.retile(rows,int(config[0])) if config is not None and len(config)==6 and int(config[0])!=256 else tiles
            result=self.kernel(transpose,config,dense_payload)(x,table,rows,actual_tiles,wire,inverse,table.numel(),int(sms),torch.cuda.current_stream())
        if result:raise RuntimeError(f'Native scatter launch failed: {result}')


def return_wire(x,weight,table,rows,tiles,probability,mapping,transpose=False,inverse=None,return_inverse=False,output=None):
    """Exact pinned matrix result stored directly in the return wire layout."""
    if os.environ.get('MEGA_MOE_GEMM_PRESET','default')!='default':
        raise ValueError('Scatter epilogue requires qualified default GEMM configuration')
    import deep_gemm as dg
    ext=extension()
    if inverse is None:
        wire,inverse,ok=ext.prepare(mapping,probability,rows,2048,output)
        torch._assert_async(ok.bool(),'Invalid fused return permutation')
    else:
        # This exact map/inverse pair was validated in forward and saved by autograd.
        wire=ext.prepare_cached(mapping,probability,output)
    ext.scatter(x,weight,table,rows,tiles,wire,inverse,transpose,dg.get_num_sms())
    CALLS['dx' if transpose else 'down']+=1
    return (wire,inverse) if return_inverse else wire
