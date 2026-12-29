"""Native PPU FP8 batched GEMM reused from the PR128 training experiments."""
from functools import lru_cache


SOURCE=r'''
#include <deep_gemm/impls/fp8_gemm.cuh>
#include <tools/util/include/cutlass/util/packed_stride.hpp>
using namespace cute;
using TrainingTileShape=Shape<Int<BM>,Int<BN>,_128>;
using ScaleShape=Shape<_1,_128,_128>;
using Scale=decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleShape,false,true>(ScaleShape{}));
using LA=decltype(Scale::deduce_layoutSFA());using LB=decltype(Scale::deduce_layoutSFB());
using FP8=cutlass::float_e4m3_t;
using Mainloop=typename cutlass::gemm::collective::CollectiveBuilder<
 cutlass::arch::PPU0015,cutlass::arch::OpClassTensorOp,
 FP8,cute::tuple<cutlass::layout::RowMajor,LA>,1,
 FP8,cute::tuple<cutlass::layout::ColumnMajor,LB>,1,
 float,TrainingTileShape,Shape<Int<WM>,Int<WN>,_128>,Int<STAGES>,
 cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
using MMA=typename Mainloop::TiledMma;
static constexpr int kThreads=int(size(MMA{}));
using Out=float;
static constexpr int kEpilogueBytes=BM*(BN+8)*sizeof(Out);
static constexpr int kMainloopBytes=sizeof(typename Mainloop::SharedStorage);
static constexpr int kSharedBytes=kMainloopBytes>kEpilogueBytes?kMainloopBytes:kEpilogueBytes;
__global__ __launch_bounds__(kThreads,1) void grouped_fp8_train(
 const FP8* a,const float* sa,const FP8* b,const float* sb,const int64_t* tables,const int* offsets,int m,int n){
 extern __shared__ __align__(128) char smem[];
 int e=blockIdx.z,mi=blockIdx.x,ni=blockIdx.y,t=threadIdx.x;
 const int begin=offsets[e], k=(offsets[e+1]-begin)*128;
 if(k==0)return;
 Out* out=reinterpret_cast<Out*>(tables[e]);
 auto problem=make_shape(m,n,k,1);
 typename Mainloop::Params p{
 a+int64_t(begin)*m*128,cutlass::make_cute_packed_stride(typename Mainloop::StrideA{},make_shape(m,k,1)),
 b+int64_t(begin)*n*128,cutlass::make_cute_packed_stride(typename Mainloop::StrideB{},make_shape(n,k,1)),4,
 sa+int64_t(begin)*m,Scale::tile_atom_to_shape_SFA(problem),
 sb+int64_t(begin)*(n/128),Scale::tile_atom_to_shape_SFB(problem)};
 Mainloop loop;auto inputs=loop.load_init(problem,make_coord(mi,ni,_,0),p);
 auto gA=get<0>(inputs);MMA mma;auto acc=partition_fragment_C(mma,take<0,2>(TrainingTileShape{}));clear(acc);
 auto it=make_coord_iterator(shape<2>(gA));
 loop(p,inputs,acc,it,int(size<2>(gA)),t,smem);
 auto identity=make_identity_tensor(make_shape(m,n));
 auto tile=local_tile(identity,take<0,2>(TrainingTileShape{}),make_coord(mi,ni));
 auto coords=mma.get_thread_slice(t).partition_C(tile);
 // Reuse mainloop storage for vectorized updates of FP32 main gradients.
 __syncthreads();auto* scratch=reinterpret_cast<Out*>(smem);
 CUTLASS_PRAGMA_UNROLL
 for(int i=0;i<size(acc);++i){auto c=coords(i);int r=get<0>(c),col=get<1>(c);
  int rr=r-mi*BM,cc=col-ni*BN;
  if(r<m&&col<n)scratch[rr*(BN+8)+cc]=acc(i);}
 __syncthreads();
 for(int j=t*4;j<BM*BN;j+=kThreads*4){int rr=j/BN,cc=j%BN,r=mi*BM+rr,col=ni*BN+cc;
  if(r<m&&col+3<n){
   const float4 value=*reinterpret_cast<const float4*>(scratch+rr*(BN+8)+cc);
   auto* dst=reinterpret_cast<float4*>(out+int64_t(r)*n+col);
   const float4 prior=*dst;
   *dst=make_float4(prior.x+value.x,prior.y+value.y,prior.z+value.z,prior.w+value.w);
  }
 }
}
extern "C" void launch(void* a,void* sa,void* b,void* sb,void* tables,void* offsets,int e,int m,int n,void* stream,int& return_code){
 constexpr int smem=kSharedBytes;
 static bool configured=false;
 if(!configured){return_code=hggcFuncSetAttribute(grouped_fp8_train,hggcFuncAttributeMaxDynamicSharedMemorySize,smem);if(return_code)return;configured=true;}
 grouped_fp8_train<<<dim3((m+BM-1)/BM,(n+BN-1)/BN,e),kThreads,smem,(hggcStream_t)stream>>>(
 (FP8*)a,(float*)sa,(FP8*)b,(float*)sb,(const int64_t*)tables,(const int*)offsets,m,n);return_code=hggcGetLastError();
}
'''


def _persistent_wgrad_source(source, resident_ctas):
    kernel = "__global__ __launch_bounds__(kThreads,1) void grouped_fp8_train"
    index = """ extern __shared__ __align__(128) char smem[];
 int e=blockIdx.z,mi=blockIdx.x,ni=blockIdx.y,t=threadIdx.x;"""
    source = source.replace(kernel, "__device__ __forceinline__ void train_tile", 1)
    source = source.replace("int m,int n){\n" + index,
                            "int m,int n,int e,int mi,int ni,char* smem){\n int t=threadIdx.x;", 1)
    marker = 'extern "C" void launch('
    launch = r"""
__global__ __launch_bounds__(kThreads,1) void grouped_fp8_train(
 const FP8* a,const float* sa,const FP8* b,const float* sb,const int64_t* tables,const int* offsets,
 int m,int n,int experts){
 extern __shared__ __align__(128) char smem[];
 const int m_tiles=(m+BM-1)/BM,n_tiles=(n+BN-1)/BN;
 const int expert_tiles=m_tiles*n_tiles;
 for(int tile=blockIdx.x;tile<experts*expert_tiles;tile+=gridDim.x){
  const int e=tile/expert_tiles, within=tile%expert_tiles;
  train_tile(a,sa,b,sb,tables,offsets,m,n,e,within%m_tiles,within/m_tiles,smem);
  __syncthreads();
 }
}
"""
    source = source.replace(marker, launch + marker, 1)
    source = source.replace("dim3((m+BM-1)/BM,(n+BN-1)/BN,e)", str(resident_ctas), 1)
    source = source.replace("m,n);return_code", "m,n,e);return_code", 1)
    return source



def _compact_scale_mainloop(header, fused_scales, bf16_scales=False, merge_scale_runs=False):
    """Stage compact scale products for the native FP32 promotion."""
    scale_type = "uint16_t" if bf16_scales else "uint8_t"
    for operand in ("SFA", "SFB"):
        argument = "A" if operand == "SFA" else "B"
        old = f"ElementScale const* ptr_scale_{argument};"
        if header.count(old) != 1:
            raise RuntimeError("Unexpected native scale argument")
        header = header.replace(old, f"{scale_type} const* ptr_scale_{argument};")
        start = header.index(f"    gmem_tiled_copy_{operand}.desc_.template init")
        end = header.index(";", start) + 1
        header = header[:start] + header[end:]
        start = header.index(f"    auto gmem_thr_copy_{operand} =")
        end = header.index(";", header.index(f"partition_D(s{operand})", start)) + 1
        header = header[:start] + header[end:]
        line = f"copy(gmem_tiled_copy_{operand}, t{operand}g{operand}(_,_,_,k_idx), t{operand}s{operand}(_,_,_,k_pipe_write));"
        if header.count(line) != 1:
            raise RuntimeError("Unexpected native scale copy")
        if fused_scales and operand == "SFA":
            header = header.replace(line, "")
            continue
        width = "ScaleMsPerTile" if operand == "SFA" else "ScaleNsPerTile"
        axis = "x" if operand == "SFA" else "y"
        header = header.replace(line, f"""
          static_assert(ScaleKsPerTile == 1, "Expected one scale step per K tile");
          const int lane = thread_idx % 32;
          if (lane < {width}) {{
            const auto& layout = mainloop_params.layout_{operand};
            const int panel = int(blockIdx.{axis}) * {width} + lane;
            const int64_t offset = int64_t(panel) * int(stride<0,1>(layout)) +
                                   int64_t(k_idx) * int(stride<1,1>(layout));
            const uint32_t code = mainloop_params.ptr_scale_{argument}[offset];
            const uint32_t bits = code == 0 ? 0x00400000u :
                code == 255 ? 0x7fc00000u : code << 23;
            s{operand}(lane, 0, k_pipe_write) = __uint_as_float(bits);
          }}""".lstrip())
    if fused_scales:
        header = header.replace("  struct SharedStorage\n  {", "  struct SharedStorage\n  {\n    CUTE_ALIGNAS(128) cute::array<float,128> combined;")
        source = "    auto copy_to_tsm ="
        if header.count(source) != 1:
            raise RuntimeError("Unexpected native scale loader")
        header = header.replace(source, """    static_assert(ScaleMsPerTile == 1 && ScaleNsPerTile == 2);
    float* combined = storage.combined.data();
    const int tile_count = k_tile_count;
    const auto combined_scale = [&](int column_panel, int k_index) {
      const auto& a_layout = mainloop_params.layout_SFA;
      const auto& b_layout = mainloop_params.layout_SFB;
      const int64_t offset_a = int64_t(blockIdx.x) * int(stride<0,1>(a_layout))
                             + int64_t(k_index) * int(stride<1,1>(a_layout));
      const int panel_b = int(blockIdx.y) * ScaleNsPerTile + column_panel;
      const int64_t offset_b = int64_t(panel_b) * int(stride<0,1>(b_layout))
                             + int64_t(k_index) * int(stride<1,1>(b_layout));
      const unsigned a = mainloop_params.ptr_scale_A[offset_a];
      const unsigned b = mainloop_params.ptr_scale_B[offset_b];
      const int sum = int(a) + int(b) - 127;
      if (a > 0 && a < 255 && b > 0 && b < 255 && sum > 0 && sum < 255)
        return __uint_as_float(unsigned(sum) << 23);
      const auto decode = [](unsigned code) {
        return __uint_as_float(code == 0 ? 0x00400000u : code == 255 ? 0x7fc00000u : code << 23);
      };
      return decode(a) * decode(b);
    };
    if (tile_count <= 64) {
      if (thread_idx < 2 * tile_count)
        combined[thread_idx] = combined_scale(thread_idx / tile_count, thread_idx % tile_count);
      __syncthreads();
    }
""" + source, 1)
        if bf16_scales:
            start_product = header.index("      const int sum = int(a) + int(b) - 127;")
            end_product = header.index("    };\n    if (tile_count", start_product)
            header = (header[:start_product] +
                      "      return __uint_as_float(a << 16) * __uint_as_float(b << 16);\n" +
                      header[end_product:])
        start = header.index("            const auto& layout = mainloop_params.layout_SFB;")
        stop = header.index(";", header.index("sSFB(lane, 0, k_pipe_write)", start)) + 1
        header = header[:start] + """            sSFB(lane, 0, k_pipe_write) = tile_count <= 64
                ? combined[lane * tile_count + k_idx] : combined_scale(lane, k_idx);""" + header[stop:]
        for old,new in (
            ("      copy(tCsSFA(_,_,_,make_coord(_0{}, _0{})), tCrSFA);", ""),
            ("        copy(tCsSFA(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFA);", ""),
            ("accumulation.scale_with_scalar(tCrSFB, tCrSFA(_0{}));", "accumulation.scale_with_scalar(tCrSFB, 1.f);"),
        ):
            if header.count(old) != 1:
                raise RuntimeError("Unexpected native scale promotion")
            header = header.replace(old, new)
    if merge_scale_runs:
        old = "      auto preprocess_scale = [&]() {"
        if header.count(old) != 1:
            raise RuntimeError("Unexpected native promotion setup")
        header = header.replace(old, """      int scale_index = 0;
      bool reset = true;
      auto preprocess_scale = [&]() {""", 1)
        old = "        clear(accumulation());"
        if header.count(old) != 1:
            raise RuntimeError("Unexpected native accumulator clear")
        header = header.replace(old, "        if (reset) clear(accumulation());", 1)
        old = "          accumulation.scale_with_scalar(tCrSFB, 1.f);"
        if header.count(old) != 1:
            raise RuntimeError("Unexpected compact scale promotion")
        header = header.replace(old, """          const bool same_next = tile_count <= 64 && scale_index + 1 < tile_count
              && combined[scale_index] == combined[scale_index + 1]
              && combined[tile_count + scale_index] == combined[tile_count + scale_index + 1];
          reset = !same_next;
          if (reset) accumulation.scale_with_scalar(tCrSFB, 1.f);
          ++scale_index;""", 1)
    return header


@lru_cache(None)
def kernel(bm=128,bn=256,wm=32,wn=64,stages=3,vendor_schedule=False,a_scale_rows=1, factor_b_scale=False, ue8m0=False, fused_ue8m0_scales=False, prefetch_main_grad=False, merge_scale_runs=False, bf16_scales=False, resident_ctas=0):
    if resident_ctas and (resident_ctas < 1 or not (fused_ue8m0_scales or bf16_scales)):
        raise ValueError("Persistent gradient blocks require preloaded compact scale products")
    if merge_scale_runs and not (fused_ue8m0_scales or bf16_scales):
        raise ValueError("Merging scale runs requires preloaded compact products")
    if fused_ue8m0_scales and not ue8m0:
        raise ValueError("Fused exponents require UE8M0 inputs")
    if ue8m0 and bf16_scales:
        raise ValueError("Select only one compact scale format")
    if (ue8m0 or bf16_scales) and (a_scale_rows != 128 or (bm, bn) != (128, 256)):
        raise ValueError("Compact wgrad scales require the 128 by 256 tile")
    if factor_b_scale and a_scale_rows != 1:
        raise ValueError('Factoring the input scale requires per-row dZ scales')
    if a_scale_rows not in (1, 128) or bm % a_scale_rows:
        raise ValueError("Invalid FP8 gradient scale granularity")
    if min(bm,bn,wm,wn)<=0 or bm%wm or bn%wn:raise ValueError("Invalid native FP8 tile geometry")
    threads=(bm//wm)*(bn//wn)*32
    if not 128<=threads<=1024:raise ValueError("Qualified native FP8 training tiles require128..1024 threads")
    # Native SDK compilation avoids mixing CUDA compatibility and native FP8
    # headers, and works with wheels that have no Python deep_gemm.jit module.
    import ctypes,hashlib,os,re,subprocess
    if ue8m0 or bf16_scales:
        import torch
    from pathlib import Path
    root=Path(os.environ['MEGA_MOE_FP8_INCLUDE_ROOT']).resolve()
    if not (root/'deep_gemm/impls/fp8_gemm.cuh').is_file():raise ValueError('Invalid native FP8 include root')
    compiler=Path('/usr/local/PPU_SDK/bin/hgcc')
    source='#define USE_HGGC\n#define USE_CLANG\n#define USE_ACWRAPPER\n'+SOURCE
    if resident_ctas:
        source = _persistent_wgrad_source(source, resident_ctas)
    if a_scale_rows == 128:
        source = source.replace("ScaleShape=Shape<_1,", "ScaleShape=Shape<_128,")
        source = source.replace("begin)*m,Scale::tile_atom_to_shape_SFA(",
                                "begin)*(m/128),Scale::tile_atom_to_shape_SFA(")
    if prefetch_main_grad:
        marker = " Out* out=reinterpret_cast<Out*>(tables[e]);"
        source = "#include <hgrt/hggc_extend_device_functions.h>\n" + source
        source = source.replace(marker, marker + """
 constexpr int floats_per_line=32;
 for(int line=t;line<BM*BN/floats_per_line;line+=kThreads){
  const int row=mi*BM+line/(BN/floats_per_line);
  const int col=ni*BN+line%(BN/floats_per_line)*floats_per_line;
  if(row<m&&col<n)__ppu_prefetch_nonebulk_LLC(out+int64_t(row)*n+col);
 }""")
    if ue8m0 or bf16_scales:
        scale_type = "uint16_t" if bf16_scales else "uint8_t"
        source = source.replace("const float* sa", f"const {scale_type}* sa").replace("const float* sb", f"const {scale_type}* sb")
        source = source.replace("(float*)sa", f"({scale_type}*)sa").replace("(float*)sb", f"({scale_type}*)sb")
    for k,v in dict(BM=bm,BN=bn,WM=wm,WN=wn,STAGES=stages).items():
        source=re.sub(r'\b'+k+r'\b',str(v),source)
    llvm = ['-ppu-simt-branch=false', '-ppu-fix-uninit=true']
    if vendor_schedule:
        # Match the SDK22 grouped FP8 math pipeline's compiler scheduling.
        llvm += ['-ppu-patch-fence-ppu=false', '-wno-loop-miss-transform',
                 '-ppu-cg-to-kp1=true', '-ppu-blksync-nb-schedule-boundary=true',
                 '-ppu-adjust-tsm-valu-war=13', '-ppu-reassign-subregs=true',
                 '-ppu-pref-fma-reuse=true', '-ppu-pref-mma-reuse=true']
    if factor_b_scale:
        marker = "   const float4 prior=*dst;"
        assert source.count(marker) == 1
        source = source.replace(marker, marker + """
   const int k_tiles = k / 128;
   const float input_scale = sb[int64_t(begin) * (n / 128) + (col / 128) * k_tiles];""")
        for channel in "xyzw":
            source = source.replace(f"prior.{channel}+value.{channel}",
                                    f"prior.{channel}+value.{channel}*input_scale")
    digest=hashlib.sha256(source.encode())
    scale_headers = {}
    if a_scale_rows == 128 and bm == 128 and bn > 128:
        collective = Path("cutlass/gemm/collective")
        promotion = collective / "ppu_promotion_with_scale_accumulation.hpp"
        mainloop = collective / "ppu_mma_aiu_multistage_with_scale.hpp"
        sdk = root / "actlize_v1.0.0"
        header = (sdk / promotion).read_text()
        marker = "  /// scale (multiply_add) the residue results"
        if header.count(marker) != 1:
            raise RuntimeError("Unexpected SDK scale promotion header")
        header = header.replace(marker, """  template<class EngineScale, class LayoutScale>
  CUTLASS_DEVICE
  void scale_with_scalar(const cute::Tensor<EngineScale, LayoutScale> &scale, ElementAccumulator scalar) {
    static_assert(size(LayoutAccum{}) == size(LayoutScale{}),
                  "Scale and accumulator fragments must cover the same entries.");
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * (scalar * scale(i));
    }
  }

""" + marker)
        scale_headers[promotion] = header
        header = (sdk / mainloop).read_text()
        inplace = """        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
          ElementScale scale_a = tCrSFA(_0{});
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
            filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
          }
        }
"""
        promotion_call = "          accumulation.scale(tCrSFB);"
        if header.count(inplace) != 1 or header.count(promotion_call) != 1:
            raise RuntimeError("Unexpected SDK mainloop scale promotion")
        header = header.replace(inplace, "").replace(
            promotion_call, "          accumulation.scale_with_scalar(tCrSFB, tCrSFA(_0{}));",
        )
        scale_headers[mainloop] = header
        for header in scale_headers.values():
            digest.update(header.encode())
    if factor_b_scale:
        relative = Path("cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp")
        header = (root / "actlize_v1.0.0" / relative).read_text()
        replacements = {
            "          copy(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,k_idx), tSFBsSFB(_,_,_,k_pipe_write));": "",
            "      copy(tCsSFB(_,_,_,make_coord(_0{}, _0{})), tCrSFB);": "",
            "        copy(tCsSFB(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFB);": "",
            "        if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile == 1) {\n          ElementScale scale_b":
                "        if constexpr (false) {\n          ElementScale scale_b",
            "          accumulation.scale(tCrSFA, tCrSFB);": "          accumulation.scale(tCrSFA);",
        }
        for original, replacement in replacements.items():
            if header.count(original) != 1:
                raise RuntimeError(f"Unexpected SDK input-scale load site: {original}")
            header = header.replace(original, replacement)
        scale_headers[relative] = header
        digest.update(header.encode())
    if ue8m0 or bf16_scales:
        scale_headers[mainloop] = _compact_scale_mainloop(
            scale_headers[mainloop], fused_ue8m0_scales or bf16_scales, bf16_scales, merge_scale_runs,
        )
        if resident_ctas:
            header = scale_headers[mainloop]
            header = header.replace("return cute::make_tuple(gA, gB, gSFA, gSFB);",
                                    "return cute::make_tuple(gA, gB, gSFA, gSFB, m_coord, n_coord);", 1)
            header = header.replace("int64_t(blockIdx.x)", "int64_t(get<4>(load_inputs))", 1)
            header = header.replace("int(blockIdx.y) * ScaleNsPerTile + column_panel",
                                    "int(get<5>(load_inputs)) * ScaleNsPerTile + column_panel", 1)
            scale_headers[mainloop] = header
        digest.update(scale_headers[mainloop].encode())
    if vendor_schedule:
        digest.update(' '.join(llvm).encode())
    digest.update(str(root).encode());digest.update(compiler.resolve().stat().st_mtime_ns.to_bytes(8,'little'))
    for header in sorted((root/'deep_gemm').rglob('*.cuh')):digest.update(header.read_bytes())
    cache=Path(os.environ.get('MEGA_MOE_FP8_CACHE',str(Path.home()/'.cache/mega_moe_fp8')))/digest.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True);src=cache/'kernel.cu';lib=cache/'kernel.so'
    if not lib.exists():
        import fcntl
        with (cache/'build.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not lib.exists():
                src.write_text(source)
                command=[str(compiler),str(src),'-o',str(lib.with_suffix('.tmp.so')),'-std=c++17','-shared','-x','hg',
                    '-arch=ppu_15','-O3','-Xcompiler','-fPIC','-ftemplate-depth=8192']
                if scale_headers:
                    overlay = cache / "include"
                    for filename, contents in scale_headers.items():
                        header = overlay / filename
                        header.parent.mkdir(parents=True, exist_ok=True)
                        header.write_text(contents)
                    command.append('-I'+str(overlay))
                command.extend(('-I'+str(root), '-I'+str(root/'actlize_v1.0.0')))
                for flag in llvm:
                    command.extend(('-Xllvm', flag))
                with (cache/'build.log').open('w') as log:
                    result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError('Native FP8 build failed; see '+str(cache/'build.log'))
                lib.with_suffix('.tmp.so').replace(lib)
    handle=ctypes.CDLL(str(lib));fn=handle.launch
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)]
    fn.restype=None
    def invoke(a,sa,b,sb,tables,offsets,e,m,n,stream):
        if ue8m0 and (sa.dtype != torch.uint8 or sb.dtype != torch.uint8):
            raise ValueError("Expected packed UE8M0 bytes for both inputs")
        if bf16_scales and (sa.dtype != torch.bfloat16 or sb.dtype != torch.bfloat16):
            raise ValueError("Expected BF16 scales for both inputs")
        result=ctypes.c_int(0)
        fn(*(v.data_ptr() for v in (a,sa,b,sb,tables,offsets)),e,m,n,stream.cuda_stream,ctypes.byref(result))
        return result.value
    invoke.library=handle
    return invoke
