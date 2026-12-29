"""Scatter terminal blockscale FP8 GEMMs into the existing PCCL return wire."""

import fcntl
import hashlib
from torch.utils.cpp_extension import get_default_build_root
from functools import lru_cache
from pathlib import Path

import torch


SCATTER = """
      // Preserve the stock FP8 epilogue's pairs of adjacent accumulator
      // values. Redirect only the output row so prefetched tiles stay live.
      using Fragment = typename CollectiveEpilogue::FragmentAccumulator;
      using Vector = typename CollectiveEpilogue::VectorType;
      using CopyAtom = typename CollectiveEpilogue::CopyAtomR2G;
      typename CollectiveEpilogue::ThreadEpilogueOp convert(params.epilogue.thread);
      auto coords = tiled_mma.get_thread_slice(thread_idx).partition_C(
          local_tile(make_identity_tensor(make_shape(M, N)), take<0,2>(TileShape{}),
                     make_coord(get<0>(blk_coord_mnkl), get<1>(blk_coord_mnkl))));
      const int sorted_start = deep_scheduler.curr_offset_m();
      CUTLASS_PRAGMA_UNROLL
      for (int warp_m = 0; warp_m < size<1>(coords); ++warp_m) {
        CUTLASS_PRAGMA_UNROLL
        for (int mma_m = 0; mma_m < size<1>(shape<0>(coords)); ++mma_m) {
          const int row = get<0>(coords(make_coord(Int<0>{}, mma_m, Int<0>{}),
                                        warp_m, Int<0>{}));
          if (row < M) {
            const int wire_row = params.signal[sorted_start + row];
            if (wire_row >= 0) {
              auto* output = params.epilogue.ptr_D + int64_t(wire_row) * (N + 8);
              CUTLASS_PRAGMA_UNROLL
              for (int warp_n = 0; warp_n < size<2>(coords); ++warp_n) {
                CUTLASS_PRAGMA_UNROLL
                for (int mma_n = 0; mma_n < size<2>(shape<0>(coords)); ++mma_n) {
                  const int col = get<1>(coords(make_coord(Int<0>{}, mma_m, mma_n), warp_m, warp_n));
                  if (CollectiveEpilogue::kIsAlignedN || col + 1 < N) {
                    const auto& values = *reinterpret_cast<const Fragment*>(
                        accumulators(make_coord(_, mma_m, mma_n), warp_m, warp_n).data());
                    auto converted = convert(values);
                    auto source = make_tensor(reinterpret_cast<Vector*>(converted.data()), make_shape(1));
                    auto dest = make_tensor(reinterpret_cast<Vector*>(output + col), make_shape(1));
                    copy(CopyAtom{}, source, dest);
                  }
                }
              }
            }
          }
        }
      }
"""


@lru_cache(None)
def scatter_header(dense_payload=False):

    original = Path(__file__).parent / "csrc/include/deep_gemm/impls/fp8_gemm.cuh"
    contents = original.read_text()
    marker = "// update params.epilogue for ptrC and ptrD"
    pieces = contents.split(marker)
    if len(pieces) != 3:
        raise ValueError("Expected both DeepGEMM FP8 mainloop variants")
    epilogue = SCATTER.replace("(N + 8)", "N") if dense_payload else SCATTER
    for i in (1, 2):
        end = pieces[i].index("(char*)&shared_storage.tensors.epilogue")
        end = pieces[i].index(");", end) + 2
        pieces[i] = epilogue + pieces[i][end:]
    generated = "".join(pieces)
    directory = (Path(get_default_build_root()) / "mega_moe_fp8_scatter").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("fp8_scatter_dense_payload.cuh" if dense_payload else "fp8_scatter.cuh")
    with (directory / "header.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists() or target.read_text() != generated:
            target.write_text(generated)
    return target, hashlib.sha256(generated.encode()).hexdigest()


@lru_cache(None)
def kernel(n, k, experts, config, dense_payload=False):
    from . import grouped_gemm as compiler

    _, bm, bn, bk, wm, wn, stages, smem = config
    header, digest = scatter_header(dense_payload)
    header_bytes = 0 if dense_payload else 16
    source = f"""
#include "{header}"
// Generated header sha256 {digest}
using Gemm=deep_gemm::Fp8Gemm<{n},{k},{bm},{bn},{bk},{wm},{wn},{smem[2]},{smem[1]},
                            {experts},{stages},GemmType::GroupedNoPad>;
extern "C" void launch(void* a,void* sa,void* b,void* sb,void* wire,void* inverse,
    void* counts,void* tiles,int m,int sms,void* stream,int& return_code){{
 Gemm::run(reinterpret_cast<__ppu_bfloat16*>(static_cast<char*>(wire)+{header_bytes}),
           static_cast<__hg_fp8_e4m3*>(a),static_cast<__hg_fp8_e4m3*>(b),
           static_cast<float*>(sa),static_cast<float*>(sb),static_cast<int*>(counts),
           static_cast<int*>(tiles),m,m/{experts},static_cast<hggcStream_t>(stream),
           sms,{smem[0]},static_cast<int*>(inverse));
 return_code=hggcGetLastError();
}}
"""
    args = (
        ("a", torch.float8_e4m3fn), ("sa", torch.float32),
        ("b", torch.float8_e4m3fn), ("sb", torch.float32),
        ("wire", torch.uint8), ("inverse", torch.int32),
        ("counts", torch.int32), ("tiles", torch.int32),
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
        sms, bm, *_ = config
        if grid is not None:
            if not 0 < grid <= 4 * get_num_sms():
                raise ValueError("FP8 scatter launch count is outside the supported tuning range")
            sms = grid
        if not 0 <= reserve_sms < sms:
            raise ValueError(f"Invalid FP8 scatter SM reservation of {reserve_sms} for {sms} SMs")
        sms -= reserve_sms
        block_info = torch.empty((experts + ceil_div(m + 1 - experts, bm)) * 4,
                                 dtype=torch.int32, device=rows.device)
        launch = kernel(n, k, experts, (*config[:-1], tuple(config[-1])), dense_payload)
        launch(a, column_scales(sa), b, sb, wire, inverse, rows.diff(), block_info, m, sms,
               torch.cuda.current_stream(a.device))
    return wire, inverse
