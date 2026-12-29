#pragma once
// K-grouped (MoE wgrad) BF16 GEMM on PPU1.5, CuteFree-style mainloop with MN-major operands.
//
//   dW[e] (Mo x No) (+)= dY[rows_e, :]^T . X[rows_e, :]      for every expert e
//   dY: [T, Mo] row-major, X: [T, No] row-major (the per-expert rows are contiguous, row_off = int32[G+1]),
//   D : [G, Mo, No] row-major, bf16 (AccMode 0), fp32 (1) or fp32 accumulate (2, TE/Megatron main_grad fusion).
//
// Both operands are MN-major (contiguous along the output dimension), so each pipeline stage holds, per operand,
// BLOCK/64 AIU sub-tiles of [BLOCK_K x 64] (128-byte swizzled rows along M/N; the AIU zero-pads rows past the
// expert's K range), read back with the transposing fragment load ldmatrix...m8n8.x4.b16.trans
// (lbo/sbo as actlize's PPU0015_TSM_LD_SWZL with Trans=true: A lbo=row_stride, sbo=1; B lbo=1, sbo=row_stride).
// Warp tiles are 64x64, so each warp's M (N) range is exactly one sub-tile.
#include <cstdint>
#include <type_traits>
#include "cutlass/bfloat16.h"
#include "cutlass/arch/memory_ppu.h"
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/common/wgrad_pair_lane_layout.cuh>

namespace moe_gemm {


using bf16w = cutlass::bfloat16_t;

struct WgradParams {
  bf16w const* dY;
  bf16w const* X;
  void* const* Dtab;  // Destination per expert, possibly a fused main_grad.
  int const* row_off;
  int G, Mo, No;
};

__device__ __forceinline__ void ldsm_x4_trans(int tsm_add, int lbo, int sbo, uint32_t (&f)[4]) {
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
               : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
               : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(0));
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES, int AccMode>
struct WgradKernel {
  static constexpr int WM = 64, WN = 64;
  static constexpr int kWarpsM = BLOCK_M / WM, kWarpsN = BLOCK_N / WN;
  static constexpr int kThreads = kWarpsM * kWarpsN * 32;
  static constexpr int kMM = WM / 16, kMN = WN / 16, kKS = BLOCK_K / 16;
  static constexpr int kSubElems = BLOCK_K * 64;       // one [BLOCK_K x 64] sub-tile
  static constexpr int kSub16 = kSubElems * 2 / 16;    // ... in 16-byte units
  static constexpr int kStageA = BLOCK_M * BLOCK_K, kStageB = BLOCK_N * BLOCK_K;
  static constexpr int kRingBytes = STAGES * (kStageA + kStageB) * 2;
  static constexpr int kStageRow = WN + 8;                                   // padded fp32 row (conflict-free)
  static constexpr int kStageWarpBytes = 8 * kStageRow * 4;                  // 8 rows per chunk per warp
  static constexpr int kStageOff = (kRingBytes + 1023) / 1024 * 1024;
  static constexpr int kSmem = kStageOff + (kStageWarpBytes * (kThreads / 32) + 1023) / 1024 * 1024;
  static constexpr int kRowStride = 8 * 64 * 2 / 16;   // 8 rows of 128 B, in 16-byte units
  static_assert(BLOCK_M % 64 == 0 && BLOCK_N % 64 == 0 && kKS >= 2 && kKS % 2 == 0 && STAGES >= 3, "config");
  using Mma = deep_gemm::mma::Bf16MmaAtom;

  static __device__ __forceinline__ void load_stage(bf16w* sA, bf16w* sB, bf16w const* A, bf16w const* B, int rows,
                                                    int Mo, int No, int m0, int n0, int k0) {
    #pragma unroll
    for (int j = 0; j < BLOCK_M / 64; ++j)
      deep_gemm::arch::aiu_bulk_tensor_load_bf16<BLOCK_K, 64>(sA + j * kSubElems, A, rows, Mo, k0, m0 + j * 64);
    #pragma unroll
    for (int j = 0; j < BLOCK_N / 64; ++j)
      deep_gemm::arch::aiu_bulk_tensor_load_bf16<BLOCK_K, 64>(sB + j * kSubElems, B, rows, No, k0, n0 + j * 64);
  }

  static __device__ __forceinline__ void load_frags(int tA, int tB, int ks, uint32_t (&a)[kMM][4], uint32_t (&b)[kMN][4]) {
    #pragma unroll
    for (int i = 0; i < kMM; ++i) ldsm_x4_trans(tA + ks * 16 * 8 + i * 2, kRowStride, 1, a[i]);
    #pragma unroll
    for (int j = 0; j < kMN; ++j) ldsm_x4_trans(tB + ks * 16 * 8 + j * 2, 1, kRowStride, b[j]);
  }

  // Raw FP32 AIU transfer, matching actlize_v1.0.0's linear.b32 form.
  static __device__ __forceinline__ void load_old_chunk(WgradParams const& p, char* smem,
                                                        float const* D, int m0, int n0, int chunk) {
    constexpr int Rows = 16;
    constexpr int StageFloats = (BLOCK_M / WM) * Rows * BLOCK_N;
    float* dst = reinterpret_cast<float*>(smem) + (chunk & 1) * StageFloats;
    const uint64_t stride_w = uint64_t(p.No) * 4, stride_n = stride_w * p.Mo;
    #pragma unroll
    for (int wr = 0; wr < kWarpsM; ++wr) {
      uint32_t shared = deep_gemm::arch::smem_ptr_to_uint(dst + wr * Rows * BLOCK_N);
      asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b32 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(shared), "l"(D), "r"(p.No), "r"(p.Mo), "r"(1),
           "r"(BLOCK_N), "r"(Rows), "r"(1), "l"(stride_w), "l"(stride_n),
           "r"(n0), "r"(m0 + wr * WM + chunk * Rows), "r"(0), "r"(1));
    }
  }

  // Two old-gradient stages occupy the dead operand ring. Each stage contains
  // 16 rows from every warp-row stripe, with full block-N width. All warps keep
  // their original output ownership and FP32 accumulation order.
  static __device__ __forceinline__ void store_staged_aiu(WgradParams const& p, char* smem,
                                                         int e, int m0, int n0, int warp_id,
                                                         int warp_row, int warp_col, int lane,
                                                         float (&acc)[kMM][kMN][8]) {
    constexpr int StageFloats = (BLOCK_M / WM) * 16 * BLOCK_N;
    static_assert(2 * StageFloats * 4 <= kRingBytes, "old-gradient stage capacity");
    float* D = reinterpret_cast<float*>(p.Dtab[e]);
    #pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      if (warp_id == 0) load_old_chunk(p, smem, D, m0, n0, slot);
      cutlass::arch::cp_async_fence();
    }
    #pragma unroll
    for (int i = 0; i < kMM; ++i) {
      cutlass::arch::cp_async_wait<1>();
      __syncthreads();
      float const* old = reinterpret_cast<float const*>(smem) + (i & 1) * StageFloats
                          + warp_row * 16 * BLOCK_N + warp_col * WN;
      // Pair lanes exchange the two values needed to assemble a contiguous
      // float4. No accumulator shared-memory repack or warp scratch is used.
      // Every warp instruction covers eight aligned 64-byte output row spans.
      using L = WgradPairLaneLayout;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < kMN; ++j) {
          // Select scalar values, not a runtime register-array index: dynamic
          // accumulator indexing could force the fragments into private memory.
          const int low = L::local_base(0, h), high = L::local_base(1, h);
          const float send0 = L::odd(lane) ? acc[i][j][low] : acc[i][j][high];
          const float send1 = L::odd(lane) ? acc[i][j][low + 1] : acc[i][j][high + 1];
          const float peer0 = __shfl_xor_sync(0xFFFFFFFFU, send0, 1);
          const float peer1 = __shfl_xor_sync(0xFFFFFFFFU, send1, 1);
          const float local0 = L::odd(lane) ? acc[i][j][high] : acc[i][j][low];
          const float local1 = L::odd(lane) ? acc[i][j][high + 1] : acc[i][j][low + 1];
          float4 x = L::odd(lane) ? make_float4(peer0, peer1, local0, local1)
                                   : make_float4(local0, local1, peer0, peer1);
          const int r = L::row(lane, h), c = L::col(lane, j);
          const float4 o = *reinterpret_cast<float4 const*>(old + r * BLOCK_N + c);
          x.x += o.x; x.y += o.y; x.z += o.z; x.w += o.w;
          const int gr = m0 + warp_row * WM + i * 16 + r;
          const int gc = n0 + warp_col * WN + c;
          __stcs(reinterpret_cast<float4*>(D + int64_t(gr) * p.No + gc), x);
        }
      }
      __syncthreads(); // Every old-stage reader finishes before this slot is reused.
      if (warp_id == 0 && i + 2 < kMM) load_old_chunk(p, smem, D, m0, n0, i + 2);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads(); // Protect the next tile's operand-ring writes.
  }

  // Staged epilogue: each warp writes 8-row chunks of its fp32 accumulators into a padded smem buffer and reads
  // them back as float4 rows, so every global instruction covers 2 rows x 256 B contiguous. The fragment-layout
  // version (8 rows x 32 B per instruction) saturated the memory pipe on transactions (acu: vmem.ld/st.b32x2 18 %
  // of stall samples each, 99 % pipe_busy, at the 397B shapes with fp32 main_grad accumulation).
  static __device__ __forceinline__ void store_staged(WgradParams const& p, char* smem, int e, int m0, int n0,
                                                      int warp_id, int warp_row, int warp_col, int lane,
                                                      float (&acc)[kMM][kMN][8]) {
    if constexpr (AccMode == 2 && 2 * (BLOCK_M / WM) * 16 * BLOCK_N * 4 <= kRingBytes) {
      store_staged_aiu(p, smem, e, m0, n0, warp_id, warp_row, warp_col, lane, acc);
      return;
    }
    float* buf = reinterpret_cast<float*>(smem + kStageOff + warp_id * kStageWarpBytes);
    const int t_row = lane >> 2, t_col = lane & 3;
    const int rr = lane >> 4, c4 = (lane & 15) * 4;
    char* Dbase = reinterpret_cast<char*>(p.Dtab[e]);
    const int64_t base = 0;
    #pragma unroll
    for (int i = 0; i < kMM; ++i) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int gr0 = m0 + warp_row * WM + i * 16 + h * 8;
        const int gc = n0 + warp_col * WN + c4;
        [[maybe_unused]] float4 old[4];
        if constexpr (AccMode == 2) {
          float const* Df = reinterpret_cast<float const*>(Dbase);
          #pragma unroll
          for (int v = 0; v < 4; ++v)
            old[v] = __ldcs(reinterpret_cast<const float4*>(Df + base + int64_t(gr0 + v * 2 + rr) * p.No + gc));
        }
        #pragma unroll
        for (int j = 0; j < kMN; ++j) {
          float* w = buf + t_row * kStageRow + j * 16 + 2 * t_col;
          *reinterpret_cast<float2*>(w) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
          *reinterpret_cast<float2*>(w + 8) = make_float2(acc[i][j][2 * (h + 2)], acc[i][j][2 * (h + 2) + 1]);
        }
        __syncwarp();
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
          const int row = v * 2 + rr;
          float4 x = *reinterpret_cast<const float4*>(buf + row * kStageRow + c4);
          const int64_t off = base + int64_t(gr0 + row) * p.No + gc;
          if constexpr (AccMode == 2) {
            x.x += old[v].x; x.y += old[v].y; x.z += old[v].z; x.w += old[v].w;
            __stcs(reinterpret_cast<float4*>(reinterpret_cast<float*>(Dbase) + off), x);
          } else if constexpr (AccMode == 1) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(Dbase) + off) = x;
          } else {
            uint32_t lo, hi;
            asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(lo) : "f"(x.y), "f"(x.x));
            asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(hi) : "f"(x.w), "f"(x.z));
            *reinterpret_cast<uint2*>(reinterpret_cast<bf16w*>(Dbase) + off) = make_uint2(lo, hi);
          }
        }
        __syncwarp();
      }
    }
  }

  // Pipelined mainloop over k-tiles [kb, ke) of one output tile; initializes acc.
  template <bool Continue = false>
  static __device__ __forceinline__ void mainloop(WgradParams const& p, char* smem, bf16w const* A, bf16w const* B,
                                                  int rows, int m0, int n0, int kb, int ke, int warp_id, int warp_row,
                                                  int warp_col, float (&acc)[kMM][kMN][8]) {
    bf16w* smA = reinterpret_cast<bf16w*>(smem);
    bf16w* smB = smA + STAGES * kStageA;
    const int KT = ke - kb;
    if (KT <= 0) {
      if constexpr (Continue) return;
      // Overwrite modes still need zeros for empty experts. Nonempty segments
      // initialize through their first MMA instead of clearing every accumulator.
      #pragma unroll
      for (int i = 0; i < kMM; ++i)
        #pragma unroll
        for (int j = 0; j < kMN; ++j)
          #pragma unroll
          for (int q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
      return;
    }
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      if (warp_id == 0 && s < KT)
        load_stage(smA + s * kStageA, smB + s * kStageB, A, B, rows, p.Mo, p.No, m0, n0, (kb + s) * BLOCK_K);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<STAGES - 1>();
    __syncthreads();
    uint32_t a[2][kMM][4], b[2][kMN][4];
    int rs = 0;
    int tA = deep_gemm::arch::smem_ptr_to_tsm_base(smA, warp_row * kSub16);
    int tB = deep_gemm::arch::smem_ptr_to_tsm_base(smB, warp_col * kSub16);
    load_frags(tA, tB, 0, a[0], b[0]);
    auto k_step = [&](int kt, auto first, auto last) __attribute__((always_inline)) {
      const int nx = (rs + 1 >= STAGES) ? 0 : rs + 1;
      const int nA = deep_gemm::arch::smem_ptr_to_tsm_base(smA + nx * kStageA, warp_row * kSub16);
      const int nB = deep_gemm::arch::smem_ptr_to_tsm_base(smB + nx * kStageB, warp_col * kSub16);
      #pragma unroll
      for (int ks = 0; ks < kKS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kKS) load_frags(tA, tB, ks + 1, a[cur ^ 1], b[cur ^ 1]);
        else if constexpr (!decltype(last)::value)
          load_frags(nA, nB, 0, a[cur ^ 1], b[cur ^ 1]);  // next stage (landed: see wait below)
        #pragma unroll
        for (int i = 0; i < kMM; ++i)
          #pragma unroll
          for (int j = 0; j < kMN; ++j) {
            if constexpr (decltype(first)::value) {
              if (ks == 0) {
                const float zero[8] = {};
                if constexpr (Continue) Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
                else Mma::mma(acc[i][j], a[cur][i], b[cur][j], zero);
              } else {
                Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
              }
            } else {
              Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
            }
          }
        if constexpr (!decltype(last)::value) {
          if (ks == kKS - 2) {
            cutlass::arch::cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (warp_id == 0 && kt + STAGES < KT)
              load_stage(smA + rs * kStageA, smB + rs * kStageB, A, B, rows, p.Mo, p.No, m0, n0,
                         (kb + kt + STAGES) * BLOCK_K);
            cutlass::arch::cp_async_fence();
          }
        }
      }
      rs = nx; tA = nA; tB = nB;
    };
    // Start each reduction exactly once. Later chunks retain the live accumulators.
    // Literal zero MMA inputs allow the non-accumulating form
    // form without changing the shared MMA atom or the reduction order.
    if constexpr (AccMode != 2) {
      // Keep overwrite modes on the established uniform schedule. Boundary
      // peeling is selected only for FP32 main_grad accumulation.
      for (int kt = 0; kt < KT; ++kt)
        k_step(kt, std::false_type{}, std::false_type{});
    } else if (KT == 1) {
      k_step(0, std::true_type{}, std::true_type{});
    } else {
      k_step(0, std::true_type{}, std::false_type{});
      for (int kt = 1; kt < KT - 1; ++kt)
        k_step(kt, std::false_type{}, std::false_type{});
      k_step(KT - 1, std::false_type{}, std::true_type{});
    }
    // The final step has no producer or next-stage reader. Retain completion
    // and the CTA barrier here before the epilogue aliases the operand ring.
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  static __device__ __forceinline__ void run(WgradParams const& p, char* smem) {
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_row = warp_id / kWarpsN, warp_col = warp_id % kWarpsN;
    const int m_blocks = p.Mo / BLOCK_M, n_blocks = p.No / BLOCK_N;
    const int tiles_per_e = m_blocks * n_blocks;
    const int total = p.G * tiles_per_e;
    // Zero-CTA assigns whole expert tiles. Each CTA owns its accumulator
    // until all K panels from this expert have been reduced.
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
      const int e = t / tiles_per_e;
      const int r = t - e * tiles_per_e;
      const int m0 = (r / n_blocks) * BLOCK_M, n0 = (r % n_blocks) * BLOCK_N;
      const int row0 = __ldg(p.row_off + e);
      const int rows = __ldg(p.row_off + e + 1) - row0;
      const int KT = (rows + BLOCK_K - 1) / BLOCK_K;
      float acc[kMM][kMN][8];
      if constexpr (AccMode != 2) {
        #pragma unroll
        for (int i = 0; i < kMM; ++i)
          #pragma unroll
          for (int j = 0; j < kMN; ++j)
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
      }
      mainloop(p, smem, p.dY + int64_t(row0) * p.Mo, p.X + int64_t(row0) * p.No, rows, m0, n0, 0, KT, warp_id,
               warp_row, warp_col, acc);
      if (AccMode != 2 || KT > 0) store_staged(p, smem, e, m0, n0, warp_id, warp_row, warp_col, lane, acc);
    }
  }
};

}  // namespace moe_gemm
