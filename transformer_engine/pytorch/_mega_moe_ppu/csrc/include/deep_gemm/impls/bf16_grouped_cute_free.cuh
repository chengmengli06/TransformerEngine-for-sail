#pragma once
// Grouped (MoE, "nopad") BF16 NT GEMM built on DeepGEMM-for-sail's cute-free atoms/mainloop/epilogue.
//
//   D[r, :] = A[r, :] . B[e]^T   for every row r of expert e (rows of one expert are contiguous)
//   A: [T, K] row-major, B: [G, N, K] (K-major), D: [T, N] row-major
//   row_off : int32[G+1]  prefix sum of rows per expert (device)
//   tile_off: int32[G+1]  prefix sum of ceil(rows_e / BLOCK_M) (device)
//
// Persistent: grid = #CU, CTA c takes tiles c, c+grid, ...; tile t -> (m-tile mt, n-block nb) with nb fastest,
// so the CTAs running together share one A row-block (L2 reuse). The expert of mt is found by binary search
// in tile_off. No host sync: the tile count is read on device.
#include <cstdint>
#include <type_traits>
#include <cutlass/bfloat16.h>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>

namespace moe_gemm {

using bf16 = cutlass::bfloat16_t;

struct GroupedParams {
  bf16 const* A;
  bf16 const* B;                 // [G, N, K] (or [G, K, N] with TransB) when Btab == nullptr
  bf16 const* const* Btab;       // optional per-expert weight pointers (separate parameters, no stacking)
  bf16* D;
  int const* row_off;
  int const* tile_off;
  int G, N, K;
#if defined(NVTE_MOE_SCATTER)
  const int* output_rows;
  int output_stride;
#elif defined(NVTE_MOE_SWIGLU_GRAD)
  const bf16* gate_up;
  const float* probability;
  bf16* hidden;
  float* partial_dp;
#endif
  int stagger;  // cycles the second half of the grid waits before starting (phase-offset co-resident CTAs)
};

// MN-major B (dgrad: Megatron weight W_e [out = K, in = N] used as D = A . W_e without a transposed copy).
// Mainloop calls G2SAtomB::load(dst, ptr_B, params.N, params.ldb, n_offset, k_offset); for TransB the kernel sets
// params.N := K (tensor rows) and params.ldb := N (row pitch), and this atom swaps the offsets.
template <int BLOCK_N, int BLOCK_K>
struct TransBG2SAtom {
  static __device__ __forceinline__ void load(bf16* dst, bf16 const* base, int rows, int ld, int n_off, int k_off) {
    #pragma unroll
    for (int j = 0; j < BLOCK_N / 64; ++j)
      deep_gemm::arch::aiu_bulk_tensor_load_bf16<BLOCK_K, 64>(dst + j * BLOCK_K * 64, base, rows, ld, k_off, n_off + j * 64);
  }
};
template <int BLOCK_K>
struct TransBS2RAtom {
  static constexpr int kSubTileStride16B = BLOCK_K * 64 * 2 / 16;   // one [BLOCK_K x 64] sub-tile
  template <int kCoordScale, int WARP>
  static __device__ __forceinline__ int warp_coord(int w) { return w * (WARP / 64) * kSubTileStride16B; }
  template <int kCoordScale>
  static __device__ __forceinline__ int mma_offset(int i) { return i * 2; }  // 16 columns = 2 x 16 bytes
  static __device__ __forceinline__ void load(int tsm_add_base, int k_step, uint32_t (&frag)[4]) {
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
                 : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                 : "l"(tsm_add_base + k_step * 16 * 8), "r"(1), "r"(8 * 64 * 2 / 16), "r"(0));
  }
};

// Smem-staged epilogue: each warp converts its accumulators to bf16 and writes one MMA row
// (16 rows x WARP_N cols) at a time into a private, row-padded smem buffer placed AFTER the pipeline ring
// (so it never aliases the next tile's in-flight AIU loads), then reads full rows back as 16-byte vectors and
// issues coalesced 16-byte global stores. Row padding of 8 bf16 (16 B) makes the fragment writes conflict-free
// (row r -> bank offset 4r) and keeps every row 16-byte aligned.
template <int WARP_M, int WARP_N>
struct StagedEpilogue {
  static constexpr int kMmaM = 16, kMmaN = 16;
  static constexpr int kMmasM = WARP_M / kMmaM, kMmasN = WARP_N / kMmaN;
  static constexpr int kRowElems = WARP_N + 8;                // padded row (bf16)
  static constexpr int kWarpBytes = kMmaM * kRowElems * 2;     // one 16-row chunk per warp
  static constexpr int kVecPerRow = WARP_N / 8;                // 16-byte vectors per row
  static constexpr int kRowsPerPass = 32 / kVecPerRow;         // rows covered by one warp-wide pass
  static_assert(32 % kVecPerRow == 0 && kMmaM % kRowsPerPass == 0, "unsupported WARP_N");

  static __device__ __forceinline__ uint32_t cvt(float hi, float lo) {
    uint32_t p;
    asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
  }

  static __device__ __forceinline__ void store(char* stage, int m_off, int n_off, int warp_row, int warp_col,
                                               int lane, bf16* D, int ldd, int max_row,
                                               float const (&acc)[kMmasM][kMmasN][8],
                                               const GroupedParams& args, int base_row) {
    uint16_t* buf = reinterpret_cast<uint16_t*>(stage);
    const int t_row = lane >> 2, t_col = lane & 3;
    const int rd_row = lane / kVecPerRow, rd_vec = lane % kVecPerRow;
    const int col0 = n_off + warp_col * WARP_N;
    #pragma unroll
    for (int mm = 0; mm < kMmasM; ++mm) {
      #pragma unroll
      for (int mn = 0; mn < kMmasN; ++mn) {
        uint16_t* p0 = buf + t_row * kRowElems + mn * kMmaN + t_col * 2;
        uint16_t* p1 = p0 + 8 * kRowElems;
        *reinterpret_cast<uint32_t*>(p0) = cvt(acc[mm][mn][1], acc[mm][mn][0]);
        *reinterpret_cast<uint32_t*>(p0 + 8) = cvt(acc[mm][mn][5], acc[mm][mn][4]);
        *reinterpret_cast<uint32_t*>(p1) = cvt(acc[mm][mn][3], acc[mm][mn][2]);
        *reinterpret_cast<uint32_t*>(p1 + 8) = cvt(acc[mm][mn][7], acc[mm][mn][6]);
      }
      __syncwarp();
      const int row_base = m_off + warp_row * WARP_M + mm * kMmaM;
      #pragma unroll
      for (int pass = 0; pass < kMmaM / kRowsPerPass; ++pass) {
        const int r = pass * kRowsPerPass + rd_row;
        const uint4 v = *reinterpret_cast<const uint4*>(buf + r * kRowElems + rd_vec * 8);
        const int row = row_base + r, col = col0 + rd_vec * 8;
#if defined(NVTE_MOE_SWIGLU_GRAD)
        const auto *z = args.gate_up + int64_t(base_row) * 1024;
        const auto *p = args.probability + base_row;
        auto *h = args.hidden + int64_t(base_row) * 512;
        auto *dp = args.partial_dp + int64_t(base_row) * 8;
        // Padded rows must participate in the warp reduction.
        const bool valid = row < max_row;
        float dot = 0.f;
        if (valid) {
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
        if (valid && rd_vec == 0) dp[int64_t(row) * 8 + col0 / 64] = dot;
#elif defined(NVTE_MOE_SCATTER)
        if (row < max_row) {
          const int wire = args.output_rows[base_row + row];
          *reinterpret_cast<uint4*>(args.D + int64_t(wire) * args.output_stride + col) = v;
        }
#else
        if (row < max_row)
          *reinterpret_cast<uint4*>(D + int64_t(row) * ldd + col) = v;
#endif
      }
      __syncwarp();
    }
  }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WARP_M, int WARP_N, int STAGES, bool DenseS2Opt, bool OverlapPrologue,
          bool FullPro = false, bool Continuous = false, bool TransB = false>
struct GroupedKernel {
  using MmaAtom = deep_gemm::mma::Bf16MmaAtom;
  using G2SAtomA = deep_gemm::copy::AiuG2SAtom<bf16, BLOCK_M, BLOCK_K>;
  using G2SB = std::conditional_t<TransB, TransBG2SAtom<BLOCK_N, BLOCK_K>,
                                 deep_gemm::copy::AiuG2SAtom<bf16, BLOCK_N, BLOCK_K>>;
  using S2RA = deep_gemm::copy::TsmS2RAtom<bf16, BLOCK_M, BLOCK_K, false>;
  using S2RB = std::conditional_t<TransB, TransBS2RAtom<BLOCK_K>,
                                 deep_gemm::copy::TsmS2RAtom<bf16, BLOCK_N, BLOCK_K, true>>;
  using Mainloop = deep_gemm::mainloop::Mainloop<
      bf16, G2SAtomA, G2SB, S2RA, S2RB,
      MmaAtom, BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, STAGES, DenseS2Opt, OverlapPrologue,
      (OverlapPrologue ? (FullPro ? STAGES : 1) : 0)>;
  static_assert(!FullPro || OverlapPrologue, "FullPro requires OverlapPrologue");
  static_assert(BLOCK_M % WARP_M == 0 && BLOCK_N % WARP_N == 0 && STAGES >= 2);
  static constexpr int kWarpsN = BLOCK_N / WARP_N;
  static constexpr int kThreads = BLOCK_M / WARP_M * kWarpsN * 32;
  static constexpr int kMmasPerWarpM = WARP_M / MmaAtom::kMmaM;
  static constexpr int kMmasPerWarpN = WARP_N / MmaAtom::kMmaN;
  static constexpr int kAccumPerThread = MmaAtom::kAccumPerThread;
  using Staged = StagedEpilogue<WARP_M, WARP_N>;
  static constexpr int kRingBytes = STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(bf16);
  static constexpr int kEpiBytes = Staged::kWarpBytes;
  static constexpr int kSmem = ((kRingBytes + kEpiBytes * (kThreads / 32)) + 1023) / 1024 * 1024;

  struct Tile {
    int e, m_off, n_off, row0, rows;
  };

  // Per-kernel register copy of the expert tables: lane i holds tile_off[i], tile_off[i+32], row_off[i],
  // row_off[i+32] (entries > G are padded with INT_MAX). Tile -> expert is then a warp ballot + popcount and
  // the offsets come from __shfl_sync: no dependent global-memory round trips between tiles (the old per-tile
  // binary search over tile_off cost several L2 latencies on every tile). G > 63 falls back to the search.
  struct Tables {
    int toff_lo, toff_hi, roff_lo, roff_hi;
    bool regs;
  };

  static __device__ __forceinline__ Tables load_tables(GroupedParams const& p, int lane) {
    Tables t;
    t.regs = p.G <= 63;
    const int big = 0x7fffffff;
    t.toff_lo = lane <= p.G ? p.tile_off[lane] : big;
    t.toff_hi = lane + 32 <= p.G ? p.tile_off[lane + 32] : big;
    t.roff_lo = lane <= p.G ? p.row_off[lane] : big;
    t.roff_hi = lane + 32 <= p.G ? p.row_off[lane + 32] : big;
    return t;
  }

  static __device__ __forceinline__ int shfl_entry(int lo, int hi, int idx) {
    const int a = __shfl_sync(0xFFFFFFFFU, lo, idx & 31);
    const int b = __shfl_sync(0xFFFFFFFFU, hi, idx & 31);
    return idx < 32 ? a : b;
  }

  static __device__ __forceinline__ bool get_tile(GroupedParams const& p, Tables const& tb, int t, int total,
                                                  int n_blocks, Tile& tile) {
    if (t >= total) return false;
    const int mt = t / n_blocks;
    const int nb = t - mt * n_blocks;
    int e, toff_e;
    if (tb.regs) {
      // number of entries tile_off[i] <= mt (i = 0..G) minus one = expert index
      const unsigned lo = __ballot_sync(0xFFFFFFFFU, tb.toff_lo <= mt);
      const unsigned hi = __ballot_sync(0xFFFFFFFFU, tb.toff_hi <= mt);
      e = __popc(lo) + __popc(hi) - 1;
      // skip empty experts sharing the same tile_off value: popcount already lands on the last one
      toff_e = shfl_entry(tb.toff_lo, tb.toff_hi, e);
      tile.row0 = shfl_entry(tb.roff_lo, tb.roff_hi, e);
      tile.rows = shfl_entry(tb.roff_lo, tb.roff_hi, e + 1) - tile.row0;
    } else {
      int lo = 0, hi = p.G;  // find e with tile_off[e] <= mt < tile_off[e+1]
      while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (__ldg(p.tile_off + mid) <= mt) lo = mid; else hi = mid;
      }
      e = lo;
      toff_e = __ldg(p.tile_off + lo);
      tile.row0 = __ldg(p.row_off + lo);
      tile.rows = __ldg(p.row_off + lo + 1) - tile.row0;
    }
    tile.e = e;
    tile.m_off = (mt - toff_e) * BLOCK_M;
    tile.n_off = nb * BLOCK_N;
    return true;
  }

  static __device__ __forceinline__ typename Mainloop::Params ml_params(GroupedParams const& p, Tile const& t) {
    bf16 const* B = p.Btab != nullptr ? p.Btab[t.e] : p.B + int64_t(t.e) * p.N * p.K;
    if constexpr (TransB)  // B tensor is [K rows x N cols]: rows = K, pitch = N (see TransBG2SAtom)
      return typename Mainloop::Params{p.A + int64_t(t.row0) * p.K, B, t.rows, p.K, p.K, p.K, p.N};
    return typename Mainloop::Params{p.A + int64_t(t.row0) * p.K, B, t.rows, p.N, p.K, p.K, p.K};
  }

  static __device__ __forceinline__ void epilogue(GroupedParams const& p, char* smem, Tile const& tile, int warp_id,
                                                  int warp_row, int warp_col, int lane,
                                                  float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
#if defined(NVTE_MOE_SWIGLU_GRAD)
    const int stride = 1024;  // dGate and dUp share a row.
#else
    const int stride = p.N;
#endif
    Staged::store(smem + kRingBytes + warp_id * Staged::kWarpBytes, tile.m_off, tile.n_off, warp_row, warp_col,
                  lane, p.D + int64_t(tile.row0) * stride, p.N, tile.rows, accum, p, tile.row0);
  }

  // Continuous cross-tile pipeline: the whole persistent sequence of tiles is one long K loop. The load cursor
  // (ltile, lk) runs STAGES k-tiles ahead of the compute cursor and simply continues into the next tile, so
  // k-tile j of the global stream always sits in ring stage j % STAGES and the pipeline never drains between
  // tiles. At a tile boundary: epilogue + zeroed accumulators; the next tile's step-0 fragments were already
  // prefetched by the last k-step's cross-stage S2R (landed per the wait<STAGES-2> schedule).
  static __device__ __forceinline__ void run_continuous(GroupedParams const& p, char* smem) {
    if (p.stagger > 0 && blockIdx.x >= gridDim.x / 2) {
      const long long t0 = clock64();
      while (clock64() - t0 < p.stagger) {}
    }
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_row = warp_id / kWarpsN;
    const int warp_col = warp_id % kWarpsN;
    const int n_blocks = (p.N + BLOCK_N - 1) / BLOCK_N;
    const Tables tb = load_tables(p, lane);
    const int total = __ldg(p.tile_off + p.G) * n_blocks;
    const int KT = (p.K + BLOCK_K - 1) / BLOCK_K;  // host guarantees KT >= STAGES
    bf16* smem_a = reinterpret_cast<bf16*>(smem);
    bf16* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;

    int ct = blockIdx.x;  // compute cursor
    Tile ctile;
    if (!get_tile(p, tb, ct, total, n_blocks, ctile)) return;
    int lt = ct, lk = 0;  // load cursor
    Tile ltile = ctile;
    bool lvalid = true;
    auto advance_load = [&]() {
      if (++lk == KT) {
        lk = 0;
        lt += gridDim.x;
        lvalid = get_tile(p, tb, lt, total, n_blocks, ltile);
      }
    };
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      if (warp_id == 0 && lvalid) {
        auto lp = ml_params(p, ltile);
        G2SAtomA::load(smem_a + s * BLOCK_M * BLOCK_K, lp.ptr_A, lp.M, lp.lda, ltile.m_off, lk * BLOCK_K);
        G2SB::load(smem_b + s * BLOCK_N * BLOCK_K, lp.ptr_B, lp.N, lp.ldb, ltile.n_off, lk * BLOCK_K);
      }
      cutlass::arch::cp_async_fence();
      if (lvalid) advance_load();
    }
    cutlass::arch::cp_async_wait<STAGES - 1>();
    __syncthreads();

    uint32_t a_reg[2][kMmasPerWarpM][4];
    uint32_t b_reg[2][kMmasPerWarpN][4];
    auto lp = ml_params(p, ltile);
    int read_stage = 0;
    bool skip_preload = false;
    while (true) {
      float accum[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread] = {};
      auto k_step = [&](bool preload_done) __attribute__((always_inline)) {
        const int next_read_stage = (read_stage + 1 >= STAGES) ? 0 : read_stage + 1;
        Mainloop::mma_tile(read_stage, warp_row, warp_col, 0, smem, accum, warp_id, lvalid,
                           smem_a + read_stage * BLOCK_M * BLOCK_K, smem_b + read_stage * BLOCK_N * BLOCK_K,
                           lp, ltile.m_off, ltile.n_off, lk * BLOCK_K, preload_done, next_read_stage, a_reg, b_reg);
        if (lvalid && ++lk == KT) {
          lk = 0;
          lt += gridDim.x;
          lvalid = get_tile(p, tb, lt, total, n_blocks, ltile);
          if (lvalid) lp = ml_params(p, ltile);
        }
        read_stage = next_read_stage;
      };
      // Peeled first k-iteration: accumulators are known zero here, so the compiler can emit the
      // non-accumulating MMA form instead of zeroing 128 registers per thread every tile.
      k_step(skip_preload);
      skip_preload = true;
      for (int ck = 1; ck < KT; ++ck) k_step(true);
      epilogue(p, smem, ctile, warp_id, warp_row, warp_col, lane, accum);
      ct += gridDim.x;
      if (!get_tile(p, tb, ct, total, n_blocks, ctile)) break;
    }
    cutlass::arch::cp_async_wait<0>();
  }

  static __device__ __forceinline__ void run(GroupedParams const& p, char* smem) {
    if constexpr (Continuous) {
      run_continuous(p, smem);
      return;
    }
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_row = warp_id / kWarpsN;
    const int warp_col = warp_id % kWarpsN;
    const int n_blocks = (p.N + BLOCK_N - 1) / BLOCK_N;
    const Tables tb = load_tables(p, lane);
    const int total = __ldg(p.tile_off + p.G) * n_blocks;

    int t = blockIdx.x;
    Tile tile;
    bool valid = get_tile(p, tb, t, total, n_blocks, tile);
    if constexpr (OverlapPrologue) {
      if (valid) Mainloop::issue_prologue_stages(smem, warp_id, ml_params(p, tile), tile.m_off, tile.n_off);
    }
    while (valid) {
      float accum[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread] = {};
      Mainloop::run(ml_params(p, tile), smem, warp_id, warp_row, warp_col, 0, tile.m_off, tile.n_off, accum);
      Tile next;
      t += gridDim.x;
      const bool next_valid = get_tile(p, tb, t, total, n_blocks, next);
      if constexpr (OverlapPrologue) {
        if (next_valid) Mainloop::issue_prologue_stages(smem, warp_id, ml_params(p, next), next.m_off, next.n_off);
      }
      epilogue(p, smem, tile, warp_id, warp_row, warp_col, lane, accum);
      tile = next;
      valid = next_valid;
    }
  }
};

}  // namespace moe_gemm
