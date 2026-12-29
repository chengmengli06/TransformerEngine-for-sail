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
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>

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

// Smem-staged epilogue (EpiMode 1): each warp converts its accumulators to bf16 and writes one MMA row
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

  // PROBE (EpiMode 4): identical traffic, but 16-byte fragment writes in a lane-contiguous permuted order.
  // Output is scrambled on purpose; timing only.
  static __device__ __forceinline__ void store_probe_wide(char* stage, int m_off, int n_off, int warp_row, int warp_col,
                                                          int lane, bf16* D, int ldd, int max_row,
                                                          float const (&acc)[kMmasM][kMmasN][8]) {
    uint16_t* buf = reinterpret_cast<uint16_t*>(stage);
    const int t_row = lane >> 2, t_col = lane & 3;
    const int rd_row = lane / kVecPerRow, rd_vec = lane % kVecPerRow;
    const int col0 = n_off + warp_col * WARP_N;
    #pragma unroll
    for (int mm = 0; mm < kMmasM; ++mm) {
      uint4* p0 = reinterpret_cast<uint4*>(buf + t_row * kRowElems + t_col * 16);
      uint4* p1 = reinterpret_cast<uint4*>(buf + (t_row + 8) * kRowElems + t_col * 16);
      p0[0] = make_uint4(cvt(acc[mm][0][1], acc[mm][0][0]), cvt(acc[mm][0][5], acc[mm][0][4]),
                         cvt(acc[mm][1][1], acc[mm][1][0]), cvt(acc[mm][1][5], acc[mm][1][4]));
      p0[1] = make_uint4(cvt(acc[mm][2][1], acc[mm][2][0]), cvt(acc[mm][2][5], acc[mm][2][4]),
                         cvt(acc[mm][3][1], acc[mm][3][0]), cvt(acc[mm][3][5], acc[mm][3][4]));
      p1[0] = make_uint4(cvt(acc[mm][0][3], acc[mm][0][2]), cvt(acc[mm][0][7], acc[mm][0][6]),
                         cvt(acc[mm][1][3], acc[mm][1][2]), cvt(acc[mm][1][7], acc[mm][1][6]));
      p1[1] = make_uint4(cvt(acc[mm][2][3], acc[mm][2][2]), cvt(acc[mm][2][7], acc[mm][2][6]),
                         cvt(acc[mm][3][3], acc[mm][3][2]), cvt(acc[mm][3][7], acc[mm][3][6]));
      __syncwarp();
      const int row_base = m_off + warp_row * WARP_M + mm * kMmaM;
      #pragma unroll
      for (int pass = 0; pass < kMmaM / kRowsPerPass; ++pass) {
        const int r = pass * kRowsPerPass + rd_row;
        const uint4 v = *reinterpret_cast<const uint4*>(buf + r * kRowElems + rd_vec * 8);
        if (row_base + r < max_row)
          *reinterpret_cast<uint4*>(D + int64_t(row_base + r) * ldd + col0 + rd_vec * 8) = v;
      }
      __syncwarp();
    }
  }

  static __device__ __forceinline__ void store(char* stage, int m_off, int n_off, int warp_row, int warp_col,
                                               int lane, bf16* D, int ldd, int max_row,
                                               float const (&acc)[kMmasM][kMmasN][8]) {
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
        if (row_base + r < max_row)
          *reinterpret_cast<uint4*>(D + int64_t(row_base + r) * ldd + col0 + rd_vec * 8) = v;
      }
      __syncwarp();
    }
  }
};

// Deferred-half epilogue (EpiMode 3). Per warp a 4 KB buffer (32 rows x 64 bf16, 16-byte chunks XOR-swizzled by
// row so fragment writes and row reads are conflict-free) placed after the pipeline ring. At a tile's end the
// warp stores its top 32 rows immediately through the buffer, then parks its bottom 32 rows there; those are
// written one 16-byte vector per lane per k-iteration of the NEXT tile (via Mainloop::run_hooked), so half of
// the output write stream overlaps MMA work instead of backing up in the LSU at the DRAM write rate.
template <int WARP_M, int WARP_N>
struct DeferredEpilogue {
  static_assert(WARP_M == 64 && WARP_N == 64, "DeferredEpilogue assumes 64x64 warp tiles");
  static constexpr int kRows = 32;                       // rows held in the buffer
  static constexpr int kWarpBytes = kRows * WARP_N * 2;  // 4 KB
  static constexpr int kVecs = kRows * WARP_N / 8 / 32;  // 16-byte vectors per lane per half (8)

  struct Pending {
    bf16* D;       // expert base of D (row0 applied)
    int ldd, row, col, max_row;
    bool active;
  };

  static __device__ __forceinline__ uint32_t cvt(float hi, float lo) {
    uint32_t p;
    asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
  }
  // byte offset of (row r, 16-byte chunk c) in the swizzled buffer
  static __device__ __forceinline__ int off(int r, int c) { return r * (WARP_N * 2) + ((c ^ (r & 7)) << 4); }

  // write accumulator rows [mm0*16, mm0*16+32) of the warp tile into the buffer
  template <int kMmasN>
  static __device__ __forceinline__ void write_half(char* buf, int lane, int mm0, float const (&acc)[4][kMmasN][8]) {
    const int t_row = lane >> 2, t_col = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      #pragma unroll
      for (int mn = 0; mn < kMmasN; ++mn) {
        const int r0 = mi * 16 + t_row, r1 = r0 + 8;
        const int b = t_col * 4;
        *reinterpret_cast<uint32_t*>(buf + off(r0, 2 * mn) + b) = cvt(acc[mm0 + mi][mn][1], acc[mm0 + mi][mn][0]);
        *reinterpret_cast<uint32_t*>(buf + off(r0, 2 * mn + 1) + b) = cvt(acc[mm0 + mi][mn][5], acc[mm0 + mi][mn][4]);
        *reinterpret_cast<uint32_t*>(buf + off(r1, 2 * mn) + b) = cvt(acc[mm0 + mi][mn][3], acc[mm0 + mi][mn][2]);
        *reinterpret_cast<uint32_t*>(buf + off(r1, 2 * mn + 1) + b) = cvt(acc[mm0 + mi][mn][7], acc[mm0 + mi][mn][6]);
      }
    }
  }
  // store vector v (0..kVecs-1) of the buffered half: rows v*4 + lane/8, chunk lane%8
  static __device__ __forceinline__ void store_vec(char const* buf, int lane, int v, Pending const& pd) {
    const int r = v * 4 + (lane >> 3), c = lane & 7;
    const uint4 val = *reinterpret_cast<uint4 const*>(buf + off(r, c));
    if (pd.row + r < pd.max_row) *reinterpret_cast<uint4*>(pd.D + int64_t(pd.row + r) * pd.ldd + pd.col + c * 8) = val;
  }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WARP_M, int WARP_N, int STAGES, bool DenseS2Opt, bool OverlapPrologue,
          int EpiMode = 0, bool FullPro = false, bool Continuous = false, bool TransB = false>
struct GroupedKernel {
  using Base = deep_gemm::BF16GemmCuteFreeKernel<
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, /*WARP_K=*/BLOCK_K, STAGES,
      DenseS2Opt, OverlapPrologue, /*IsAlignedN=*/true,
      std::integral_constant<::GemmType, ::GemmType::DenseGemm>>;
  using BaseMainloop = typename Base::Mainloop;
  // FullPro: the kernel issues all STAGES of the next tile before the epilogue (requires OverlapPrologue).
  using G2SB = std::conditional_t<TransB, TransBG2SAtom<BLOCK_N, BLOCK_K>, typename Base::G2SAtomB>;
  using S2RB = std::conditional_t<TransB, TransBS2RAtom<BLOCK_K>, typename Base::S2RAtomB>;
  using Mainloop = deep_gemm::mainloop::Mainloop<
      bf16, typename Base::G2SAtomA, G2SB, typename Base::S2RAtomA, S2RB,
      typename Base::MmaAtom, BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, STAGES, DenseS2Opt, OverlapPrologue,
      (OverlapPrologue ? (FullPro ? STAGES : 1) : 0)>;
  static_assert(!FullPro || OverlapPrologue, "FullPro requires OverlapPrologue");
  using Epilogue = typename Base::Epilogue;
  static constexpr int kThreads = Base::kThreads;
  static constexpr int kWarpsN = Base::kWarpsN;
  using Staged = StagedEpilogue<WARP_M, WARP_N>;
  static constexpr int kRingBytes = int(Base::SharedStorageSize);
  using Deferred = DeferredEpilogue<WARP_M, WARP_N>;
  static constexpr int kEpiBytes = (EpiMode == 1 || EpiMode == 4) ? Staged::kWarpBytes : (EpiMode == 3 ? Deferred::kWarpBytes : 0);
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
                                                  float (&accum)[Base::kMmasPerWarpM][Base::kMmasPerWarpN][Base::kAccumPerThread]) {
    if constexpr (EpiMode == 2) {  // probe only: no epilogue (keeps the mainloop alive), results invalid
      float probe = 0.f;
      #pragma unroll
      for (int i = 0; i < Base::kMmasPerWarpM; ++i)
        #pragma unroll
        for (int j = 0; j < Base::kMmasPerWarpN; ++j)
          #pragma unroll
          for (int k = 0; k < Base::kAccumPerThread; ++k) probe += accum[i][j][k];
      if (probe == 1234567.f) p.D[threadIdx.x] = bf16(probe);
    } else if constexpr (EpiMode == 4) {
      Staged::store_probe_wide(smem + kRingBytes + warp_id * Staged::kWarpBytes, tile.m_off, tile.n_off, warp_row,
                               warp_col, lane, p.D + int64_t(tile.row0) * p.N, p.N, tile.rows, accum);
    } else if constexpr (EpiMode == 1) {
      Staged::store(smem + kRingBytes + warp_id * Staged::kWarpBytes, tile.m_off, tile.n_off, warp_row, warp_col,
                    lane, p.D + int64_t(tile.row0) * p.N, p.N, tile.rows, accum);
    } else {
      Epilogue::store(tile.m_off, tile.n_off, warp_row, warp_col, lane, p.D + int64_t(tile.row0) * p.N, p.N,
                      tile.rows, p.N, accum);
    }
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
        Base::G2SAtomA::load(smem_a + s * BLOCK_M * BLOCK_K, lp.ptr_A, lp.M, lp.lda, ltile.m_off, lk * BLOCK_K);
        G2SB::load(smem_b + s * BLOCK_N * BLOCK_K, lp.ptr_B, lp.N, lp.ldb, ltile.n_off, lk * BLOCK_K);
      }
      cutlass::arch::cp_async_fence();
      if (lvalid) advance_load();
    }
    cutlass::arch::cp_async_wait<STAGES - 1>();
    __syncthreads();

    uint32_t a_reg[2][Base::kMmasPerWarpM][4];
    uint32_t b_reg[2][Base::kMmasPerWarpN][4];
    auto lp = ml_params(p, ltile);
    [[maybe_unused]] typename Deferred::Pending pend{nullptr, 0, 0, 0, 0, false};
    [[maybe_unused]] char* dbuf = smem + kRingBytes + warp_id * kEpiBytes;
    [[maybe_unused]] int dv = 0;  // next deferred vector to store
    int read_stage = 0;
    bool skip_preload = false;
    while (true) {
      float accum[Base::kMmasPerWarpM][Base::kMmasPerWarpN][Base::kAccumPerThread] = {};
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
        if constexpr (EpiMode == 3) {  // spread the previous tile's parked rows over this tile's k-iterations
          if (pend.active && dv < Deferred::kVecs) {
            Deferred::store_vec(dbuf, lane, dv, pend);
            ++dv;
          }
        }
      };
      // Peeled first k-iteration: accumulators are known zero here, so the compiler can emit the
      // non-accumulating MMA form instead of zeroing 128 registers per thread every tile.
      k_step(skip_preload);
      skip_preload = true;
      for (int ck = 1; ck < KT; ++ck) k_step(true);
      if constexpr (EpiMode == 3) {
        if (pend.active)
          for (; dv < Deferred::kVecs; ++dv) Deferred::store_vec(dbuf, lane, dv, pend);
        __syncwarp();
        bf16* Dt = p.D + int64_t(ctile.row0) * p.N;
        const int row = ctile.m_off + warp_row * WARP_M, col = ctile.n_off + warp_col * WARP_N;
        Deferred::template write_half<Base::kMmasPerWarpN>(dbuf, lane, 0, accum);
        __syncwarp();
        const typename Deferred::Pending now{Dt, p.N, row, col, ctile.rows, true};
        #pragma unroll
        for (int v = 0; v < Deferred::kVecs; ++v) Deferred::store_vec(dbuf, lane, v, now);
        __syncwarp();
        Deferred::template write_half<Base::kMmasPerWarpN>(dbuf, lane, 2, accum);
        __syncwarp();
        pend = typename Deferred::Pending{Dt, p.N, row + 32, col, ctile.rows, true};
        dv = 0;
      } else {
        epilogue(p, smem, ctile, warp_id, warp_row, warp_col, lane, accum);
      }
      ct += gridDim.x;
      if (!get_tile(p, tb, ct, total, n_blocks, ctile)) break;
    }
    if constexpr (EpiMode == 3) {
      if (pend.active)
        for (; dv < Deferred::kVecs; ++dv) Deferred::store_vec(dbuf, lane, dv, pend);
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
    [[maybe_unused]] typename Deferred::Pending pend{nullptr, 0, 0, 0, 0, false};
    [[maybe_unused]] char* dbuf = smem + kRingBytes + warp_id * kEpiBytes;
    while (valid) {
      float accum[Base::kMmasPerWarpM][Base::kMmasPerWarpN][Base::kAccumPerThread] = {};
      if constexpr (EpiMode == 3) {
        Mainloop::run_hooked(ml_params(p, tile), smem, warp_id, warp_row, warp_col, 0, tile.m_off, tile.n_off, accum,
                             [&](int k_iter) {
                               if (pend.active && k_iter < Deferred::kVecs) Deferred::store_vec(dbuf, lane, k_iter, pend);
                             });
      } else {
        Mainloop::run(ml_params(p, tile), smem, warp_id, warp_row, warp_col, 0, tile.m_off, tile.n_off, accum);
      }
      Tile next;
      t += gridDim.x;
      const bool next_valid = get_tile(p, tb, t, total, n_blocks, next);
      if constexpr (OverlapPrologue) {
        if (next_valid) Mainloop::issue_prologue_stages(smem, warp_id, ml_params(p, next), next.m_off, next.n_off);
      }
      if constexpr (EpiMode == 3) {
        const int KT = (p.K + BLOCK_K - 1) / BLOCK_K;
        if (pend.active) {  // leftovers when the tile had fewer k-iterations than vectors
          for (int v = KT; v < Deferred::kVecs; ++v) Deferred::store_vec(dbuf, lane, v, pend);
        }
        __syncwarp();
        bf16* Dt = p.D + int64_t(tile.row0) * p.N;
        const int row = tile.m_off + warp_row * WARP_M, col = tile.n_off + warp_col * WARP_N;
        Deferred::template write_half<Base::kMmasPerWarpN>(dbuf, lane, 0, accum);
        __syncwarp();
        typename Deferred::Pending now{Dt, p.N, row, col, tile.rows, true};
        #pragma unroll
        for (int v = 0; v < Deferred::kVecs; ++v) Deferred::store_vec(dbuf, lane, v, now);
        __syncwarp();
        Deferred::template write_half<Base::kMmasPerWarpN>(dbuf, lane, 2, accum);
        __syncwarp();
        pend = typename Deferred::Pending{Dt, p.N, row + 32, col, tile.rows, true};
      } else {
        epilogue(p, smem, tile, warp_id, warp_row, warp_col, lane, accum);
      }
      tile = next;
      valid = next_valid;
    }
    if constexpr (EpiMode == 3) {
      if (pend.active) {
        #pragma unroll
        for (int v = 0; v < Deferred::kVecs; ++v) Deferred::store_vec(dbuf, lane, v, pend);
      }
    }
  }
};

}  // namespace moe_gemm
