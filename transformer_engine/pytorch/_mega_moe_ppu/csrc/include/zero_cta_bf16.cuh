#pragma once
using cudaStream_t = hggcStream_t;
#include <cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp>
#include <cutlass/gemm/kernel/nvte_grouped_tensor.hpp>

#include "zero_cta_scatter.cuh"

namespace moe_gemm {
using namespace cute;
using bf16 = cutlass::bfloat16_t;
using Expert = cutlass::gemm::kernel::NativeExpert;

template<int M, int N, int Stages, bool TA, bool TB>
struct Tile {
  using Traits = transformer_engine::grouped_gemm_rtc::GemmTraits<TA, TB, 89, bf16, M, N, 64, Stages>;
  using Gemm = cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                        typename Traits::CollectiveEpilogue, false>;
  using MMA = typename Gemm::TiledMma;
  using ShapeMN = Shape<Int<M>, Int<N>>;
  static constexpr int kThreads = Gemm::MaxThreadsPerBlock;
  static constexpr int kSmem = Gemm::SharedStorageSize;
  static constexpr int BM = M, BN = N;

  CUTLASS_DEVICE static auto fragment() {
    auto acc = partition_fragment_C(MMA{}, ShapeMN{});
    clear(acc);
    return acc;
  }

  CUTLASS_DEVICE static auto positions() {
    return MMA{}.get_thread_slice(threadIdx.x).partition_C(make_identity_tensor(ShapeMN{}));
  }
};

struct GroupedParams {
  const bf16* input;
  const bf16* const* weights;
  bf16* output;
  const int *rows, *tiles;
  int groups, n, k;
#ifdef NVTE_MOE_SCATTER
  const int* inverse;
  int pitch;
#elif defined(NVTE_MOE_SWIGLU_GRAD)
  const bf16* z;
  const float* probability;
  bf16* hidden;
  float* partial;
#endif
};

#ifdef NVTE_MOE_SWIGLU_GRAD
// Each eight-lane subgroup owns a 64-channel contribution to dP.
CUTLASS_DEVICE void adjoint(const GroupedParams& p, int row, int col, bool live, uint4 dh) {
  using Pack = cutlass::AlignedArray<bf16, 8>;
  float sum = 0.f;
  if (live) {
    const int64_t offset = int64_t(row) * 1024 + col;
    const auto gate = *reinterpret_cast<const Pack*>(p.z + offset);
    const auto up = *reinterpret_cast<const Pack*>(p.z + offset + 512);
    const auto grad = *reinterpret_cast<const Pack*>(&dh);
    const float prob = p.probability[row];
    Pack dg, du, h;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      float x = float(gate[i]), u = float(up[i]), d = float(grad[i]);
      float sigmoid = __fdividef(1.f, 1.f + __expf(-x));
      float silu = x * sigmoid;
      sum += silu * u * d;
      dg[i] = bf16(d * prob * u * sigmoid * (1.f + x * (1.f - sigmoid)));
      du[i] = bf16(d * prob * silu);
      h[i] = bf16(silu * u * prob);
    }
    *reinterpret_cast<Pack*>(p.output + offset) = dg;
    *reinterpret_cast<Pack*>(p.output + offset + 512) = du;
    *reinterpret_cast<Pack*>(p.hidden + int64_t(row) * 512 + col) = h;
  }
  for (int delta = 4; delta; delta /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, delta, 8);
  if (live && col % 64 == 0) p.partial[int64_t(row) * 8 + col / 64] = sum;
}
#endif

template<int M, int N, int Stages, bool Transpose, int Width, int Depth>
struct Projection : Tile<M, N, Stages, false, !Transpose> {
  using Base = Tile<M, N, Stages, false, !Transpose>;
  using Gemm = cutlass::gemm::kernel::NvteNativeGrouped<typename Base::Traits::CollectiveMainloop,
      typename Base::Traits::CollectiveEpilogue, false, Width, Depth>;

  CUTLASS_DEVICE static void run(const GroupedParams& p, char* smem) {
    constexpr int columns = Width / N;
    int group = 0;
#ifndef NVTE_MOE_SWIGLU_GRAD
    if constexpr (M == 256 && ((N == 256 && Stages == 3) || (N == 128 && Stages == 2)) && Depth >= 192 && Depth % 64 == 0) {
      // One expert per lane for the EP8 layout. Count completed experts,
      // including empty ones, then broadcast the selected bounds.
      const int lane = threadIdx.x % 32;
      if (!p.groups) return;
      const int index = min(lane, p.groups - 1);
      const int begin = p.rows[index], end = p.rows[index + 1];
      const int first = p.tiles[index], limit = p.tiles[index + 1];
      const auto weight = reinterpret_cast<unsigned long long>(p.weights[index]);
      auto fetch = [&](int id) {
        const int tile = id / columns;
        int row, stop;
        uint64_t b;
        if (p.groups <= 32) {
          group = __popc(__ballot_sync(0xffffffff, tile >= limit));
          row = __shfl_sync(0xffffffff, begin, group) +
                (tile - __shfl_sync(0xffffffff, first, group)) * M;
          stop = __shfl_sync(0xffffffff, end, group);
          b = __shfl_sync(0xffffffff, weight, group);
        } else {
          while (tile >= p.tiles[group + 1]) ++group;
          row = p.rows[group] + (tile - p.tiles[group]) * M;
          stop = p.rows[group + 1];
          b = reinterpret_cast<uint64_t>(p.weights[group]);
        }
#ifdef NVTE_MOE_SCATTER
        const auto* target = p.inverse + row;
#else
        auto* target = p.output + int64_t(row) * Width;
#endif
        return typename Gemm::OutputTile{
            reinterpret_cast<uint64_t>(p.input + int64_t(row) * Depth),
            b,
            reinterpret_cast<uint64_t>(target), id % columns, 0, Depth, min(M, stop - row)};
      };
      auto store = [&](auto t, auto& acc, auto mma, int tid) {
#ifdef NVTE_MOE_SCATTER
        auto coords = Base::positions();
        scatter<M, N>(p.output, reinterpret_cast<const int*>(t.d), p.pitch, Width,
                      t.valid_rows, 0, t.ni, acc, coords);
#else
        using Store = typename Base::Traits::CollectiveEpilogue;
        auto* dst = reinterpret_cast<bf16*>(t.d);
        auto coord = make_coord(0, t.ni, _, 0);
        if (t.valid_rows == M)
          Store::store_full_tile(dst, M, Width, typename Gemm::TileShape{}, coord, acc, mma, tid);
        else
          Store::compute_native_rows(dst, t.valid_rows, Width, typename Gemm::TileShape{},
                                     coord, acc, mma, tid);
#endif
      };
      Gemm::template run_stream<M, Width>(blockIdx.x, gridDim.x, columns * p.tiles[p.groups],
                                          fetch, smem, store);
      return;
    }
#endif
    for (int id = blockIdx.x; id < columns * p.tiles[p.groups]; id += gridDim.x) {
      const int tile = id / columns;
      while (tile >= p.tiles[group + 1]) ++group;
      const int begin = p.rows[group], end = p.rows[group + 1];
      const int mi = tile - p.tiles[group], ni = id % columns;
      Expert e{};
      e.a = reinterpret_cast<uint64_t>(p.input + int64_t(begin) * Depth);
      e.b = reinterpret_cast<uint64_t>(p.weights[group]);
      e.m = end - begin;
      e.n = Width;
      e.k = Depth;
      e.alpha = 1.f;
      auto acc = Base::fragment();
      Gemm::template accumulate_tile<(Stages == 3)>(e, mi, ni, smem, acc);
#ifdef NVTE_MOE_SCATTER
      auto coords = Base::positions();
      scatter<M, N>(p.output, p.inverse + begin, p.pitch, Width, e.m, mi, ni, acc, coords);
#elif defined(NVTE_MOE_SWIGLU_GRAD)
      auto coords = Base::positions();
      auto* scratch = reinterpret_cast<bf16*>(smem);
      static_assert(Base::kSmem >= M * (N + 8) * sizeof(bf16));
      auto pairs = recast<cutlass::Array<float, 2>>(acc);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(pairs); ++i) {
        auto pos = coords(2 * i);
        auto pair = cutlass::NumericArrayConverter<bf16, float, 2>{}(pairs(i));
        auto* dst = scratch + get<0>(pos) * (N + 8) + get<1>(pos);
        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t*>(pair.data());
      }
      __syncthreads();
      CUTLASS_PRAGMA_UNROLL
      for (int i = threadIdx.x * 8; i < M * N; i += Base::kThreads * 8) {
        const int row = begin + mi * M + i / N, col = ni * N + i % N;
        auto value = *reinterpret_cast<uint4*>(scratch + i + (i / N) * 8);
        adjoint(p, row, col, row < end, value);
      }
      __syncthreads();
#else
      auto* dst = p.output + int64_t(begin) * Width;
      using Store = typename Base::Traits::CollectiveEpilogue;
      Store::compute_native_rows(dst, e.m, Width, typename Gemm::TileShape{},
                                 make_coord(mi, ni, _, 0), acc, typename Base::MMA{}, threadIdx.x);
#endif
    }
  }
};

struct WgradParams {
  const bf16 *dy, *x;
  void* const* outputs;
  const int* rows;
  int groups, m, n;
};

template<int M, int N, int Mode>
struct WgradKernel : Tile<M, N, 3, true, false> {
  using Base = Tile<M, N, 3, true, false>;
  using Gemm = typename Base::Gemm;

  template<class Acc>
  CUTLASS_DEVICE static void reduce(Acc& acc, char* smem, const bf16* dy, const bf16* x,
                                    int m, int n, int k, int mi, int ni) {
    Expert e{};
    e.a = reinterpret_cast<uint64_t>(dy);
    e.b = reinterpret_cast<uint64_t>(x);
    e.m = m;
    e.n = n;
    e.k = k;
    Gemm::template accumulate_tile<false, true>(e, mi, ni, smem, acc);
  }

  template<class Acc>
  CUTLASS_DEVICE static void store(Acc& acc, void* dst, int m, int n, int mi, int ni, char* smem) {
    using Output = typename transformer_engine::grouped_gemm_rtc::GemmTraits<
        true, false, 89, bf16, M, N, 64, 3, Mode != 0>::CollectiveEpilogue;
    auto* out = static_cast<typename Output::ElementD*>(dst);
    Output::compute_native(out, out, m, n, typename Gemm::TileShape{}, make_coord(mi, ni, _, 0),
                           acc, typename Base::MMA{}, threadIdx.x, 1.f, Mode == 2 ? 1.f : 0.f,
                           reinterpret_cast<uintptr_t>(out) % 16 == 0, smem, Int<Base::kSmem>{});
    __syncthreads();
  }

  CUTLASS_DEVICE static void run(const WgradParams& p, char* smem) {
    const int cols = (p.n + N - 1) / N, count = cols * ((p.m + M - 1) / M);
    for (int id = blockIdx.x; id < p.groups * count; id += gridDim.x) {
      const int group = id / count, mi = id % count / cols, ni = id % cols;
      const int begin = p.rows[group], k = p.rows[group + 1] - begin;
      if (!k && Mode == 2) continue;
      auto acc = Base::fragment();
      if (k) reduce(acc, smem, p.dy + int64_t(begin) * p.m, p.x + int64_t(begin) * p.n,
                    p.m, p.n, k, mi, ni);
      store(acc, p.outputs[group], p.m, p.n, mi, ni, smem);
    }
  }
};
}  // namespace moe_gemm
