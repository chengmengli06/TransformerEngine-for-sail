#pragma once

/*! \file
    \brief Parameters structures for deepgemm schedulers
*/

#include <deep_gemm/common/utils_rtc.cuh>
#include "cutlass/coord.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/workspace.h"
#include "cutlass/platform/platform.h"
#include "cutlass/fast_math.h"
#include "cutlass/gemm_coord.hpp"
#include "cutlass/cutlass.h"
////////////////////////////////////////////////////////////////////////////////

#define EnableGroupNoPadOpt

// namespace cutlass::gemm::kernel {
namespace deep_gemm {
using cutlass::KernelHardwareInfo;
struct TileSchedulerArguments
{
    int* grouped_layout;
    uint32_t shape_m;

    //
    // Methods
    //

    /// Ctor
    CUTLASS_HOST_DEVICE
    TileSchedulerArguments()
        : grouped_layout(nullptr)
        , shape_m(0)
    {
    }

    /// Ctor
    CUTLASS_HOST_DEVICE
    TileSchedulerArguments(uint32_t shape_m, int* grouped_layout_ptr = nullptr)
        : grouped_layout(grouped_layout_ptr)
        , shape_m(shape_m)
    {
    }

};
using TileSchedulerParams = TileSchedulerArguments;

#pragma clang diagnostic push
#pragma ide diagnostic ignored "cppcoreguidelines-pro-type-member-init"
// `kTransposedBatchOutput` only affects `GemmType::BatchGemm`. It defaults to `true` because
// the original BatchGemm user is `einsum("bhr,hdr->bhd")`, whose output `[M, B, N]` keeps the
// batch dim in the middle. Pass `false` for a plain `[B, M, N]` batched output.
template <GemmType kGemmType,
          uint32_t SHAPE_N_, uint32_t SHAPE_K_,
          uint32_t BLOCK_M_, uint32_t BLOCK_N_,
          uint32_t kNumGroups_,
          uint32_t kNumNBlocks = ceil_div(SHAPE_N_, BLOCK_N_),
          uint32_t kNum1DBlocksPerGroup = 2,
          EpilogueType kEpilogueType = EpilogueType::Default,
          bool kTransposedBatchOutput = true>
struct DeepGemmScheduler {
    constexpr static uint32_t SHAPE_N = SHAPE_N_;
    constexpr static uint32_t SHAPE_K = SHAPE_K_;
    constexpr static uint32_t BLOCK_M = BLOCK_M_;
    constexpr static uint32_t BLOCK_N = BLOCK_N_;
    constexpr static uint32_t kNumGroups = kNumGroups_;
    constexpr static uint32_t SHAPE_N_OUT = EpilogueTraits<kEpilogueType>::get_shape_n_out(SHAPE_N);
    int current_iter = 0;
    constexpr static GemmType GEMM_TYPE = kGemmType;
    constexpr static bool kIsTMAMulticastOnA = false;
    static_assert(kGemmType == GemmType::GroupedNoPad, "Zero-CTA uses packed expert rows");
    constexpr static bool kIsNoPadPreprocessLayout = false;
    uint32_t curr_group_idx = 0, curr_cumsum = 0, curr_group_m = 0, curr_cumsum_m = 0;

    using Arguments = TileSchedulerArguments;
    using Params = TileSchedulerParams;
    Params const& params;

#if defined(__HGGC__)
    // --- Device-only methods below (guarded from host compilation) ---

    CUTLASS_DEVICE explicit DeepGemmScheduler(Params const& params_, const int warp_group_id = 0) : params(params_), current_iter(warp_group_id) {
    }

    CUTLASS_DEVICE void get_swizzled_block_idx(const uint32_t num_m_blocks, int block_idx,
                                               uint32_t& m_block_idx, uint32_t& n_block_idx, int n_expand=1) {
        // Swizzle for better L2 usages
        auto primary_num_blocks = kIsTMAMulticastOnA ? kNumNBlocks : num_m_blocks;
        auto secondary_num_blocks = kIsTMAMulticastOnA ? num_m_blocks : (kNumNBlocks / n_expand);
        auto num_blocks_per_group = secondary_num_blocks * kNum1DBlocksPerGroup;
        auto group_idx = block_idx / num_blocks_per_group;
        auto first_block_idx = group_idx * kNum1DBlocksPerGroup;
        auto in_group_idx = block_idx % num_blocks_per_group;
        uint32_t num_blocks_in_group = min(kNum1DBlocksPerGroup, primary_num_blocks - first_block_idx);

        // Convert to final M/N block indices
        if constexpr (kIsTMAMulticastOnA) {
            m_block_idx = in_group_idx / num_blocks_in_group;
            n_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
        } else {
            m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
            n_block_idx = in_group_idx / num_blocks_in_group;
        }
    }

    CUTLASS_DEVICE bool fetch_next_work(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const auto next_block_idx = (current_iter++) * gridDim.x + blockIdx.x;
        uint32_t num_m_blocks;
        while (curr_group_idx < kNumGroups) {
            curr_group_m = static_cast<uint32_t>(__ldg(params.grouped_layout + curr_group_idx));
            num_m_blocks = ceil_div(curr_group_m, BLOCK_M);
            const auto end = curr_cumsum + num_m_blocks;
            if (next_block_idx < end * kNumNBlocks) {
                get_swizzled_block_idx(num_m_blocks, next_block_idx - curr_cumsum * kNumNBlocks,
                                       m_block_idx, n_block_idx);
                return true;
            }
            ++curr_group_idx;
            curr_cumsum = end;
            curr_cumsum_m += curr_group_m;
        }
        return false;
    }
#endif  // defined(__HGGC__)

    // Host-callable: to_underlying_arguments and get_workspace_size
    template <class ProblemShapeMNKL, class TileShape, class ClusterShape>
    static Params
    to_underlying_arguments(
      int* groups_layout,
      ProblemShapeMNKL problem_shape_mnkl,
      TileShape tile_shape,
      ClusterShape cluster_shape,
      [[maybe_unused]] KernelHardwareInfo const& hw_info,
      Arguments const& arguments,
      [[maybe_unused]] void* workspace=nullptr,
      [[maybe_unused]] const uint32_t epilogue_subtile = 1,
      [[maybe_unused]] uint32_t ktile_start_alignment_count = 1u) {

        // cutlass3 change
        // rtc will use this to get grid size on host
        // We only need the tile and cluster shape during scheduler setup, so let FTAD do the magic
        static_assert(cute::is_static<TileShape>::value);
        static_assert(cute::is_static<ClusterShape>::value);

        // dim3 problem_blocks = get_tiled_cta_shape_mnl(problem_shape_mnkl, tile_shape, cluster_shape);
        auto problem_shape = cutlass::gemm::to_gemm_coord(problem_shape_mnkl);
        Params params(problem_shape.m(), groups_layout);
        return params;
    }

    // The basic tile scheduler does not require any additional workspace
    template <class ProblemShape, class ElementAccumulator>
    static size_t
    get_workspace_size(Arguments const&, ProblemShape, KernelHardwareInfo const&, uint32_t, const uint32_t = 1, uint32_t = 1) {
        return 0;
    }

#if defined(__HGGC__)
    // --- Device-only accessor methods below ---


    __device__ __forceinline__ int32_t curr_problem_m() const
    {
        return curr_group_m;
    }

    __device__ __forceinline__ int64_t curr_offset_a() const
    {
        return int64_t(curr_cumsum_m) * SHAPE_K;
    }

    __device__ __forceinline__ int64_t curr_offset_scalea() const
    {
        return curr_cumsum_m;
    }

    __device__ __forceinline__ int64_t curr_offset_m() const
    {
        return curr_cumsum_m;
    }

    __device__ __forceinline__ int64_t curr_offset_b(int = 0) const
    {
        return int64_t(curr_group_idx) * SHAPE_N * SHAPE_K;
    }

    __device__ __forceinline__ int64_t curr_offset_c() const
    {
        return int64_t(curr_cumsum_m) * SHAPE_N_OUT;
    }
#endif  // defined(__HGGC__)

};

}  // namespace deep_gemm
