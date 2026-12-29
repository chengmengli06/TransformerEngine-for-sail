#pragma once

namespace moe_gemm {

#ifdef BF16_HGRTC
#define DG_PAIR_INLINE __device__ __forceinline__
#else
#define DG_PAIR_INLINE inline
#endif

// Two adjacent tc02 accumulator lanes cooperate on a contiguous FP32 vector.
// Kept SDK-independent so the register-to-output ownership can be checked on CPU.
struct WgradPairLaneLayout {
  static DG_PAIR_INLINE constexpr int odd(int lane) { return lane & 1; }
  static DG_PAIR_INLINE constexpr int peer(int lane) { return lane ^ 1; }
  static DG_PAIR_INLINE constexpr int local_base(int lane, int half) {
    return 2 * half + (odd(lane) ? 4 : 0);
  }
  static DG_PAIR_INLINE constexpr int exchange_base(int lane, int half) {
    return 2 * half + (odd(lane) ? 0 : 4);
  }
  static DG_PAIR_INLINE constexpr int row(int lane, int half) {
    return (lane >> 2) + half * 8;
  }
  static DG_PAIR_INLINE constexpr int col(int lane, int mma_n) {
    return mma_n * 16 + (lane & 2) * 2 + odd(lane) * 8;
  }
};

#undef DG_PAIR_INLINE
}  // namespace moe_gemm
