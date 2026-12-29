#pragma once

namespace moe_gemm {

// Kept independent of the PPU SDK so the production scheduler can be tested on CPU.
#ifdef BF16_HGRTC
#define DG_STREAMK_INLINE __device__ __forceinline__
#else
#define DG_STREAMK_INLINE inline
#endif

DG_STREAMK_INLINE int next_streamk_contributor(long long covered, long long unit_offset,
                                              long long units, int partitions, int current) {
    // A partition owns [offset + U*c/P, offset + U*(c+1)/P). When U < P,
    // some CTAs own no units and never publish a workspace partial or a flag.
    // Preserve CTA reduction order, but never wait on those empty partitions.
    int next = current + 1;
    while (next < partitions && unit_offset + units * (next + 1) / partitions <= covered)
        ++next;
    return next;
}

#undef DG_STREAMK_INLINE

}  // namespace moe_gemm
