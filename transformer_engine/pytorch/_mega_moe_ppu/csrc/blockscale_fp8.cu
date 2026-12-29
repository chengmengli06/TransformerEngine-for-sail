#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include "fp8_quantize.cuh"

namespace {
using BF = at::BFloat16;
constexpr int block = 128;
using fp8_blockscale::pack_pair;
using fp8_blockscale::store_four;
using fp8_blockscale::warp_max;

__device__ float block_scale(float value, float* maxima) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_max(lane < 8 ? maxima[lane] : 0.f);
        if (lane == 0) maxima[0] = __fdiv_rn(fmaxf(value, 1.e-10f), 448.f);
    }
    __syncthreads();
    return maxima[0];
}

__global__ void quantize_rows(const BF* x, const int* end, uint8_t* q,
                              float* scales, int m, int k, int scale_stride,
                              const float* probabilities, BF* saved_h) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int last = end ? *end : m;
    const int c = blockIdx.x * block + 4 * lane;
    for (int r = blockIdx.y * 32 + warp; r < min(last, int(blockIdx.y * 32 + 32)); r += 4) {
        const int64_t offset = int64_t(r) * k * (probabilities ? 2 : 1) + c;
        const uint2 gate = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&gate);
        float values[4] = {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
        if (probabilities) {
            const uint2 up = *reinterpret_cast<const uint2*>(x + offset + k);
            const BF* u = reinterpret_cast<const BF*>(&up);
            const float p = probabilities[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float silu = values[j] * (1.f / (1.f + __expf(-values[j])));
                values[j] = float(BF(silu * float(u[j]) * p));
            }
        }
        if (saved_h) {
            const uint2 up = *reinterpret_cast<const uint2*>(x + offset + k);
            const BF* u = reinterpret_cast<const BF*>(&up);
            const float p = probabilities[r];
            alignas(8) BF activation[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = float(v[j]);
                const float sig = __fdividef(1.f, 1.f + __expf(-a));
                activation[j] = BF((a * sig) * float(u[j]) * p);
            }
            *reinterpret_cast<uint2*>(saved_h + int64_t(r) * k + c) =
                *reinterpret_cast<const uint2*>(activation);
        }
        const float a = values[0], b = values[1], c0 = values[2], d = values[3];
        const float peak = warp_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c0), fabsf(d))));
        const float scale = __fdiv_rn(fmaxf(peak, 1.e-10f), 448.f);
        store_four(q + int64_t(r) * k + c, a, b, c0, d, __fdiv_rn(1.f, scale));
        if (lane == 0) scales[int64_t(blockIdx.x) * scale_stride + r] = scale;
    }
}

// Each subwarp owns a 128-channel activation block, as in the PR128 FC1 epilogue.
template<int Lanes, bool SaveH>
__global__ void quantize_swiglu_subwarp(const BF* x, const int* end, uint8_t* q,
    float* scales, int k, int scale_stride, const float* probabilities, BF* saved_h) {
    constexpr int elements = block / Lanes, groups = 128 / Lanes, rows_per_cta = 32;
    using Packed = std::conditional_t<elements == 16, uint4, uint2>;
    const int lane = threadIdx.x % Lanes, group = threadIdx.x / Lanes;
    const int last = *end;
    const int column = blockIdx.x * block + lane * elements;
    const int start = blockIdx.y * rows_per_cta;
    for (int row = start + group; row < min(last, start + rows_per_cta); row += groups) {
        const unsigned active = __activemask();
        const BF* input = x + int64_t(row) * k * 2 + column;
        const float probability = probabilities[row];
        float values[elements];
        float peak = 1.e-10f;
        #pragma unroll
        for (int v = 0; v < elements; v += 8) {
            const auto gate = *reinterpret_cast<const uint4*>(input + v);
            const auto up = *reinterpret_cast<const uint4*>(input + k + v);
            const auto* g = reinterpret_cast<const BF*>(&gate);
            const auto* u = reinterpret_cast<const BF*>(&up);
            alignas(16) BF h[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = float(g[j]);
                const float denominator = 1.f + __expf(-a);
                const float silu = a * (1.f / denominator);
                values[v + j] = float(BF(silu * float(u[j]) * probability));
                peak = fmaxf(peak, fabsf(values[v + j]));
                if constexpr (SaveH) {
                    const float sig = __fdividef(1.f, denominator);
                    h[j] = BF((a * sig) * float(u[j]) * probability);
                }
            }
            if constexpr (SaveH) {
                *reinterpret_cast<uint4*>(saved_h + int64_t(row) * k + column + v) =
                    *reinterpret_cast<const uint4*>(h);
            }
        }
        #pragma unroll
        for (int shift = Lanes / 2; shift > 0; shift /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(active, peak, shift, Lanes));
        const float scale = __fdiv_rn(peak, 448.f);
        const float inv = __fdiv_rn(1.f, scale);
        Packed packed;
        auto* bytes = reinterpret_cast<uint8_t*>(&packed);
        #pragma unroll
        for (int j = 0; j < elements; j += 4)
            store_four(bytes + j, values[j], values[j+1], values[j+2], values[j+3], inv);
        *reinterpret_cast<Packed*>(q + int64_t(row) * k + column) = packed;
        if (lane == 0) scales[int64_t(blockIdx.x) * scale_stride + row] = scale;
    }
}

// Share the exact weighted SwiGLU and row-scale math between schedules.
__device__ __forceinline__ float swiglu_quantize_panel(
    const BF* dh, const BF* z, const float* probabilities,
    BF* dz, BF* h, uint8_t* q, float* scales, int f, int stride,
    int row, int panel, int lane) {
    const int c = panel * block + lane * 4;
    const int64_t offset = int64_t(row) * (2 * f) + c;
    const uint2 gate = *reinterpret_cast<const uint2*>(z + offset);
    const uint2 up = *reinterpret_cast<const uint2*>(z + offset + f);
    const uint2 grad = *reinterpret_cast<const uint2*>(dh + int64_t(row) * f + c);
    const BF* g = reinterpret_cast<const BF*>(&gate);
    const BF* u = reinterpret_cast<const BF*>(&up);
    const BF* d = reinterpret_cast<const BF*>(&grad);
    alignas(8) BF ga[4], gb[4], hv[4];
    float pa[4], pb[4];
    float ds = 0.f, ma = 1.e-10f, mb = 1.e-10f;
    const float p = probabilities[row];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = float(g[j]), y = float(u[j]), dy = float(d[j]);
        const float sig = __fdividef(1.f, 1.f + __expf(-x)), silu = x * sig;
        const float activation = silu * y, grad_p = dy * p;
        ds += activation * dy;
        ga[j] = BF(grad_p * y * sig * (1.f + x * (1.f - sig)));
        gb[j] = BF(grad_p * silu);
        hv[j] = BF(activation * p);
        pa[j] = float(ga[j]);
        pb[j] = float(gb[j]);
        ma = fmaxf(ma, fabsf(pa[j]));
        mb = fmaxf(mb, fabsf(pb[j]));
    }
    *reinterpret_cast<uint2*>(dz + offset) = *reinterpret_cast<const uint2*>(ga);
    *reinterpret_cast<uint2*>(dz + offset + f) = *reinterpret_cast<const uint2*>(gb);
    if (h) *reinterpret_cast<uint2*>(h + int64_t(row) * f + c) = *reinterpret_cast<const uint2*>(hv);
    const float sa = __fdiv_rn(warp_max(ma), 448.f), sb = __fdiv_rn(warp_max(mb), 448.f);
    store_four(q + offset, pa[0], pa[1], pa[2], pa[3], __fdiv_rn(1.f, sa));
    store_four(q + offset + f, pb[0], pb[1], pb[2], pb[3], __fdiv_rn(1.f, sb));
    for (int sh = 16; sh > 0; sh /= 2) ds += __shfl_xor_sync(0xffffffff, ds, sh);
    if (lane == 0) {
        scales[int64_t(panel) * stride + row] = sa;
        scales[int64_t(panel + f / block) * stride + row] = sb;
    }
    return ds;
}

// Match the weighted SwiGLU backward operation order and quantize the rounded
// BF16 dZ in registers. dZ and H still feed the separate wgrad layout.
__global__ void swiglu_backward_quantize(
    const BF* dh, const BF* z, const float* probabilities, const int* end,
    BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride) {
    __shared__ float partials[2][8];
    const int warps_per_row = f / block;
    const int warp = (threadIdx.x / 32) % warps_per_row, lane = threadIdx.x % 32;
    const int in_block = threadIdx.x / (warps_per_row * 32);
    const int row = blockIdx.x * 2 + in_block;
    const bool live = row < *end;
    if (live) {
        const float ds = swiglu_quantize_panel(
            dh, z, probabilities, dz, h, q, scales, f, stride, row, warp, lane);
        if (lane == 0) partials[in_block][warp] = ds;
    }
    __syncthreads();
    if (live && warp == 0 && lane == 0) {
        float sum = 0.f;
        for (int w = 0; w < warps_per_row; ++w) sum += partials[in_block][w];
        dp[row] = sum;
    }
}

template<int Warps>
__global__ void swiglu_backward_warp_rows(
    const BF* dh, const BF* z, const float* probabilities, const int* end,
    BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride) {
    const int row = blockIdx.x * Warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= *end) return;
    float sum = 0.f;
    for (int panel = 0; panel < f / block; ++panel)
        sum += swiglu_quantize_panel(dh, z, probabilities, dz, h, q, scales, f, stride, row, panel, lane);
    if (lane == 0) dp[row] = sum;
}

// Cooperating subwarps process different 128-feature panels of one row.
template<int Warps, int Lanes, bool CompactOnly = false>
__global__ void swiglu_backward_subwarp(const BF* dh, const BF* z, const float* probabilities,
    const int* end, BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride, uint8_t* return_packet, const int* inverse, int return_slots, float* compact_dp) {
    constexpr int elements = block / Lanes;
    constexpr int panels_per_warp = 32 / Lanes;
    using Encoded = std::conditional_t<elements == 16, uint4, uint2>;
    const int lane = threadIdx.x % 32, panel_lane = lane % Lanes;
    const int row = blockIdx.x * Warps + threadIdx.x / 32;
    if (row >= *end) return;
    const unsigned full = 0xffffffffu;
    const float probability = probabilities[row];
    float ds = 0.f;
    for (int panel = lane / Lanes; panel < f / block; panel += panels_per_warp) {
        const unsigned active = __activemask();
        const int c = panel * block + panel_lane * elements;
        const int64_t h_offset = int64_t(row) * f + c;
        const int64_t z_offset = int64_t(row) * 2 * f + c;
        float pa[elements], pb[elements];
        float ma = 1.e-10f, mb = 1.e-10f;
        #pragma unroll
        for (int i = 0; i < elements; i += 8) {
            const auto gate = *reinterpret_cast<const uint4*>(z + z_offset + i);
            const auto up = *reinterpret_cast<const uint4*>(z + z_offset + f + i);
            const auto grad = *reinterpret_cast<const uint4*>(dh + h_offset + i);
            const auto* g = reinterpret_cast<const BF*>(&gate);
            const auto* u = reinterpret_cast<const BF*>(&up);
            const auto* d = reinterpret_cast<const BF*>(&grad);
            alignas(16) BF ga[8], gb[8], activation_out[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x = float(g[j]), y = float(u[j]), dy = float(d[j]);
                const float sig = __fdividef(1.f, 1.f + __expf(-x)), silu = x * sig;
                const float activation = silu * y, grad_p = dy * probability;
                ds += activation * dy;
                ga[j] = BF(grad_p * y * sig * (1.f + x * (1.f - sig)));
                gb[j] = BF(grad_p * silu);
                if constexpr (!CompactOnly) activation_out[j] = BF(activation * probability);
                pa[i + j] = float(ga[j]);
                pb[i + j] = float(gb[j]);
                ma = fmaxf(ma, fabsf(pa[i + j]));
                mb = fmaxf(mb, fabsf(pb[i + j]));
            }
            if constexpr (!CompactOnly) {
                if (dz) {
                    *reinterpret_cast<uint4*>(dz + z_offset + i) = *reinterpret_cast<const uint4*>(ga);
                    *reinterpret_cast<uint4*>(dz + z_offset + f + i) = *reinterpret_cast<const uint4*>(gb);
                }
                if (h) *reinterpret_cast<uint4*>(h + h_offset + i) = *reinterpret_cast<const uint4*>(activation_out);
            }
        }
        #pragma unroll
        for (int offset = Lanes / 2; offset > 0; offset /= 2) {
            ma = fmaxf(ma, __shfl_xor_sync(active, ma, offset, Lanes));
            mb = fmaxf(mb, __shfl_xor_sync(active, mb, offset, Lanes));
        }
        const float sa = __fdiv_rn(ma, 448.f), sb = __fdiv_rn(mb, 448.f);
        const float ia = __fdiv_rn(1.f, sa), ib = __fdiv_rn(1.f, sb);
        Encoded qa, qb;
        #pragma unroll
        for (int i = 0; i < elements; i += 4) {
            store_four(reinterpret_cast<uint8_t*>(&qa) + i, pa[i], pa[i+1], pa[i+2], pa[i+3], ia);
            store_four(reinterpret_cast<uint8_t*>(&qb) + i, pb[i], pb[i+1], pb[i+2], pb[i+3], ib);
        }
        *reinterpret_cast<Encoded*>(q + z_offset) = qa;
        *reinterpret_cast<Encoded*>(q + z_offset + f) = qb;
        if (panel_lane == 0) {
            scales[int64_t(panel) * stride + row] = sa;
            scales[int64_t(panel + f / block) * stride + row] = sb;
        }
    }
    for (int sh = 16; sh > 0; sh /= 2) ds += __shfl_xor_sync(full, ds, sh);
    if (lane == 0) {
        if constexpr (CompactOnly) {
            const int slot = inverse[row];
            if (slot >= 0 && slot < return_slots) compact_dp[slot] = ds;
            return;
        }
        dp[row] = ds;
        if (return_packet) {
            const int slot = inverse[row];
            if (slot >= 0 && slot < return_slots) {
                if (compact_dp) compact_dp[slot] = ds;
                else *reinterpret_cast<uint4*>(return_packet + int64_t(slot) * 4112) =
                    make_uint4(0, __float_as_uint(ds), 0, 0);
            }
        }
    }
}

__global__ void quantize_weights(const int64_t* pointers, uint8_t* q, float* scales, int n, int k) {
    __shared__ float maxima[8];
    const int expert = blockIdx.z, nr = blockIdx.y * block, kc = blockIdx.x * block;
    const BF* x = reinterpret_cast<const BF*>(pointers[expert]);
    float peak = 0.f;
    for (int i = 4 * threadIdx.x; i < block * block; i += 4 * blockDim.x) {
        const int64_t offset = int64_t(nr + i / block) * k + kc + i % block;
        const uint2 packed = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&packed);
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(float(v[j])));
    }
    const float scale = block_scale(peak, maxima);
    const float inv = __fdiv_rn(1.f, scale);
    if (threadIdx.x == 0) scales[(expert * (n / block) + blockIdx.y) * (k / block) + blockIdx.x] = scale;
    for (int i = 4 * threadIdx.x; i < block * block; i += 4 * blockDim.x) {
        const int64_t offset = int64_t(nr + i / block) * k + kc + i % block;
        const uint2 packed = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&packed);
        store_four(q + int64_t(expert) * n * k + offset, float(v[0]), float(v[1]), float(v[2]), float(v[3]), inv);
    }
}

__global__ void wgrad_plan(const int* first, const int* second, int* offsets, int experts) {
    // The metadata is tiny. Compute the prefix in one CTA, including empty experts.
    for (int e = threadIdx.x; e <= experts; e += blockDim.x) {
        int tiles = 0;
        for (int i = 0; i < e; ++i) {
            const int count = first[i + 1] - first[i] + (second ? second[i + 1] - second[i] : 0);
            tiles += (count + block - 1) / block;
        }
        offsets[e] = tiles;
    }
}

struct WgradOperand {
    const BF* first;
    const BF* second;
    uint8_t* q;
    float* scales;
    int features;
};

struct CompressedRows {
    const uint8_t* data;
    const float* scales;
    int scale_stride;
    int height;
    const int* inverse;
    const int* offsets;
    uint8_t* expanded;
};

struct CompressedOperand {
    CompressedRows first;
    CompressedRows second;
};

__device__ __forceinline__ uint2 wgrad_decode(CompressedRows rows, int row, int feature, int width, int ft) {
    const auto word = *reinterpret_cast<const uint32_t*>(rows.data + int64_t(row) * width + feature);
    return fp8_blockscale::decode_four(word, rows.scales[int64_t(ft) * rows.scale_stride + row]);
}

struct WgradPack {
    WgradOperand operands[4];
    CompressedOperand compressed[2];
    const float* panel_scales[2];
    const int* first_rows;
    const int* second_rows;
    const int* offsets;
    int experts;
    int phase;
    const float2* scale_table;
    const int* split_offsets;
    int expert_begin, expert_end;
};

__device__ uint4 transpose_fp8_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t lo0 = __byte_perm(a, b, 0x5140), lo1 = __byte_perm(c, d, 0x5140);
    const uint32_t hi0 = __byte_perm(a, b, 0x7362), hi1 = __byte_perm(c, d, 0x7362);
    return make_uint4(__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                      __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632));
}

template<int Bytes>
__device__ __forceinline__ void wgrad_issue_tile(
    uint8_t* destination, const uint8_t* source, int height, int row, int col, int features);

__device__ __forceinline__ void wgrad_wait_fp8_tile();

// Each CTA quantizes one square block and writes both expert-major layouts.
// Keep the BF16 input in registers across the scale reduction.
__device__ __forceinline__ unsigned ceil_scale_exponent(float scale) {
    const unsigned bits = __float_as_uint(scale);
    return min(254u, (bits + 0x007fffffu) >> 23);
}

template<bool Aiu, bool VectorTranspose, int Packed = 0>
__global__ void quantize_weights_both(const int64_t* pointers, uint8_t* q, float* scales,
                                     uint8_t* qt, float* transposed_scales, int n, int k,
                                     uint8_t* packed_scales, uint8_t* packed_transposed) {
    __shared__ float maxima[8];
    __shared__ uint32_t tile[block][block / 4];
    constexpr int rows_per_warp = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = blockIdx.z, nr = blockIdx.y * block, kc = blockIdx.x * block;
    const int row = warp * rows_per_warp, col = 4 * lane;
    const int64_t expert_offset = int64_t(e) * n * k;
    const BF* x = reinterpret_cast<const BF*>(pointers[e]);
    __shared__ __align__(128) BF staged[Aiu ? block * block : 1];
    const bool aligned_aiu = Aiu && reinterpret_cast<uintptr_t>(x) % 128 == 0;
    if (aligned_aiu) {
        wgrad_issue_tile<2>(reinterpret_cast<uint8_t*>(staged), reinterpret_cast<const uint8_t*>(x), n, nr, kc, k);
        wgrad_wait_fp8_tile();
    }
    uint2 input[rows_per_warp];
    float peak = 0.f;
    #pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        if (aligned_aiu)
            input[r] = *reinterpret_cast<const uint2*>(staged + (row + r) * block + col);
        else
            input[r] = *reinterpret_cast<const uint2*>(x + int64_t(nr + row + r) * k + kc + col);
        const auto* values = reinterpret_cast<const BF*>(&input[r]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) peak = fmaxf(peak, fabsf(float(values[c])));
    }
    const float norm = block_scale(peak, maxima);
    const unsigned exponent = Packed == 1 ? ceil_scale_exponent(norm) : 0u;
    const float scale = Packed == 1 ? __uint_as_float(exponent << 23) : Packed == 2 ? float(BF(norm)) : norm;
    const float inv = Packed == 1 ? __uint_as_float((254u - exponent) << 23) : __fdiv_rn(1.f, scale);
    if (threadIdx.x == 0) {
        const int regular = (e * (n / block) + blockIdx.y) * (k / block) + blockIdx.x;
        const int transposed = (e * (k / block) + blockIdx.x) * (n / block) + blockIdx.y;
        scales[regular] = scale;
        transposed_scales[transposed] = scale;
        if constexpr (Packed == 1) {
            packed_scales[regular] = exponent;
            packed_transposed[transposed] = exponent;
        } else if constexpr (Packed == 2) {
            reinterpret_cast<BF*>(packed_scales)[regular] = BF(scale);
            reinterpret_cast<BF*>(packed_transposed)[transposed] = BF(scale);
        }
    }
    #pragma unroll
    for (int r = 0; r < rows_per_warp; r += 4) {
        uint32_t words[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto* v = reinterpret_cast<const BF*>(&input[r + j]);
            words[j] = uint32_t(pack_pair(float(v[0]) * inv, float(v[1]) * inv))
                     | (uint32_t(pack_pair(float(v[2]) * inv, float(v[3]) * inv)) << 16);
            const int64_t offset = expert_offset + int64_t(nr + row + r + j) * k + kc + col;
            *reinterpret_cast<uint32_t*>(q + offset) = words[j];
        }
        const uint4 columns = transpose_fp8_quad(words[0], words[1], words[2], words[3]);
        const auto* packed = reinterpret_cast<const uint32_t*>(&columns);
        #pragma unroll
        for (int c = 0; c < 4; ++c) tile[col + c][((row + r) / 4) ^ lane] = packed[c];
    }
    __syncthreads();
    if constexpr (VectorTranspose) {
        constexpr int vectors_per_row = block / 16;
        #pragma unroll
        for (int i = threadIdx.x; i < block * vectors_per_row; i += 256) {
            const int c = i / vectors_per_row, word = (i % vectors_per_row) * 4;
            const int swizzle = c / 4;
            const auto value = make_uint4(tile[c][word ^ swizzle], tile[c][(word + 1) ^ swizzle],
                                          tile[c][(word + 2) ^ swizzle], tile[c][(word + 3) ^ swizzle]);
            const int64_t offset = expert_offset + int64_t(kc + c) * n + nr + 4 * word;
            *reinterpret_cast<uint4*>(qt + offset) = value;
        }
    } else {
        #pragma unroll
        for (int c = warp; c < block; c += 8) {
            const int64_t offset = expert_offset + int64_t(kc + c) * n + nr + 4 * lane;
            *reinterpret_cast<uint32_t*>(qt + offset) = tile[c][lane ^ (c / 4)];
        }
    }
}

// PR128's feature-column pack retains BF16 samples in registers, then
// transposes packed bytes using a bank-swizzled shared tile.
// BF16-derived maxima can index a small table of the exact two RN divisions
// used by the PR128 quantizer. This trades divisions for a read-only lookup.
__global__ void build_wgrad_scale_table(float2* table) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const float peak = fmaxf(__uint_as_float(index << 16), 1.e-10f);
    const float scale = __fdiv_rn(peak, 448.f);
    table[index] = make_float2(scale, __fdiv_rn(1.f, scale));
}

template<bool UseTable>
__device__ __forceinline__ float2 wgrad_normalization(float peak, const float2* table) {
    if constexpr (UseTable) {
        const unsigned index = peak <= 1.e-10f ? 0 : (__float_as_uint(peak) >> 16) & 0x7fff;
        return table[index];
    } else {
        const float scale = __fdiv_rn(peak, 448.f);
        return make_float2(scale, __fdiv_rn(1.f, scale));
    }
}



template<int Packed>
__device__ __forceinline__ void store_wgrad_scale(float* target, int64_t index, float scale) {
    if constexpr (Packed == 1)
        reinterpret_cast<uint8_t*>(target)[index] = __float_as_uint(scale) >> 23;
    else if constexpr (Packed == 2)
        reinterpret_cast<BF*>(target)[index] = BF(scale);
    else
        target[index] = scale;
}

template<bool UseTable, int Packed>
__device__ __forceinline__ float2 normalize_wgrad_block(float peak, const float2* table) {
    if constexpr (Packed == 1) {
        static_assert(!UseTable);
        const unsigned exponent = ceil_scale_exponent(__fdiv_rn(peak, 448.f));
        return make_float2(__uint_as_float(exponent << 23), __uint_as_float((254u - exponent) << 23));
    }
    if constexpr (Packed == 2) {
        static_assert(!UseTable);
        const float scale = float(BF(__fdiv_rn(peak, 448.f)));
        return make_float2(scale, __fdiv_rn(1.f, scale));
    }
    return wgrad_normalization<UseTable>(peak, table);
}

__global__ void round_shared_scales_ue8m0(float* scales, int count) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < count)
        scales[i] = __uint_as_float(ceil_scale_exponent(scales[i]) << 23);
}

__global__ void pack_panel_scales_ue8m0(const float* scales, uint8_t* exponent, int count) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < count) exponent[i] = __float_as_uint(scales[i]) >> 23;
}

// Same linear 2D AIU load as DeepGEMM's PPU1.5 copy atom. The source
// is local device memory and a CTA only takes this path for a complete tile.
template<int Bytes>
__device__ __forceinline__ void wgrad_issue_tile(
    uint8_t* destination, const uint8_t* source, int height, int row, int col, int features) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    if (threadIdx.x == 0) {
        const int64_t row_stride = int64_t(features) * Bytes;
        const int64_t tensor_stride = row_stride * height;
        if constexpr (Bytes == 1) {
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8"
                "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
                :: "r"(destination), "l"(source), "r"(features), "r"(height),
                "r"(1), "r"(block), "r"(block), "r"(1), "l"(row_stride), "l"(tensor_stride),
                "r"(col), "r"(row), "r"(0), "r"(0) : "memory");
        } else {
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
                "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
                :: "r"(destination), "l"(source), "r"(features), "r"(height),
                "r"(1), "r"(block), "r"(block), "r"(1), "l"(row_stride), "l"(tensor_stride),
                "r"(col), "r"(row), "r"(0), "r"(1) : "memory");
        }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
#else
    constexpr int words_per_row = block * Bytes / 4;
    auto* words = reinterpret_cast<uint32_t*>(destination);
    for (int index = threadIdx.x; index < block * words_per_row; index += blockDim.x) {
        const int tile_row = index / words_per_row, tile_col = index % words_per_row * 4;
        words[index] = *reinterpret_cast<const uint32_t*>(
            source + (int64_t(row + tile_row) * features + col) * Bytes + tile_col);
    }
#endif
}

__device__ __forceinline__ void wgrad_wait_fp8_tile() {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

template<bool PerRow, int Warps, bool UseTable, bool Decode = false, int StoreWords = 1, bool Aiu = false, bool PrefetchScales = false, bool ReuseScale = false, bool CompactAScale = false, bool ShareScratch = false, bool DirectDecode = false, bool MappedWire = false, int PeakMode = 0, int PackedScales = 0, bool PowerOfTwoInput = false>
__device__ __forceinline__ void quantize_wgrad_tile(WgradOperand operand, int first_start, int first_count,
                                     int second_start, int second_count, int base, int length,
                                     int kt, int ft, const float2* table, CompressedOperand compressed = {}, int first_height = 0, int second_height = 0,
                                     const float* panel_scales = nullptr) {
    static_assert(!MappedWire || (ReuseScale && !Aiu));
    constexpr int warps = Warps, rows = block / warps;
    constexpr bool BlockPeak = PeakMode == 1, RowScalePeak = PeakMode == 2;
    static_assert(!PeakMode || (!PerRow && CompactAScale && DirectDecode && !ReuseScale));
    static_assert(!RowScalePeak || (Aiu && !ShareScratch && !PrefetchScales));
    __shared__ float maxima[PeakMode ? 1 : warps][PeakMode ? 1 : block];
    __shared__ float inverse[PeakMode ? 1 : block], groups[BlockPeak ? warps : 4];
    __shared__ float row_scales[RowScalePeak ? block : 1];
    static_assert(!ShareScratch || (Aiu && !ReuseScale));
    __shared__ uint32_t transpose_buffer[ShareScratch ? 1 : block][block / 4];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int feature = ft * block + lane * 4;
    const int features = operand.features;
    __shared__ __align__(128) uint8_t staged[Aiu ? block * block * (Decode ? 1 : 2) : 1];
    // The CTA reduction barrier ends the lifetime of the BF16 staging loads.
    uint32_t (*tile)[block / 4] = ShareScratch
        ? reinterpret_cast<uint32_t (*)[block / 4]>(staged) : transpose_buffer;
    bool full = false;
    CompressedRows local{};
    int start = 0;
    bool first_source = false;
    float input_scales[PrefetchScales ? rows : 1];
    if constexpr (Aiu) {
        const int begin = kt * block;
        if (begin + block <= first_count) {
            full = true;
            first_source = true;
            local = compressed.first;
            start = first_start + begin;
        } else if (begin >= first_count && begin + block <= first_count + second_count) {
            full = true;
            local = compressed.second;
            start = second_start + begin - first_count;
        }
        if (full) {
            if constexpr (Decode) {
                wgrad_issue_tile<1>(staged, local.data, local.height, start, ft * block, features);
            } else {
                const auto* input = reinterpret_cast<const uint8_t*>(first_source ? operand.first : operand.second);
                wgrad_issue_tile<2>(staged, input, first_source ? first_height : second_height,
                                   start, ft * block, features);
            }
            if constexpr (PrefetchScales) {
                const float* scale = local.scales + int64_t(ft) * local.scale_stride + start + warp * rows;
                #pragma unroll
                for (int r = 0; r < rows; ++r) input_scales[r] = scale[r];
            }
            if constexpr (!RowScalePeak) wgrad_wait_fp8_tile();
        }
    }
    if constexpr (RowScalePeak) {
        // The native row cast maps every finite, non-floor panel's maximum
        // to 448. Recover the per-row decoded maxima without reading the
        // FP8 bytes. The floor protects zero and sub-floor source panels.
        if (warp == 0) {
            float max_scale = 0.f;
            #pragma unroll
            for (int row = lane; row < block; row += 32) {
                const int token = kt * block + row;
                float scale = 0.f;
                if (full) {
                    scale = local.scales[int64_t(ft) * local.scale_stride + start + row];
                } else if (token < first_count + second_count) {
                    const bool first = token < first_count;
                    const auto source = first ? compressed.first : compressed.second;
                    const int index = first ? first_start + token : second_start + token - first_count;
                    scale = source.scales[int64_t(ft) * source.scale_stride + index];
                }
                row_scales[row] = scale;
                max_scale = fmaxf(max_scale, isfinite(scale) ? scale : 0.f);
            }
            max_scale = warp_max(max_scale);
            if (lane == 0) {
                const float peak = fmaxf(1.e-10f, max_scale * 448.f);
                const float2 norm = normalize_wgrad_block<UseTable, PackedScales>(peak, table);
                inverse[0] = norm.y;
                store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * (features / block) + ft, norm.x);
            }
        }
        if (full) wgrad_wait_fp8_tile();
        else __syncthreads();
    }
    float inv[4];
    float values[(ReuseScale || RowScalePeak) ? 1 : rows][4];
    if constexpr (ReuseScale) {
        if constexpr (CompactAScale) {
            if (threadIdx.x == 0)
                store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * (features / block) + ft, panel_scales[ft]);
        } else if constexpr (PerRow) {
            if (threadIdx.x < block)
                store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * features + ft * block + threadIdx.x, panel_scales[ft]);
        } else {
            if (threadIdx.x == 0)
                store_wgrad_scale<PackedScales>(operand.scales, int64_t(base) * (features / block) + ft * length + kt, panel_scales[ft]);
        }
    } else if constexpr (!RowScalePeak) {
        float peak[4] = {1.e-10f, 1.e-10f, 1.e-10f, 1.e-10f};
    #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int token = kt * block + warp * rows + r;
            if constexpr (DirectDecode || PowerOfTwoInput) {
                const int row = warp * rows + r;
                uint32_t word = 0;
                float scale = 0.f;
                if (full) {
                    word = *reinterpret_cast<const uint32_t*>(staged + row * block + lane * 4);
                    scale = PrefetchScales ? input_scales[r] :
                        local.scales[int64_t(ft) * local.scale_stride + start + row];
                } else if (token < first_count + second_count) {
                    const bool first = token < first_count;
                    const auto source = first ? compressed.first : compressed.second;
                    const int src_row = first ? first_start + token : second_start + token - first_count;
                    word = *reinterpret_cast<const uint32_t*>(source.data + int64_t(src_row) * features + feature);
                    scale = source.scales[int64_t(ft) * source.scale_stride + src_row];
                }
                const float2 lo = fp8_blockscale::decode_pair(uint16_t(word));
                const float2 hi = fp8_blockscale::decode_pair(uint16_t(word >> 16));
                const float decoded[] = {lo.x * scale, lo.y * scale, hi.x * scale, hi.y * scale};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float value = decoded[c];
                    if constexpr (PowerOfTwoInput) {
                        const unsigned bits = __float_as_uint(scale);
                        // An E4M3 value times a normal power of two fits in
                        // BF16 exactly when the result stays in the normal range.
                        if (bits != 0 && (bits < (10u << 23) || bits > (245u << 23) ||
                                          (bits & 0x007fffffu) != 0))
                            value = float(BF(value));
                    }
                    values[r][c] = value;
                    peak[c] = fmaxf(peak[c], fabsf(value));
                }
                continue;
            }
            uint2 payload{0, 0};
            if (full) {
                const int row = warp * rows + r;
                if constexpr (Decode) {
                    const auto word = *reinterpret_cast<const uint32_t*>(staged + row * block + lane * 4);
                    const float scale = PrefetchScales ? input_scales[r] :
                        local.scales[int64_t(ft) * local.scale_stride + start + row];
                    payload = fp8_blockscale::decode_four(word, scale);
                } else {
                    payload = *reinterpret_cast<const uint2*>(staged + (row * block + lane * 4) * sizeof(BF));
                }
            } else if (token < first_count) {
                const int row = first_start + token;
                if constexpr (Decode) payload = wgrad_decode(compressed.first, row, feature, features, ft);
                else payload = *reinterpret_cast<const uint2*>(operand.first + int64_t(row) * features + feature);
            } else if (token < first_count + second_count) {
                const int row = second_start + token - first_count;
                if constexpr (Decode) payload = wgrad_decode(compressed.second, row, feature, features, ft);
                else payload = *reinterpret_cast<const uint2*>(operand.second + int64_t(row) * features + feature);
            }
            const BF* bf = reinterpret_cast<const BF*>(&payload);
        #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = float(bf[c]);
                values[r][c] = v;
                peak[c] = fmaxf(peak[c], fabsf(v));
            }
        }
        if constexpr (BlockPeak) {
            const float warp_peak = warp_max(fmaxf(fmaxf(peak[0], peak[1]), fmaxf(peak[2], peak[3])));
            if (lane == 0) groups[warp] = warp_peak;
            __syncthreads();
            if (warp == 0) {
                const float panel_peak = warp_max(lane < warps ? groups[lane] : 0.f);
                if (lane == 0) {
                    const float2 norm = normalize_wgrad_block<UseTable, PackedScales>(panel_peak, table);
                    inverse[0] = norm.y;
                    store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * (features / block) + ft, norm.x);
                }
            }
            __syncthreads();
        } else {
    #pragma unroll
            for (int c = 0; c < 4; ++c) maxima[warp][lane * 4 + c] = peak[c];
            __syncthreads();
            if (threadIdx.x < block) {
                const int f = threadIdx.x;
                float all = 1.e-10f;
        #pragma unroll
                for (int w = 0; w < warps; ++w) all = fmaxf(all, maxima[w][f]);
                if constexpr (PerRow) {
                    const float2 norm = normalize_wgrad_block<UseTable, PackedScales>(all, table);
                    inverse[f] = norm.y;
                    store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * features + ft * block + f, norm.x);
                } else {
                    all = warp_max(all);
                    if (lane == 0) groups[warp] = all;
                }
            }
            __syncthreads();
            if constexpr (!PerRow) {
                if (threadIdx.x == 0) {
                    const float peak = fmaxf(fmaxf(groups[0], groups[1]), fmaxf(groups[2], groups[3]));
                    const float2 norm = normalize_wgrad_block<UseTable, PackedScales>(peak, table);
                    inverse[0] = norm.y;
                    if constexpr (CompactAScale)
                        store_wgrad_scale<PackedScales>(operand.scales, int64_t(base + kt) * (features / block) + ft, norm.x);
                    else
                        store_wgrad_scale<PackedScales>(operand.scales, int64_t(base) * (features / block) + ft * length + kt, norm.x);
                }
                __syncthreads();
            }
        }
    #pragma unroll
        for (int c = 0; c < 4; ++c) inv[c] = inverse[PerRow ? lane * 4 + c : 0];
    }
    #pragma unroll
    for (int r = 0; r < rows; r += 4) {
        uint32_t packed[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (ReuseScale) {
                const int row = warp * rows + r + j, token = kt * block + row;
                if (full) {
                    packed[j] = *reinterpret_cast<const uint32_t*>(staged + row * block + lane * 4);
                } else if (token < first_count + second_count) {
                    const bool first = token < first_count;
                    const auto source = first ? compressed.first : compressed.second;
                    const int grouped = first ? first_start + token : second_start + token - first_count;
                    int64_t byte_offset;
                    if constexpr (MappedWire) {
                        byte_offset = int64_t(source.offsets[source.inverse[grouped]]) * sizeof(BF);
                    } else {
                        byte_offset = int64_t(grouped) * features;
                    }
                    packed[j] = *reinterpret_cast<const uint32_t*>(source.data + byte_offset + feature);
                    if constexpr (MappedWire) {
                        if (source.expanded && !first)
                            *reinterpret_cast<uint32_t*>(source.expanded + int64_t(grouped) * features + feature) = packed[j];
                    }
                } else {
                    packed[j] = 0;
                }
            } else if constexpr (RowScalePeak) {
                const int row = warp * rows + r + j, token = kt * block + row;
                uint32_t word = 0;
                if (full) {
                    word = *reinterpret_cast<const uint32_t*>(staged + row * block + lane * 4);
                } else if (token < first_count + second_count) {
                    const bool first = token < first_count;
                    const auto source = first ? compressed.first : compressed.second;
                    const int index = first ? first_start + token : second_start + token - first_count;
                    word = *reinterpret_cast<const uint32_t*>(source.data + int64_t(index) * features + feature);
                }
                const float2 lo = fp8_blockscale::decode_pair(uint16_t(word));
                const float2 hi = fp8_blockscale::decode_pair(uint16_t(word >> 16));
                const float scale = row_scales[row], inv_scale = inverse[0];
                if constexpr (PackedScales == 1) {
                    const float adjusted_scale = scale * inv_scale;
                    packed[j] = uint32_t(pack_pair(lo.x * adjusted_scale, lo.y * adjusted_scale))
                              | (uint32_t(pack_pair(hi.x * adjusted_scale, hi.y * adjusted_scale)) << 16);
                } else {
                    packed[j] = uint32_t(pack_pair((lo.x * scale) * inv_scale, (lo.y * scale) * inv_scale))
                              | (uint32_t(pack_pair((hi.x * scale) * inv_scale, (hi.y * scale) * inv_scale)) << 16);
                }
            } else {
                packed[j] = uint32_t(pack_pair(values[r + j][0] * inv[0], values[r + j][1] * inv[1]))
                          | (uint32_t(pack_pair(values[r + j][2] * inv[2], values[r + j][3] * inv[3])) << 16);
            }
        }
        const uint4 words = transpose_fp8_quad(packed[0], packed[1], packed[2], packed[3]);
        const auto* bytes = reinterpret_cast<const uint32_t*>(&words);
        const int word = (warp * rows + r) / 4;
        #pragma unroll
        for (int c = 0; c < 4; ++c) tile[lane * 4 + c][word ^ lane] = bytes[c];
    }
    __syncthreads();
    constexpr int threads = Warps * 32, words_per_column = block / 4;
    #pragma unroll
    for (int j = 0; j < rows / StoreWords; ++j) {
        const int idx = (j * threads + threadIdx.x) * StoreWords;
        const int f = idx / words_per_column, word = idx % words_per_column, swizzle = f / 4;
        const int64_t dest = int64_t(base) * features * block
                           + int64_t(ft * block + f) * length * block + kt * block + word * 4;
        if constexpr (StoreWords == 4) {
            const auto result = make_uint4(tile[f][word ^ swizzle], tile[f][(word + 1) ^ swizzle],
                                           tile[f][(word + 2) ^ swizzle], tile[f][(word + 3) ^ swizzle]);
            *reinterpret_cast<uint4*>(operand.q + dest) = result;
        } else if constexpr (StoreWords == 2) {
            const auto result = make_uint2(tile[f][word ^ swizzle], tile[f][(word + 1) ^ swizzle]);
            *reinterpret_cast<uint2*>(operand.q + dest) = result;
        } else {
            *reinterpret_cast<uint32_t*>(operand.q + dest) = tile[f][word ^ swizzle];
        }
    }
}

template<int Warps, bool UseTable, bool Decode = false, int SingleMode = -1, int StoreWords = 1, bool Aiu = false, bool PrefetchScales = false, bool ReuseScale = false, bool CompactAScale = false, bool ShareScratch = false, bool DirectDecode = false, bool MappedWire = false, bool SplitTiles = false, bool ExpertRange = false, int PeakMode = 0, int PackedScales = 0, bool PowerOfTwoInput = false>
__global__ void quantize_wgrad(WgradPack p) {
    const auto prefix = [&](int expert) {
        if constexpr (!SplitTiles) return p.offsets[expert];
        return p.phase == 1 ? p.split_offsets[expert] : p.offsets[expert] - p.split_offsets[expert];
    };
    int lo = ExpertRange ? p.expert_begin : 0;
    int hi = ExpertRange ? p.expert_end : p.experts;
    const int tile = ExpertRange ? p.offsets[lo] + blockIdx.x : blockIdx.x;
    if (tile >= prefix(hi)) return;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (tile < prefix(mid)) hi = mid;
        else lo = mid;
    }
    const int token_tile = SplitTiles
        ? p.offsets[lo] + tile - prefix(lo) + (p.phase == 2 ? p.split_offsets[lo + 1] - p.split_offsets[lo] : 0)
        : tile;
    int mode = SingleMode < 0 ? 0 : SingleMode, ft = blockIdx.y;
    if constexpr (SingleMode < 0) {
        while (ft >= p.operands[mode].features / block) {
            ft -= p.operands[mode].features / block;
            ++mode;
        }
    }
    const int first = p.first_rows[lo], first_count = p.first_rows[lo + 1] - first;
    const int second = p.second_rows ? p.second_rows[lo] : 0;
    const int second_count = p.second_rows ? p.second_rows[lo + 1] - second : 0;
    const int base = p.offsets[lo], length = p.offsets[lo + 1] - base;
    const bool needs_second = second_count > 0 && (token_tile - base + 1) * block > first_count;
    if ((p.phase == 1 && needs_second) || (p.phase == 2 && !needs_second)) return;
    if constexpr (ReuseScale) {
        constexpr bool per_row = SingleMode == 2;
        quantize_wgrad_tile<per_row, Warps, false, true, StoreWords, Aiu, false, true, CompactAScale, false, false, MappedWire, 0, PackedScales>(
            p.operands[SingleMode], first, first_count, second, second_count, base, length,
            token_tile - base, ft, nullptr, p.compressed[SingleMode - 1], 0, 0,
            p.panel_scales[SingleMode - 1]);
        return;
    }
    if constexpr (Decode) {
        if constexpr (SingleMode == 0) {
            quantize_wgrad_tile<!CompactAScale, Warps, false, true, StoreWords, true, PrefetchScales, false, CompactAScale, ShareScratch, DirectDecode, false, PeakMode, PackedScales>(
                p.operands[0], first, first_count, second, second_count, base, length,
                token_tile - base, ft, nullptr, p.compressed[0]);
            return;
        }
        if (mode == 1) {
            quantize_wgrad_tile<false, Warps, UseTable, true, StoreWords, Aiu, PrefetchScales, false, false, ShareScratch, false, false, 0, 0, PowerOfTwoInput>(p.operands[mode], first, first_count,
                second, second_count, base, length, token_tile - base, ft, p.scale_table, p.compressed[0]);
            return;
        }
        if (mode == 2) {
            quantize_wgrad_tile<true, Warps, UseTable, true, StoreWords, Aiu, PrefetchScales, false, false, ShareScratch, false, false, 0, 0, PowerOfTwoInput>(p.operands[mode], first, first_count,
                second, second_count, base, length, token_tile - base, ft, p.scale_table, p.compressed[1]);
            return;
        }
    }
    if constexpr (Aiu && !Decode) {
        quantize_wgrad_tile<SingleMode % 2 == 0, Warps, UseTable, false, StoreWords, true, false, false, false, ShareScratch, false, false, 0, PackedScales>(
            p.operands[mode], first, first_count, second, second_count, base, length,
            token_tile - base, ft, p.scale_table, {}, p.first_rows[p.experts], p.second_rows[p.experts]);
        return;
    }
    if (mode % 2 == 0)
        quantize_wgrad_tile<true, Warps, UseTable, false, StoreWords>(p.operands[mode], first, first_count, second, second_count,
                                  base, length, token_tile - base, ft, p.scale_table);
    else
        quantize_wgrad_tile<false, Warps, UseTable, false, StoreWords>(p.operands[mode], first, first_count, second, second_count,
                                   base, length, token_tile - base, ft, p.scale_table);
}

__global__ void transpose_fp8(const uint8_t* source, uint8_t* output, int rows, int cols) {
    __shared__ uint8_t tile[32][33];
    const int x = threadIdx.x % 32, y = threadIdx.x / 32;
    const int64_t base = int64_t(blockIdx.z) * rows * cols;
    #pragma unroll
    for (int i = 0; i < 32; i += 4)
        tile[y + i][x] = source[base + int64_t(blockIdx.y * 32 + y + i) * cols + blockIdx.x * 32 + x];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; i += 4)
        output[base + int64_t(blockIdx.x * 32 + y + i) * rows + blockIdx.y * 32 + x] = tile[x][y + i];
}

void check(const torch::Tensor& x, torch::ScalarType dtype) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dtype,
                "expected a contiguous device tensor with the required dtype");
}

// Reduce each 128-channel panel across local rows. The caller can
// all-reduce these maxima before constructing one shared panel scale.
__global__ void reduce_wire_panel_max(const BF* input, uint32_t* maxima, int rows, int width) {
    __shared__ float warp_peaks[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int c = blockIdx.x * block + 4 * lane;
    const int begin = blockIdx.y * 128;
    float peak = 0.f;
    for (int row = begin + warp; row < rows && row < begin + 128; row += 8) {
        const auto data = *reinterpret_cast<const uint2*>(input + int64_t(row) * width + c);
        const auto* v = reinterpret_cast<const BF*>(&data);
        #pragma unroll
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(float(v[j])));
    }
    peak = warp_max(peak);
    if (lane == 0) warp_peaks[warp] = peak;
    __syncthreads();
    if (warp == 0) {
        peak = warp_max(lane < 8 ? warp_peaks[lane] : 0.f);
        if (lane == 0) atomicMax(maxima + blockIdx.x, __float_as_uint(peak));
    }
}

template<int Values, int Rows>
__global__ void reduce_packed_wire_panel_max(const BF* input, uint32_t* maxima, int rows, int width) {
    constexpr int lanes_per_row = block / Values, rows_per_step = 256 / lanes_per_row;
    using Load = std::conditional_t<Values == 4, uint2, uint4>;
    __shared__ float warp_peaks[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int column = blockIdx.x * block + (threadIdx.x % lanes_per_row) * Values;
    const int first = blockIdx.y * Rows;
    uint32_t packed_peak = 0;
    for (int row = first + threadIdx.x / lanes_per_row; row < min(rows, first + Rows); row += rows_per_step) {
        const auto data = *reinterpret_cast<const Load*>(input + int64_t(row) * width + column);
        const auto* words = reinterpret_cast<const uint32_t*>(&data);
        #pragma unroll
        for (int word = 0; word < Values / 2; ++word) {
            const auto abs = words[word] & 0x7fff7fffu;
            const auto finite_or_inf = __vcmpleu2(abs, 0x7f807f80u);
            packed_peak = __vmaxu2(packed_peak, abs & finite_or_inf);
        }
    }
    const unsigned peak_bits = max(packed_peak & 0xffffu, packed_peak >> 16) << 16;
    const float peak = warp_max(__uint_as_float(peak_bits));
    if (lane == 0) warp_peaks[warp] = peak;
    __syncthreads();
    if (warp == 0) {
        const float panel = warp_max(lane < 8 ? warp_peaks[lane] : 0.f);
        if (lane == 0) atomicMax(maxima + blockIdx.x, __float_as_uint(panel));
    }
}

torch::Tensor wire_panel_max(torch::Tensor x, int packed) {
    check(x, torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % block == 0, "invalid FP8 wire panel input");
    c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::zeros({x.size(1) / block}, x.options().dtype(torch::kFloat32));
    TORCH_CHECK(packed >= 0 && packed <= 4, "Invalid packed panel maximum schedule");
    if (x.size(0)) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto* source = x.data_ptr<BF>();
        auto* maxima = reinterpret_cast<uint32_t*>(output.data_ptr<float>());
        const int cols = x.size(1) / block, rows = x.size(0);
        switch (packed) {
            case 1:
                reduce_packed_wire_panel_max<4, 128><<<dim3(cols, (rows + 127) / 128), 256, 0, stream>>>(source, maxima, rows, x.size(1));
                break;
            case 2:
                reduce_packed_wire_panel_max<8, 128><<<dim3(cols, (rows + 127) / 128), 256, 0, stream>>>(source, maxima, rows, x.size(1));
                break;
            case 3:
                reduce_packed_wire_panel_max<4, 256><<<dim3(cols, (rows + 255) / 256), 256, 0, stream>>>(source, maxima, rows, x.size(1));
                break;
            case 4:
                reduce_packed_wire_panel_max<8, 256><<<dim3(cols, (rows + 255) / 256), 256, 0, stream>>>(source, maxima, rows, x.size(1));
                break;
            default:
                reduce_wire_panel_max<<<dim3(cols, (rows + 127) / 128), 256, 0, stream>>>(source, maxima, rows, x.size(1));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

template<bool PanelScale = false>
__global__ void encode_wire_tokens(const BF* x, uint8_t* wire, int m, int k, int stride, const float* scales) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= m) return;
    const int c = blockIdx.y * block;
    auto* packet = wire + int64_t(row) * stride;
    const BF* source = x + int64_t(row) * k + c;
    auto* scale_out = reinterpret_cast<float*>(packet + k) + blockIdx.y;
    if constexpr (PanelScale) {
        const auto data = *reinterpret_cast<const uint2*>(source + lane * 4);
        const auto* v = reinterpret_cast<const BF*>(&data);
        const float scale = scales[blockIdx.y];
        store_four(packet + c + lane * 4, float(v[0]), float(v[1]), float(v[2]), float(v[3]),
                   __fdiv_rn(1.f, scale));
        if (lane == 0) *scale_out = scale;
    } else {
        fp8_blockscale::copy_quantize(source, nullptr, packet + c, scale_out, lane);
    }
}

// BF16 occupies the high half of its corresponding FP32 bit pattern.
__device__ __forceinline__ void expand_router_values(const BF* source, float* output) {
    const auto data = *reinterpret_cast<const uint4*>(source);
    auto* lanes = reinterpret_cast<uint4*>(output);
    lanes[0] = make_uint4(data.x << 16, data.x & 0xffff0000u,
                          data.y << 16, data.y & 0xffff0000u);
    lanes[1] = make_uint4(data.z << 16, data.z & 0xffff0000u,
                          data.w << 16, data.w & 0xffff0000u);
}

constexpr int router_cast_threads = 512;

__global__ void router_cast_kernel(const BF* source, float* output, int64_t size) {
    const int64_t offset = (int64_t(blockIdx.x) * router_cast_threads + threadIdx.x) * 8;
    if (offset < size) expand_router_values(source + offset, output + offset);
}

void router_cast_fp32(torch::Tensor x, torch::Tensor out) {
    check(x, torch::kBFloat16);
    check(out, torch::kFloat32);
    TORCH_CHECK(x.sizes() == out.sizes() && x.device() == out.device(),
                "FP32 cast must preserve the input shape and device");
    TORCH_CHECK(x.numel() % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(uint4) == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(uint4) == 0,
                "FP32 cast requires aligned vectors");
    if (!x.numel()) return;
    c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int values_per_cta = router_cast_threads * 8;
    router_cast_kernel<<<(x.numel() + values_per_cta - 1) / values_per_cta, router_cast_threads, 0, stream>>>(
        x.data_ptr<BF>(), out.data_ptr<float>(), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void remap_dy_offsets(const int* source, int* output, int size,
                                 int old_stride, int new_stride, int old_width, int new_width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size) return;
    const int value = source[row];
    if (value < 0) {
        output[row] = value;
        return;
    }
    output[row] = value / old_stride * new_stride + value % old_stride / old_width * new_width;
}

torch::Tensor encode_wire(torch::Tensor x, std::optional<torch::Tensor> panel_scales) {
    check(x, torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % block == 0, "invalid FP8 wire token input");
    c10::cuda::CUDAGuard guard(x.device());
    const int m = x.size(0), k = x.size(1), stride = k + k / block * sizeof(float);
    TORCH_CHECK(stride % 16 == 0, "FP8 wire token stride must be 16-byte aligned");
    auto result = torch::empty({m, stride / 2}, x.options());
    const auto launch = [&](auto tag) {
        encode_wire_tokens<decltype(tag)::value>
            <<<dim3((m + 3) / 4, k / block), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
                x.data_ptr<BF>(), reinterpret_cast<uint8_t*>(result.data_ptr()), m, k, stride,
                panel_scales ? panel_scales->data_ptr<float>() : nullptr);
    };
    if (panel_scales) {
        check(*panel_scales, torch::kFloat32);
        TORCH_CHECK(panel_scales->numel() == k / block && panel_scales->device() == x.device(),
                    "invalid shared FP8 wire scales");
    }
    if (m) {
        if (panel_scales) launch(std::true_type{});
        else launch(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

void encode_wire_into_packets(torch::Tensor x, torch::Tensor offsets, torch::Tensor packets,
                              int lanes, int chunk, std::optional<torch::Tensor> panel_scales, bool omit_scales, bool power_of_two) {
    check(x, torch::kBFloat16);
    check(offsets, torch::kInt32);
    check(packets, torch::kUInt8);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % 512 == 0
                && offsets.dim() == 2 && offsets.size(0) == x.size(0)
                && offsets.size(1) > 0 && offsets.size(1) <= 8 && packets.dim() == 3
                && packets.numel() % 32 == 0 && packets.numel() / 2 <= INT_MAX
                && x.device() == offsets.device() && x.device() == packets.device(),
                "invalid FP8 wire destinations");
    TORCH_CHECK(chunk == -1 || (packets.size(0) == 2 && (chunk == 0 || chunk == 1)),
                "individual FP8 wire packing requires two chunks");
    TORCH_CHECK(lanes == 8 || lanes == 16 || lanes == 32, "invalid FP8 wire lane count");
    if (panel_scales) {
        check(*panel_scales, torch::kFloat32);
        TORCH_CHECK(panel_scales->numel() == x.size(1) / block && panel_scales->device() == x.device(),
                    "invalid shared FP8 scatter scales");
    }
    TORCH_CHECK((!omit_scales && !power_of_two) || panel_scales, "Compact wire requires shared panel scales");
    const int format = fp8_blockscale::token_scale_format();
    TORCH_CHECK(!format || (!panel_scales && !omit_scales && x.size(1) % 2048 == 0),
                "Packed per-token scales require aligned rows with a scale for each token panel");
    const int last = packets.numel() / 2, half = last / 2;
    const int lower = chunk == 1 ? half : 0, upper = chunk == 0 ? half : last;
    const int64_t tiles = x.size(0) * (x.size(1) / block);
    if (tiles == 0) return;
    c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto launch = [&](auto tag, auto shared, auto omit, auto packed) {
        constexpr int lane_count = decltype(tag)::value;
        constexpr int groups = 128 / lane_count;
        fp8_blockscale::encode_and_scatter_wire<lane_count, decltype(shared)::value, decltype(omit)::value, decltype(packed)::value>
            <<<(tiles + groups - 1) / groups, 128, 0, stream>>>(
                x.data_ptr<BF>(), offsets.data_ptr<int>(), packets.data_ptr<uint8_t>(),
                x.size(0), x.size(1), offsets.size(1), lower, upper,
                panel_scales ? panel_scales->data_ptr<float>() : nullptr, format);
    };
    const auto select = [&](auto lanes_tag) {
        if (power_of_two && omit_scales)
            launch(lanes_tag, std::true_type{}, std::true_type{}, std::true_type{});
        else if (power_of_two)
            launch(lanes_tag, std::true_type{}, std::false_type{}, std::true_type{});
        else if (omit_scales)
            launch(lanes_tag, std::true_type{}, std::true_type{}, std::false_type{});
        else if (panel_scales)
            launch(lanes_tag, std::true_type{}, std::false_type{}, std::false_type{});
        else launch(lanes_tag, std::false_type{}, std::false_type{}, std::false_type{});
    };
    if (lanes == 8) select(std::integral_constant<int, 8>{});
    else if (lanes == 16) select(std::integral_constant<int, 16>{});
    else select(std::integral_constant<int, 32>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor reindex_dy(torch::Tensor offsets, int old_stride, int new_stride, int old_width, int new_width) {
    check(offsets, torch::kInt32);
    TORCH_CHECK(old_stride > 0 && new_stride > 0 && old_width > 0 && new_width > 0,
                "invalid dispatch and dY payload sizes");
    c10::cuda::CUDAGuard guard(offsets.device());
    auto result = torch::empty_like(offsets);
    if (offsets.numel())
        remap_dy_offsets<<<(offsets.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            offsets.data_ptr<int>(), result.data_ptr<int>(), offsets.numel(), old_stride, new_stride, old_width, new_width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

std::vector<torch::Tensor> rows(torch::Tensor x, torch::Tensor offsets,
                                std::optional<torch::Tensor> probabilities, int lanes, bool save_h) {
    check(x, torch::kBFloat16);
    TORCH_CHECK(lanes == 32 || ((lanes == 8 || lanes == 16) && probabilities),
                "subwarp quantization requires weighted SwiGLU");
    check(offsets, torch::kInt32);
    const int row_columns = probabilities ? 2 * block : block;
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % row_columns == 0
                && offsets.numel() > 0 && offsets.device() == x.device(), "invalid FP8 row input");
    TORCH_CHECK(!save_h || probabilities, "saving H requires weighted SwiGLU");
    if (probabilities) {
        check(*probabilities, torch::kFloat32);
        TORCH_CHECK(probabilities->numel() == x.size(0) && probabilities->device() == x.device(),
                    "invalid SwiGLU routing probabilities");
    }
    c10::cuda::CUDAGuard guard(x.device());
    const int m = x.size(0), k = x.size(1) / (probabilities ? 2 : 1), stride = (m + 3) / 4 * 4;
    auto q = torch::empty({m, k}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({k / block, stride}, x.options().dtype(torch::kFloat32));
    auto h = save_h ? torch::empty({m, k}, x.options()) : torch::Tensor();
    if (m > 0) {
        const dim3 grid(k / block, (m + 31) / 32);
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto* input = reinterpret_cast<const BF*>(x.data_ptr());
        const auto* last = offsets.data_ptr<int>() + offsets.numel() - 1;
        auto* packed = reinterpret_cast<uint8_t*>(q.data_ptr());
        auto* scale = scales.data_ptr<float>();
        const auto* probability = probabilities ? probabilities->data_ptr<float>() : nullptr;
        auto* activation = save_h ? h.data_ptr<BF>() : nullptr;
        if (lanes == 8) {
            if (save_h)
                quantize_swiglu_subwarp<8, true><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability, activation);
            else
                quantize_swiglu_subwarp<8, false><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability, nullptr);
        } else if (lanes == 16) {
            if (save_h)
                quantize_swiglu_subwarp<16, true><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability, activation);
            else
                quantize_swiglu_subwarp<16, false><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability, nullptr);
        } else {
            quantize_rows<<<grid, 128, 0, stream>>>(input, last, packed, scale, m, k, stride, probability, activation);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<torch::Tensor> result{q, scales.transpose(0, 1).narrow(0, 0, m)};
    if (save_h) result.push_back(h);
    return result;
}

torch::ScalarType compact_scale_dtype(int format) {
    TORCH_CHECK(format >= 0 && format <= 2, "Invalid FP8 scale storage format");
    return format == 1 ? torch::kUInt8 : format == 2 ? torch::kBFloat16 : torch::kFloat32;
}

std::vector<torch::Tensor> weights(torch::Tensor pointers, int n, int k, bool both, bool aiu, bool vector_transpose,
                                   int packed_scales) {
    check(pointers, torch::kInt64);
    TORCH_CHECK(both || (!aiu && !vector_transpose && !packed_scales), "weight cast options require both FP8 layouts");
    TORCH_CHECK(pointers.numel() > 0 && n > 0 && k > 0 && n % block == 0 && k % block == 0,
                "invalid FP8 weight shape");
    c10::cuda::CUDAGuard guard(pointers.device());
    const int experts = pointers.numel();
    auto q = torch::empty({experts, n, k}, pointers.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({experts, n / block, k / block}, pointers.options().dtype(torch::kFloat32));
    if (both) {
        auto qt = torch::empty({experts, k, n}, q.options());
        auto st = torch::empty({experts, k / block, n / block}, scales.options());
        auto packed = packed_scales ? torch::empty(scales.sizes(), scales.options().dtype(compact_scale_dtype(packed_scales))) : torch::Tensor();
        auto packed_t = packed_scales ? torch::empty(st.sizes(), st.options().dtype(compact_scale_dtype(packed_scales))) : torch::Tensor();
        const auto launch = [&](auto source, auto destination, auto compact) {
            quantize_weights_both<decltype(source)::value, decltype(destination)::value, decltype(compact)::value>
                <<<dim3(k / block, n / block, experts), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
                    pointers.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(),
                    reinterpret_cast<uint8_t*>(qt.data_ptr()), st.data_ptr<float>(), n, k,
                    packed_scales ? reinterpret_cast<uint8_t*>(packed.data_ptr()) : nullptr,
                    packed_scales ? reinterpret_cast<uint8_t*>(packed_t.data_ptr()) : nullptr);
        };
        const auto select = [&](auto source, auto compact) {
            if (vector_transpose) launch(source, std::true_type{}, compact);
            else launch(source, std::false_type{}, compact);
        };
        if (packed_scales == 2) {
            if (aiu) select(std::true_type{}, std::integral_constant<int, 2>{});
            else select(std::false_type{}, std::integral_constant<int, 2>{});
        } else if (packed_scales == 1) {
            if (aiu) select(std::true_type{}, std::true_type{});
            else select(std::false_type{}, std::true_type{});
        } else if (aiu) select(std::true_type{}, std::false_type{});
        else select(std::false_type{}, std::false_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (packed_scales) return {q, scales, qt, st, packed, packed_t};
        return {q, scales, qt, st};
    }
    quantize_weights<<<dim3(k / block, n / block, experts), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        pointers.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scales};
}

torch::Tensor wgrad_scale_table(torch::Tensor reference) {
    c10::cuda::CUDAGuard guard(reference.device());
    auto table = torch::empty({32768, 2}, reference.options().dtype(torch::kFloat32));
    build_wgrad_scale_table<<<128, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<float2*>(table.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return table;
}

std::vector<torch::Tensor> prepack_token_wgrad(
    torch::Tensor q0, torch::Tensor scales0,
    std::optional<torch::Tensor> q1, std::optional<torch::Tensor> scales1,
    torch::Tensor rows0, torch::Tensor rows1, std::optional<torch::Tensor> saved_offsets, int threads,
    bool reuse_fp8_staging, bool power_of_two_input, int second_capacity, std::vector<torch::Tensor> packed) {
    const bool first_only = !q1, second_only = !packed.empty();
    TORCH_CHECK(bool(q1) == bool(scales1) && (!first_only || (saved_offsets && second_capacity >= 0 && !second_only))
                && (!second_only || (saved_offsets && packed.size() == 2)), "invalid split dY repack");
    check(q0, torch::kFloat8_e4m3fn);
    check(rows0, torch::kInt32);
    check(rows1, torch::kInt32);
    TORCH_CHECK(q0.dim() == 2 && q0.size(1) > 0 && q0.size(1) % block == 0 &&
                rows0.dim() == 1 && rows0.sizes() == rows1.sizes() && rows0.numel() > 1,
                "invalid per-token FP8 wgrad pack shape");
    TORCH_CHECK(rows0.device() == q0.device() && rows1.device() == q0.device(),
                "FP8 wgrad operands must be on one PPU");
    if (q1) {
        check(*q1, torch::kFloat8_e4m3fn);
        TORCH_CHECK(q1->dim() == 2 && q1->size(1) == q0.size(1) && q1->device() == q0.device(),
                    "FP8 wgrad segments must match");
    }
    TORCH_CHECK(threads == 256 || threads == 512, "invalid per-token FP8 wgrad pack threads");
    const int experts = rows0.numel() - 1, features = q0.size(1);
    const auto source = [&](const torch::Tensor& q, const torch::Tensor& scales) {
        TORCH_CHECK(scales.device() == q.device() && scales.scalar_type() == torch::kFloat32 &&
                    scales.dim() == 2 && scales.size(0) == q.size(0) &&
                    scales.size(1) == features / block && scales.stride(0) == 1 &&
                    scales.stride(1) >= q.size(0), "invalid per-token FP8 scales");
        return CompressedRows{reinterpret_cast<const uint8_t*>(q.data_ptr()),
                              scales.data_ptr<float>(), int(scales.stride(1)), int(q.size(0))};
    };
    c10::cuda::CUDAGuard guard(q0.device());
    const int second_height = first_only ? second_capacity : q1->size(0);
    const int max_tiles = (q0.size(0) + second_height + block - 1) / block + experts - 1;
    auto offsets = saved_offsets ? *saved_offsets : torch::empty_like(rows0);
    if (saved_offsets) {
        check(offsets, torch::kInt32);
        TORCH_CHECK(offsets.sizes() == rows0.sizes() && offsets.device() == rows0.device(),
                    "invalid saved FP8 wgrad offsets");
    }
    const int mode = saved_offsets ? 2 : 1;
    const int64_t data_size = int64_t(max_tiles) * block * features;
    const int64_t scale_size = int64_t(max_tiles) * (mode == 2 ? features : features / block);
    auto data = second_only ? packed[0] : torch::empty({data_size}, q0.options());
    auto norms = second_only ? packed[1] : torch::empty({scale_size}, scales0.options());
    if (second_only) {
        check(data, torch::kFloat8_e4m3fn);
        check(norms, torch::kFloat32);
        TORCH_CHECK(data.device() == q0.device() && norms.device() == q0.device() &&
                    data.numel() == data_size && norms.numel() == scale_size, "invalid split dY workspace");
    }
    WgradPack pack{};
    pack.first_rows = rows0.data_ptr<int>();
    pack.second_rows = rows1.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    pack.operands[mode] = {nullptr, nullptr, reinterpret_cast<uint8_t*>(data.data_ptr()),
                           norms.data_ptr<float>(), features};
    pack.compressed[mode - 1] = {source(q0, scales0), q1 ? source(*q1, *scales1) : CompressedRows{}};
    pack.phase = first_only ? 1 : second_only ? 2 : 0;
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (!saved_offsets)
        wgrad_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, offsets.data_ptr<int>(), experts);
    if (max_tiles > 0) {
        const dim3 grid(max_tiles, features / block);
        const auto launch = [&](auto size) {
            constexpr int cta = decltype(size)::value;
            const auto launch_operand = [&](auto operand) {
                constexpr int mode = decltype(operand)::value;
                if (power_of_two_input)
                    quantize_wgrad<cta / 32, false, true, mode, 4, true, true, false, false, true,
                                   false, false, false, false, 0, 0, true><<<grid, cta, 0, stream>>>(pack);
                else if (reuse_fp8_staging)
                    quantize_wgrad<cta / 32, false, true, mode, 4, true, true, false, false, true>
                        <<<grid, cta, 0, stream>>>(pack);
                else
                    quantize_wgrad<cta / 32, false, true, mode, 4, true, true><<<grid, cta, 0, stream>>>(pack);
            };
            if (saved_offsets)
                launch_operand(std::integral_constant<int, 2>{});
            else
                launch_operand(std::integral_constant<int, 1>{});
        };
        if (threads == 256)
            launch(std::integral_constant<int, 256>{});
        else
            launch(std::integral_constant<int, 512>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offsets, data, norms};
}

std::vector<torch::Tensor> prepack_shared_activation(torch::Tensor x0, torch::Tensor x1,
    torch::Tensor rows0, torch::Tensor rows1, torch::Tensor scales,
    std::optional<torch::Tensor> saved_offsets, int packed_scales) {
    check(x0, torch::kFloat8_e4m3fn);
    check(x1, torch::kFloat8_e4m3fn);
    check(rows0, torch::kInt32);
    check(rows1, torch::kInt32);
    check(scales, torch::kFloat32);
    TORCH_CHECK(x0.dim() == 2 && x1.dim() == 2 && x0.size(1) > 0 &&
                x0.size(1) == x1.size(1) && x0.size(1) % block == 0 &&
                rows0.dim() == 1 && rows0.sizes() == rows1.sizes() && rows0.numel() > 1 &&
                scales.numel() == x0.size(1) / block, "invalid shared-scale FP8 wgrad pack shape");
    TORCH_CHECK(x0.device() == x1.device() && rows0.device() == x0.device() &&
                rows1.device() == x0.device() && scales.device() == x0.device(),
                "shared-scale FP8 wgrad pack expects tensors on one PPU");
    c10::cuda::CUDAGuard guard(x0.device());
    const int experts = rows0.numel() - 1, features = x0.size(1);
    const int max_tiles = (x0.size(0) + x1.size(0) + block - 1) / block + experts - 1;
    auto offsets = saved_offsets ? *saved_offsets : torch::empty_like(rows0);
    if (saved_offsets) {
        check(offsets, torch::kInt32);
        TORCH_CHECK(offsets.sizes() == rows0.sizes() && offsets.device() == rows0.device(),
                    "invalid saved FP8 wgrad offsets");
    }
    auto data = torch::empty({int64_t(max_tiles) * block * features}, x0.options());
    auto norms = torch::empty({int64_t(max_tiles) * (features / block)}, scales.options().dtype(compact_scale_dtype(packed_scales)));
    WgradPack pack{};
    pack.first_rows = rows0.data_ptr<int>();
    pack.second_rows = rows1.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    const int slot = saved_offsets ? 1 : 0;
    pack.operands[slot + 1] = {nullptr, nullptr, reinterpret_cast<uint8_t*>(data.data_ptr()),
                       reinterpret_cast<float*>(norms.data_ptr()), features};
    pack.compressed[slot] = {
        {reinterpret_cast<const uint8_t*>(x0.data_ptr()), nullptr, 0, int(x0.size(0))},
        {reinterpret_cast<const uint8_t*>(x1.data_ptr()), nullptr, 0, int(x1.size(0))},
    };
    pack.panel_scales[slot] = scales.data_ptr<float>();
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (!saved_offsets)
        wgrad_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, offsets.data_ptr<int>(), experts);
    if (max_tiles > 0) {
        const dim3 grid(max_tiles, features / block);
        if (packed_scales == 2 && saved_offsets)
            quantize_wgrad<8, false, true, 2, 4, true, false, true, true, false, false, false, false, false, 0, 2>
                <<<grid, 256, 0, stream>>>(pack);
        else if (packed_scales == 2)
            quantize_wgrad<8, false, true, 1, 4, true, false, true, false, false, false, false, false, false, 0, 2>
                <<<grid, 256, 0, stream>>>(pack);
        else if (packed_scales && saved_offsets)
            quantize_wgrad<8, false, true, 2, 4, true, false, true, true, false, false, false, false, false, 0, true>
                <<<grid, 256, 0, stream>>>(pack);
        else if (packed_scales)
            quantize_wgrad<8, false, true, 1, 4, true, false, true, false, false, false, false, false, false, 0, true>
                <<<grid, 256, 0, stream>>>(pack);
        else if (saved_offsets)
            quantize_wgrad<8, false, true, 2, 4, true, false, true, true><<<grid, 256, 0, stream>>>(pack);
        else
            quantize_wgrad<8, false, true, 1, 4, true, false, true><<<grid, 256, 0, stream>>>(pack);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offsets, data, norms};
}

std::vector<torch::Tensor> prepack_shared_x(torch::Tensor x0, torch::Tensor x1,
    torch::Tensor rows0, torch::Tensor rows1, torch::Tensor scales, int packed_scales) {
    return prepack_shared_activation(x0, x1, rows0, rows1, scales, std::nullopt, packed_scales);
}

std::vector<torch::Tensor> prepack_shared_dy(torch::Tensor dy0, torch::Tensor dy1,
    torch::Tensor rows0, torch::Tensor rows1, torch::Tensor scales, torch::Tensor offsets, int packed_scales) {
    return prepack_shared_activation(dy0, dy1, rows0, rows1, scales, offsets, packed_scales);
}

__global__ void split_dz_plan(const int* first, const int* second, int* offsets, int experts) {
    for (int expert = threadIdx.x; expert <= experts; expert += blockDim.x) {
        int tiles = 0;
        for (int e = 0; e < expert; ++e) {
            const int tokens = first[e + 1] - first[e];
            const bool second_empty = second[e + 1] == second[e];
            tiles += (tokens + (second_empty ? block - 1 : 0)) / block;
        }
        offsets[expert] = tiles;
    }
}

// Pack complete first-chunk tiles early. The boundary tile and remaining
// second-chunk tiles keep the exact combined expert and reduction layout.
std::vector<torch::Tensor> prepack_split_dz(
    std::vector<torch::Tensor> inputs, torch::Tensor first_rows, torch::Tensor second_rows,
    torch::Tensor offsets, int second_capacity, std::vector<torch::Tensor> staged,
    bool wide, int expert_begin, int expert_end, bool compact) {
    const bool early = inputs.size() == 2;
    const bool partial = expert_end != -1;
    const bool whole = inputs.size() == 4 && staged.size() != 3;
    TORCH_CHECK((early && staged.empty() && !partial) ||
                (inputs.size() == 4 && (staged.empty() || staged.size() == (partial ? 2 : 3))),
                "Invalid staged dZ operands");
    TORCH_CHECK(!wide || whole, "Wide dZ packing requires both chunks");
    TORCH_CHECK(!compact || (whole && !partial), "Compact dZ scales require a whole expert pack");
    for (const auto& rows : {first_rows, second_rows, offsets}) {
        check(rows, torch::kInt32);
        TORCH_CHECK(rows.dim() == 1 && rows.sizes() == first_rows.sizes() &&
                    rows.device() == first_rows.device(), "Invalid dZ expert offsets");
    }
    TORCH_CHECK(first_rows.numel() > 1 && second_capacity >= 0, "Invalid staged dZ capacity");
    c10::cuda::CUDAGuard guard(first_rows.device());
    const auto& first = inputs[0];
    check(first, torch::kFloat8_e4m3fn);
    TORCH_CHECK(first.dim() == 2 && first.size(1) > 0 && first.size(1) % block == 0,
                "Invalid dZ feature width");
    const int features = first.size(1);
    const auto read = [&](int index, int height) {
        const auto& data = inputs[index];
        const auto& scales = inputs[index + 1];
        check(data, torch::kFloat8_e4m3fn);
        TORCH_CHECK(data.dim() == 2 && data.size(0) == height && data.size(1) == features &&
                    scales.dim() == 2 && scales.size(0) == height && scales.size(1) == features / block &&
                    scales.stride(0) == 1 && scales.stride(1) >= height && scales.scalar_type() == torch::kFloat32 &&
                    data.device() == first_rows.device() && scales.device() == first_rows.device(),
                    "Invalid dZ scale layout");
        return CompressedRows{reinterpret_cast<const uint8_t*>(data.data_ptr()),
                              scales.data_ptr<float>(), int(scales.stride(1)), height};
    };
    const int experts = first_rows.numel() - 1;
    TORCH_CHECK(partial ? (expert_begin >= 0 && expert_begin < expert_end && expert_end <= experts)
                        : expert_begin == 0, "Invalid dZ expert range");
    const int max_tiles = (first.size(0) + second_capacity + block - 1) / block + experts - 1;
    const int64_t data_count = int64_t(max_tiles) * features * block;
    const int64_t scale_count = int64_t(max_tiles) * (compact ? features / block : features);
    if (staged.empty()) {
        staged = {torch::empty({data_count}, first.options()),
                  torch::empty({scale_count}, first.options().dtype(torch::kFloat32))};
        if (!whole) staged.push_back(torch::empty_like(offsets));
    }
    check(staged[0], torch::kFloat8_e4m3fn);
    check(staged[1], torch::kFloat32);
    if (!whole) check(staged[2], torch::kInt32);
    TORCH_CHECK(staged[0].numel() == data_count && staged[1].numel() == scale_count &&
                staged[0].device() == first_rows.device() && staged[1].device() == first_rows.device() &&
                (whole || (staged[2].sizes() == offsets.sizes() && staged[2].device() == first_rows.device())),
                "Invalid staged dZ buffers");
    WgradPack pack{};
    pack.first_rows = first_rows.data_ptr<int>();
    pack.second_rows = second_rows.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.split_offsets = whole ? nullptr : staged[2].data_ptr<int>();
    pack.experts = experts;
    pack.phase = whole ? 0 : early ? 1 : 2;
    pack.expert_begin = expert_begin;
    pack.expert_end = expert_end;
    pack.operands[0] = {nullptr, nullptr, reinterpret_cast<uint8_t*>(staged[0].data_ptr()),
                        staged[1].data_ptr<float>(), features};
    pack.compressed[0].first = read(0, first.size(0));
    if (!early) pack.compressed[0].second = read(2, second_capacity);
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (early)
        split_dz_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, staged[2].data_ptr<int>(), experts);
    if (whole) {
        if (!max_tiles) return staged;
        const dim3 grid(max_tiles, features / block);
        if (partial) {
            TORCH_CHECK(!wide, "Expert-range dZ packing uses 256 threads");
            quantize_wgrad<8, false, true, 0, 4, true, false, false, false, true, true, false, false, true>
                <<<grid, 256, 0, stream>>>(pack);
        } else if (compact) {
            if (wide) {
                quantize_wgrad<16, false, true, 0, 4, true, true, false, true, true, true>
                    <<<grid, 512, 0, stream>>>(pack);
            } else {
                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, true, true>
                    <<<grid, 256, 0, stream>>>(pack);
            }
        } else if (wide) {
            quantize_wgrad<16, false, true, 0, 4, true, true, false, false, true, true>
                <<<grid, 512, 0, stream>>>(pack);
        } else {
            quantize_wgrad<8, false, true, 0, 4, true, false, false, false, true, true>
                <<<grid, 256, 0, stream>>>(pack);
        }
    } else {
        const int capacity = early ? first.size(0) : second_capacity;
        if (capacity > 0) {
            // A partial chunk-zero tail can add at most one tile per expert.
            const dim3 grid((capacity + block - 1) / block + (early ? experts : 2 * experts), features / block);
            quantize_wgrad<8, false, true, 0, 4, true, false, false, false, true, true, false, true>
                <<<grid, 256, 0, stream>>>(pack);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return staged;
}

std::vector<torch::Tensor> prepack_wire_dy(
    torch::Tensor wire0, torch::Tensor wire1, torch::Tensor inverse0, torch::Tensor inverse1,
    torch::Tensor source_offsets0, torch::Tensor source_offsets1, torch::Tensor rows0,
    torch::Tensor rows1, torch::Tensor scales, torch::Tensor offsets, bool expand_second, int packed_scales) {
    check(wire0, torch::kUInt8);
    check(wire1, torch::kUInt8);
    for (const auto& tensor : {inverse0, inverse1, source_offsets0, source_offsets1, rows0, rows1, offsets}) {
        check(tensor, torch::kInt32);
        TORCH_CHECK(tensor.device() == wire0.device(), "dY wire routing must be on one PPU");
    }
    check(scales, torch::kFloat32);
    TORCH_CHECK(wire1.device() == wire0.device() && scales.device() == wire0.device() &&
                inverse0.dim() == 1 && inverse1.dim() == 1 && inverse0.sizes() == source_offsets0.sizes() &&
                inverse1.sizes() == source_offsets1.sizes() && rows0.dim() == 1 && rows0.numel() > 1 &&
                rows0.sizes() == rows1.sizes() && rows0.sizes() == offsets.sizes() && scales.numel() > 0,
                "Invalid shared-scale dY receive pack");
    c10::cuda::CUDAGuard guard(wire0.device());
    const int experts = rows0.numel() - 1, features = scales.numel() * block;
    const int max_tiles = (inverse0.numel() + inverse1.numel() + block - 1) / block + experts - 1;
    auto data = torch::empty({int64_t(max_tiles) * block * features}, wire0.options().dtype(torch::kFloat8_e4m3fn));
    auto norms = torch::empty({int64_t(max_tiles) * (features / block)}, scales.options().dtype(compact_scale_dtype(packed_scales)));
    auto row_major = expand_second ? torch::empty({inverse1.numel(), features}, data.options()) : torch::Tensor();
    WgradPack pack{};
    pack.first_rows = rows0.data_ptr<int>();
    pack.second_rows = rows1.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    pack.operands[2] = {nullptr, nullptr, reinterpret_cast<uint8_t*>(data.data_ptr()),
                        reinterpret_cast<float*>(norms.data_ptr()), features};
    pack.compressed[1] = {
        {wire0.data_ptr<uint8_t>(), nullptr, 0, int(inverse0.numel()),
         inverse0.data_ptr<int>(), source_offsets0.data_ptr<int>()},
        {wire1.data_ptr<uint8_t>(), nullptr, 0, int(inverse1.numel()),
         inverse1.data_ptr<int>(), source_offsets1.data_ptr<int>(),
         expand_second ? reinterpret_cast<uint8_t*>(row_major.data_ptr()) : nullptr},
    };
    pack.panel_scales[1] = scales.data_ptr<float>();
    if (max_tiles > 0) {
        const dim3 grid(max_tiles, features / block);
        if (packed_scales == 2)
            quantize_wgrad<8, false, true, 2, 4, false, false, true, true, false, false, true, false, false, 0, 2>
                <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
        else if (packed_scales)
            quantize_wgrad<8, false, true, 2, 4, false, false, true, true, false, false, true, false, false, 0, true>
                <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
        else quantize_wgrad<8, false, true, 2, 4, false, false, true, true, false, false, true>
            <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (expand_second)
        return {data, norms, row_major, scales.unsqueeze(0).expand({inverse1.numel(), features / block})};
    return {data, norms};
}

std::vector<torch::Tensor> prepack_wgrad_h(torch::Tensor h0, torch::Tensor h1,
    torch::Tensor rows0, torch::Tensor rows1, torch::Tensor offsets, int packed_scales) {
    check(h0, torch::kBFloat16);
    check(h1, torch::kBFloat16);
    check(rows0, torch::kInt32);
    check(rows1, torch::kInt32);
    check(offsets, torch::kInt32);
    TORCH_CHECK(h0.dim() == 2 && h1.dim() == 2 && h0.size(1) > 0 &&
                h0.size(1) == h1.size(1) && h0.size(1) % block == 0 &&
                rows0.dim() == 1 && rows0.numel() > 1 && rows0.sizes() == rows1.sizes() &&
                rows0.sizes() == offsets.sizes(), "invalid H wgrad pack shape");
    TORCH_CHECK(h0.device() == h1.device() && h0.device() == rows0.device() &&
                h0.device() == rows1.device() && h0.device() == offsets.device(),
                "H wgrad pack expects tensors on one PPU");
    c10::cuda::CUDAGuard guard(h0.device());
    const int experts = rows0.numel() - 1, features = h0.size(1);
    const int max_tiles = (h0.size(0) + h1.size(0) + block - 1) / block + experts - 1;
    auto q = torch::empty({int64_t(max_tiles) * block * features}, h0.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({int64_t(max_tiles) * (features / block)}, h0.options().dtype(compact_scale_dtype(packed_scales)));
    WgradPack pack{};
    pack.first_rows = rows0.data_ptr<int>();
    pack.second_rows = rows1.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    pack.operands[3] = {h0.data_ptr<BF>(), h1.data_ptr<BF>(), reinterpret_cast<uint8_t*>(q.data_ptr()),
                        reinterpret_cast<float*>(scale.data_ptr()), features};
    if (max_tiles > 0) {
        const dim3 grid(max_tiles, features / block);
        if (packed_scales == 2)
            quantize_wgrad<8, false, false, 3, 4, true, false, false, false, false, false, false, false, false, 0, 2>
                <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
        else if (packed_scales)
            quantize_wgrad<8, false, false, 3, 4, true, false, false, false, false, false, false, false, false, 0, true>
                <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
        else quantize_wgrad<8, false, false, 3, 4, true><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pack);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scale};
}

std::vector<torch::Tensor> wgrad_tiles(
    std::vector<torch::Tensor> first, std::vector<torch::Tensor> second,
    torch::Tensor first_rows, std::optional<torch::Tensor> second_rows,
    std::vector<torch::Tensor> packed, int second_capacity, int phase, int threads,
    std::optional<torch::Tensor> scale_table, std::vector<torch::Tensor> compressed, bool separate, int store_words, bool aiu, bool prefetch_scales, bool aiu_bf16, std::vector<torch::Tensor> panel_scales, std::vector<torch::Tensor> packed_x, bool compact_dy, bool reuse_dz_staging, std::vector<torch::Tensor> compressed_dz, bool direct_dz, int64_t dz_stream, std::vector<torch::Tensor> packed_dy, std::vector<torch::Tensor> packed_dz, bool compact_dz, int inline_dz_threads, int dz_peak_mode, int packed_scales,
    bool reuse_fp8_staging, bool power_of_two_input, bool first_projection_only, bool dense_bf16_dy) {
    check(first_rows, torch::kInt32);
    const int experts = first_rows.numel() - 1;
    TORCH_CHECK(experts > 0 && first.size() == 4 && phase >= 0 && phase <= 2
                && (phase == 2 ? packed.size() == 9 : packed.empty())
                && (phase == 0 || second_rows), "invalid first FP8 wgrad segment");
    if (second_rows) {
        check(*second_rows, torch::kInt32);
        TORCH_CHECK((phase == 1 ? second.empty() && second_capacity >= 0 : second.size() == 4)
                    && second_rows->device() == first_rows.device()
                    && second_rows->numel() == experts + 1, "invalid second FP8 wgrad segment");
    }
    TORCH_CHECK(!reuse_dz_staging || (aiu_bf16 && store_words == 4 && separate),
                "Reusing dZ staging requires separate AIU BF16 packing");
    const bool decode = !compressed.empty();
    const bool reuse_x = !packed_x.empty();
    const bool omit_x = reuse_x && compressed.size() == 4;
    const bool reblock_dz = !compressed_dz.empty();
    const bool reuse_dz = !packed_dz.empty();
    TORCH_CHECK(dz_peak_mode >= 0 && dz_peak_mode <= 2, "invalid dZ peak mode");
    TORCH_CHECK(!dz_peak_mode || (compact_dz && !reuse_dz), "dZ peak mode requires inline compact dZ");
    TORCH_CHECK(!compact_dz || reuse_dz || (direct_dz && reblock_dz &&
                (inline_dz_threads == 256 || inline_dz_threads == 512)),
                "Compact dZ scales require staged or direct inline packing");
    TORCH_CHECK(!reuse_dz || (packed_dz.size() == 2 && reblock_dz && direct_dz && dz_stream == 0),
                "Staged dZ requires the direct compressed wgrad layout");
    TORCH_CHECK(dz_stream == 0 || (reblock_dz && reuse_x),
                "A separate dZ stream requires reblocking with prepacked X");
    TORCH_CHECK(!reblock_dz || (compressed_dz.size() == 4 && omit_x && second_rows &&
                               phase == 0 && aiu && separate && store_words == 4),
                "FP8 dZ reblocking requires two segments with cached X and AIU packing");
    TORCH_CHECK(!decode || ((compressed.size() == 8 || omit_x) && second_rows && phase == 0
                            && !scale_table && (threads == 512 || threads == 256)),
                "invalid compressed wgrad pack");
    TORCH_CHECK(store_words == 1 || ((store_words == 2 || store_words == 4) && separate),
                "vectorized stores require separate operand kernels");
    TORCH_CHECK(!prefetch_scales || aiu, "scale prefetch requires native AIU packing");
    TORCH_CHECK(!(reuse_fp8_staging || power_of_two_input) ||
                (prefetch_scales && panel_scales.empty() && store_words == 4),
                "Per-token FP8 staging requires vectorized AIU packing with separate token scales");
    TORCH_CHECK(!aiu_bf16 || aiu, "BF16 tile staging requires AIU packing");
    TORCH_CHECK(panel_scales.empty() || (panel_scales.size() == 2 && separate && aiu && store_words == 4),
                "Reusing FP8 panel scales requires separate vectorized AIU packing");
    TORCH_CHECK(!aiu || (separate && decode), "AIU packing requires separate compressed operands");
    const bool reuse_h = packed_x.size() == 5;
    const bool reuse_dy = !packed_dy.empty();
    TORCH_CHECK(!packed_scales || (reuse_h && reuse_dy && compact_dz && !reuse_dz &&
                dz_peak_mode == 2 && inline_dz_threads == 256),
                "Packed scales require cached inputs and the 256-thread compact dZ row-scale path");
    const auto scale_dtype = compact_scale_dtype(packed_scales);
    const bool cached_token_x = omit_x && packed_x.size() == 3 && panel_scales.empty() &&
        aiu && prefetch_scales && store_words == 4;
    TORCH_CHECK(!dense_bf16_dy || (cached_token_x && !reuse_dy && !compact_dy && !first_projection_only),
                "Dense BF16 dY packing requires cached per-token X and an unpacked FC2 gradient");
    TORCH_CHECK(!first_projection_only || (cached_token_x && !reuse_dy),
                "Single-projection FP8 packing requires prepacked per-token X");
    TORCH_CHECK(!reuse_dy || (packed_dy.size() == 2 && (compact_dy || cached_token_x)),
                "cached dY requires a compatible cached activation layout");
    TORCH_CHECK(!compact_dy || (reuse_h && !panel_scales.empty()),
                "compact dY scales require prepacked operands and shared panel scales");
    TORCH_CHECK(!reuse_x || (phase == 0 && decode &&
                (cached_token_x || ((packed_x.size() == 3 || reuse_h) && !panel_scales.empty()))),
                "cached X requires compatible compressed wgrad packing");
    TORCH_CHECK(!separate || (phase == 0 && !scale_table && (threads == 512 || threads == 256)),
                "invalid separate wgrad operand pack");
    c10::cuda::CUDAGuard guard(first_rows.device());
    const int first_height = reblock_dz ? compressed_dz[0].size(0) : first[0].size(0);
    const int second_height = reblock_dz ? compressed_dz[2].size(0) :
        phase == 1 ? second_capacity : second_rows ? second[0].size(0) : 0;
    const int capacity = first_height + second_height;
    const int max_tiles = std::max(0, (capacity + block - 1) / block + experts - 1);
    auto offsets = reuse_x ? packed_x[0] : phase == 2 ? packed[0] : torch::empty_like(first_rows);
    if (reuse_x) {
        check(offsets, torch::kInt32);
        check(packed_x[1], torch::kFloat8_e4m3fn);
        check(packed_x[2], scale_dtype);
        TORCH_CHECK(offsets.sizes() == first_rows.sizes() && offsets.device() == first_rows.device() &&
                    packed_x[1].device() == offsets.device() && packed_x[2].device() == offsets.device(),
                    "mismatched cached X wgrad layout");
    }
    std::vector<torch::Tensor> result{offsets};
    WgradPack pack{};
    pack.first_rows = first_rows.data_ptr<int>();
    pack.second_rows = second_rows ? second_rows->data_ptr<int>() : nullptr;
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    pack.phase = phase;
    if (scale_table) {
        check(*scale_table, torch::kFloat32);
        TORCH_CHECK(scale_table->numel() == 65536 && scale_table->device() == first_rows.device(),
                    "invalid BF16 scale table");
        pack.scale_table = reinterpret_cast<const float2*>(scale_table->data_ptr<float>());
    }
    int feature_tiles = 0;
    for (int i = 0; i < (first_projection_only ? 2 : 4); ++i) {
        const auto a = first[i];
        check(a, torch::kBFloat16);
        const bool compact = (decode && (i == 1 || (i == 2 && !dense_bf16_dy))) || (reblock_dz && i == 0);
        const bool cached_h = reuse_h && i == 3;
        TORCH_CHECK(a.dim() == 2 && a.size(0) == (compact || cached_h ? 0 : first_height) && a.size(1) > 0
                    && a.size(1) % block == 0 && a.device() == first_rows.device(),
                    "invalid FP8 wgrad operand");
        const BF* b_ptr = nullptr;
        if (second_rows && phase != 1) {
            const auto b = second[i];
            check(b, torch::kBFloat16);
            TORCH_CHECK(b.dim() == 2 && b.size(0) == (compact || cached_h ? 0 : second_height) && b.size(1) == a.size(1)
                        && b.device() == a.device(), "mismatched FP8 wgrad operand");
            b_ptr = b.data_ptr<BF>();
        }
        const int features = a.size(1);
        if (compact && !(i == 1 && omit_x)) {
            const bool is_dz = i == 0;
            const auto& source = is_dz ? compressed_dz : compressed;
            const auto read = [&](int entry, int height) {
                const auto& q = source[entry];
                const auto& scales = source[entry + 1];
                check(q, torch::kFloat8_e4m3fn);
                const bool shared = !is_dz && !panel_scales.empty() && scales.dim() == 2 && scales.stride(0) == 0
                    && scales.stride(1) == 1 && scales.scalar_type() == torch::kFloat32
                    && scales.data_ptr<float>() == panel_scales[i - 1].data_ptr<float>();
                TORCH_CHECK(q.dim() == 2 && q.size(0) == height && q.size(1) == features &&
                            scales.is_cuda() && scales.scalar_type() == torch::kFloat32 &&
                            scales.dim() == 2 && scales.size(0) == height && scales.size(1) == features / block &&
                            (shared || (scales.stride(0) == 1 && scales.stride(1) >= height)) &&
                            scales.device() == a.device() && q.device() == a.device(),
                            "invalid FP8 packed source layout");
                return CompressedRows{reinterpret_cast<const uint8_t*>(q.data_ptr()),
                                      scales.data_ptr<float>(), int(scales.stride(1)), height};
            };
            const int entry = omit_x ? 0 : 2 * (i - 1);
            const int stride = omit_x ? 2 : 4;
            // With cached X its decoded-operand slot is unused.
            pack.compressed[is_dz ? 0 : i - 1] = {read(entry, first_height), read(entry + stride, second_height)};
            if (!is_dz && !panel_scales.empty()) {
                const auto& scale = panel_scales[i - 1];
                check(scale, torch::kFloat32);
                TORCH_CHECK(scale.device() == a.device() && scale.numel() == features / block,
                            "invalid reused FP8 panel scales");
                pack.panel_scales[i - 1] = scale.data_ptr<float>();
            }
        }
        const int64_t q_size = int64_t(max_tiles) * block * features;
        const bool tile_scaled = i % 2 || (compact_dy && i == 2) || (compact_dz && i == 0);
        const int64_t s_size = int64_t(max_tiles) * (tile_scaled ? features / block : features);
        const bool cached_dy = reuse_dy && i == 2;
        const bool cached_dz = reuse_dz && i == 0;
        auto q = cached_dz ? packed_dz[0] : cached_dy ? packed_dy[0] : cached_h ? packed_x[3] : reuse_x && i == 1 ? packed_x[1] : phase == 2 ? packed[2 * i + 1] : torch::empty({q_size}, a.options().dtype(torch::kFloat8_e4m3fn));
        auto scales = cached_dz ? packed_dz[1] : cached_dy ? packed_dy[1] : cached_h ? packed_x[4] : reuse_x && i == 1 ? packed_x[2] : phase == 2 ? packed[2 * i + 2] : torch::empty({s_size}, a.options().dtype(scale_dtype));
        if (cached_h || cached_dy || cached_dz) {
            check(q, torch::kFloat8_e4m3fn);
            check(scales, scale_dtype);
            TORCH_CHECK(q.device() == a.device() && scales.device() == a.device(), "mismatched cached activation wgrad layout");
        }
        TORCH_CHECK(q.numel() == q_size && scales.numel() == s_size, "mismatched FP8 wgrad tile workspace");
        pack.operands[i] = {a.data_ptr<BF>(), b_ptr, reinterpret_cast<uint8_t*>(q.data_ptr()),
                            reinterpret_cast<float*>(scales.data_ptr()), features};
        result.push_back(q);
        result.push_back(scales);
        feature_tiles += features / block;
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (!reuse_x && phase != 2)
        wgrad_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, offsets.data_ptr<int>(), experts);
    if (max_tiles > 0 && separate) {
        const auto launch = [&](auto size, auto width) {
            constexpr int words = decltype(width)::value;
            constexpr int cta = decltype(size)::value;
            const auto launch_one = [&](auto value) {
                constexpr int mode = decltype(value)::value;
                if constexpr (mode >= 2) { if (first_projection_only) return; }
                if constexpr (mode == 0) { if (reuse_dz) return; }
                if constexpr (mode == 1) { if (reuse_x) return; }
                if constexpr (mode == 2) { if (reuse_dy) return; }
                if constexpr (mode == 3) { if (reuse_h) return; }
                const cudaStream_t operand_stream = mode == 0 && dz_stream
                    ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(dz_stream)) : stream.stream();
                const dim3 grid(max_tiles, pack.operands[mode].features / block);
                if constexpr (mode == 2) {
                    if (dense_bf16_dy) {
                        quantize_wgrad<cta / 32, false, false, mode, words, true>
                            <<<grid, cta, 0, operand_stream>>>(pack);
                        return;
                    }
                }
                if constexpr (mode == 1 || mode == 2) {
                    if constexpr (words == 4) {
                        if (!panel_scales.empty()) {
                            if constexpr (mode == 2) {
                                if (compact_dy) {
                                    quantize_wgrad<cta / 32, false, true, mode, 4, true, false, true, true>
                                        <<<grid, cta, 0, operand_stream>>>(pack);
                                    return;
                                }
                            }
                            quantize_wgrad<cta / 32, false, true, mode, 4, true, false, true>
                                <<<grid, cta, 0, operand_stream>>>(pack);
                            return;
                        }
                    }
                    if (decode) {
                        if constexpr (words == 4) {
                            if (power_of_two_input) {
                                quantize_wgrad<cta / 32, false, true, mode, 4, true, true, false, false, true,
                                               false, false, false, false, 0, 0, true>
                                    <<<grid, cta, 0, operand_stream>>>(pack);
                                return;
                            }
                            if (reuse_fp8_staging) {
                                quantize_wgrad<cta / 32, false, true, mode, 4, true, true, false, false, true>
                                    <<<grid, cta, 0, operand_stream>>>(pack);
                                return;
                            }
                        }
                        if (prefetch_scales)
                            quantize_wgrad<cta / 32, false, true, mode, words, true, true>
                                <<<grid, cta, 0, operand_stream>>>(pack);
                        else if (aiu)
                            quantize_wgrad<cta / 32, false, true, mode, words, true><<<grid, cta, 0, operand_stream>>>(pack);
                        else
                            quantize_wgrad<cta / 32, false, true, mode, words><<<grid, cta, 0, operand_stream>>>(pack);
                        return;
                    }
                }
                if constexpr (mode == 0 && words == 4) {
                    if (reblock_dz) {
                        if (compact_dz) {
                            if (packed_scales == 2) {
                                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, false, true, false, false, false, 2, 2>
                                    <<<grid, 256, 0, operand_stream>>>(pack);
                            } else if (packed_scales) {
                                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, false, true, false, false, false, 2, true>
                                    <<<grid, 256, 0, operand_stream>>>(pack);
                            } else if (dz_peak_mode == 2 && inline_dz_threads == 512) {
                                quantize_wgrad<16, false, true, 0, 4, true, false, false, true, false, true, false, false, false, 2>
                                    <<<grid, 512, 0, operand_stream>>>(pack);
                            } else if (dz_peak_mode == 2) {
                                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, false, true, false, false, false, 2>
                                    <<<grid, 256, 0, operand_stream>>>(pack);
                            } else if (dz_peak_mode == 1 && inline_dz_threads == 512) {
                                quantize_wgrad<16, false, true, 0, 4, true, true, false, true, true, true, false, false, false, true>
                                    <<<grid, 512, 0, operand_stream>>>(pack);
                            } else if (dz_peak_mode == 1) {
                                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, true, true, false, false, false, true>
                                    <<<grid, 256, 0, operand_stream>>>(pack);
                            } else if (inline_dz_threads == 512) {
                                quantize_wgrad<16, false, true, 0, 4, true, true, false, true, true, true>
                                    <<<grid, 512, 0, operand_stream>>>(pack);
                            } else {
                                quantize_wgrad<8, false, true, 0, 4, true, false, false, true, true, true>
                                    <<<grid, 256, 0, operand_stream>>>(pack);
                            }
                        } else if (direct_dz) {
                            quantize_wgrad<cta / 32, false, true, 0, 4, true, false, false, false, true, true>
                                <<<grid, cta, 0, operand_stream>>>(pack);
                        } else {
                            quantize_wgrad<cta / 32, false, true, 0, 4, true, false, false, false, true>
                                <<<grid, cta, 0, operand_stream>>>(pack);
                        }
                        return;
                    }
                    if (reuse_dz_staging) {
                        quantize_wgrad<cta / 32, false, false, mode, words, true, false, false, false, true>
                            <<<grid, cta, 0, operand_stream>>>(pack);
                        return;
                    }
                }
                if constexpr (mode == 0 || mode == 3) {
                    if (aiu_bf16) {
                        quantize_wgrad<cta / 32, false, false, mode, words, true>
                            <<<grid, cta, 0, operand_stream>>>(pack);
                        return;
                    }
                }
                quantize_wgrad<cta / 32, false, false, mode, words><<<grid, cta, 0, operand_stream>>>(pack);
            };
            launch_one(std::integral_constant<int, 0>{});
            launch_one(std::integral_constant<int, 1>{});
            launch_one(std::integral_constant<int, 2>{});
            launch_one(std::integral_constant<int, 3>{});
        };
        const auto select_threads = [&](auto width) {
            if (threads == 256) launch(std::integral_constant<int, 256>{}, width);
            else launch(std::integral_constant<int, 512>{}, width);
        };
        switch (store_words) {
            case 4: select_threads(std::integral_constant<int, 4>{}); break;
            case 2: select_threads(std::integral_constant<int, 2>{}); break;
            default: select_threads(std::integral_constant<int, 1>{}); break;
        }
    } else if (max_tiles > 0 && decode) {
        const dim3 grid(max_tiles, feature_tiles);
        if (threads == 256) quantize_wgrad<8, false, true><<<grid, 256, 0, stream>>>(pack);
        else quantize_wgrad<16, false, true><<<grid, 512, 0, stream>>>(pack);
    } else if (max_tiles > 0) {
        const auto launch = [&](auto tag) {
            constexpr int cta = decltype(tag)::value;
            const dim3 grid(max_tiles, feature_tiles);
            if (scale_table) quantize_wgrad<cta / 32, true><<<grid, cta, 0, stream>>>(pack);
            else quantize_wgrad<cta / 32, false><<<grid, cta, 0, stream>>>(pack);
        };
        switch (threads) {
            case 128: launch(std::integral_constant<int, 128>{}); break;
            case 256: launch(std::integral_constant<int, 256>{}); break;
            case 512: launch(std::integral_constant<int, 512>{}); break;
            case 1024: launch(std::integral_constant<int, 1024>{}); break;
            default: TORCH_CHECK(false, "unsupported FP8 wgrad pack thread count");
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

std::vector<torch::Tensor> routed_swiglu_backward(
    torch::Tensor dh, torch::Tensor z, torch::Tensor probabilities, torch::Tensor offsets, int warp_rows, int lanes, bool write_h,
    std::optional<torch::Tensor> return_packet, std::optional<torch::Tensor> inverse,
    bool write_dz, std::optional<torch::Tensor> compact_dp, bool compact_only) {
    check(dh, torch::kBFloat16);
    check(z, torch::kBFloat16);
    check(probabilities, torch::kFloat32);
    check(offsets, torch::kInt32);
    const int m = dh.size(0), f = dh.size(1), stride = (m + 3) / 4 * 4;
    TORCH_CHECK(dh.dim() == 2 && z.dim() == 2 && z.size(0) == m && z.size(1) == 2 * f
                && f > 0 && f <= 1024 && f % block == 0 && probabilities.numel() == m && offsets.numel() > 0
                && dh.device() == z.device() && probabilities.device() == z.device() && offsets.device() == z.device(),
                "invalid weighted SwiGLU backward operands");
    TORCH_CHECK(return_packet.has_value() == inverse.has_value(), "Supply both the dP packet and its inverse");
    if (return_packet) {
        check(*return_packet, torch::kUInt8);
        check(*inverse, torch::kInt32);
        TORCH_CHECK(return_packet->device() == z.device() && inverse->device() == z.device()
                    && return_packet->dim() == 2
                    && (return_packet->size(1) == 4112 || (compact_dp && return_packet->size(1) == 4096))
                    && return_packet->size(0) == m && inverse->numel() == m && lanes != 32
                    && reinterpret_cast<uintptr_t>(return_packet->data_ptr()) % 16 == 0,
                    "Invalid FP8 SwiGLU return buffer");
    }
    c10::cuda::CUDAGuard guard(z.device());
    if (compact_dp) {
        check(*compact_dp, torch::kFloat32);
        TORCH_CHECK(return_packet && compact_dp->dim() == 1 && compact_dp->numel() == m
                    && compact_dp->device() == z.device(), "Invalid compact dP send buffer");
    }
    TORCH_CHECK(write_dz || lanes != 32, "Compressed dZ requires the native subwarp path");
    TORCH_CHECK(!compact_only || (compact_dp && !write_dz && !write_h && lanes != 32),
                "Compact-only SwiGLU requires a compact dP buffer and FP8-only dZ");
    auto dz = write_dz ? torch::empty_like(z) : z.narrow(0, 0, 0);
    auto dp = compact_only ? probabilities.narrow(0, 0, 0) : torch::empty_like(probabilities);
    auto h = write_h ? torch::empty_like(dh) : dh.narrow(0, 0, 0);
    auto* activation = write_h ? h.data_ptr<BF>() : nullptr;
    auto q = torch::empty(z.sizes(), z.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({2 * f / block, stride}, z.options().dtype(torch::kFloat32));
    TORCH_CHECK(warp_rows == 0 || warp_rows == 4 || warp_rows == 8 ||
                (compact_only && (warp_rows == 2 || warp_rows == 16)), "invalid FP8 pointwise warp count");
    TORCH_CHECK(lanes == 32 || (warp_rows != 0 && (lanes == 8 || lanes == 16)),
                "invalid FP8 pointwise subwarp");
    if (m > 0 && lanes != 32) {
        const auto launch = [&](auto rows_tag, auto lane_tag, auto compact_tag) {
            constexpr int warps = decltype(rows_tag)::value;
            constexpr int width = decltype(lane_tag)::value;
            constexpr bool compact = decltype(compact_tag)::value;
            swiglu_backward_subwarp<warps, width, compact><<<(m + warps - 1) / warps, warps * 32, 0,
                                                     at::cuda::getCurrentCUDAStream()>>>(
                dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
                offsets.data_ptr<int>() + offsets.numel() - 1, write_dz ? dz.data_ptr<BF>() : nullptr,
                compact ? nullptr : dp.data_ptr<float>(),
                activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride,
                return_packet ? return_packet->data_ptr<uint8_t>() : nullptr, inverse ? inverse->data_ptr<int>() : nullptr, m,
                compact_dp ? compact_dp->data_ptr<float>() : nullptr);
        };
        const auto select = [&](auto tag, auto compact) {
            if (lanes == 8) launch(tag, std::integral_constant<int, 8>{}, compact);
            else launch(tag, std::integral_constant<int, 16>{}, compact);
        };
        if (compact_only) {
            switch (warp_rows) {
                case 2: select(std::integral_constant<int, 2>{}, std::true_type{}); break;
                case 4: select(std::integral_constant<int, 4>{}, std::true_type{}); break;
                case 8: select(std::integral_constant<int, 8>{}, std::true_type{}); break;
                case 16: select(std::integral_constant<int, 16>{}, std::true_type{}); break;
            }
        } else if (warp_rows == 4) select(std::integral_constant<int, 4>{}, std::false_type{});
        else select(std::integral_constant<int, 8>{}, std::false_type{});
    } else if (m > 0 && warp_rows != 0) {
        const auto launch = [&](auto tag) {
            constexpr int warps = decltype(tag)::value;
            swiglu_backward_warp_rows<warps><<<(m + warps - 1) / warps, warps * 32, 0,
                                               at::cuda::getCurrentCUDAStream()>>>(
                dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
                offsets.data_ptr<int>() + offsets.numel() - 1, dz.data_ptr<BF>(), dp.data_ptr<float>(),
                activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride);
        };
        if (warp_rows == 4) launch(std::integral_constant<int, 4>{});
        else launch(std::integral_constant<int, 8>{});
    } else if (m > 0)
        swiglu_backward_quantize<<<(m + 1) / 2, 2 * (f / block) * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
            dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
            offsets.data_ptr<int>() + offsets.numel() - 1, dz.data_ptr<BF>(), dp.data_ptr<float>(),
            activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dz, dp, h, q, scales.transpose(0, 1).narrow(0, 0, m)};
}

torch::Tensor transposed_weights(torch::Tensor q) {
    check(q, torch::kFloat8_e4m3fn);
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0
                && q.size(1) % 32 == 0 && q.size(2) % 32 == 0, "invalid FP8 weight layout");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({q.size(0), q.size(2), q.size(1)}, q.options());
    transpose_fp8<<<dim3(q.size(2) / 32, q.size(1) / 32, q.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(out.data_ptr()),
        q.size(1), q.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rows", &rows, pybind11::arg("x"), pybind11::arg("offsets"),
          pybind11::arg("probabilities") = std::nullopt, pybind11::arg("lanes") = 32,
          pybind11::arg("save_h") = false);
    m.def("wire_panel_max", &wire_panel_max, pybind11::arg("x"), pybind11::arg("packed") = 0);
    m.def("router_cast_fp32", &router_cast_fp32);
    m.def("encode_wire", &encode_wire, pybind11::arg("x"), pybind11::arg("panel_scales") = std::nullopt);
    m.def("encode_wire_into_packets", &encode_wire_into_packets, pybind11::arg("x"),
          pybind11::arg("offsets"), pybind11::arg("packets"), pybind11::arg("lanes"), pybind11::arg("chunk") = -1,
          pybind11::arg("panel_scales") = std::nullopt, pybind11::arg("omit_scales") = false,
          pybind11::arg("power_of_two") = false);
    m.def("reindex_dy", &reindex_dy);
    m.def("weights", &weights, pybind11::arg("pointers"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("both") = false,
          pybind11::arg("aiu") = false, pybind11::arg("vector_transpose") = false, pybind11::arg("packed_scales") = 0);
    m.def("round_shared_scales_ue8m0", [](torch::Tensor scales) {
        check(scales, torch::kFloat32);
        c10::cuda::CUDAGuard guard(scales.device());
        if (scales.numel())
            round_shared_scales_ue8m0<<<(scales.numel() + 31) / 32, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
                scales.data_ptr<float>(), scales.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return scales;
    });
    m.def("pack_panel_scales_ue8m0", [](torch::Tensor scales) {
        check(scales, torch::kFloat32);
        c10::cuda::CUDAGuard guard(scales.device());
        auto result = torch::empty(scales.sizes(), scales.options().dtype(torch::kUInt8));
        if (scales.numel())
            pack_panel_scales_ue8m0<<<(scales.numel() + 31) / 32, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
                scales.data_ptr<float>(), result.data_ptr<uint8_t>(), scales.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return result;
    });
    m.def("prepack_shared_x", &prepack_shared_x, pybind11::arg("x0"), pybind11::arg("x1"),
          pybind11::arg("rows0"), pybind11::arg("rows1"), pybind11::arg("scales"), pybind11::arg("packed_scales") = 0);
    m.def("prepack_shared_dy", &prepack_shared_dy, pybind11::arg("dy0"), pybind11::arg("dy1"),
          pybind11::arg("rows0"), pybind11::arg("rows1"), pybind11::arg("scales"), pybind11::arg("offsets"),
          pybind11::arg("packed_scales") = 0);
    m.def("prepack_wire_dy", &prepack_wire_dy,
          pybind11::arg("wire0"), pybind11::arg("wire1"), pybind11::arg("inverse0"), pybind11::arg("inverse1"),
          pybind11::arg("source_offsets0"), pybind11::arg("source_offsets1"), pybind11::arg("rows0"),
          pybind11::arg("rows1"), pybind11::arg("scales"), pybind11::arg("offsets"),
          pybind11::arg("expand_second") = false, pybind11::arg("packed_scales") = 0);
    m.def("prepack_token_wgrad", &prepack_token_wgrad, pybind11::arg("q0"), pybind11::arg("scales0"),
          pybind11::arg("q1"), pybind11::arg("scales1"), pybind11::arg("rows0"), pybind11::arg("rows1"),
          pybind11::arg("offsets") = std::nullopt, pybind11::arg("threads") = 512,
          pybind11::arg("reuse_fp8_staging") = false, pybind11::arg("power_of_two_input") = false,
          pybind11::arg("second_capacity") = -1, pybind11::arg("packed") = std::vector<torch::Tensor>{});
    m.def("prepack_wgrad_h", &prepack_wgrad_h, pybind11::arg("h0"), pybind11::arg("h1"),
          pybind11::arg("rows0"), pybind11::arg("rows1"), pybind11::arg("offsets"), pybind11::arg("packed_scales") = 0);
    m.def("prepack_split_dz", &prepack_split_dz, pybind11::arg("inputs"),
          pybind11::arg("first_rows"), pybind11::arg("second_rows"), pybind11::arg("offsets"),
          pybind11::arg("second_capacity"), pybind11::arg("staged"), pybind11::arg("wide") = false,
          pybind11::arg("expert_begin") = 0, pybind11::arg("expert_end") = -1,
          pybind11::arg("compact") = false);
    m.def("wgrad_tiles", &wgrad_tiles, pybind11::arg("first"), pybind11::arg("second"),
          pybind11::arg("first_rows"), pybind11::arg("second_rows"),
          pybind11::arg("packed") = std::vector<torch::Tensor>{},
          pybind11::arg("second_capacity") = 0, pybind11::arg("phase") = 0,
          pybind11::arg("threads") = 512, pybind11::arg("scale_table") = std::nullopt,
          pybind11::arg("compressed") = std::vector<torch::Tensor>{}, pybind11::arg("separate") = false, pybind11::arg("store_words") = 1, pybind11::arg("aiu") = false, pybind11::arg("prefetch_scales") = false, pybind11::arg("aiu_bf16") = false, pybind11::arg("panel_scales") = std::vector<torch::Tensor>{}, pybind11::arg("packed_x") = std::vector<torch::Tensor>{}, pybind11::arg("compact_dy") = false, pybind11::arg("reuse_dz_staging") = false,
          pybind11::arg("compressed_dz") = std::vector<torch::Tensor>{}, pybind11::arg("direct_dz") = false,
          pybind11::arg("dz_stream") = 0, pybind11::arg("packed_dy") = std::vector<torch::Tensor>{},
          pybind11::arg("packed_dz") = std::vector<torch::Tensor>{}, pybind11::arg("compact_dz") = false,
          pybind11::arg("inline_dz_threads") = 0, pybind11::arg("dz_peak_mode") = 0, pybind11::arg("packed_scales") = 0,
          pybind11::arg("reuse_fp8_staging") = false, pybind11::arg("power_of_two_input") = false,
          pybind11::arg("first_projection_only") = false, pybind11::arg("dense_bf16_dy") = false);
    m.def("wgrad_scale_table", &wgrad_scale_table);
    m.def("swiglu_backward", &routed_swiglu_backward, pybind11::arg("dh"), pybind11::arg("z"),
          pybind11::arg("probabilities"), pybind11::arg("offsets"), pybind11::arg("warp_rows") = 0, pybind11::arg("lanes") = 32, pybind11::arg("write_h") = true,
          pybind11::arg("return_packet") = std::nullopt, pybind11::arg("inverse") = std::nullopt,
          pybind11::arg("write_dz") = true, pybind11::arg("compact_dp") = std::nullopt, pybind11::arg("compact_only") = false);
    m.def("transposed_weights", &transposed_weights);
}
