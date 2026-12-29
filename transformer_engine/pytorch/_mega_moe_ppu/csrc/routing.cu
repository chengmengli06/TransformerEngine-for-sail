#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

template <typename T, int K>
__global__ void route_sum_kernel(const T* y, const int64_t* inverse, T* output,
                                int64_t hidden, int runtime_k) {
    const int64_t token = blockIdx.x;
    const int k = K ? K : runtime_k;
    for (int64_t column = threadIdx.x; column < hidden; column += blockDim.x) {
        float sum = 0.f;
#pragma unroll
        for (int slot = 0; slot < k; ++slot) {
            const int64_t row = inverse[token * k + slot];
            sum += static_cast<float>(y[row * hidden + column]);
        }
        output[token * hidden + column] = static_cast<T>(sum);
    }
}

template <typename T>
__global__ void route_gather_kernel(const T* x, const int64_t* order, T* output,
                                   int64_t hidden, int topk) {
    const int64_t route = blockIdx.x;
    const int64_t token = order[route] / topk;
    for (int64_t column = threadIdx.x; column < hidden; column += blockDim.x)
        output[route * hidden + column] = x[token * hidden + column];
}

__global__ void route_sum_bf16_vec8(const at::BFloat16* y, const int64_t* inverse,
                                  at::BFloat16* output, int64_t hidden) {
    const int64_t column = (static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x) * 8;
    if (column >= hidden) return;
    float accum[8] = {0.f};
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int64_t row = inverse[static_cast<int64_t>(blockIdx.x) * 8 + slot];
        uint4 packed = *reinterpret_cast<const uint4*>(y + row * hidden + column);
        const auto* values = reinterpret_cast<const at::BFloat16*>(&packed);
#pragma unroll
        for (int index = 0; index < 8; ++index)
            accum[index] += static_cast<float>(values[index]);
    }
    uint4 packed;
    auto* values = reinterpret_cast<at::BFloat16*>(&packed);
#pragma unroll
    for (int index = 0; index < 8; ++index)
        values[index] = static_cast<at::BFloat16>(accum[index]);
    *reinterpret_cast<uint4*>(output + static_cast<int64_t>(blockIdx.x)*hidden + column) = packed;
}

__global__ void route_gather_bf16_vec8(const at::BFloat16* x, const int64_t* order,
                                     at::BFloat16* output, int64_t hidden, int topk) {
    const int64_t column = (static_cast<int64_t>(blockIdx.y)*blockDim.x + threadIdx.x)*8;
    if (column >= hidden) return;
    const int64_t route = blockIdx.x;
    const int64_t token = order[route] / topk;
    *reinterpret_cast<uint4*>(output + route*hidden + column) =
        *reinterpret_cast<const uint4*>(x + token*hidden + column);
}

void validate(const torch::Tensor& input, const torch::Tensor& indices) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.is_contiguous(),
                "Expected contiguous CUDA [rows, hidden] input");
    TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16
                || input.scalar_type() == at::ScalarType::Float, "Expected BF16 or FP32 input");
    TORCH_CHECK(indices.is_cuda() && indices.device() == input.device()
                && indices.scalar_type() == torch::kInt64 && indices.is_contiguous(),
                "Expected contiguous int64 indices on input device");
}

torch::Tensor route_sum(torch::Tensor y, torch::Tensor inverse, int64_t tokens, int64_t topk, int64_t threads) {
    validate(y, inverse);
    TORCH_CHECK(threads == 64 || threads == 128 || threads == 256 || threads == 512, "Invalid CUDA route tile");
    TORCH_CHECK(topk > 0 && tokens >= 0 && inverse.numel() == tokens * topk
                && y.size(0) == tokens * topk, "Inconsistent route sum dimensions");
    c10::cuda::CUDAGuard guard(y.device());
    auto output = torch::empty({tokens, y.size(1)}, y.options());
    if (tokens && y.size(1)) {
        auto stream = at::cuda::getCurrentCUDAStream();
        if (y.scalar_type() == at::ScalarType::BFloat16 && topk == 8 && y.size(1)%8 == 0) {
            dim3 grid(tokens, (y.size(1)/8 + threads-1)/threads);
            route_sum_bf16_vec8<<<grid, threads, 0, stream>>>(y.data_ptr<at::BFloat16>(),
                inverse.data_ptr<int64_t>(), output.data_ptr<at::BFloat16>(), y.size(1));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
                                       y.scalar_type(), "mega_route_sum", [&] {
            if (topk == 8)
                route_sum_kernel<scalar_t, 8><<<tokens, 256, 0, stream>>>(
                    y.data_ptr<scalar_t>(), inverse.data_ptr<int64_t>(),
                    output.data_ptr<scalar_t>(), y.size(1), topk);
            else
                route_sum_kernel<scalar_t, 0><<<tokens, 256, 0, stream>>>(
                    y.data_ptr<scalar_t>(), inverse.data_ptr<int64_t>(),
                    output.data_ptr<scalar_t>(), y.size(1), topk);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}

torch::Tensor route_gather(torch::Tensor x, torch::Tensor order, int64_t topk) {
    validate(x, order);
    TORCH_CHECK(topk > 0 && order.numel() == x.size(0) * topk,
                "Inconsistent route gather dimensions");
    c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::empty({order.numel(), x.size(1)}, x.options());
    if (order.numel() && x.size(1)) {
        auto stream = at::cuda::getCurrentCUDAStream();
        if (x.scalar_type() == at::ScalarType::BFloat16 && x.size(1)%8 == 0) {
            dim3 grid(order.numel(), (x.size(1)/8+255)/256);
            route_gather_bf16_vec8<<<grid, 256, 0, stream>>>(x.data_ptr<at::BFloat16>(),
                order.data_ptr<int64_t>(), output.data_ptr<at::BFloat16>(), x.size(1), topk);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
                                       x.scalar_type(), "mega_route_gather", [&] {
            route_gather_kernel<scalar_t><<<order.numel(), 256, 0, stream>>>(
                x.data_ptr<scalar_t>(), order.data_ptr<int64_t>(),
                output.data_ptr<scalar_t>(), x.size(1), topk);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}

__global__ void route_pack_kernel(const float* probabilities, const bool* mapping,
                                  float* packed_probabilities, int64_t* packed_indices,
                                  int64_t tokens) {
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x)*(blockDim.x/32) + threadIdx.x/32;
    if (row >= tokens) return;
    const int expert = lane*8;
    int bits = 0;
#pragma unroll
    for (int index = 0; index < 8; ++index)
        bits |= static_cast<int>(mapping[row*256 + expert + index]) << index;
    const int count = __popc(static_cast<unsigned int>(bits));
    int prefix = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int previous = __shfl_up_sync(0xffffffff, prefix, offset);
        if (lane >= offset) prefix += previous;
    }
    prefix -= count;
#pragma unroll
    for (int index = 0; index < 8; ++index) {
        if (bits & (1 << index)) {
            const int slot = prefix + __popc(static_cast<unsigned int>(bits & ((1 << index)-1)));
            if (slot < 8) {
                packed_probabilities[row*8 + slot] = probabilities[row*256 + expert + index];
                packed_indices[row*8 + slot] = expert + index;
            }
        }
    }
}

__global__ void route_pack_backward_kernel(const float* gradient, const int64_t* indices,
                                           float* dense_gradient, int64_t tokens) {
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x)*(blockDim.x/32) + threadIdx.x/32;
    if (row >= tokens) return;
#pragma unroll
    for (int index = 0; index < 8; ++index)
        dense_gradient[row*256 + lane*8 + index] = 0.f;
    __syncwarp(0xffffffff);
    if (lane < 8)
        dense_gradient[row*256 + indices[row*8 + lane]] = gradient[row*8 + lane];
}

std::vector<torch::Tensor> route_pack(torch::Tensor probabilities, torch::Tensor mapping) {
    TORCH_CHECK(probabilities.is_cuda() && probabilities.is_contiguous()
        && probabilities.scalar_type() == at::ScalarType::Float
        && probabilities.dim() == 2 && probabilities.size(1) == 256,
        "Expected contiguous CUDA FP32 [tokens,256] probabilities");
    TORCH_CHECK(mapping.device() == probabilities.device() && mapping.is_contiguous()
        && mapping.scalar_type() == at::ScalarType::Bool && mapping.sizes() == probabilities.sizes(),
        "Expected matching contiguous Boolean expert mask");
    c10::cuda::CUDAGuard guard(probabilities.device());
    const int64_t tokens = probabilities.size(0);
    auto packed = torch::empty({tokens,8},probabilities.options());
    auto indices = torch::empty({tokens,8},probabilities.options().dtype(at::ScalarType::Long));
    if (tokens) {
        route_pack_kernel<<<(tokens+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
            probabilities.data_ptr<float>(), mapping.data_ptr<bool>(),
            packed.data_ptr<float>(), indices.data_ptr<int64_t>(), tokens);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {packed,indices};
}

torch::Tensor route_pack_backward(torch::Tensor gradient, torch::Tensor indices) {
    TORCH_CHECK(gradient.is_cuda() && gradient.is_contiguous()
        && gradient.scalar_type() == at::ScalarType::Float && gradient.dim() == 2
        && gradient.size(1) == 8 && indices.is_contiguous()
        && indices.device() == gradient.device() && indices.scalar_type() == at::ScalarType::Long
        && indices.sizes() == gradient.sizes(), "Expected FP32 [tokens,8] gradients and int64 indices");
    c10::cuda::CUDAGuard guard(gradient.device());
    auto output = torch::empty({gradient.size(0),256},gradient.options());
    if (gradient.size(0)) {
        route_pack_backward_kernel<<<(gradient.size(0)+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
            gradient.data_ptr<float>(), indices.data_ptr<int64_t>(),output.data_ptr<float>(),gradient.size(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("route_sum", &route_sum, pybind11::arg("y"), pybind11::arg("inverse"),
               pybind11::arg("tokens"), pybind11::arg("topk"), pybind11::arg("threads")=128);
    module.def("route_gather", &route_gather);
    module.def("route_pack", &route_pack);
    module.def("route_pack_backward", &route_pack_backward);
}
