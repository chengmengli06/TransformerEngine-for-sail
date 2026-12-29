// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// See LICENSE for license information.

// Optional PPU adapter linked separately so the main TE extension can load without PCCL.
#include <hggc_runtime.h>
#include <pccl.h>
#include <pccl_device.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace {

void check(pcclResult_t status) {
  if (status != pcclSuccess) throw std::runtime_error(pcclGetErrorString(status));
}

void check(hggcError_t status) {
  if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

py::bytes unique_id() {
  pcclUniqueId id;
  check(pcclGetUniqueId(&id));
  return py::bytes(reinterpret_cast<const char*>(&id), sizeof(id));
}

// One control warp for the whole EP group. No CTA copies the payload.
__global__ void fence_peers(pcclDevComm dev, int channel) {
  pcclCoopWarp warp;
  pcclLsaBarrierSession<pcclCoopWarp> sync(warp, dev, pcclTeamTagLsa{}, channel);
  sync.sync(warp, hggc::memory_order_acq_rel);
}

__global__ void map_slots(pcclWindow_t window, size_t offset, void** slots) {
  slots[threadIdx.x] = pcclGetLsaPointer(window, offset, threadIdx.x);
}

constexpr int kPeers = 32;

class Window {
 public:
  Window(const std::string& key, int rank, int size, size_t hidden, size_t capacity) {
    pcclUniqueId id;
    if (key.size() != sizeof(id) || size != kPeers || rank < 0 || rank >= size || !capacity ||
        !hidden || hidden % 128 != 0 || hidden > SIZE_MAX / sizeof(uint16_t) / kPeers / capacity) {
      throw std::invalid_argument("Invalid Zero-CTA communicator or packet size");
    }
    std::memcpy(&id, key.data(), sizeof(id));
    row_bytes_ = hidden * sizeof(uint16_t);
    stride_ = capacity * row_bytes_;
    pcclConfig_t config = PCCL_CONFIG_INITIALIZER;
    config.CTAPolicy = PCCL_CTA_POLICY_ZERO;
    try {
      check(pcclCommInitRankConfig(&comm_, size, id, rank, &config));
      pcclCommProperties props = PCCL_COMM_PROPERTIES_INITIALIZER;
      check(pcclCommQueryProperties(comm_, &props));
      if (!props.deviceApiSupport || props.nLsaTeams != 1) {
        throw std::runtime_error(
            "Zero-CTA requires a single PCCL LSA team with device API support");
      }
      pcclDevCommRequirements req = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
      req.lsaBarrierCount = 2;
      check(pcclDevCommCreate(comm_, &req, &dev_));
      check(pcclMemAlloc(&inbox_, size * stride_));
      check(
          pcclCommWindowRegister(comm_, inbox_, size * stride_, &window_, PCCL_WIN_COLL_SYMMETRIC));
      // Reuse the idle window as scratch once at setup. The device resolves
      // rank-relative mappings. No address is exchanged via a Python object.
      map_slots<<<1, kPeers>>>(window_, rank * stride_, static_cast<void**>(inbox_));
      check(hggcGetLastError());
      check(hggcMemcpy(slots_.data(), inbox_, sizeof(slots_), hggcMemcpyDeviceToHost));
    } catch (...) {
      abort();
      throw;
    }
  }

  // Successful exit closes collectively. Never run a collective from Python GC.
  ~Window() {
    if (comm_) abort();
  }

  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;

  void exchange(const py::object& input, const py::object& output, const std::vector<size_t>& send,
                const std::vector<size_t>& receive, uintptr_t handle) {
    if (!comm_ || send.size() != kPeers || receive.size() != kPeers) {
      throw std::invalid_argument("Invalid peer list or closed workspace");
    }
    const auto* src = packet(input, send);
    auto* dst = packet(output, receive);
    auto stream = reinterpret_cast<hggcStream_t>(handle);
    py::gil_scoped_release release;
    // Do not overwrite a peer's previous inbox until it has drained its reads.
    fence_peers<<<1, kPeers, 0, stream>>>(dev_, 0);
    check(hggcGetLastError());
    for (int peer = 0; peer < kPeers; ++peer) {
      const size_t bytes = send[peer] * row_bytes_;
      if (bytes == 0) continue;
      check(hggcMemcpyAsync(slots_[peer], src, bytes, hggcMemcpyDeviceToDevice, stream));
      src += bytes;
    }
    fence_peers<<<1, kPeers, 0, stream>>>(dev_, 1);
    check(hggcGetLastError());
    for (int peer = 0; peer < kPeers; ++peer) {
      const size_t bytes = receive[peer] * row_bytes_;
      if (bytes == 0) continue;
      const auto* slot = static_cast<const char*>(inbox_) + peer * stride_;
      check(hggcMemcpyAsync(dst, slot, bytes, hggcMemcpyDeviceToDevice, stream));
      dst += bytes;
    }
  }

  void close() {
    py::gil_scoped_release release;
    if (!comm_) return;
    check(pcclDevCommDestroy(comm_, &dev_));
    check(hggcDeviceSynchronize());
    check(pcclCommWindowDeregister(comm_, window_));
    check(pcclCommFinalize(comm_));
    check(pcclCommDestroy(comm_));
    comm_ = nullptr;
    check(pcclMemFree(inbox_));
    inbox_ = nullptr;
  }

 private:
  char* packet(const py::object& tensor, const std::vector<size_t>& counts) const {
    size_t rows = 0;
    for (auto count : counts) {
      if (count > stride_ / row_bytes_) throw std::invalid_argument("Peer capacity exceeded");
      rows += count;
    }
    if (!tensor.attr("is_cuda").cast<bool>() || !tensor.attr("is_contiguous")().cast<bool>() ||
        tensor.attr("numel")().cast<size_t>() != rows * (row_bytes_ / 2) ||
        tensor.attr("element_size")().cast<size_t>() != 2) {
      throw std::invalid_argument("Expected a compact 16-bit MegaMoE payload");
    }
    return reinterpret_cast<char*>(tensor.attr("data_ptr")().cast<uintptr_t>());
  }

  void abort() {
    if (comm_) pcclCommAbort(comm_);
    if (inbox_) pcclMemFree(inbox_);
  }

  pcclComm_t comm_ = nullptr;
  pcclDevComm dev_{};
  pcclWindow_t window_ = nullptr;
  void* inbox_ = nullptr;
  size_t stride_, row_bytes_;
  std::array<void*, kPeers> slots_{};
};

}  // namespace

PYBIND11_MODULE(_te_pccl_zero_cta, m) {
  m.def("unique_id", &unique_id);
  py::class_<Window>(m, "Window")
      .def(py::init<const std::string&, int, int, size_t, size_t>())
      .def("exchange", &Window::exchange)
      .def("close", &Window::close);
}
