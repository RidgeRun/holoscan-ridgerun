// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "drm_display/drm_display.hpp"

#include <cuda_runtime_api.h>
#include <poll.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "drm_display/drm_buffer.hpp"
#include "drm_display/drm_device.hpp"
#include "drm_display/drm_display_kernel.hpp"
#include "operator_utils/tensor_utils.hpp"

namespace holoscan::ops {
namespace {

using holoscan::ops::kUInt8Dtype;
using holoscan::ops::same_dtype;
using holoscan::ops::shape_equals;

[[nodiscard]] holoscan::expected<void, holoscan::Error> failure(
    holoscan::ErrorCode code, std::string message) {
  return holoscan::make_unexpected(holoscan::Error{code, std::move(message)});
}

[[nodiscard]] std::string errno_message(std::string_view operation) {
  std::ostringstream message;
  message << operation << " failed: " << std::strerror(errno);
  return message.str();
}

[[nodiscard]] std::string cuda_message(std::string_view operation, cudaError_t status) {
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status);
  return message.str();
}

}  // namespace

struct DrmDisplayOp::Impl {
  Impl(int width,
       int height,
       std::string device,
       std::uint32_t requested_connector,
       std::string requested_mode,
       int cuda_device)
      : drm(width,
            height,
            std::move(device),
            requested_connector,
            std::move(requested_mode)),
        cuda_device(cuda_device) {
    event_context.version = DRM_EVENT_CONTEXT_VERSION;
    event_context.page_flip_handler = &Impl::page_flip_handler;
  }

  ~Impl() { cleanup(); }

  static void page_flip_handler(int,
                                unsigned int,
                                unsigned int,
                                unsigned int,
                                void* data) {
    auto* self = static_cast<Impl*>(data);
    self->flip_pending = false;
    self->current_buffer = self->pending_buffer;
  }

  void start() {
    cleanup();
    try {
      const cudaError_t selected = cudaSetDevice(cuda_device);
      if (selected != cudaSuccess) {
        throw std::runtime_error(cuda_message("cudaSetDevice(DRM display)", selected));
      }
      drm.start();
      const auto& selected_mode = drm.mode();
      for (auto& buffer : buffers) {
        buffer = std::make_unique<DrmBuffer>(
            drm.fd(), selected_mode.hdisplay, selected_mode.vdisplay, cuda_device);
      }
      drm.set_framebuffer(buffers.front()->framebuffer());

      std::fprintf(stderr,
                   "[drm_display] device=%s connector=%u crtc=%u mode=%dx%d@%d\n",
                   drm.path().c_str(),
                   drm.connector_id(),
                   drm.crtc_id(),
                   selected_mode.hdisplay,
                   selected_mode.vdisplay,
                   selected_mode.vrefresh);
    } catch (const std::exception& exception) {
      std::fprintf(stderr,
                   "[drm_display] start failed on %s: %s\n",
                   drm.path().c_str(),
                   exception.what());
      cleanup();
      throw;
    } catch (...) {
      std::fprintf(stderr,
                   "[drm_display] start failed on %s: unknown error\n",
                   drm.path().c_str());
      cleanup();
      throw;
    }
  }

  void stop() { cleanup(); }

  void wait_for_flip() {
    while (flip_pending) {
      pollfd descriptor{};
      descriptor.fd = drm.fd();
      descriptor.events = POLLIN;
      int result = 0;
      do {
        result = poll(&descriptor, 1, 2000);
      } while (result < 0 && errno == EINTR);
      if (result == 0) {
        throw std::runtime_error("timed out waiting for DRM page-flip event");
      }
      if (result < 0) {
        throw std::runtime_error(errno_message("poll DRM page-flip"));
      }
      if (drmHandleEvent(drm.fd(), &event_context) != 0) {
        throw std::runtime_error(errno_message("drmHandleEvent"));
      }
    }
  }

  void cleanup() noexcept {
    if (flip_pending) {
      try {
        wait_for_flip();
      } catch (const std::exception&) {
        // The device may already be disconnected during shutdown. Continue
        // cleanup and let the kernel reclaim the active DRM resources.
        flip_pending = false;
      }
    }

    if (!drm.is_open()) {
      for (auto& buffer : buffers) {
        buffer.reset();
      }
      return;
    }

    // Restore the saved CRTC while our current framebuffer still exists.
    drm.restore_crtc();
    for (auto& buffer : buffers) {
      buffer.reset();
    }
    drm.close();

    flip_pending = false;
    current_buffer = 0U;
    pending_buffer = 0U;
  }

  DrmDevice drm;
  int cuda_device{};
  std::array<std::unique_ptr<DrmBuffer>, 2U> buffers{};
  drmEventContext event_context{};
  std::uint32_t current_buffer{};
  std::uint32_t pending_buffer{};
  bool flip_pending{};
};

DrmDisplayOp::DrmDisplayOp(int width,
                           int height,
                           std::string device,
                           std::uint32_t connector_id,
                           std::string mode,
                           const DrmInputFormat input_format,
                           const int cuda_device)
    : width_(width),
      height_(height),
      input_format_(input_format),
      cuda_device_(cuda_device),
      frame_bytes_(0U) {
  if (width_ <= 0 || height_ <= 0) {
    throw std::invalid_argument("DRM display width and height must be positive");
  }
  if (cuda_device_ < 0) {
    throw std::invalid_argument("DRM display CUDA device must be nonnegative");
  }
  if ((width_ & 1) != 0 || (input_format_ == DrmInputFormat::kNv12 && (height_ & 1) != 0)) {
    throw std::invalid_argument("DRM display dimensions must be even for the selected format");
  }
  const auto unsigned_width = static_cast<std::size_t>(width_);
  const auto unsigned_height = static_cast<std::size_t>(height_);
  if (input_format_ == DrmInputFormat::kNv12) {
    if (unsigned_height > std::numeric_limits<std::size_t>::max() / 3U ||
        unsigned_width >
            std::numeric_limits<std::size_t>::max() / (unsigned_height + unsigned_height / 2U)) {
      throw std::invalid_argument("DRM NV12 frame byte count overflows size_t");
    }
  } else if (unsigned_width > std::numeric_limits<std::size_t>::max() / 2U ||
             unsigned_height >
                 std::numeric_limits<std::size_t>::max() / (unsigned_width * 2U)) {
    throw std::invalid_argument("DRM YUYV frame byte count overflows size_t");
  }
  frame_bytes_ = input_format_ == DrmInputFormat::kNv12
                     ? unsigned_width * (unsigned_height + unsigned_height / 2U)
                     : unsigned_width * unsigned_height * 2U;
  impl_ = std::make_unique<Impl>(
      width_, height_, std::move(device), connector_id, std::move(mode), cuda_device_);
}

DrmDisplayOp::~DrmDisplayOp() = default;

void DrmDisplayOp::setup(holoscan::OperatorSpec& spec) {
  const holoscan::TensorRepresentation representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt8Dtype,
      .rank = input_format_ == DrmInputFormat::kNv12 ? 2U : 3U,
  };
  spec.input(input, "input")
      .queue_depth(1U)
      .expects_tensor(holoscan::TensorInputSpec{.representation = representation});
}

holoscan::Contract DrmDisplayOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void DrmDisplayOp::start() { impl_->start(); }

void DrmDisplayOp::stop() { impl_->stop(); }

holoscan::expected<void, holoscan::Error> DrmDisplayOp::compute(
    holoscan::ExecutionContext& context) {
  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }

  const holoscan::Tensor& tensor = sample->data;
  const bool is_nv12 = input_format_ == DrmInputFormat::kNv12;
  const std::array<std::int64_t, 2U> expected_nv12_shape{
      static_cast<std::int64_t>(height_ + height_ / 2), static_cast<std::int64_t>(width_)};
  const std::array<std::int64_t, 3U> expected_yuyv_shape{
      static_cast<std::int64_t>(height_), static_cast<std::int64_t>(width_), 2};
  const bool expected_shape = is_nv12 ? shape_equals(tensor, expected_nv12_shape)
                                      : shape_equals(tensor, expected_yuyv_shape);
  if (tensor.data() == nullptr || tensor.device().device_type != kDLCUDA ||
      tensor.device().device_id != cuda_device_ || !same_dtype(tensor.dtype(), kUInt8Dtype) ||
      !expected_shape || !tensor.is_contiguous() ||
      tensor.nbytes() != static_cast<std::int64_t>(frame_bytes_)) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   is_nv12 ? "DrmDisplayOp expects contiguous CUDA uint8 [height + height / 2,width] NV12 input"
                           : "DrmDisplayOp expects contiguous CUDA uint8 [height,width,2] YUYV input");
  }

  try {
    impl_->wait_for_flip();
    const cudaStream_t stream = context.cuda_stream().get();
    if (stream == nullptr) {
      return failure(holoscan::ErrorCode::kNotSupported,
                     "DrmDisplayOp has no runtime CUDA stream");
    }

    const std::uint32_t next_buffer = (impl_->current_buffer + 1U) % 2U;
    DrmBuffer& destination = *impl_->buffers[next_buffer];
    if (!destination.cuda_accessible()) {
      return failure(
          holoscan::ErrorCode::kNotSupported,
          "DrmDisplayOp requires a CUDA-accessible DRM mapping on this platform");
    }
    const cudaError_t launched =
        is_nv12
            ? launch_nv12_to_bgra(tensor.data_as<std::uint8_t>(), destination.device_pointer(),
                                  destination.pitch(), width_, height_, stream)
            : launch_yuyv_to_bgra(tensor.data_as<std::uint8_t>(), destination.device_pointer(),
                                  destination.pitch(), width_, height_, stream);
    if (launched != cudaSuccess) {
      return failure(holoscan::ErrorCode::kFailure,
                     cuda_message(is_nv12 ? "NV12-to-DRM-BGRA kernel launch"
                                           : "YUYV-to-DRM-BGRA kernel launch",
                                  launched));
    }

    // DRM starts scanning after the page flip. This synchronization prevents
    // it from observing a partially written framebuffer; it is not a payload copy.
    const cudaError_t synchronized = cudaStreamSynchronize(stream);
    if (synchronized != cudaSuccess) {
      return failure(holoscan::ErrorCode::kFailure,
                     cuda_message("cudaStreamSynchronize(DRM framebuffer)", synchronized));
    }

    impl_->pending_buffer = next_buffer;
    if (drmModePageFlip(impl_->drm.fd(),
                        impl_->drm.crtc_id(),
                        destination.framebuffer(),
                        DRM_MODE_PAGE_FLIP_EVENT,
                        impl_.get()) != 0) {
      impl_->pending_buffer = impl_->current_buffer;
      return failure(holoscan::ErrorCode::kFailure, errno_message("drmModePageFlip"));
    }
    impl_->flip_pending = true;
    return {};
  } catch (const std::exception& error) {
    return failure(holoscan::ErrorCode::kFailure, error.what());
  }
}

}  // namespace holoscan::ops
