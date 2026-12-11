// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file file_sink.cpp
 * @brief Implementation of the generic contiguous tensor file sink.
 *
 *   Host or CUDA tensor -> binary file
 *
 * The sink keeps the output open for the graph lifetime and validates the
 * tensor size and performs a final CUDA-to-host transfer only for file I/O.
 */

#include "file_sink/file_sink.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace holoscan::ops {

FileSinkOp::FileSinkOp(std::string path, const std::size_t expected_bytes, std::string format_label,
                       const std::uint64_t frame_limit, std::shared_ptr<std::atomic_bool> done,
                       const int cuda_device)
    : path_(std::move(path)),
      expected_bytes_(expected_bytes),
      format_label_(std::move(format_label)),
      frame_limit_(frame_limit),
      done_(std::move(done)),
      cuda_device_(cuda_device) {
  if (path_.empty() || expected_bytes_ == 0U || format_label_.empty() || cuda_device_ < 0) {
    throw std::invalid_argument(
        "FileSinkOp path, byte count, format, and CUDA device are required");
  }
}

FileSinkOp::~FileSinkOp() { stop(); }

void FileSinkOp::setup(holoscan::OperatorSpec& spec) { spec.input(input, "input").queue_depth(1U); }

holoscan::Contract FileSinkOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void FileSinkOp::start() {
  stop();
  output_.open(path_, std::ios::binary | std::ios::trunc);
  if (!output_) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                 "cannot open " + format_label_ + " output: " + path_);
  }
  frames_written_ = 0U;
}

void FileSinkOp::stop() {
  if (output_.is_open()) {
    output_.flush();
    output_.close();
  }
  if (host_staging_ != nullptr) {
    static_cast<void>(cudaFreeHost(host_staging_));
    host_staging_ = nullptr;
  }
}

holoscan::expected<void, holoscan::Error> FileSinkOp::compute(holoscan::ExecutionContext&) {
  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }

  const auto& tensor = sample->data;
  if (tensor.data() == nullptr || !tensor.is_contiguous() ||
      tensor.nbytes() != static_cast<std::int64_t>(expected_bytes_) ||
      (tensor.device().device_type != kDLCPU && tensor.device().device_type != kDLCUDA)) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                        "FileSinkOp received an invalid contiguous tensor for " + format_label_});
  }

  auto ready = tensor.synchronize_for_host();
  if (!ready) {
    return holoscan::make_unexpected(std::move(ready).error());
  }

  const void* write_data = tensor.data();
  if (tensor.device().device_type == kDLCUDA) {
    if (tensor.device().device_id != cuda_device_) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kInvalidArgument,
          "FileSinkOp CUDA tensor device does not match the configured CUDA device"});
    }
    const cudaError_t selected = cudaSetDevice(tensor.device().device_id);
    if (selected != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kNotSupported,
          std::string("FileSinkOp cudaSetDevice failed: ") + cudaGetErrorString(selected)});
    }
    if (host_staging_ == nullptr) {
      const cudaError_t allocated =
          cudaHostAlloc(&host_staging_, expected_bytes_, cudaHostAllocPortable);
      if (allocated != cudaSuccess) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kResourceExhausted,
            std::string("FileSinkOp cudaHostAlloc failed: ") + cudaGetErrorString(allocated)});
      }
    }
    const cudaError_t copied =
        cudaMemcpy(host_staging_, tensor.data(), expected_bytes_, cudaMemcpyDeviceToHost);
    if (copied != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kFailure,
          std::string("FileSinkOp D2H copy failed: ") + cudaGetErrorString(copied)});
    }
    write_data = host_staging_;
  }
  output_.write(reinterpret_cast<const char*>(write_data),
                static_cast<std::streamsize>(expected_bytes_));
  if (!output_) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "failed to write output: " + path_});
  }

  ++frames_written_;
  if (done_ != nullptr && frame_limit_ != 0U && frames_written_ >= frame_limit_) {
    done_->store(true, std::memory_order_release);
  }
  return {};
}

}  // namespace holoscan::ops
