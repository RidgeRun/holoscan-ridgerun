// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file raw_file_source.cpp
 * @brief Implementation of the generic finite file source.
 *
 *   File record -> CUDA uint8 tensor
 *
 * File I/O uses one pinned host record as the explicit I/O boundary. The
 * graph-facing output is a CUDA tensor and carries no format-specific decode.
 */

#include "raw_file_source/raw_file_source.hpp"

#include <cuda_runtime_api.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "operator_utils/tensor_utils.hpp"

namespace holoscan::ops {

RawFileSourceOp::RawFileSourceOp(std::string path,
                                 const std::size_t frame_bytes,
                                 const int fps,
                                 const int cuda_device,
                                 FrameLimit frame_limit)
    : path_(std::move(path)),
      frame_bytes_(frame_bytes),
      fps_(fps),
      cuda_device_(cuda_device),
      period_(std::chrono::nanoseconds{fps > 0 ? 1'000'000'000LL / fps : 0}),
      frame_limit_(std::move(frame_limit)) {
  if (path_.empty() || frame_bytes_ == 0U || fps_ <= 0 || cuda_device_ < 0) {
    throw std::invalid_argument(
        "file source path, frame size, FPS, and CUDA device must be valid");
  }
}

RawFileSourceOp::~RawFileSourceOp() { stop(); }

void RawFileSourceOp::setup(holoscan::OperatorSpec& spec) {
  const holoscan::TensorRepresentation representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt8Dtype,
      .rank = 1U,
      .strides = holoscan::TensorStridePolicy::kContiguousOnly,
  };
  spec.output(frame, "frame")
      .max_emits_per_compute(1U)
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = representation,
          .bounds = holoscan::tensor_bounds(frame_bytes_),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
          .transfer = std::nullopt,
      });
}

holoscan::Contract RawFileSourceOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnClock{.period = period_});
  return result;
}

void RawFileSourceOp::start() {
  stop();
  const cudaError_t selected = cudaSetDevice(cuda_device_);
  if (selected != cudaSuccess) {
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kNotSupported,
        std::string("cudaSetDevice failed: ") + cudaGetErrorString(selected));
  }
  input_.open(path_, std::ios::binary | std::ios::ate);
  if (!input_) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kNotFound,
                                 "cannot open file input: " + path_);
  }
  const auto size = input_.tellg();
  if (size <= 0 || static_cast<std::uintmax_t>(size) % frame_bytes_ != 0U) {
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kInvalidArgument,
        "file input size is not an integer number of records: " + path_);
  }
  frame_count_ = static_cast<std::uint64_t>(size) / frame_bytes_;
  input_.seekg(0, std::ios::beg);
  const cudaError_t allocated =
      cudaHostAlloc(reinterpret_cast<void**>(&frame_buffer_), frame_bytes_, cudaHostAllocPortable);
  if (allocated != cudaSuccess) {
    stop();
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kResourceExhausted,
        std::string("cudaHostAlloc(file record) failed: ") + cudaGetErrorString(allocated));
  }
}

void RawFileSourceOp::stop() {
  if (input_.is_open()) {
    input_.close();
  }
  if (frame_buffer_ != nullptr) {
    static_cast<void>(cudaFreeHost(frame_buffer_));
    frame_buffer_ = nullptr;
  }
  frame_count_ = 0U;
  frame_index_ = 0U;
  frame_id_ = 0U;
}

holoscan::expected<void, holoscan::Error> RawFileSourceOp::compute(
    holoscan::ExecutionContext& context) {
  if (frame_limit_.reached()) {
    return {};
  }
  if (frame_index_ >= frame_count_) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "file source has no record available"});
  }

  const holoscan::TensorShape shape{static_cast<std::int64_t>(frame_bytes_)};
  auto loan = frame.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = shape, .dtype = kUInt8Dtype});
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return holoscan::make_unexpected(std::move(writer).error());
  }
  if (writer->data() == nullptr || writer->byte_size() != frame_bytes_) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                        "file source output allocation is invalid"});
  }
  if (context.cuda_stream().get() == nullptr || frame_buffer_ == nullptr) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kNotSupported, "file source requires a CUDA stream and host buffer"});
  }

  input_.read(reinterpret_cast<char*>(frame_buffer_), static_cast<std::streamsize>(frame_bytes_));
  if (input_.gcount() != static_cast<std::streamsize>(frame_bytes_)) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure,
                        "file input ended before a complete record"});
  }

  const cudaError_t copied = cudaMemcpyAsync(writer->data(), frame_buffer_, frame_bytes_,
                                             cudaMemcpyHostToDevice, context.cuda_stream().get());
  if (copied != cudaSuccess) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure,
                        std::string("file source H2D copy failed: ") +
                            cudaGetErrorString(copied)});
  }
  const cudaError_t synchronized = cudaStreamSynchronize(context.cuda_stream().get());
  if (synchronized != cudaSuccess) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kFailure,
        std::string("file source H2D synchronization failed: ") +
            cudaGetErrorString(synchronized)});
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    return holoscan::make_unexpected(std::move(committed).error());
  }

  ++frame_index_;
  frame_limit_.record_frame();
  return frame.emit(
      std::move(*loan),
      holoscan::EmitOptions{.capture_time = context.activation_time(), .frame_id = ++frame_id_});
}

}  // namespace holoscan::ops
