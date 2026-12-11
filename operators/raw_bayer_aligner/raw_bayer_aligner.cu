// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file raw_bayer_aligner.cu
 * @brief CUDA decoding of byte records into uint16 Bayer tensors.
 */

#include "raw_bayer_aligner/raw_bayer_aligner.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "operator_utils/tensor_utils.hpp"

namespace holoscan::ops {
namespace {

std::size_t checked_pixels(const int width, const int height) {
  if (width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0) {
    throw std::invalid_argument("RAW Bayer dimensions must be positive and even");
  }
  const auto unsigned_width = static_cast<std::size_t>(width);
  const auto unsigned_height = static_cast<std::size_t>(height);
  if (unsigned_width > std::numeric_limits<std::size_t>::max() / unsigned_height) {
    throw std::overflow_error("RAW Bayer pixel count overflows size_t");
  }
  return unsigned_width * unsigned_height;
}

std::size_t encoded_bytes(const std::size_t pixels, const RawBayerFormat format) {
  if (format == RawBayerFormat::kUInt16LittleEndian) {
    if (pixels > std::numeric_limits<std::size_t>::max() / 2U) {
      throw std::overflow_error("RAW Bayer byte count overflows size_t");
    }
    return pixels * 2U;
  }
  if ((pixels % 4U) != 0U || pixels > (std::numeric_limits<std::size_t>::max() / 5U) * 4U) {
    throw std::invalid_argument("packed RG10 dimensions must contain groups of four pixels");
  }
  return pixels / 4U * 5U;
}

[[nodiscard]] holoscan::Error cuda_error(const char* operation, const cudaError_t status) {
  return holoscan::Error{holoscan::ErrorCode::kFailure,
                          std::string(operation) + " failed: " + cudaGetErrorString(status)};
}

__global__ void align_u16_le_kernel(const std::uint8_t* input,
                                    std::uint16_t* output,
                                    std::size_t pixels) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= pixels) {
    return;
  }
  const std::size_t offset = index * 2U;
  output[index] = static_cast<std::uint16_t>(input[offset]) |
                  (static_cast<std::uint16_t>(input[offset + 1U]) << 8U);
}

__global__ void align_rg10_kernel(const std::uint8_t* input,
                                  std::uint16_t* output,
                                  std::size_t pixels) {
  const std::size_t group = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t groups = pixels / 4U;
  if (group >= groups) {
    return;
  }
  const std::size_t input_offset = group * 5U;
  const std::uint8_t low_bits = input[input_offset + 4U];
  const std::size_t output_offset = group * 4U;
  output[output_offset] = static_cast<std::uint16_t>(input[input_offset]) |
                          ((low_bits & 0x03U) << 8U);
  output[output_offset + 1U] = static_cast<std::uint16_t>(input[input_offset + 1U]) |
                              ((low_bits & 0x0CU) << 6U);
  output[output_offset + 2U] = static_cast<std::uint16_t>(input[input_offset + 2U]) |
                              ((low_bits & 0x30U) << 4U);
  output[output_offset + 3U] = static_cast<std::uint16_t>(input[input_offset + 3U]) |
                              ((low_bits & 0xC0U) << 2U);
}

}  // namespace

RawBayerAlignerOp::RawBayerAlignerOp(const int width,
                                     const int height,
                                     const RawBayerFormat format,
                                     const int cuda_device)
    : width_(width),
      height_(height),
      format_(format),
      cuda_device_(cuda_device),
      encoded_bytes_(encoded_bytes(checked_pixels(width, height), format)),
      decoded_bytes_(checked_pixels(width, height) * sizeof(std::uint16_t)) {
  if (cuda_device_ < 0) {
    throw std::invalid_argument("RAW Bayer CUDA device must be nonnegative");
  }
}

void RawBayerAlignerOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(input, "input")
      .queue_depth(1U)
      .expects_tensor(holoscan::TensorInputSpec{
          .representation = {
              .memory_kind = holoscan::MemoryKind::kCudaDevice,
              .dtype = kUInt8Dtype,
              .rank = 1U,
          },
          .bounds = holoscan::tensor_bounds(encoded_bytes_),
      });
  spec.output(output, "output")
      .max_emits_per_compute(1U)
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = {
              .memory_kind = holoscan::MemoryKind::kCudaDevice,
              .dtype = kUInt16Dtype,
              .rank = 3U,
          },
          .bounds = holoscan::tensor_bounds(decoded_bytes_),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
}

holoscan::Contract RawBayerAlignerOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

holoscan::expected<void, holoscan::Error> RawBayerAlignerOp::compute(
    holoscan::ExecutionContext& context) {
  const cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kNotSupported, "RAW Bayer aligner has no CUDA stream"});
  }
  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }
  const holoscan::Tensor& tensor = sample->data;
  const std::array<std::int64_t, 1U> input_shape{
      static_cast<std::int64_t>(encoded_bytes_)};
  if (tensor.data() == nullptr || tensor.device().device_type != kDLCUDA ||
      tensor.device().device_id != cuda_device_ || !same_dtype(tensor.dtype(), kUInt8Dtype) ||
      !shape_equals(tensor, input_shape) || !tensor.is_contiguous() ||
      tensor.nbytes() != static_cast<std::int64_t>(encoded_bytes_)) {
    return holoscan::make_unexpected(invalid_tensor(
        "RawBayerAlignerOp expects a contiguous CUDA uint8 byte record"));
  }

  const holoscan::TensorShape output_shape{
      static_cast<std::int64_t>(height_), static_cast<std::int64_t>(width_), 1};
  auto loan = output.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = output_shape, .dtype = kUInt16Dtype});
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto writer = loan->write(stream);
  if (!writer) {
    return holoscan::make_unexpected(std::move(writer).error());
  }
  constexpr unsigned int kThreads = 256U;
  const std::size_t pixels = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
  const unsigned int blocks = static_cast<unsigned int>((
      (format_ == RawBayerFormat::kUInt16LittleEndian ? pixels : pixels / 4U) + kThreads - 1U) /
      kThreads);
  if (format_ == RawBayerFormat::kUInt16LittleEndian) {
    align_u16_le_kernel<<<blocks, kThreads, 0U, stream>>>(
        tensor.data_as<std::uint8_t>(), writer->data_as<std::uint16_t>(), pixels);
  } else {
    align_rg10_kernel<<<blocks, kThreads, 0U, stream>>>(
        tensor.data_as<std::uint8_t>(), writer->data_as<std::uint16_t>(), pixels);
  }
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
    return holoscan::make_unexpected(cuda_error("RAW Bayer alignment kernel", status));
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    return holoscan::make_unexpected(std::move(committed).error());
  }
  return output.emit(std::move(*loan), forwarded_emit_options(sample->metadata));
}

}  // namespace holoscan::ops
