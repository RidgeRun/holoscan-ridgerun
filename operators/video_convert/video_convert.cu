// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_convert/video_convert.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "operator_utils/tensor_utils.hpp"

namespace holoscan::ops {
namespace {

struct RgbPixel {
  float red;
  float green;
  float blue;
};

struct YuvPixel {
  float y;
  float u;
  float v;
};

[[nodiscard]] holoscan::Error cuda_error(const char* operation, cudaError_t status) {
  return holoscan::Error{
      holoscan::ErrorCode::kFailure,
      std::string(operation) + " failed: " + cudaGetErrorString(status)};
}

__device__ __forceinline__ float clamp_component(float value) {
  return fminf(255.0F, fmaxf(0.0F, value));
}

__device__ __forceinline__ std::uint8_t to_byte(float value) {
  return static_cast<std::uint8_t>(clamp_component(value) + 0.5F);
}

__device__ __forceinline__ RgbPixel yuv_to_rgb(
    float y, float u, float v, VideoColorMatrix matrix, VideoColorRange range) {
  const float centered_u = u - 128.0F;
  const float centered_v = v - 128.0F;
  RgbPixel result{};
  if (range == VideoColorRange::kLimited) {
    const float luma = 1.16438356F * fmaxf(0.0F, y - 16.0F);
    if (matrix == VideoColorMatrix::kBt709) {
      result = {luma + 1.79274107F * centered_v,
                luma - 0.21324861F * centered_u - 0.53290933F * centered_v,
                luma + 2.11240179F * centered_u};
    } else {
      result = {luma + 1.59602678F * centered_v,
                luma - 0.39176229F * centered_u - 0.81296765F * centered_v,
                luma + 2.01723214F * centered_u};
    }
  } else if (matrix == VideoColorMatrix::kBt709) {
    result = {y + 1.5748F * centered_v,
              y - 0.187324F * centered_u - 0.468124F * centered_v,
              y + 1.8556F * centered_u};
  } else {
    result = {y + 1.402F * centered_v,
              y - 0.344136F * centered_u - 0.714136F * centered_v,
              y + 1.772F * centered_u};
  }
  result.red = clamp_component(result.red);
  result.green = clamp_component(result.green);
  result.blue = clamp_component(result.blue);
  return result;
}

__device__ __forceinline__ YuvPixel rgb_to_yuv(
    RgbPixel rgb, VideoColorMatrix matrix, VideoColorRange range) {
  float y = 0.0F;
  float u = 0.0F;
  float v = 0.0F;
  if (matrix == VideoColorMatrix::kBt709) {
    y = 0.2126F * rgb.red + 0.7152F * rgb.green + 0.0722F * rgb.blue;
    u = 128.0F - 0.114572F * rgb.red - 0.385428F * rgb.green + 0.5F * rgb.blue;
    v = 128.0F + 0.5F * rgb.red - 0.454153F * rgb.green - 0.045847F * rgb.blue;
  } else {
    y = 0.299F * rgb.red + 0.587F * rgb.green + 0.114F * rgb.blue;
    u = 128.0F - 0.168736F * rgb.red - 0.331264F * rgb.green + 0.5F * rgb.blue;
    v = 128.0F + 0.5F * rgb.red - 0.418688F * rgb.green - 0.081312F * rgb.blue;
  }
  if (range == VideoColorRange::kLimited) {
    y = 16.0F + y * (219.0F / 255.0F);
    u = 128.0F + (u - 128.0F) * (224.0F / 255.0F);
    v = 128.0F + (v - 128.0F) * (224.0F / 255.0F);
  }
  return {clamp_component(y), clamp_component(u), clamp_component(v)};
}

__device__ __forceinline__ RgbPixel read_rgb(
    const std::uint8_t* input,
    VideoFormat format,
    std::int32_t x,
    std::int32_t y,
    std::int32_t width,
    std::int32_t height,
    VideoColorMatrix matrix,
    VideoColorRange range) {
  const std::size_t pixel =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
      static_cast<std::size_t>(x);
  switch (format) {
    case VideoFormat::kGray8: {
      const float value = static_cast<float>(input[pixel]);
      return {value, value, value};
    }
    case VideoFormat::kRgb8: {
      const std::size_t offset = pixel * 3U;
      return {static_cast<float>(input[offset]),
              static_cast<float>(input[offset + 1U]),
              static_cast<float>(input[offset + 2U])};
    }
    case VideoFormat::kBgr8: {
      const std::size_t offset = pixel * 3U;
      return {static_cast<float>(input[offset + 2U]),
              static_cast<float>(input[offset + 1U]),
              static_cast<float>(input[offset])};
    }
    case VideoFormat::kRgba8: {
      const std::size_t offset = pixel * 4U;
      return {static_cast<float>(input[offset]),
              static_cast<float>(input[offset + 1U]),
              static_cast<float>(input[offset + 2U])};
    }
    case VideoFormat::kBgra8: {
      const std::size_t offset = pixel * 4U;
      return {static_cast<float>(input[offset + 2U]),
              static_cast<float>(input[offset + 1U]),
              static_cast<float>(input[offset])};
    }
    case VideoFormat::kYuyv:
    case VideoFormat::kUyvy: {
      const std::int32_t even_x = x & ~1;
      const std::size_t offset =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(even_x)) *
          2U;
      float luma = 0.0F;
      float u = 0.0F;
      float v = 0.0F;
      if (format == VideoFormat::kYuyv) {
        luma = static_cast<float>(input[offset + ((x & 1) != 0 ? 2U : 0U)]);
        u = static_cast<float>(input[offset + 1U]);
        v = static_cast<float>(input[offset + 3U]);
      } else {
        luma = static_cast<float>(input[offset + ((x & 1) != 0 ? 3U : 1U)]);
        u = static_cast<float>(input[offset]);
        v = static_cast<float>(input[offset + 2U]);
      }
      return yuv_to_rgb(luma, u, v, matrix, range);
    }
    case VideoFormat::kNv12: {
      const std::size_t y_plane = static_cast<std::size_t>(width) *
                                  static_cast<std::size_t>(height);
      const std::size_t uv_offset =
          y_plane + static_cast<std::size_t>(y / 2) * static_cast<std::size_t>(width) +
          static_cast<std::size_t>(x & ~1);
      return yuv_to_rgb(static_cast<float>(input[pixel]),
                        static_cast<float>(input[uv_offset]),
                        static_cast<float>(input[uv_offset + 1U]),
                        matrix,
                        range);
    }
  }
  return {};
}

__global__ void convert_to_rgb_family_kernel(
    const std::uint8_t* input,
    std::uint8_t* output,
    std::int32_t width,
    std::int32_t height,
    VideoFormat input_format,
    VideoFormat output_format,
    VideoColorMatrix matrix,
    VideoColorRange range) {
  const std::int32_t x = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const std::int32_t y = static_cast<std::int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= width || y >= height) {
    return;
  }

  const RgbPixel rgb = read_rgb(input, input_format, x, y, width, height, matrix, range);
  const std::size_t pixel =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
      static_cast<std::size_t>(x);
  switch (output_format) {
    case VideoFormat::kGray8:
      output[pixel] = to_byte(rgb_to_yuv(rgb, matrix, VideoColorRange::kFull).y);
      break;
    case VideoFormat::kRgb8: {
      const std::size_t offset = pixel * 3U;
      output[offset] = to_byte(rgb.red);
      output[offset + 1U] = to_byte(rgb.green);
      output[offset + 2U] = to_byte(rgb.blue);
      break;
    }
    case VideoFormat::kBgr8: {
      const std::size_t offset = pixel * 3U;
      output[offset] = to_byte(rgb.blue);
      output[offset + 1U] = to_byte(rgb.green);
      output[offset + 2U] = to_byte(rgb.red);
      break;
    }
    case VideoFormat::kRgba8: {
      const std::size_t offset = pixel * 4U;
      output[offset] = to_byte(rgb.red);
      output[offset + 1U] = to_byte(rgb.green);
      output[offset + 2U] = to_byte(rgb.blue);
      output[offset + 3U] = 255U;
      break;
    }
    case VideoFormat::kBgra8: {
      const std::size_t offset = pixel * 4U;
      output[offset] = to_byte(rgb.blue);
      output[offset + 1U] = to_byte(rgb.green);
      output[offset + 2U] = to_byte(rgb.red);
      output[offset + 3U] = 255U;
      break;
    }
    default: break;
  }
}

__global__ void convert_to_yuv422_kernel(
    const std::uint8_t* input,
    std::uint8_t* output,
    std::int32_t width,
    std::int32_t height,
    VideoFormat input_format,
    VideoFormat output_format,
    VideoColorMatrix matrix,
    VideoColorRange range) {
  const std::int32_t pair_x =
      static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const std::int32_t y = static_cast<std::int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (pair_x >= width / 2 || y >= height) {
    return;
  }

  const std::int32_t x = pair_x * 2;
  const YuvPixel first = rgb_to_yuv(
      read_rgb(input, input_format, x, y, width, height, matrix, range), matrix, range);
  const YuvPixel second = rgb_to_yuv(
      read_rgb(input, input_format, x + 1, y, width, height, matrix, range), matrix, range);
  const std::uint8_t u = to_byte((first.u + second.u) * 0.5F);
  const std::uint8_t v = to_byte((first.v + second.v) * 0.5F);
  const std::size_t offset =
      (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
       static_cast<std::size_t>(x)) *
      2U;
  if (output_format == VideoFormat::kYuyv) {
    output[offset] = to_byte(first.y);
    output[offset + 1U] = u;
    output[offset + 2U] = to_byte(second.y);
    output[offset + 3U] = v;
  } else {
    output[offset] = u;
    output[offset + 1U] = to_byte(first.y);
    output[offset + 2U] = v;
    output[offset + 3U] = to_byte(second.y);
  }
}

__global__ void convert_to_nv12_y_kernel(
    const std::uint8_t* input,
    std::uint8_t* output,
    std::int32_t width,
    std::int32_t height,
    VideoFormat input_format,
    VideoColorMatrix matrix,
    VideoColorRange range) {
  const std::int32_t x = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const std::int32_t y = static_cast<std::int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= width || y >= height) {
    return;
  }
  const RgbPixel rgb = read_rgb(input, input_format, x, y, width, height, matrix, range);
  const YuvPixel yuv = rgb_to_yuv(rgb, matrix, range);
  output[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)] = to_byte(yuv.y);
}

__global__ void convert_to_nv12_uv_kernel(
    const std::uint8_t* input,
    std::uint8_t* output,
    std::int32_t width,
    std::int32_t height,
    VideoFormat input_format,
    VideoColorMatrix matrix,
    VideoColorRange range) {
  const std::int32_t block_x =
      static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const std::int32_t block_y =
      static_cast<std::int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (block_x >= width / 2 || block_y >= height / 2) {
    return;
  }

  const std::int32_t x = block_x * 2;
  const std::int32_t y = block_y * 2;
  float u = 0.0F;
  float v = 0.0F;
  for (std::int32_t dy = 0; dy < 2; ++dy) {
    for (std::int32_t dx = 0; dx < 2; ++dx) {
      const RgbPixel rgb =
          read_rgb(input, input_format, x + dx, y + dy, width, height, matrix, range);
      const YuvPixel yuv = rgb_to_yuv(rgb, matrix, range);
      u += yuv.u;
      v += yuv.v;
    }
  }
  const std::size_t y_plane =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  const std::size_t offset =
      y_plane + static_cast<std::size_t>(block_y) * static_cast<std::size_t>(width) +
      static_cast<std::size_t>(x);
  output[offset] = to_byte(u * 0.25F);
  output[offset + 1U] = to_byte(v * 0.25F);
}

}  // namespace

VideoConvertOp::VideoConvertOp(VideoConvertConfig config)
    : config_(config),
      input_bytes_(video_frame_bytes(config.width, config.height, config.input_format)),
      output_bytes_(video_frame_bytes(config.width, config.height, config.output_format)) {
  if (config_.cuda_device < 0) {
    throw std::invalid_argument("VideoConvertOp CUDA device must be nonnegative");
  }
}

void VideoConvertOp::setup(holoscan::OperatorSpec& spec) {
  holoscan::TensorRepresentation input_representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt8Dtype,
      .rank = std::nullopt,
  };
  if (config_.input_format != VideoFormat::kNv12) {
    input_representation.rank = 3U;
  }
  holoscan::TensorRepresentation output_representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt8Dtype,
      .rank = 3U,
  };
  spec.input(input, "input")
      .queue_depth(1U)
      .expects_tensor(holoscan::TensorInputSpec{.representation = input_representation});
  spec.output(output, "output")
      .max_emits_per_compute(1U)
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = output_representation,
          .bounds = holoscan::tensor_bounds(output_bytes_),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
}

holoscan::Contract VideoConvertOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

holoscan::expected<void, holoscan::Error> VideoConvertOp::compute(
    holoscan::ExecutionContext& context) {
  cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kNotSupported, "CUDA stream is unavailable"});
  }

  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }

  const auto expected_shape =
      video_frame_shape(config_.width, config_.height, config_.input_format);
  const std::array<std::int64_t, 2U> rank2_nv12_shape{
      static_cast<std::int64_t>(config_.height + config_.height / 2),
      static_cast<std::int64_t>(config_.width)};
  const holoscan::Tensor& tensor = sample->data;
  const std::uint8_t* input_data = tensor.data_as<std::uint8_t>();
  const bool is_rank2_nv12_layout =
      config_.input_format == VideoFormat::kNv12 && shape_equals(tensor, rank2_nv12_shape);
  const bool expected_shape_matches =
      shape_equals(tensor, expected_shape) ||
      is_rank2_nv12_layout;
  if (!is_cuda_tensor(tensor) || tensor.device().device_id != config_.cuda_device ||
      !same_dtype(tensor.dtype(), kUInt8Dtype) ||
      !expected_shape_matches || !tensor.is_contiguous() ||
      tensor.nbytes() != static_cast<std::int64_t>(input_bytes_) || input_data == nullptr) {
    return holoscan::make_unexpected(invalid_tensor(
        "VideoConvertOp input does not match the configured CUDA uint8 format"));
  }

  if (config_.input_format == config_.output_format) {
    if (is_rank2_nv12_layout) {
      return holoscan::make_unexpected(invalid_tensor(
          "VideoConvertOp cannot forward rank-2 NV12 without conversion"));
    }
    return output.emit(std::move(*sample));
  }

  const auto output_shape =
      video_frame_shape(config_.width, config_.height, config_.output_format);
  auto loan = output.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = output_shape, .dtype = kUInt8Dtype});
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return holoscan::make_unexpected(std::move(writer).error());
  }
  if (writer->byte_size() != output_bytes_ || writer->data() == nullptr) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure,
                        "VideoConvertOp received an invalid output allocation"});
  }

  constexpr dim3 block{16U, 16U, 1U};
  if (config_.output_format == VideoFormat::kYuyv ||
      config_.output_format == VideoFormat::kUyvy) {
    const dim3 grid{
        static_cast<unsigned int>((config_.width / 2 + 15) / 16),
        static_cast<unsigned int>((config_.height + 15) / 16), 1U};
    convert_to_yuv422_kernel<<<grid, block, 0U, stream>>>(
        input_data, writer->data_as<std::uint8_t>(), config_.width, config_.height,
        config_.input_format, config_.output_format,
        config_.color_matrix, config_.color_range);
  } else if (config_.output_format == VideoFormat::kNv12) {
    const dim3 y_grid{
        static_cast<unsigned int>((config_.width + 15) / 16),
        static_cast<unsigned int>((config_.height + 15) / 16), 1U};
    const dim3 uv_grid{
        static_cast<unsigned int>((config_.width / 2 + 15) / 16),
        static_cast<unsigned int>((config_.height / 2 + 15) / 16), 1U};
    convert_to_nv12_y_kernel<<<y_grid, block, 0U, stream>>>(
        input_data, writer->data_as<std::uint8_t>(), config_.width, config_.height,
        config_.input_format, config_.color_matrix, config_.color_range);
    convert_to_nv12_uv_kernel<<<uv_grid, block, 0U, stream>>>(
        input_data, writer->data_as<std::uint8_t>(), config_.width, config_.height,
        config_.input_format, config_.color_matrix, config_.color_range);
  } else {
    const dim3 grid{
        static_cast<unsigned int>((config_.width + 15) / 16),
        static_cast<unsigned int>((config_.height + 15) / 16), 1U};
    convert_to_rgb_family_kernel<<<grid, block, 0U, stream>>>(
        input_data, writer->data_as<std::uint8_t>(), config_.width, config_.height,
        config_.input_format, config_.output_format,
        config_.color_matrix, config_.color_range);
  }
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
    return holoscan::make_unexpected(cuda_error("VideoConvertOp kernel launch", status));
  }

  auto committed = std::move(*writer).commit();
  if (!committed) {
    return holoscan::make_unexpected(std::move(committed).error());
  }
  return output.emit(std::move(*loan), forwarded_emit_options(sample->metadata));
}

}  // namespace holoscan::ops
