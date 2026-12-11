// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "operator_utils/video_format.hpp"

namespace holoscan::ops {

struct VideoConvertConfig {
  std::int32_t width{};
  std::int32_t height{};
  VideoFormat input_format{VideoFormat::kBgra8};
  VideoFormat output_format{VideoFormat::kBgra8};
  VideoColorMatrix color_matrix{VideoColorMatrix::kBt601};
  VideoColorRange color_range{VideoColorRange::kLimited};
  std::int32_t cuda_device{};
};

/**
 * Convert CUDA video tensors between supported RGB, grayscale, and YUV formats.
 *
 * Input and output tensors are contiguous uint8 CUDA tensors. RGB and packed YUV tensors use
 * rank 3. NV12 input accepts both a rank-2 single-allocation layout and the rank-3 layout used by
 * this operator. Dimensions, formats, color matrix, and range are specified by `VideoConvertConfig`.
 * Identical input and output formats are forwarded without allocating or copying the payload when
 * their representation is already compatible.
 */
class VideoConvertOp final : public holoscan::Operator<> {
 public:
  explicit VideoConvertOp(VideoConvertConfig config);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::Tensor> input;
  holoscan::Output<holoscan::Tensor> output;

 private:
  VideoConvertConfig config_;
  std::size_t input_bytes_{};
  std::size_t output_bytes_{};
};

}  // namespace holoscan::ops
