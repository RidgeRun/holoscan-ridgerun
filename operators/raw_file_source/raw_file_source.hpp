// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file raw_file_source.hpp
 * @brief Public declaration of the generic finite file source.
 *
 * The source reads fixed-size records from a file and publishes each record
 * as a contiguous CUDA uint8 tensor. Interpretation of the bytes belongs to
 * the downstream operator.
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "frame_limit/frame_limit.hpp"

namespace holoscan::ops {

/**
 * @brief Read one fixed-size record per compute call from a finite file.
 *
 * The source validates that the file contains an integer number of records in
 * start(). It does not decode, reshape, or assign a pixel format to the
 * record. The output is a CUDA uint8 tensor with shape `[frame_bytes]`.
 */
class RawFileSourceOp final : public holoscan::Operator<> {
 public:
  /**
   * @param path Input file.
   * @param frame_bytes Number of bytes in each emitted record.
   * @param fps Replay rate.
   * @param cuda_device CUDA device ordinal for the output tensor.
   * @param frame_limit Optional number of records to emit.
   */
  RawFileSourceOp(std::string path,
                  std::size_t frame_bytes,
                  int fps = 30,
                  int cuda_device = 0,
                  FrameLimit frame_limit = FrameLimit{});
  ~RawFileSourceOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Output<holoscan::Tensor> frame;

 private:
  std::string path_;
  std::size_t frame_bytes_{};
  int fps_{};
  int cuda_device_{};
  std::chrono::nanoseconds period_{};
  std::uint64_t frame_count_{};
  std::uint64_t frame_index_{};
  std::uint64_t frame_id_{};
  FrameLimit frame_limit_;
  std::ifstream input_;
  std::uint8_t* frame_buffer_{};
};

}  // namespace holoscan::ops
