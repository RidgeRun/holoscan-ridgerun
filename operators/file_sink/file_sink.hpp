// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file file_sink.hpp
 * @brief Public declaration of the generic contiguous tensor file sink.
 *
 * The sink is format-agnostic: the application supplies the expected byte
 * count and a label used for diagnostics instead of hard-coding NV12.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <memory>
#include <string>

namespace holoscan::ops {

/**
 * @brief Write contiguous host or CUDA tensor payloads to a binary file.
 *
 * The application supplies the expected byte count and a format label. The
 * operator does not assume NV12 or a particular camera and keeps the file
 * open for the lifetime of the graph. CUDA tensors must reside on the
 * configured cuda_device; CPU tensors remain supported without CUDA staging.
 */
class FileSinkOp final : public holoscan::Operator<> {
 public:
  /**
   * @param path Output file path.
   * @param expected_bytes Payload size for each frame.
   * @param format_label Format name used in diagnostics.
   * @param frame_limit Optional number of frames before signaling completion.
   * @param done Shared completion flag.
   * @param cuda_device CUDA device ordinal expected for CUDA input tensors.
   */
  FileSinkOp(std::string path, std::size_t expected_bytes, std::string format_label,
             std::uint64_t frame_limit = 0U, std::shared_ptr<std::atomic_bool> done = {},
             int cuda_device = 0);
  ~FileSinkOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::Tensor> input;

 private:
  std::string path_;
  std::size_t expected_bytes_{};
  std::string format_label_;
  std::uint64_t frame_limit_{};
  std::uint64_t frames_written_{};
  std::shared_ptr<std::atomic_bool> done_;
  int cuda_device_{};
  void* host_staging_{};
  std::ofstream output_;
};

}  // namespace holoscan::ops
