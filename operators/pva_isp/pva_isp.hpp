// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file pva_isp.hpp
 * @brief Public declaration of the generic Holoscan PVA ISP operator.
 *
 * The operator accepts a CUDA-visible uint16 Bayer tensor and produces a CUDA
 * uint8 NV12 tensor. Its input contract is intentionally independent of V4L2
 * so that live capture and file replay can reuse the same implementation.
 */

#pragma once

#include <pva_isp/core/pipeline.h>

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
#include <memory>
#include <string>
#include <vector>

namespace holoscan::ops {

/**
 * @brief Run the RidgeRun PVA ISP pipeline on a CUDA Bayer tensor.
 *
 * Input is a CUDA-visible uint16 tensor with shape [height, width, 1]. Output
 * is a CUDA uint8 tensor with shape [height + height / 2, width] containing
 * NV12 bytes. The input may come from any upstream operator that satisfies
 * this tensor contract; the operator does not depend on V4L2.
 *
 * Both PVA boundaries are registered as external CUDA frames and rebound for
 * each frame. Output storage comes from a small rotating CUDA-mapped pool and
 * remains alive until downstream consumers release the corresponding tensor.
 */
class PvaIspOp final : public holoscan::Operator<> {
 public:
  PvaIspOp(std::uint32_t width, std::uint32_t height, std::string parameters,
           std::int32_t cuda_device = 0, bool enable_stats = false,
           std::uint32_t output_buffer_count = 3U);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::Tensor> input;
  holoscan::Output<holoscan::Tensor> output;

 private:
  struct Config;
  struct OutputSlot;
  struct OutputTensorMemoryReference;

  [[nodiscard]] bool build_pipeline(const Config& config);
  [[nodiscard]] holoscan::expected<void, holoscan::Error> invalid_input(const char* message) const;
  [[nodiscard]] std::shared_ptr<OutputSlot> acquire_output_slot() noexcept;
  void release_output_slots() noexcept;

  std::uint32_t width_;
  std::uint32_t height_;
  std::int32_t cuda_device_;
  std::string parameters_path_;
  bool enable_stats_;
  std::uint32_t output_buffer_count_;
  std::size_t input_bytes_{};
  std::size_t output_bytes_{};
  std::unique_ptr<isp::Pipeline> pipeline_;
  isp::Frame* input_frame_{};
  isp::Frame* output_frame_{};
  std::vector<std::shared_ptr<OutputSlot>> output_slots_;
  std::size_t next_output_slot_{};
};

}  // namespace holoscan::ops
