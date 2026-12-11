// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file raw_bayer_aligner.hpp
 * @brief Public declaration of the CUDA RAW Bayer byte-record aligner.
 */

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

namespace holoscan::ops {

enum class RawBayerFormat {
  kUInt16LittleEndian,
  kPackedRG10,
};

/**
 * @brief Decode one CUDA byte record into a CUDA uint16 Bayer tensor.
 *
 * The operator is deliberately separate from RawFileSourceOp: file reading
 * remains format agnostic while Bayer packing and tensor alignment are owned
 * by the consumer that needs them.
 */
class RawBayerAlignerOp final : public holoscan::Operator<> {
 public:
  RawBayerAlignerOp(int width, int height, RawBayerFormat format, int cuda_device = 0);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::Tensor> input;
  holoscan::Output<holoscan::Tensor> output;

 private:
  int width_{};
  int height_{};
  RawBayerFormat format_{};
  int cuda_device_{};
  std::size_t encoded_bytes_{};
  std::size_t decoded_bytes_{};
};

}  // namespace holoscan::ops
