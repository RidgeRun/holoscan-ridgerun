// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file pva_isp.cpp
 * @brief Holoscan wrapper around the RidgeRun PVA ISP pipeline.
 *
 *   CUDA Bayer tensor -> external CUDA PVA frame -> external CUDA NV12 tensor
 *
 * The operator loads the YAML configuration, builds the configured PVA graph,
 * registers the input and output frames, and processes one frame per compute
 * invocation. It is independent of the upstream capture mechanism.
 */

#include "pva_isp/pva_isp.hpp"

#include <cuda_runtime_api.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/memory/memory_storage_type.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "operator_utils/tensor_utils.hpp"

namespace holoscan::ops {
namespace {

constexpr char kInputStage[] = "input_stage0";
constexpr char kPreRgbStage[] = "pre_rgb0";
constexpr char kConvolutionColorCorrectionStage[] = "convolution_color_correction0";
constexpr char kPostRgbDlutStage[] = "post_rgb_dlut0";

template <typename T>
std::vector<T> yaml_vector(const YAML::Node& node, const char* key) {
  const auto values = node[key];
  if (!values || !values.IsSequence()) {
    throw std::runtime_error(std::string("missing YAML sequence: ") + key);
  }
  std::vector<T> result;
  result.reserve(values.size());
  for (const auto& value : values) {
    result.push_back(value.as<T>());
  }
  return result;
}

std::size_t checked_image_bytes(std::uint32_t width, std::uint32_t height,
                                std::size_t bytes_per_pixel) {
  const auto pixels = static_cast<std::size_t>(width) * height;
  if (width == 0U || height == 0U ||
      pixels > std::numeric_limits<std::size_t>::max() / bytes_per_pixel) {
    throw std::invalid_argument("invalid PVA ISP image dimensions");
  }
  return pixels * bytes_per_pixel;
}

holoscan::Error failure(const std::string& message) {
  return holoscan::Error{holoscan::ErrorCode::kFailure, message};
}

}  // namespace

struct PvaIspOp::Config {
  int input_shift{};
  std::vector<std::uint16_t> x_pts;
  std::vector<std::uint16_t> y_pts;
  std::array<std::uint16_t, 4U> black_level{};
  std::array<float, 4U> channel_gains{1.0F, 1.0F, 1.0F, 1.0F};
  std::array<float, 5U> u_ref{};
  std::array<float, 5U> v_ref{};
  bool use_calibration{};
  bool manual_wb{};
  std::array<float, 3U> manual_wb_gains{1.0F, 1.0F, 1.0F};
  std::uint32_t bayer_pattern{};
  std::vector<std::int16_t> kernel;
  int convolution_shift{};
  std::vector<std::int16_t> color_matrix;
  int color_shift{};
  bool build_lut{true};
  double gamma{1.0};
  std::vector<std::uint16_t> gamma_lut;
  double brightness{};
  double gtm_scale_min{};
  double gtm_scale_max{1.0};
  double gtm_white_point_min{};
  double gtm_highlight_boost{1.0};
  double gtm_temporal_alpha{1.0};
};

constexpr double kSceneGrayTarget = 0.18;

struct PvaIspOp::OutputSlot {
  ~OutputSlot() {
    if (host_address != nullptr) {
      static_cast<void>(cudaFreeHost(host_address));
    }
  }

  void* host_address{};
  void* device_address{};
  std::atomic_bool in_use{false};
};

struct PvaIspOp::OutputTensorMemoryReference final : public holoscan::TensorMemoryReference {
  explicit OutputTensorMemoryReference(std::shared_ptr<OutputSlot> slot) : slot_(std::move(slot)) {}

  [[nodiscard]] bool has_readiness_stream_contract() const noexcept override { return true; }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> synchronize_for_consumer(
      cudaStream_t) override {
    // PVA::process() is synchronous and returns only after the output is ready.
    return {};
  }

  [[nodiscard]] bool set_deallocation_stream(cudaStream_t stream) override {
    deallocation_stream_ = stream;
    return true;
  }

  ~OutputTensorMemoryReference() override {
    if (deallocation_stream_ != nullptr) {
      const cudaError_t status = cudaStreamSynchronize(deallocation_stream_);
      if (status != cudaSuccess) {
        std::fprintf(stderr, "[pva_isp] output CUDA stream synchronization failed: %s\n",
                     cudaGetErrorString(status));
      }
    }
    if (slot_ != nullptr) {
      slot_->in_use.store(false, std::memory_order_release);
    }
  }

 private:
  std::shared_ptr<OutputSlot> slot_;
  cudaStream_t deallocation_stream_{};
};

PvaIspOp::PvaIspOp(const std::uint32_t width, const std::uint32_t height, std::string parameters,
                   const std::int32_t cuda_device, const bool enable_stats,
                   const std::uint32_t output_buffer_count)
    : width_(width),
      height_(height),
      cuda_device_(cuda_device),
      parameters_path_(std::move(parameters)),
      enable_stats_(enable_stats),
      output_buffer_count_(output_buffer_count),
      input_bytes_(checked_image_bytes(width, height, sizeof(std::uint16_t))),
      output_bytes_(checked_image_bytes(width, height + height / 2U, sizeof(std::uint8_t))) {
  if ((width_ & 1U) != 0U || (height_ & 1U) != 0U) {
    throw std::invalid_argument("PvaIspOp requires even image dimensions");
  }
  if (cuda_device_ < 0) {
    throw std::invalid_argument("PvaIspOp CUDA device must be nonnegative");
  }
  if (output_buffer_count_ == 0U) {
    throw std::invalid_argument("PvaIspOp requires at least one output buffer");
  }
}

void PvaIspOp::setup(holoscan::OperatorSpec& spec) {
  const holoscan::TensorRepresentation input_representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt16Dtype,
      .rank = 3U,
      .strides = std::nullopt,
  };
  const holoscan::TensorRepresentation output_representation{
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .dtype = kUInt8Dtype,
      .rank = 2U,
      .strides = holoscan::TensorStridePolicy::kContiguousOnly,
  };
  spec.input(input, "input")
      // PVA processes one frame synchronously. Keeping a second RAW frame here
      // only increases host memory pressure and latency when the producer is
      // faster than the PVA stage.
      .queue_depth(1U)
      .expects_tensor(holoscan::TensorInputSpec{
          .representation = input_representation,
          .bounds = holoscan::tensor_bounds(input_bytes_),
          .memory_conversion = std::nullopt,
      });
  spec.output(output, "output")
      .max_emits_per_compute(1U)
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = output_representation,
          .bounds = holoscan::tensor_bounds(output_bytes_),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
          .transfer = std::nullopt,
      });
}

holoscan::Contract PvaIspOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void PvaIspOp::start() {
  try {
    const YAML::Node root = YAML::LoadFile(parameters_path_);
    const YAML::Node decompand = root["decompand"];
    const YAML::Node black_level = root["black_level"];
    const YAML::Node digital_gain = root["digital_gain"];
    const YAML::Node white_balance = root["white_balance"];
    const YAML::Node demosaic = root["demosaic"];
    const YAML::Node convolution = root["convolution"];
    const YAML::Node color_correction = root["color_correction"];
    const YAML::Node gamma = root["gamma_tone_mapping"];
    const YAML::Node global_tm = root["global_tone_mapping"];
    if (!decompand || !black_level || !digital_gain || !white_balance || !demosaic ||
        !convolution || !color_correction || !gamma || !global_tm) {
      throw std::runtime_error("PVA ISP YAML is missing a required section");
    }

    Config config;
    config.input_shift = decompand["input_shift"].as<int>();
    config.x_pts = yaml_vector<std::uint16_t>(decompand, "x_pts");
    config.y_pts = yaml_vector<std::uint16_t>(decompand, "y_pts");
    config.black_level = {
        black_level["channel00"].as<std::uint16_t>(),
        black_level["channel01"].as<std::uint16_t>(),
        black_level["channel10"].as<std::uint16_t>(),
        black_level["channel11"].as<std::uint16_t>(),
    };
    const auto channel_gains = yaml_vector<float>(digital_gain, "channel_gains");
    if (channel_gains.size() != config.channel_gains.size()) {
      throw std::runtime_error("PVA ISP channel gains must have four entries");
    }
    if (!std::all_of(channel_gains.begin(), channel_gains.end(),
                     [](const float gain) { return std::isfinite(gain) && gain > 0.0F; })) {
      throw std::runtime_error("PVA ISP channel gains must be finite and positive");
    }
    std::copy(channel_gains.begin(), channel_gains.end(), config.channel_gains.begin());

    const auto u_ref = yaml_vector<float>(white_balance, "u_ref");
    const auto v_ref = yaml_vector<float>(white_balance, "v_ref");
    if (u_ref.size() != config.u_ref.size() || v_ref.size() != config.v_ref.size()) {
      throw std::runtime_error("PVA ISP white-balance references must have five entries");
    }
    std::copy(u_ref.begin(), u_ref.end(), config.u_ref.begin());
    std::copy(v_ref.begin(), v_ref.end(), config.v_ref.begin());
    config.use_calibration = white_balance["use_calibration"].as<bool>();
    config.manual_wb = white_balance["manual_wb"].as<bool>();
    const auto manual_gains = yaml_vector<float>(white_balance, "manual_wb_gains");
    if (manual_gains.size() != config.manual_wb_gains.size()) {
      throw std::runtime_error("PVA ISP manual white-balance gains must have three entries");
    }
    std::copy(manual_gains.begin(), manual_gains.end(), config.manual_wb_gains.begin());

    config.bayer_pattern = demosaic["bayer_pattern"].as<std::uint32_t>();
    config.kernel = yaml_vector<std::int16_t>(convolution, "kernel");
    config.convolution_shift = convolution["shift"].as<int>();
    config.color_matrix = yaml_vector<std::int16_t>(color_correction, "matrix");
    config.color_shift = color_correction["shift"].as<int>();
    config.build_lut = gamma["build_lut"].as<bool>();
    config.gamma = gamma["gamma"].as<double>();
    if (!config.build_lut) {
      config.gamma_lut = yaml_vector<std::uint16_t>(gamma, "lut");
    }
    config.brightness = global_tm["brightness"].as<double>();
    config.gtm_scale_min = global_tm["gtm_scale_min"].as<double>();
    config.gtm_scale_max = global_tm["gtm_scale_max"].as<double>();
    if (global_tm["gtm_white_point_min"]) {
      config.gtm_white_point_min = global_tm["gtm_white_point_min"].as<double>();
    }
    if (global_tm["gtm_highlight_boost"]) {
      config.gtm_highlight_boost = global_tm["gtm_highlight_boost"].as<double>();
    }
    config.gtm_temporal_alpha = global_tm["gtm_temporal_alpha"].as<double>();

    if (!build_pipeline(config)) {
      throw std::runtime_error("PVA ISP pipeline construction failed");
    }
  } catch (const YAML::Exception& error) {
    throw std::runtime_error(std::string("PVA ISP YAML error: ") + error.what());
  }
}

bool PvaIspOp::build_pipeline(const Config& config) {
  if (config.bayer_pattern > 3U || config.x_pts.size() != 9U || config.y_pts.size() != 9U ||
      config.kernel.size() != 9U || config.color_matrix.size() != 9U || config.input_shift < 0 ||
      config.input_shift > 16) {
    return false;
  }

  if (cudaSetDevice(cuda_device_) != cudaSuccess) {
    return false;
  }
  output_slots_.reserve(output_buffer_count_);
  for (std::uint32_t index = 0U; index < output_buffer_count_; ++index) {
    auto slot = std::make_shared<OutputSlot>();
    if (cudaHostAlloc(&slot->host_address, output_bytes_,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
      release_output_slots();
      return false;
    }
    if (cudaHostGetDevicePointer(&slot->device_address, slot->host_address, 0U) != cudaSuccess ||
        slot->device_address == nullptr) {
      release_output_slots();
      return false;
    }
    output_slots_.push_back(std::move(slot));
  }

  pipeline_ = std::make_unique<isp::Pipeline>();
  pipeline_->setLogger([](const isp::LogLevel level, const std::string_view message) {
    if (level == isp::LogLevel::kError || level == isp::LogLevel::kWarning) {
      std::cerr << "[PVA ISP] " << message << '\n';
    }
  });

  auto* input_stage = pipeline_->addStage(isp::StageType::kInputStage, kInputStage);
  auto* pre_rgb = pipeline_->addStage(isp::StageType::kPreRGB, kPreRgbStage);
  auto* convolution_color_correction = pipeline_->addStage(
      isp::StageType::kConvolutionColorCorrection, kConvolutionColorCorrectionStage);
  auto* post_rgb_dlut = pipeline_->addStage(isp::StageType::kPostRGBDLUT, kPostRgbDlutStage);
  if (!input_stage || !pre_rgb || !convolution_color_correction || !post_rgb_dlut ||
      !pipeline_->linkMany({input_stage, pre_rgb, convolution_color_correction, post_rgb_dlut}) ||
      (!config.manual_wb && !pipeline_->link(input_stage, "gains", pre_rgb, "gains")) ||
      !pipeline_->link(convolution_color_correction, "scene_key", post_rgb_dlut, "scene_key")) {
    return false;
  }

  const auto set = [this](const std::string_view stage, const std::string_view property,
                          const isp::StagePropertyValue& value) {
    return pipeline_->setStageProperty(stage, property, value);
  };
  const std::vector<float> channel_gains(config.channel_gains.begin(), config.channel_gains.end());
  const bool uniform_channel_gains = std::all_of(
      config.channel_gains.begin() + 1, config.channel_gains.end(),
      [reference = config.channel_gains.front()](const float gain) { return gain == reference; });

  // Older PVA input stages expose only the scalar digital_gain property. Four
  // equal channel gains are equivalent to that scalar, so use it directly and
  // avoid probing an unsupported property during normal bring-up. The vector
  // property remains available for configurations that require per-channel
  // gains on PVA versions that support it.
  bool has_channel_gain_api = false;
  if (uniform_channel_gains) {
    if (!set(kInputStage, "digital_gain",
             static_cast<double>(config.channel_gains.front()))) {
      std::cerr << "[PVA ISP] input stage does not support digital_gain\n";
      return false;
    }
  } else {
    has_channel_gain_api =
        set(kInputStage, "channel_gains", isp::StagePropertyValue{channel_gains});
    if (!has_channel_gain_api) {
      std::cerr << "[PVA ISP] input stage does not support non-uniform channel gains\n";
      return false;
    }
  }
  if (!has_channel_gain_api &&
      (config.gtm_white_point_min != 0.0 || config.gtm_highlight_boost != 1.0)) {
    std::cerr << "[PVA ISP] tone-mapping controls are not supported by the "
                 "selected implementation\n";
    return false;
  }
  const double brightness =
      has_channel_gain_api ? config.brightness / kSceneGrayTarget : config.brightness;
  if (!set(kInputStage, "shift_bits", static_cast<std::int64_t>(config.input_shift)) ||
      !set(kInputStage, "x_pts", isp::StagePropertyValue{config.x_pts}) ||
      !set(kInputStage, "y_pts", isp::StagePropertyValue{config.y_pts}) ||
      !set(kInputStage, "channel00", static_cast<std::int64_t>(config.black_level[0])) ||
      !set(kInputStage, "channel01", static_cast<std::int64_t>(config.black_level[1])) ||
      !set(kInputStage, "channel10", static_cast<std::int64_t>(config.black_level[2])) ||
      !set(kInputStage, "channel11", static_cast<std::int64_t>(config.black_level[3])) ||
      !set(kInputStage, "manual_gain", config.manual_wb) ||
      !set(kInputStage, "use_calibration", config.use_calibration) ||
      !set(kInputStage, "u_ref",
           isp::StagePropertyValue{std::vector<float>(config.u_ref.begin(), config.u_ref.end())}) ||
      !set(kInputStage, "v_ref",
           isp::StagePropertyValue{std::vector<float>(config.v_ref.begin(), config.v_ref.end())}) ||
      !set(kPreRgbStage, "use_manual_gains", config.manual_wb) ||
      !set(kPreRgbStage, "manual_gains",
           isp::StagePropertyValue{
               std::vector<float>(config.manual_wb_gains.begin(), config.manual_wb_gains.end())}) ||
      !set(kPreRgbStage, "compute_scene_key", false) ||
      !set(kConvolutionColorCorrectionStage, "kernel", isp::StagePropertyValue{config.kernel}) ||
      !set(kConvolutionColorCorrectionStage, "shift",
           static_cast<std::int64_t>(config.convolution_shift)) ||
      !set(kConvolutionColorCorrectionStage, "compute_scene_key", true) ||
      !set(kConvolutionColorCorrectionStage, "color_correction_matrix",
           isp::StagePropertyValue{config.color_matrix}) ||
      !set(kConvolutionColorCorrectionStage, "color_correction_shift",
           static_cast<std::int64_t>(config.color_shift)) ||
      !set(kPostRgbDlutStage, "brightness", brightness) ||
      !set(kPostRgbDlutStage, "gtm_scale_min", config.gtm_scale_min) ||
      !set(kPostRgbDlutStage, "gtm_scale_max", config.gtm_scale_max) ||
      (has_channel_gain_api &&
       (!set(kPostRgbDlutStage, "gtm_white_point_min", config.gtm_white_point_min) ||
        !set(kPostRgbDlutStage, "gtm_highlight_boost", config.gtm_highlight_boost))) ||
      !set(kPostRgbDlutStage, "gtm_temporal_alpha", config.gtm_temporal_alpha) ||
      !set(kPostRgbDlutStage, "build_lut", config.build_lut) ||
      !set(kPostRgbDlutStage, "gamma", config.gamma) ||
      (!config.build_lut &&
       !set(kPostRgbDlutStage, "lut", isp::StagePropertyValue{config.gamma_lut}))) {
    return false;
  }

  const auto bayer_format = isp::frameFormatForBayerPattern(config.bayer_pattern);
  if (!isp::isBayerFormat(bayer_format)) {
    return false;
  }
  input_frame_ =
      pipeline_->setInput(kInputStage,
                          {width_, height_, bayer_format, isp::FrameDataType::kUInt16, width_,
                           static_cast<std::uint8_t>(16 - config.input_shift), input_bytes_},
                          "input", nullptr, nullptr, isp::FrameMemoryType::kExternalCUDA);
  output_frame_ = pipeline_->setOutput(kPostRgbDlutStage,
                                       {width_, height_ + height_ / 2U, isp::FrameFormat::kNV12,
                                        isp::FrameDataType::kUInt8, width_, 8U, output_bytes_},
                                       "output", output_slots_.front()->device_address,
                                       output_slots_.front()->host_address,
                                       isp::FrameMemoryType::kExternalCUDA);
  if (!input_frame_ || !output_frame_ || !pipeline_->prepare(enable_stats_)) {
    return false;
  }
  return input_frame_->memoryType == isp::FrameMemoryType::kExternalCUDA &&
         output_frame_->memoryType == isp::FrameMemoryType::kExternalCUDA;
}

void PvaIspOp::stop() {
  output_frame_ = nullptr;
  input_frame_ = nullptr;
  pipeline_.reset();
  release_output_slots();
}

holoscan::expected<void, holoscan::Error> PvaIspOp::invalid_input(const char* message) const {
  return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument, message});
}

std::shared_ptr<PvaIspOp::OutputSlot> PvaIspOp::acquire_output_slot() noexcept {
  if (output_slots_.empty()) {
    return {};
  }
  for (std::size_t attempt = 0U; attempt < output_slots_.size(); ++attempt) {
    const std::size_t index = (next_output_slot_ + attempt) % output_slots_.size();
    auto& slot = output_slots_[index];
    bool expected = false;
    if (slot->in_use.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
      next_output_slot_ = (index + 1U) % output_slots_.size();
      return slot;
    }
  }
  return {};
}

void PvaIspOp::release_output_slots() noexcept {
  output_slots_.clear();
  next_output_slot_ = 0U;
}

holoscan::expected<void, holoscan::Error> PvaIspOp::compute(holoscan::ExecutionContext&) {
  if (!pipeline_ || !input_frame_ || !output_frame_) {
    return holoscan::make_unexpected(failure("PVA ISP pipeline is not started"));
  }

  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }
  const auto& tensor = sample->data;
  const auto shape = tensor.shape_span();
  if (!same_dtype(tensor.dtype(), kUInt16Dtype) || tensor.device().device_type != kDLCUDA ||
      tensor.device().device_id != cuda_device_ || shape.size() != 3U ||
      shape[0] != static_cast<std::int64_t>(height_) ||
      shape[1] != static_cast<std::int64_t>(width_) || shape[2] != 1 || !tensor.is_contiguous() ||
      tensor.nbytes() != static_cast<std::int64_t>(input_bytes_) || tensor.data() == nullptr) {
    return invalid_input("PvaIspOp expects contiguous CUDA uint16 [height,width,1] input");
  }

  auto output_slot = acquire_output_slot();
  if (!output_slot) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kBackpressured, "PvaIspOp has no output CUDA buffer available"});
  }

  if (!pipeline_->updateExternalFrame(input_frame_, const_cast<void*>(tensor.data()), nullptr) ||
      !pipeline_->updateExternalFrame(output_frame_, output_slot->device_address,
                                      output_slot->host_address)) {
    output_slot->in_use.store(false, std::memory_order_release);
    return holoscan::make_unexpected(
        failure(std::string("failed to bind PVA external CUDA frame: ") +
                std::string(pipeline_->lastError())));
  }

  if (pipeline_->process() == nullptr) {
    output_slot->in_use.store(false, std::memory_order_release);
    return holoscan::make_unexpected(
        failure(std::string("PVA ISP processing failed: ") + std::string(pipeline_->lastError())));
  }

  const holoscan::TensorShape output_shape{static_cast<std::int64_t>(height_ + height_ / 2U),
                                           static_cast<std::int64_t>(width_)};
  auto reference = std::make_shared<OutputTensorMemoryReference>(output_slot);
  auto tensor_output = holoscan::make_tensor(
      output_shape, kUInt8Dtype, std::nullopt, holoscan::MemoryStorageType::kDevice,
      output_slot->device_address, std::move(reference), cuda_device_);
  if (!tensor_output) {
    output_slot->in_use.store(false, std::memory_order_release);
    return holoscan::make_unexpected(std::move(tensor_output).error());
  }

  holoscan::EmitOptions options{};
  const auto capture = sample->metadata.capture_time();
  if (capture.valid()) {
    options.capture_time = capture;
  }
  if (sample->metadata.frame_id != 0U) {
    options.frame_id = sample->metadata.frame_id;
  }
  if (sample->metadata.trace_id != 0U) {
    options.trace = holoscan::TraceContext::root(sample->metadata.trace_id);
  }
  options.flags = sample->metadata.flags;
  return output.emit(std::move(*tensor_output), options);
}

}  // namespace holoscan::ops
