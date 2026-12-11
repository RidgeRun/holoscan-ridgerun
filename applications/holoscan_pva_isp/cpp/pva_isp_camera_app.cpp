// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file pva_isp_camera_app.cpp
 * @brief Live V4L2 USERPTR to PVA ISP application.
 *
 *   V4L2 capture -> PVA ISP -> direct CUDA NV12-to-DRM/KMS display
 *
 * The V4L2 source publishes CUDA-visible uint16 Bayer tensors backed by
 * application-owned USERPTR buffers. The PVA ISP consumes that tensor as an
 * external CUDA frame. The display operator converts directly into the DRM
 * scanout buffer, so no intermediate BGRA tensor or host copy is inserted.
 */

#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "drm_display/drm_display.hpp"
#include "frame_limit/frame_limit.hpp"
#include "pva_isp/pva_isp.hpp"
#include "v4l2_userptr_source/v4l2_userptr_source.hpp"

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

struct Options {
  std::string device;
  std::string parameters;
  std::int32_t width{1920};
  std::int32_t height{1080};
  std::int32_t fps{30};
  std::int32_t sensor_mode{-1};
  std::int64_t sensor_gain{64};
  std::int64_t exposure_us{15'649};
  std::int32_t cuda_device{0};
  std::uint32_t duration_seconds{};
  std::string drm_device;
  std::uint32_t connector_id{};
  std::string drm_mode;
  bool validate_only{};
  bool show_help{};
};

void on_signal(int) { g_stop_requested = 1; }

void print_usage(std::ostream& output, std::string_view program) {
  output << "Usage: " << program << " --parameters FILE [options]\n\n"
         << "Live V4L2 USERPTR capture through Holoscan SDK PVA ISP.\n\n"
         << "Options:\n"
         << "  --parameters FILE       PVA ISP YAML parameters (required)\n"
         << "  --device PATH           V4L2 RG10 device (required)\n"
         << "  --width PIXELS          RG10 width (default: 1920)\n"
         << "  --height PIXELS         RG10 height (default: 1080)\n"
         << "  --fps RATE              Capture rate (default: 30)\n"
         << "  --sensor-mode INDEX     Tegra sensor mode (-1 disables; 0 is valid)\n"
         << "  --sensor-gain VALUE     Sensor gain in driver units (default: 64)\n"
         << "  --exposure-us VALUE     Exposure in microseconds (default: 15649)\n"
         << "  --cuda-device INDEX     CUDA device ordinal (default: 0)\n"
         << "  --duration SECONDS      Stop after this duration (default: until stopped)\n"
         << "  --drm-device PATH       DRM/KMS card (required)\n"
         << "  --connector ID          DRM connector (default: auto-select)\n"
         << "  --mode WIDTHxHEIGHT     DRM mode (default: capture dimensions)\n"
         << "  --validate              Compile without opening the camera\n"
         << "  -h, --help              Show this help text\n";
}

template <typename Integer>
Integer parse_integer(std::string_view text, std::string_view option) {
  Integer value{};
  const auto [next, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || next != text.data() + text.size()) {
    throw std::invalid_argument(std::string(option) + " requires an integer");
  }
  return value;
}

std::string_view option_value(int& index, int argc, char** argv, std::string_view option) {
  if (index + 1 >= argc) {
    throw std::invalid_argument(std::string(option) + " requires a value");
  }
  return argv[++index];
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "-h" || argument == "--help") {
      options.show_help = true;
    } else if (argument == "--validate") {
      options.validate_only = true;
    } else if (argument == "--parameters") {
      options.parameters = option_value(index, argc, argv, argument);
    } else if (argument == "--device") {
      options.device = option_value(index, argc, argv, argument);
    } else if (argument == "--width") {
      options.width =
          parse_integer<std::int32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--height") {
      options.height =
          parse_integer<std::int32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--fps") {
      options.fps =
          parse_integer<std::int32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--sensor-mode") {
      options.sensor_mode =
          parse_integer<std::int32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--sensor-gain") {
      options.sensor_gain =
          parse_integer<std::int64_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--exposure-us") {
      options.exposure_us =
          parse_integer<std::int64_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--cuda-device") {
      options.cuda_device =
          parse_integer<std::int32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--duration") {
      options.duration_seconds =
          parse_integer<std::uint32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--drm-device") {
      options.drm_device = option_value(index, argc, argv, argument);
    } else if (argument == "--connector") {
      options.connector_id =
          parse_integer<std::uint32_t>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--mode") {
      options.drm_mode = option_value(index, argc, argv, argument);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(argument));
    }
  }
  if (!options.show_help && options.parameters.empty()) {
    throw std::invalid_argument("--parameters is required");
  }
  if (!options.show_help && !options.validate_only && options.device.empty()) {
    throw std::invalid_argument("--device is required");
  }
  if (!options.show_help &&
      (options.width <= 0 || options.height <= 0 || options.fps <= 0 || options.sensor_gain <= 0 ||
       options.exposure_us <= 0 || options.sensor_mode < -1 || options.cuda_device < 0)) {
    throw std::invalid_argument(
        "capture dimensions, rate, gain, exposure, and CUDA device must be valid");
  }
  if (!options.show_help && ((options.width & 1) != 0 || (options.height & 1) != 0)) {
    throw std::invalid_argument("--width and --height must be even for RG10 capture");
  }
  if (!options.show_help && !options.validate_only && options.drm_device.empty()) {
    throw std::invalid_argument("--drm-device is required");
  }
  if (!options.show_help && options.drm_mode.empty()) {
    options.drm_mode = std::to_string(options.width) + "x" + std::to_string(options.height);
  }
  if (options.validate_only) {
    if (options.device.empty()) {
      // Validation compiles the graph without opening a device. Keep the
      // placeholder abstract so the application remains camera-agnostic.
      options.device = "validation-v4l2-device";
    }
    if (options.drm_device.empty()) {
      options.drm_device = "auto";
    }
  }
  return options;
}

holoscan::ExecutionPlan build_plan(const Options& options) {
  holoscan::Graph graph{"holoscan-pva-isp-v4l2-drm"};
  const auto camera = graph.op<holoscan::ops::V4L2UserPtrSourceOp>(
      "camera", options.device, options.width, options.height, options.fps, options.cuda_device,
      options.sensor_gain, options.exposure_us, holoscan::ops::FrameLimit{},
      holoscan::ops::FrameStartGate{}, options.sensor_mode);
  const auto pva = graph.op<holoscan::ops::PvaIspOp>(
      "pva_isp", static_cast<std::uint32_t>(options.width),
      static_cast<std::uint32_t>(options.height), options.parameters, options.cuda_device, false);
  const auto display = graph.op<holoscan::ops::DrmDisplayOp>(
      "display", options.width, options.height, options.drm_device, options.connector_id,
      options.drm_mode, holoscan::ops::DrmInputFormat::kNv12, options.cuda_device);

  const holoscan::ConnectionOptions latest_one{
      .queue_policy = holoscan::QueuePolicy::kDropOldest,
      .queue_depth = 1U,
      .topic_name = std::nullopt,
      .memory_conversion = std::nullopt,
      .max_inflight_samples = std::nullopt,
  };
  graph.add_flow(camera->frame, pva->input, latest_one);
  graph.add_flow(pva->output, display->input, latest_one);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("runtime-clock"));

  holoscan::CompileOptions compile_options;
  compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "camera",
      .output_port = "frame",
      .device = holoscan::DeviceId{options.cuda_device},
  });
  compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "pva_isp",
      .output_port = "output",
      .device = holoscan::DeviceId{options.cuda_device},
  });
  return holoscan::compile(graph, std::move(compile_options));
}

int run(const Options& options) {
  const auto plan = build_plan(options);
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }
  if (options.validate_only) {
    std::cout << "holoscan_pva_isp graph validation complete\n";
    return 0;
  }

  g_stop_requested = 0;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  holoscan::RunSession session = holoscan::run_async(plan);
  const auto deadline =
      options.duration_seconds == 0U
          ? std::chrono::steady_clock::time_point::max()
          : std::chrono::steady_clock::now() + std::chrono::seconds{options.duration_seconds};
  while (session.is_running() && g_stop_requested == 0) {
    if (std::chrono::steady_clock::now() >= deadline) {
      g_stop_requested = 1;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
  }
  if (session.is_running()) {
    session.request_stop();
  }
  session.wait();

  if (!session.diagnostics().empty()) {
    std::cerr << "holoscan_pva_isp runtime diagnostics:\n";
    for (const holoscan::Diagnostic& diagnostic : session.diagnostics()) {
      std::cerr << "  " << diagnostic.token << '\n';
    }
  }
  if (session.termination() == holoscan::RunTermination::kFailed) {
    return 2;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (options.show_help) {
      print_usage(std::cout, argc > 0 ? argv[0] : "holoscan_pva_isp");
      return 0;
    }
    return run(options);
  } catch (const std::exception& exception) {
    std::cerr << "holoscan_pva_isp: " << exception.what() << '\n';
    print_usage(std::cerr, argc > 0 ? argv[0] : "holoscan_pva_isp");
    return 64;
  }
}
