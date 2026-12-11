// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file pva_isp_file_app.cpp
 * @brief RAW file replay to PVA ISP application.
 *
 *   File bytes -> CUDA byte tensor -> Bayer aligner -> PVA ISP -> CUDA NV12 -> NV12 file
 *
 * The source supports little-endian uint16 and packed RG10 frames. Holoscan
 * uses pinned host staging only while reading the file; the graph contract
 * after the source is CUDA-only. The final file sink is an explicit I/O
 * boundary and performs the unavoidable CUDA-to-host writeback.
 */

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "file_sink/file_sink.hpp"
#include "frame_limit/frame_limit.hpp"
#include "pva_isp/pva_isp.hpp"
#include "raw_bayer_aligner/raw_bayer_aligner.hpp"
#include "raw_file_source/raw_file_source.hpp"

namespace {

using holoscan::ops::FileSinkOp;
using holoscan::ops::FrameLimit;
using holoscan::ops::PvaIspOp;
using holoscan::ops::RawBayerAlignerOp;
using holoscan::ops::RawBayerFormat;
using holoscan::ops::RawFileSourceOp;

volatile std::sig_atomic_t g_stop_requested = 0;

struct Options {
  std::string input;
  std::string parameters;
  std::string output{"holoscan_pva_isp_replay.nv12"};
  std::string format{"u16-le"};
  int width{1920};
  int height{1080};
  int fps{30};
  int cuda_device{0};
  std::uint64_t frames{1U};
  bool validate_only{};
  bool show_help{};
};

void on_signal(int) { g_stop_requested = 1; }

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

RawBayerFormat parse_format(std::string_view format) {
  if (format == "u16-le") {
    return RawBayerFormat::kUInt16LittleEndian;
  }
  if (format == "rg10-packed") {
    return RawBayerFormat::kPackedRG10;
  }
  throw std::invalid_argument("--format must be u16-le or rg10-packed");
}

std::size_t raw_frame_bytes(int width, int height, RawBayerFormat format) {
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("RAW dimensions must be positive");
  }
  const auto pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (format == RawBayerFormat::kUInt16LittleEndian) {
    return pixels * 2U;
  }
  if ((pixels % 4U) != 0U) {
    throw std::invalid_argument("packed RG10 dimensions must contain groups of four pixels");
  }
  return pixels / 4U * 5U;
}

std::size_t nv12_bytes(int width, int height) {
  if (width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0) {
    throw std::invalid_argument("width and height must be positive and even");
  }
  return static_cast<std::size_t>(width) * static_cast<std::size_t>(height + height / 2);
}

void print_usage(std::ostream& output, std::string_view program) {
  output << "Usage: " << program << " --input FILE --parameters FILE [options]\n\n"
         << "RAW replay through Holoscan SDK PVA ISP.\n\n"
         << "Options:\n"
         << "  --input FILE            Bayer RAW input (required)\n"
         << "  --parameters FILE       PVA ISP YAML parameters (required)\n"
         << "  --output FILE           NV12 output path\n"
         << "  --format FORMAT         u16-le or rg10-packed\n"
         << "  --width PIXELS          Input width (default: 1920)\n"
         << "  --height PIXELS         Input height (default: 1080)\n"
         << "  --fps RATE              Replay rate (default: 30)\n"
         << "  --cuda-device INDEX     CUDA device ordinal (default: 0)\n"
         << "  --frames COUNT          Frames to write (default: 1)\n"
         << "  --validate              Compile without opening the input\n"
         << "  -h, --help              Show this help text\n";
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "-h" || argument == "--help") {
      options.show_help = true;
    } else if (argument == "--validate") {
      options.validate_only = true;
    } else if (argument == "--input") {
      options.input = option_value(index, argc, argv, argument);
    } else if (argument == "--parameters") {
      options.parameters = option_value(index, argc, argv, argument);
    } else if (argument == "--output") {
      options.output = option_value(index, argc, argv, argument);
    } else if (argument == "--format") {
      options.format = option_value(index, argc, argv, argument);
    } else if (argument == "--width") {
      options.width = parse_integer<int>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--height") {
      options.height = parse_integer<int>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--fps") {
      options.fps = parse_integer<int>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--cuda-device") {
      options.cuda_device = parse_integer<int>(option_value(index, argc, argv, argument), argument);
    } else if (argument == "--frames") {
      options.frames =
          parse_integer<std::uint64_t>(option_value(index, argc, argv, argument), argument);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(argument));
    }
  }
  if (!options.show_help && (options.input.empty() || options.parameters.empty())) {
    throw std::invalid_argument("--input and --parameters are required");
  }
  if (!options.show_help &&
      (options.width <= 0 || options.height <= 0 || options.fps <= 0 || options.frames == 0U ||
       options.output.empty() || options.cuda_device < 0)) {
    throw std::invalid_argument(
        "replay dimensions, FPS, frame count, output, and CUDA device must be valid");
  }
  static_cast<void>(parse_format(options.format));
  static_cast<void>(nv12_bytes(options.width, options.height));
  return options;
}

holoscan::ExecutionPlan build_plan(const Options& options,
                                   const std::shared_ptr<std::atomic_bool>& done) {
  holoscan::Graph graph{"holoscan-pva-isp-file"};
  const RawBayerFormat format = parse_format(options.format);
  const auto source = graph.op<RawFileSourceOp>(
      "raw_source", options.input, raw_frame_bytes(options.width, options.height, format),
      options.fps, options.cuda_device, FrameLimit{options.frames});
  const auto aligner = graph.op<RawBayerAlignerOp>(
      "raw_bayer_aligner", options.width, options.height, format, options.cuda_device);
  const auto pva = graph.op<PvaIspOp>("pva_isp", static_cast<std::uint32_t>(options.width),
                                      static_cast<std::uint32_t>(options.height),
                                      options.parameters, options.cuda_device, false);
  const auto sink =
      graph.op<FileSinkOp>("file_sink", options.output, nv12_bytes(options.width, options.height),
                           "NV12", options.frames, done, options.cuda_device);

  const holoscan::ConnectionOptions source_to_pva{
      .queue_policy = holoscan::QueuePolicy::kBlocking,
      .queue_depth = 1U,
      .topic_name = std::nullopt,
      .memory_conversion = std::nullopt,
      .max_inflight_samples = std::nullopt,
  };
  const holoscan::ConnectionOptions latest_one{
      .queue_policy = holoscan::QueuePolicy::kBlocking,
      .queue_depth = 1U,
      .topic_name = std::nullopt,
      .memory_conversion = std::nullopt,
      .max_inflight_samples = std::nullopt,
  };
  graph.add_flow(source->frame, aligner->input, source_to_pva);
  graph.add_flow(aligner->output, pva->input, latest_one);
  graph.add_flow(pva->output, sink->input, latest_one);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("runtime-clock"));
  holoscan::CompileOptions compile_options;
  compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "raw_source",
      .output_port = "frame",
      .device = holoscan::DeviceId{options.cuda_device},
  });
  compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "raw_bayer_aligner",
      .output_port = "output",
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
  const auto done = std::make_shared<std::atomic_bool>(false);
  const auto plan = build_plan(options, done);
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }
  if (options.validate_only) {
    std::cout << "holoscan_pva_isp_file graph validation complete\n";
    return 0;
  }

  g_stop_requested = 0;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  holoscan::RunSession session = holoscan::run_async(plan);
  while (session.is_running() && g_stop_requested == 0 && !done->load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
  }
  if (session.is_running()) {
    session.request_stop();
  }
  session.wait();
  if (!session.diagnostics().empty()) {
    std::cerr << "holoscan_pva_isp_file diagnostics:\n";
    for (const holoscan::Diagnostic& diagnostic : session.diagnostics()) {
      std::cerr << "  " << diagnostic.token << '\n';
    }
  }
  if (session.termination() == holoscan::RunTermination::kFailed) {
    return 2;
  }
  return done->load(std::memory_order_acquire) ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (options.show_help) {
      print_usage(std::cout, argc > 0 ? argv[0] : "holoscan_pva_isp_file");
      return 0;
    }
    return run(options);
  } catch (const std::exception& exception) {
    std::cerr << "holoscan_pva_isp_file: " << exception.what() << '\n';
    print_usage(std::cerr, argc > 0 ? argv[0] : "holoscan_pva_isp_file");
    return 64;
  }
}
