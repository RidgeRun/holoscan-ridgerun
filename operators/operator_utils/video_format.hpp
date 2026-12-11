// SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace holoscan::ops {

enum class VideoFormat : std::uint8_t {
  kGray8, kRgb8, kBgr8, kRgba8, kBgra8, kYuyv, kUyvy, kNv12
};
enum class VideoColorMatrix : std::uint8_t { kBt601, kBt709 };
enum class VideoColorRange : std::uint8_t { kLimited, kFull };

struct VideoFormatInfo {
  VideoFormat format;
  std::string_view name;
  std::size_t channels;
  bool is_rgb;
  bool is_yuv;
};

inline constexpr std::array<VideoFormatInfo, 8U> kVideoFormats{{
    {VideoFormat::kGray8, "GRAY8", 1U, false, false},
    {VideoFormat::kRgb8, "RGB", 3U, true, false},
    {VideoFormat::kBgr8, "BGR", 3U, true, false},
    {VideoFormat::kRgba8, "RGBA", 4U, true, false},
    {VideoFormat::kBgra8, "BGRA", 4U, true, false},
    {VideoFormat::kYuyv, "YUYV", 2U, false, true},
    {VideoFormat::kUyvy, "UYVY", 2U, false, true},
    {VideoFormat::kNv12, "NV12", 1U, false, true},
}};

[[nodiscard]] constexpr const VideoFormatInfo* video_format_info(
    VideoFormat format) noexcept {
  for (const auto& info : kVideoFormats) {
    if (info.format == format) {
      return &info;
    }
  }
  return nullptr;
}

[[nodiscard]] constexpr std::string_view video_format_name(VideoFormat format) noexcept {
  const auto* info = video_format_info(format);
  return info != nullptr ? info->name : "UNKNOWN";
}

[[nodiscard]] constexpr char ascii_lower(char value) noexcept {
  return value >= 'A' && value <= 'Z' ? static_cast<char>(value + ('a' - 'A'))
                                           : value;
}

[[nodiscard]] constexpr bool equals_ascii_case_insensitive(
    std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    if (ascii_lower(lhs[index]) != ascii_lower(rhs[index])) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] inline VideoFormat parse_video_format(std::string_view value) {
  for (const auto& info : kVideoFormats) {
    if (equals_ascii_case_insensitive(value, info.name)) {
      return info.format;
    }
  }
  throw std::invalid_argument("unsupported video format");
}

[[nodiscard]] constexpr bool is_rgb_video_format(VideoFormat format) noexcept {
  const auto* info = video_format_info(format);
  return info != nullptr && info->is_rgb;
}

[[nodiscard]] constexpr bool is_yuv_video_format(VideoFormat format) noexcept {
  const auto* info = video_format_info(format);
  return info != nullptr && info->is_yuv;
}

[[nodiscard]] constexpr std::size_t video_format_channels(VideoFormat format) noexcept {
  const auto* info = video_format_info(format);
  return info != nullptr ? info->channels : 0U;
}

inline void validate_video_dimensions(
    std::int32_t width, std::int32_t height, VideoFormat format) {
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("video dimensions must be positive");
  }
  if ((format == VideoFormat::kYuyv || format == VideoFormat::kUyvy) &&
      (width & 1) != 0) {
    throw std::invalid_argument("packed 4:2:2 formats require an even width");
  }
  if (format == VideoFormat::kNv12 && (((width | height) & 1) != 0)) {
    throw std::invalid_argument("NV12 requires even width and height");
  }
}

[[nodiscard]] inline std::size_t video_frame_bytes(
    std::int32_t width, std::int32_t height, VideoFormat format) {
  validate_video_dimensions(width, height, format);
  const std::size_t w = static_cast<std::size_t>(width);
  const std::size_t h = static_cast<std::size_t>(height);
  if (w > std::numeric_limits<std::size_t>::max() / h) {
    throw std::overflow_error("video pixel count overflows size_t");
  }
  const std::size_t pixels = w * h;
  if (format == VideoFormat::kNv12) {
    if (pixels > std::numeric_limits<std::size_t>::max() / 3U) {
      throw std::overflow_error("NV12 byte size overflows size_t");
    }
    return (pixels * 3U) / 2U;
  }
  const std::size_t channels = video_format_channels(format);
  if (pixels > std::numeric_limits<std::size_t>::max() / channels) {
    throw std::overflow_error("video byte size overflows size_t");
  }
  return pixels * channels;
}

[[nodiscard]] inline std::array<std::int64_t, 3U> video_frame_shape(
    std::int32_t width, std::int32_t height, VideoFormat format) {
  validate_video_dimensions(width, height, format);
  if (format == VideoFormat::kNv12) {
    return {static_cast<std::int64_t>(height + height / 2),
            static_cast<std::int64_t>(width), 1};
  }
  return {static_cast<std::int64_t>(height),
          static_cast<std::int64_t>(width),
          static_cast<std::int64_t>(video_format_channels(format))};
}

}  // namespace holoscan::ops
