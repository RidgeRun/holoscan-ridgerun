# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(holoscan_pva_isp pva_isp_camera_app.cpp)
add_executable(holoscan_pva_isp_file pva_isp_file_app.cpp)

foreach(target IN ITEMS holoscan_pva_isp holoscan_pva_isp_file)
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()

target_link_libraries(holoscan_pva_isp
    PRIVATE
        holoscan::core
        holoscan::drm_display
        holoscan::file_sink
        holoscan::pva_isp
        holoscan::raw_bayer_aligner
        holoscan::v4l2_userptr_source
)
target_link_libraries(holoscan_pva_isp_file
    PRIVATE
        holoscan::core
        holoscan::file_sink
        holoscan::pva_isp
        holoscan::raw_bayer_aligner
        holoscan::raw_file_source
)
