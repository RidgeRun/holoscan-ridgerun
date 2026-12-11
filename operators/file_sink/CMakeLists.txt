# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(CUDAToolkit REQUIRED)

add_library(file_sink file_sink.cpp)
add_library(holoscan::file_sink ALIAS file_sink)

target_compile_features(file_sink PUBLIC cxx_std_20)
target_compile_options(file_sink PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(file_sink
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
)
target_link_libraries(file_sink PUBLIC holoscan::core PRIVATE CUDA::cudart)
