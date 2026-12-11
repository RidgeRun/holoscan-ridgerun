# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(CUDAToolkit REQUIRED)

add_library(raw_file_source raw_file_source.cpp)
add_library(holoscan::raw_file_source ALIAS raw_file_source)

target_compile_features(raw_file_source PUBLIC cxx_std_20)
target_compile_options(raw_file_source PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(raw_file_source
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
)
target_link_libraries(raw_file_source PUBLIC holoscan::operator_utils PRIVATE CUDA::cudart)
