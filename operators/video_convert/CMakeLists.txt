# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_library(video_convert video_convert.cu)
add_library(holoscan::video_convert ALIAS video_convert)

target_compile_features(video_convert PUBLIC cxx_std_20)
set_target_properties(video_convert PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(video_convert
    PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>
)
target_include_directories(video_convert
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
)
target_link_libraries(video_convert
    PUBLIC holoscan::operator_utils
    PRIVATE CUDA::cudart
)
