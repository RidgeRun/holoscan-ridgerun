# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(PvaIspDependencies)
find_pva_isp_dependencies()
if(NOT PVA_ISP_AVAILABLE)
    return()
endif()

find_package(CUDAToolkit REQUIRED)
get_filename_component(PVA_ISP_LIBRARY_DIR "${PVA_ISP_LIBRARY}" DIRECTORY)

add_library(pva_isp pva_isp.cpp)
add_library(holoscan::pva_isp ALIAS pva_isp)

target_compile_features(pva_isp PUBLIC cxx_std_20)
target_compile_options(pva_isp PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(pva_isp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        "${PVA_ISP_INCLUDE_DIR}"
        "${YAML_CPP_INCLUDE_DIR}"
)
target_link_libraries(pva_isp
    PUBLIC holoscan::operator_utils
    PRIVATE CUDA::cudart "${PVA_ISP_LIBRARY}" "${YAML_CPP_LIBRARY}"
)
set_target_properties(pva_isp PROPERTIES
    BUILD_RPATH "${PVA_ISP_LIBRARY_DIR}"
)
target_link_options(pva_isp INTERFACE
    "$<$<PLATFORM_ID:Linux>:-Wl,-rpath,${PVA_ISP_LIBRARY_DIR}>"
)
