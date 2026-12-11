# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

set(PVA_ISP_ROOT "" CACHE PATH "RidgeRun PVA ISP installation prefix")

function(find_pva_isp_dependencies)
  find_path(PVA_ISP_INCLUDE_DIR
      NAMES pva_isp/core/pipeline.h
      HINTS "${PVA_ISP_ROOT}"
      PATHS /usr /usr/local
      PATH_SUFFIXES include)
  find_library(PVA_ISP_LIBRARY
      NAMES pva_isp
      HINTS "${PVA_ISP_ROOT}"
      PATHS /usr /usr/local
      PATH_SUFFIXES lib lib/aarch64-linux-gnu)
  find_path(YAML_CPP_INCLUDE_DIR NAMES yaml-cpp/yaml.h)
  find_library(YAML_CPP_LIBRARY NAMES yaml-cpp)

  if(PVA_ISP_INCLUDE_DIR AND EXISTS "${PVA_ISP_INCLUDE_DIR}/pva_isp/core/pipeline.h" AND
     PVA_ISP_LIBRARY AND EXISTS "${PVA_ISP_LIBRARY}" AND
     YAML_CPP_INCLUDE_DIR AND EXISTS "${YAML_CPP_INCLUDE_DIR}/yaml-cpp/yaml.h" AND
     YAML_CPP_LIBRARY AND EXISTS "${YAML_CPP_LIBRARY}")
    set(PVA_ISP_AVAILABLE TRUE PARENT_SCOPE)
  else()
    set(PVA_ISP_AVAILABLE FALSE PARENT_SCOPE)
    message(STATUS
      "PVA ISP operator disabled: PVA ISP and yaml-cpp development files were not found")
  endif()
endfunction()
