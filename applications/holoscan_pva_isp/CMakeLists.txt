# SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(PvaIspDependencies)
find_pva_isp_dependencies()
if(PVA_ISP_AVAILABLE)
    add_subdirectory(cpp)
else()
    message(STATUS "Holoscan PVA ISP applications disabled because PVA ISP is unavailable")
endif()
