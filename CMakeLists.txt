cmake_minimum_required(VERSION 3.22)
project(realtime_od_kv260 VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(MALI_ROOT "$ENV{HOME}/mali-test" CACHE PATH "Path to isolated libegl-mali-xlnx extraction root")

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio dnn)
find_package(yaml-cpp REQUIRED)

# ---------------------------------------------------------------------------
# Compiler flags (deterministic Release optimization + ARMv8 NEON SIMD)
# ---------------------------------------------------------------------------
add_compile_options(-Wall -Wextra -Wpedantic)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -DNDEBUG)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
        add_compile_options(-march=armv8-a+simd)
    endif()
endif()

# ---------------------------------------------------------------------------
# Mali-400 MP2 isolated user-space EGL / GLESv2 / GBM + DRM/KMS detection
# ---------------------------------------------------------------------------
set(USE_MALI_ISOLATED OFF)
set(GPU_INCLUDE_DIRS "")
set(GPU_LINK_DIRS "")
set(GPU_LIBS "")

pkg_check_modules(LIBDRM REQUIRED libdrm)
list(APPEND GPU_INCLUDE_DIRS ${LIBDRM_INCLUDE_DIRS})
list(APPEND GPU_LIBS ${LIBDRM_LINK_LIBRARIES})

if(EXISTS "${MALI_ROOT}/lib/libEGL.so.1" AND EXISTS "${MALI_ROOT}/usr/include/mali/GBM/gbm.h")
    set(USE_MALI_ISOLATED ON)
    message(STATUS "GPU backend: Isolated ARM Mali-400 MP2 at ${MALI_ROOT}")
    list(APPEND GPU_INCLUDE_DIRS
        "${MALI_ROOT}/usr/include/mali"
        "${MALI_ROOT}/usr/include/mali/GBM"
    )
    list(APPEND GPU_LINK_DIRS "${MALI_ROOT}/lib")
    list(APPEND GPU_LIBS
        -l:libEGL.so.1
        -l:libGLESv2.so.2
        -l:libgbm.so.1
    )
    set(CMAKE_BUILD_RPATH "${MALI_ROOT}/lib")
    set(CMAKE_INSTALL_RPATH "${MALI_ROOT}/lib")
else()
    message(STATUS "GPU backend: System pkg-config EGL/GLESv2/GBM (Mesa fallback)")
    pkg_check_modules(EGL REQUIRED egl)
    pkg_check_modules(GLESV2 REQUIRED glesv2)
    pkg_check_modules(GBM REQUIRED gbm)
    list(APPEND GPU_INCLUDE_DIRS ${EGL_INCLUDE_DIRS} ${GLESV2_INCLUDE_DIRS} ${GBM_INCLUDE_DIRS})
    list(APPEND GPU_LIBS ${EGL_LINK_LIBRARIES} ${GLESV2_LINK_LIBRARIES} ${GBM_LINK_LIBRARIES})
endif()

pkg_check_modules(WAYLAND_CLIENT wayland-client)
pkg_check_modules(WAYLAND_EGL wayland-egl)
set(HAS_WAYLAND 0)
if(WAYLAND_CLIENT_FOUND AND WAYLAND_EGL_FOUND)
    set(HAS_WAYLAND 1)
    list(APPEND GPU_INCLUDE_DIRS ${WAYLAND_CLIENT_INCLUDE_DIRS} ${WAYLAND_EGL_INCLUDE_DIRS})
    list(APPEND GPU_LIBS ${WAYLAND_CLIENT_LINK_LIBRARIES} ${WAYLAND_EGL_LINK_LIBRARIES})
    message(STATUS "Wayland client headers detected (runtime fallback to DRM/KMS on Mali-400)")
endif()

# ---------------------------------------------------------------------------
# Target definition
# ---------------------------------------------------------------------------
set(PROJECT_SOURCES
    src/main.cpp
    src/core/ConfigManager.cpp
    src/core/TelemetryCollector.cpp
    src/ingestion/VideoStreamSource.cpp
    src/processing/NeonKernels.cpp
    src/processing/ByteTrackMot.cpp
    src/processing/DualDpuEngine.cpp
    src/ui/MaliDashboardRenderer.cpp
)

add_executable(${PROJECT_NAME} ${PROJECT_SOURCES})

target_include_directories(${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/hardware/common
        ${CMAKE_CURRENT_SOURCE_DIR}/hardware/driver
        ${OpenCV_INCLUDE_DIRS}
        ${GPU_INCLUDE_DIRS}
)

if(GPU_LINK_DIRS)
    target_link_directories(${PROJECT_NAME} PRIVATE ${GPU_LINK_DIRS})
endif()

target_link_libraries(${PROJECT_NAME}
    PRIVATE
        Threads::Threads
        ${OpenCV_LIBS}
        yaml-cpp::yaml-cpp
        ${GPU_LIBS}
)

target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        HAS_WAYLAND=${HAS_WAYLAND}
        USE_MALI_ISOLATED=$<BOOL:${USE_MALI_ISOLATED}>
)
