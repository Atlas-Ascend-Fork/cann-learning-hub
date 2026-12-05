cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU ARCH, e.g. dav-3510")
set(CMAKE_ASC_ENABLE_SIMT ON)

find_package(ASC REQUIRED)
project(maxpool_gm_core_limited_sample LANGUAGES ASC CXX)

add_executable(demo
    11.03_maxpool_gm_core_limited.asc
)
