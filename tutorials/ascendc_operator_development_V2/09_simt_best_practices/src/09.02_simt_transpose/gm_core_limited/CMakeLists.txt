cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU ARCH, e.g. dav-3510")
set(CMAKE_ASC_ENABLE_SIMT ON)

find_package(ASC REQUIRED)
project(simt_transpose_gm_core_limited LANGUAGES ASC CXX)

add_executable(demo
    09.02_gm_core_limited.asc
)
