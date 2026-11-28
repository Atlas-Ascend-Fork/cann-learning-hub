cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU architecture")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

find_package(ASC REQUIRED)
project(kernel_pytorch_call_sub_pybind_answer LANGUAGES ASC CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_QUERY_RESULT
)
if(NOT TORCH_QUERY_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to query Torch CMake prefix")
endif()
string(REPLACE "\r" "\n" TORCH_CMAKE_PREFIX_PATH_LINES "${TORCH_CMAKE_PREFIX_PATH_RAW}")
string(REGEX MATCH "[^\n]+$" TORCH_CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH_LINES}")
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_PATH_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_NPU_QUERY_RESULT
)
if(NOT TORCH_NPU_QUERY_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to query torch_npu path")
endif()
string(REPLACE "\r" "\n" TORCH_NPU_PATH_LINES "${TORCH_NPU_PATH_RAW}")
string(REGEX MATCH "[^\n]+$" TORCH_NPU_PATH "${TORCH_NPU_PATH_LINES}")
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_PREFIX_PATH_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_QUERY_RESULT
)
if(NOT PYBIND11_QUERY_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to query pybind11 CMake path")
endif()
string(REPLACE "\r" "\n" PYBIND11_CMAKE_PREFIX_PATH_LINES "${PYBIND11_CMAKE_PREFIX_PATH_RAW}")
string(REGEX MATCH "[^\n]+$" PYBIND11_CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_PREFIX_PATH_LINES}")
find_package(pybind11 REQUIRED HINTS ${PYBIND11_CMAKE_PREFIX_PATH})

add_library(practice_sub_kernels SHARED
    ${CMAKE_CURRENT_LIST_DIR}/../sub_custom.asc
)

pybind11_add_module(practice_sub_pybind SHARED
    pybind_binding.cpp
)

target_include_directories(practice_sub_pybind PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
)

target_link_directories(practice_sub_pybind PRIVATE
    ${TORCH_NPU_LIBRARIES}
)

target_link_libraries(practice_sub_pybind PRIVATE
    practice_sub_kernels
    torch_npu
)

target_compile_options(practice_sub_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
)

target_compile_options(practice_sub_pybind PRIVATE
    ${TORCH_CXX_FLAGS}
)

set_target_properties(practice_sub_pybind PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
