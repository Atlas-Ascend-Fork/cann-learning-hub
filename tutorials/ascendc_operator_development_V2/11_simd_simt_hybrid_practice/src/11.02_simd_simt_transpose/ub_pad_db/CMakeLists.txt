cmake_minimum_required(VERSION 3.16)

# find_package(ASC) 用于查找和配置 Ascend C 编译工具链
set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU ARCH, e.g. dav-3510")

find_package(ASC REQUIRED)
# 指定项目支持的语言包括 ASC 和 CXX，ASC 表示支持使用毕昇编译器对 Ascend C 编程语言进行编译
project(transpose_ub_pad_db_sample LANGUAGES ASC CXX)

add_executable(demo
    11.02_simd_simt_transpose_ub_pad_db.asc
)
