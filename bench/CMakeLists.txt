cmake_minimum_required(VERSION 3.20)
project(NpuBench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
# Run <openvino>\setupvars.bat first so find_package locates OpenVINO.
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
add_executable(npu_bench npu_bench.cpp)
target_link_libraries(npu_bench PRIVATE openvino::runtime)
