cmake_minimum_required(VERSION 3.20)
project(HybridUpscaler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(upscaler src/main.cpp)

target_compile_definitions(upscaler PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
target_compile_options(upscaler PRIVATE /W4 /EHsc /permissive-)
target_link_libraries(upscaler PRIVATE d3d11 dxgi d3dcompiler windowsapp avrt winmm)

# Optional Intel NPU stage. Needs OpenVINO (run its setupvars.bat in the prompt before
# configuring). Without it the build still works and --npu just prints a notice.
option(USE_OPENVINO "Enable the Intel NPU stage (OpenVINO)" ON)
if(USE_OPENVINO)
    find_package(OpenVINO QUIET COMPONENTS Runtime)
    if(OpenVINO_FOUND)
        target_link_libraries(upscaler PRIVATE openvino::runtime)
        target_compile_definitions(upscaler PRIVATE HAVE_OPENVINO)
        message(STATUS "OpenVINO found: NPU stage enabled")
    else()
        message(WARNING "OpenVINO not found: building WITHOUT the NPU stage (run setupvars.bat first)")
    endif()
endif()

# Shaders are compiled at runtime from next to the exe; the NPU model is loaded from there too.
add_custom_command(TARGET upscaler POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/shaders $<TARGET_FILE_DIR:upscaler>/shaders
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/models $<TARGET_FILE_DIR:upscaler>/models)
