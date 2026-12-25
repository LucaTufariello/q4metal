cmake_minimum_required(VERSION 3.24)
project(q4metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT APPLE)
    message(FATAL_ERROR "q4metal is engineered specifically for Apple Silicon (M1 Pro) macOS.")
endif()

add_compile_options(
    -Wall
    -Wextra
    -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-mcpu=apple-m1>
)

# Core C++20 library (GGUF loader, quantizers, tokenizer, direct-NVMe PLE streamer, sampler)
add_library(q4metal_core STATIC
    src/gguf.cpp
    src/quant_tables.cpp
    src/tokenizer.cpp
    src/ple_streamer.cpp
    src/sampler.cpp
)

target_include_directories(q4metal_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Metal GPU runtime + Hybrid KV/DeltaNet state manager + Qwen4ExpModel + MTP + OpenAI Server
add_library(q4metal_metal STATIC
    src/metal_context.mm
    src/kv_cache.mm
    src/model.mm
    src/speculative.mm
    src/server.cpp
)

target_include_directories(q4metal_metal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(q4metal_metal PUBLIC
    q4metal_core
    "-framework Metal"
    "-framework Foundation"
)

# Offline Metal shader compilation -> build/q4metal.metallib
set(Q4METAL_KERNEL_FILES
    kernels/dequant_gemv.metal
    kernels/gemm_prefill.metal
    kernels/moe_fused.metal
    kernels/hyper_conn.metal
    kernels/deltanet.metal
    kernels/qsa.metal
    kernels/ple.metal
    kernels/mtp.metal
)

file(GLOB METAL_CRYPTEX_BINS
    "/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain*/Metal.xctoolchain/usr/bin/metal"
)
if(NOT METAL_CRYPTEX_BINS)
    execute_process(
        COMMAND xcrun --sdk macosx --find metal
        OUTPUT_VARIABLE XCRUN_METAL_BIN
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(XCRUN_METAL_BIN AND EXISTS "${XCRUN_METAL_BIN}")
        set(METAL_CRYPTEX_BINS "${XCRUN_METAL_BIN}")
    endif()
endif()
if(METAL_CRYPTEX_BINS)
    list(GET METAL_CRYPTEX_BINS 0 Q4METAL_METAL_COMPILER)
    get_filename_component(METAL_BIN_DIR "${Q4METAL_METAL_COMPILER}" DIRECTORY)
    set(Q4METAL_METALLIB_LINKER "${METAL_BIN_DIR}/metallib")
    message(STATUS "Offline Metal compiler: ${Q4METAL_METAL_COMPILER}")

    set(AIR_FILES "")
    foreach(kf ${Q4METAL_KERNEL_FILES})
        get_filename_component(kname "${kf}" NAME_WE)
        set(air "${CMAKE_CURRENT_BINARY_DIR}/air/${kname}.air")
        add_custom_command(
            OUTPUT "${air}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/air"
            COMMAND "${Q4METAL_METAL_COMPILER}" -O3 -std=metal3.1 -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/${kf}" -o "${air}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${kf}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common.metal"
            COMMENT "Compiling Metal shader ${kf} -> ${kname}.air"
        )
        list(APPEND AIR_FILES "${air}")
    endforeach()

    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
        COMMAND "${Q4METAL_METALLIB_LINKER}" ${AIR_FILES} -o "${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
        DEPENDS ${AIR_FILES}
        COMMENT "Linking q4metal.metallib"
    )
    add_custom_target(q4metal_metallib ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib")
endif()

# Main q4metal executable (serve / bench / verify)
add_executable(q4metal src/main.cpp)
target_link_libraries(q4metal PRIVATE q4metal_metal)
target_compile_definitions(q4metal PRIVATE
    Q4METAL_DEFAULT_METALLIB="${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
)

# Unit tests
enable_testing()

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE q4metal_core)
add_test(NAME test_gguf COMMAND test_gguf)

add_executable(test_quant tests/test_quant.cpp)
target_link_libraries(test_quant PRIVATE q4metal_core)
if(EXISTS "/opt/homebrew/lib/libggml-base.dylib")
    target_compile_definitions(test_quant PRIVATE Q4METAL_HAS_REF_GGML=1)
endif()
add_test(NAME test_quant COMMAND test_quant)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE q4metal_core)
add_test(NAME test_tokenizer COMMAND test_tokenizer)

add_executable(test_ple_streamer tests/test_ple_streamer.cpp)
target_link_libraries(test_ple_streamer PRIVATE q4metal_core)
add_test(NAME test_ple_streamer COMMAND test_ple_streamer)

add_executable(test_metal_memory tests/test_metal_memory.cpp)
target_link_libraries(test_metal_memory PRIVATE q4metal_metal)
add_test(NAME test_metal_memory COMMAND test_metal_memory)

add_executable(test_kernels tests/test_kernels.mm)
target_link_libraries(test_kernels PRIVATE q4metal_metal)
target_compile_definitions(test_kernels PRIVATE
    Q4METAL_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
    Q4METAL_KERNELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)
add_test(NAME test_kernels COMMAND test_kernels)

add_executable(test_parity tests/test_parity.mm)
target_link_libraries(test_parity PRIVATE q4metal_metal)
target_compile_definitions(test_parity PRIVATE
    Q4METAL_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
)
add_test(NAME test_parity COMMAND test_parity)

add_executable(test_synthetic tests/test_synthetic.mm)
target_link_libraries(test_synthetic PRIVATE q4metal_metal)
target_compile_definitions(test_synthetic PRIVATE
    Q4METAL_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/q4metal.metallib"
)
add_test(NAME test_synthetic COMMAND test_synthetic)
