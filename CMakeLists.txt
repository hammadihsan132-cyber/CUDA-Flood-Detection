cmake_minimum_required(VERSION 3.24)
project(CUDA_Flood_Detection VERSION 2.0.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(FLOOD_ENABLE_CUDA        "Build the CUDA implementation (needs nvcc + an NVIDIA GPU to run)" ON)
option(FLOOD_ENABLE_OPENMP      "Use OpenMP for the optional multi-threaded CPU baseline"           ON)
option(FLOOD_BUILD_TESTS        "Build unit / integration tests"                                    ON)
option(FLOOD_BUILD_BENCHMARKS   "Build flood_benchmark"                                             ON)
option(FLOOD_BUILD_EMULATION    "Also build host-emulated CUDA targets (logic tests, no GPU needed)" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# CUDA (optional)
# ---------------------------------------------------------------------------
set(FLOOD_HAVE_CUDA OFF)
if(FLOOD_ENABLE_CUDA)
  include(CheckLanguage)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Turing, Ampere (A100 + RTX 30xx), Ada. Override, e.g. -DCMAKE_CUDA_ARCHITECTURES=86
    # or "native" to target exactly the GPU installed in this machine.
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
  endif()
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    set(FLOOD_HAVE_CUDA ON)
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER} (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(WARNING "No CUDA compiler found: building CPU-only (plus host-emulated GPU logic tests). "
                    "Install the CUDA Toolkit and make sure nvcc is on PATH for the real GPU build.")
  endif()
endif()

find_package(Threads REQUIRED)
set(FLOOD_HAVE_OPENMP OFF)
if(FLOOD_ENABLE_OPENMP)
  find_package(OpenMP QUIET COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    set(FLOOD_HAVE_OPENMP ON)
  else()
    message(STATUS "OpenMP not found: the multi-threaded CPU baseline is disabled")
  endif()
endif()

# ---------------------------------------------------------------------------
# Compile flags shared by every host target
# ---------------------------------------------------------------------------
add_library(flood_flags INTERFACE)
if(MSVC)
  target_compile_options(flood_flags INTERFACE /W4 /fp:precise /utf-8)
else()
  # -ffp-contract=off: no fused multiply-add on the host, so that CPU float
  # arithmetic is the same IEEE sequence the CUDA kernels execute (--fmad=false).
  target_compile_options(flood_flags INTERFACE -Wall -Wextra -ffp-contract=off)
endif()

# ---------------------------------------------------------------------------
# Core library: CPU reference, metrics, image I/O, synthetic scenes
# ---------------------------------------------------------------------------
add_library(flood_core STATIC
  src/cpu_pipeline.cpp
  src/metrics.cpp
  src/image_io.cpp
  src/synthetic.cpp
  src/system_info.cpp)
target_include_directories(flood_core PUBLIC include)
target_include_directories(flood_core SYSTEM PRIVATE third_party/stb)
target_link_libraries(flood_core PUBLIC flood_flags)
target_compile_definitions(flood_core PRIVATE FLOOD_BUILD_TYPE="$<CONFIG>")
if(FLOOD_HAVE_OPENMP)
  target_link_libraries(flood_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Real CUDA library
# ---------------------------------------------------------------------------
if(FLOOD_HAVE_CUDA)
  add_library(flood_gpu STATIC src/gpu_pipeline.cu)
  target_include_directories(flood_gpu PUBLIC include)
  target_compile_features(flood_gpu PUBLIC cxx_std_17)
  target_compile_definitions(flood_gpu PUBLIC FLOOD_HAVE_CUDA)
  # --fmad=false : bit-identical float arithmetic w.r.t. the CPU reference
  # -lineinfo    : source-level attribution in Nsight Compute, no runtime cost
  target_compile_options(flood_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo>)
  target_link_libraries(flood_gpu PUBLIC CUDA::cudart)
endif()

# ---------------------------------------------------------------------------
# Host-emulated "GPU" library (same .cu source compiled as C++)
# ---------------------------------------------------------------------------
if(FLOOD_BUILD_EMULATION)
  configure_file(src/gpu_pipeline.cu "${CMAKE_BINARY_DIR}/emulation/gpu_pipeline_emulated.cpp" COPYONLY)
  add_library(flood_gpu_emulated STATIC "${CMAKE_BINARY_DIR}/emulation/gpu_pipeline_emulated.cpp")
  target_include_directories(flood_gpu_emulated PUBLIC include tests/emulation)
  target_compile_definitions(flood_gpu_emulated PUBLIC FLOOD_CUDA_EMULATION FLOOD_HAVE_CUDA)
  target_link_libraries(flood_gpu_emulated PUBLIC flood_flags Threads::Threads)
endif()

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
function(flood_add_app name source gpu_lib)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE flood_core)
  if(gpu_lib)
    target_link_libraries(${name} PRIVATE ${gpu_lib})
  endif()
endfunction()

if(FLOOD_HAVE_CUDA)
  flood_add_app(flood_highlight src/main.cpp flood_gpu)
else()
  flood_add_app(flood_highlight src/main.cpp "")
endif()
if(FLOOD_BUILD_BENCHMARKS)
  if(FLOOD_HAVE_CUDA)
    flood_add_app(flood_benchmark benchmarks/benchmark.cpp flood_gpu)
  else()
    flood_add_app(flood_benchmark benchmarks/benchmark.cpp "")
  endif()
endif()
if(FLOOD_BUILD_EMULATION)
  flood_add_app(flood_highlight_emulated src/main.cpp flood_gpu_emulated)
  if(FLOOD_BUILD_BENCHMARKS)
    flood_add_app(flood_benchmark_emulated benchmarks/benchmark.cpp flood_gpu_emulated)
  endif()
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(FLOOD_BUILD_TESTS)
  enable_testing()
  set(SMOKE_DIR "${CMAKE_BINARY_DIR}/smoke")

  add_executable(test_cpu tests/test_cpu.cpp)
  target_include_directories(test_cpu PRIVATE tests)
  target_link_libraries(test_cpu PRIVATE flood_core)
  add_test(NAME cpu_unit_tests COMMAND test_cpu)

  if(FLOOD_HAVE_CUDA)
    add_executable(test_gpu tests/test_gpu.cpp)
    target_include_directories(test_gpu PRIVATE tests)
    target_link_libraries(test_gpu PRIVATE flood_core flood_gpu)
    add_test(NAME gpu_tests COMMAND test_gpu)
    set_tests_properties(gpu_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_test(NAME gpu_cli_smoke
             COMMAND flood_highlight --synthetic 640x480 --repeats 3 --warmup 1 --out "${SMOKE_DIR}/gpu")
    set_tests_properties(gpu_cli_smoke PROPERTIES TIMEOUT 120)
    add_test(NAME gpu_cli_rejects_bad_block
             COMMAND flood_highlight --synthetic 64x64 --block 99x99 --out "${SMOKE_DIR}/bad_gpu")
    set_tests_properties(gpu_cli_rejects_bad_block PROPERTIES WILL_FAIL TRUE)
  endif()

  if(FLOOD_BUILD_EMULATION)
    add_executable(test_gpu_emulated tests/test_gpu.cpp)
    target_include_directories(test_gpu_emulated PRIVATE tests)
    target_link_libraries(test_gpu_emulated PRIVATE flood_core flood_gpu_emulated)
    add_test(NAME emulated_gpu_logic_tests COMMAND test_gpu_emulated)
    set_tests_properties(emulated_gpu_logic_tests PROPERTIES TIMEOUT 900)
    add_test(NAME emulated_cli_smoke
             COMMAND flood_highlight_emulated --synthetic 160x120 --repeats 2 --warmup 1 --out "${SMOKE_DIR}/emulated")
    set_tests_properties(emulated_cli_smoke PROPERTIES TIMEOUT 300)
    add_test(NAME emulated_cli_rejects_bad_block
             COMMAND flood_highlight_emulated --synthetic 64x64 --block 99x99 --out "${SMOKE_DIR}/bad_emu")
    set_tests_properties(emulated_cli_rejects_bad_block PROPERTIES WILL_FAIL TRUE)
  endif()

  add_test(NAME cli_cpu_only_smoke
           COMMAND flood_highlight --synthetic 320x240 --cpu-only --repeats 2 --warmup 1 --out "${SMOKE_DIR}/cpu")
  add_test(NAME cli_rejects_missing_image
           COMMAND flood_highlight /no/such/image.jpg --cpu-only --out "${SMOKE_DIR}/bad")
  set_tests_properties(cli_rejects_missing_image PROPERTIES WILL_FAIL TRUE)
endif()
