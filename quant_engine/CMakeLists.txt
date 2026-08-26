cmake_minimum_required(VERSION 3.22)
project(InstitutionalQuantEngine VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable aggressive optimization & native SIMD vectorization (x86 AVX2 vs ARM64 NEON)
if(MSVC)
    add_compile_options(/O2 /arch:AVX2 /fp:fast)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    # Apple Silicon M1/M2/M3 (ARM64 NEON auto-vectorization)
    add_compile_options(-O3 -mcpu=native -ffast-math -Wall -Wextra)
else()
    # Intel / AMD x86-64 (AVX2 + FMA)
    add_compile_options(-O3 -march=native -mavx2 -mfma -ffast-math -Wall -Wextra)
endif()

include_directories(include include/quant_engine)
# Main C++ Benchmarking Binary
add_executable(quant_benchmark src/main.cpp)

# Optional pybind11 Target (if pybind11 is installed via pip/system)
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(pyquant_engine src/bindings.cpp)
    target_include_directories(pyquant_engine PRIVATE include)
endif()