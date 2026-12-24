cmake_minimum_required(VERSION 3.22)
project(QuantEngine VERSION 2.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(QUANT_USE_OPENMP "Multithread price_batch with OpenMP when available" ON)
option(QUANT_FORCE_SCALAR "Build the portable scalar path instead of NEON or AVX2" OFF)

add_library(quant_engine INTERFACE)
target_include_directories(quant_engine INTERFACE include/quant_engine)
target_compile_features(quant_engine INTERFACE cxx_std_20)

# -ffast-math is deliberately absent: it licenses the compiler to assume NaN never occurs,
# which would break the invalid-input checks, and the SIMD is explicit so it is not needed.
if(QUANT_FORCE_SCALAR)
    target_compile_definitions(quant_engine INTERFACE QUANT_FORCE_SCALAR)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    # NEON is part of the base ARM64 instruction set, so no flag is needed.
elseif(MSVC)
    target_compile_options(quant_engine INTERFACE /arch:AVX2)
else()
    target_compile_options(quant_engine INTERFACE -mavx2 -mfma)
endif()

if(QUANT_USE_OPENMP)
    # Apple Clang ships without the OpenMP runtime: brew install libomp
    if(APPLE AND NOT OpenMP_ROOT AND EXISTS /opt/homebrew/opt/libomp)
        set(OpenMP_ROOT /opt/homebrew/opt/libomp)
    endif()
    find_package(OpenMP COMPONENTS CXX)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(quant_engine INTERFACE OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not in use: price_batch will be single-threaded")
    if(NOT MSVC)
        target_compile_options(quant_engine INTERFACE -Wno-unknown-pragmas)
    endif()
endif()

function(quant_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE quant_engine)
    if(NOT MSVC)
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

quant_executable(quant_benchmark bench/benchmark.cpp)
quant_executable(quant_measurements bench/measurements.cpp)
quant_executable(risk_demo examples/risk_demo.cpp)
quant_executable(test_engine tests/test_engine.cpp)

enable_testing()
add_test(NAME engine COMMAND test_engine)

# Python module, built when pybind11 is installed (pip install pybind11).
find_package(Python COMPONENTS Interpreter Development.Module QUIET)
if(Python_FOUND AND NOT pybind11_DIR)
    execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(pyquant_engine src/bindings.cpp)
    target_link_libraries(pyquant_engine PRIVATE quant_engine)
    add_test(NAME python COMMAND ${Python_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/python_tests)
    set_tests_properties(python PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:pyquant_engine>")
else()
    message(STATUS "pybind11 not found: skipping the Python module")
endif()
