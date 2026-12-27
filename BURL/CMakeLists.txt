cmake_minimum_required(VERSION 3.20)
project(BURL VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

# Optimized by default; override with -DCMAKE_BUILD_TYPE=Debug
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── Collect sources (main.cpp and every subfolder, except the bundled Eigen) ──
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/BURL/*.cpp")
list(FILTER SOURCES EXCLUDE REGEX "/BURL/Eigen/")

# ── Define the executable ─────────────────────────────────────────────────────
add_executable(burl ${SOURCES})

# ── Include directories (sources include headers both with and without folder) ─
target_include_directories(burl PRIVATE
    ${CMAKE_SOURCE_DIR}/BURL
    ${CMAKE_SOURCE_DIR}/BURL/Eigen
    ${CMAKE_SOURCE_DIR}/BURL/Inference
    ${CMAKE_SOURCE_DIR}/BURL/Models
    ${CMAKE_SOURCE_DIR}/BURL/Parameters
    ${CMAKE_SOURCE_DIR}/BURL/Trees
    ${CMAKE_SOURCE_DIR}/BURL/Utils
)

# ── Threads (ThreadPool, parallel MC3 chains) ─────────────────────────────────
find_package(Threads REQUIRED)
target_link_libraries(burl PRIVATE Threads::Threads)

# ── Compiler flags ────────────────────────────────────────────────────────────
# -march=native tunes the binary to this computer's CPU. It can run faster, but the binary may fail with
# "illegal instruction" on another machine (for example cluster compute nodes) and some compilers reject the flag.
option(BURL_NATIVE "Tune the build to this computer's CPU (-march=native)" OFF)
target_compile_options(burl PRIVATE -O3)
if(BURL_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native BURL_HAS_MARCH_NATIVE)
    if(BURL_HAS_MARCH_NATIVE)
        target_compile_options(burl PRIVATE -march=native)
    else()
        message(WARNING "BURL_NATIVE was requested but this compiler does not accept -march=native; building without it.")
    endif()
endif()

# ── Tests: run with "ctest --output-on-failure" from the build folder ─────────
enable_testing()
add_test(NAME burl_cli
         COMMAND bash ${CMAKE_SOURCE_DIR}/../tests/run_tests.sh $<TARGET_FILE:burl>)
