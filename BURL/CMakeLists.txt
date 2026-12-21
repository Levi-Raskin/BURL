cmake_minimum_required(VERSION 3.20)
project(BURL CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

# Optimized by default; override with -DCMAKE_BUILD_TYPE=Debug
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BURL_NATIVE "Tune for this machine's CPU (-march=native); turn off for portable binaries" ON)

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
target_compile_options(burl PRIVATE -Wall -Wextra)
if(BURL_NATIVE)
    target_compile_options(burl PRIVATE -march=native)
endif()
