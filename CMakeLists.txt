cmake_minimum_required(VERSION 3.18)
project(GalaxyLM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(galaxy_test_cpu
    src/galaxy_cpu.cpp
    src/test_sanity.cpp
)
target_include_directories(galaxy_test_cpu PRIVATE include)
