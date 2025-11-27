cmake_minimum_required(VERSION 3.20)
project(realtime_engine VERSION 1.0.0 LANGUAGES CXX)

# C++20 + otimizações
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -O3 -march=native)

add_executable(realtime_engine src/main.cpp src/processor.cpp)
target_include_directories(realtime_engine PRIVATE include)
