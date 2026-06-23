cmake_minimum_required(VERSION 3.20)
project(realtime_fraud_engine VERSION 1.0.0 LANGUAGES CXX)

# C++20 standard with optimizations
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
add_compile_options(-Wall -Wextra -O3 -march=native)

# Optional: ONNX Runtime (for model inference)
# find_package(ONNXRuntime REQUIRED)

# Optional: Crow (for HTTP server)
# find_package(Crow REQUIRED)

# Optional: nlohmann_json (for JSON parsing)
# find_package(nlohmann_json REQUIRED)

# Optional: Intel TBB (for parallelization)
# find_package(TBB REQUIRED)

# Main executable
add_executable(realtime_engine
    cpp/src/main.cpp
    cpp/src/feature_extractor.cpp
    cpp/src/model_inference.cpp
)

target_include_directories(realtime_engine PRIVATE cpp/include)

# Link libraries as needed
# target_link_libraries(realtime_engine
#     PRIVATE ONNXRuntime::ONNXRuntime
#     PRIVATE nlohmann_json::nlohmann_json
#     PRIVATE TBB::tbb
# )

# Build configuration
set_target_properties(realtime_engine PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    CXX_STANDARD 20
)

# Optional: Tests
# enable_testing()
# add_subdirectory(cpp/tests)

# Optional: Installation
# install(TARGETS realtime_engine DESTINATION bin)
