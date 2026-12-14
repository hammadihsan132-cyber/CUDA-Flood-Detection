
cmake_minimum_required(VERSION 3.24)

project(CUDA_Flood_Detection LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

# Find CUDA Runtime and OpenCV
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

add_executable(flood_highlight
    src/main.cpp
    src/cpu_processing.cpp
    src/gpu_processing.cu
)

target_include_directories(flood_highlight PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(flood_highlight PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
)

set_target_properties(flood_highlight PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 86
)
