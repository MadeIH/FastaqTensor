cmake_minimum_required(VERSION 3.18)
project(FastaTensorLoader LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)


if(NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT DEFINED TORCH_CUDA_ARCH_LIST)
    set(TORCH_CUDA_ARCH_LIST "8.6;8.9" CACHE STRING "CUDA Arch List" FORCE)
endif()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

find_package(Torch REQUIRED)
find_package(ZLIB REQUIRED)
find_package(pybind11 REQUIRED)

if(NOT DEFINED _GLIBCXX_USE_CXX11_ABI)
    if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=([01])")
        set(PYTORCH_ABI_VALUE ${CMAKE_MATCH_1})
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${PYTORCH_ABI_VALUE})
        message(STATUS "ABI C++11 detectado desde TORCH_CXX_FLAGS: ${PYTORCH_ABI_VALUE}")
    endif()
endif()

add_library(fasta_tensor_loader_core STATIC
        src/fasta_tensor_loader.cpp
)

target_include_directories(fasta_tensor_loader_core
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
)


target_link_libraries(fasta_tensor_loader_core
        PUBLIC
             ${TORCH_LIBRARIES}
        PRIVATE
             ZLIB::ZLIB
)

pybind11_add_module(fasta_tensor_loader MODULE src/Binding.cpp)

target_link_libraries(fasta_tensor_loader
        PRIVATE
            fasta_tensor_loader_core
)

add_executable(fasta_loader
        app/main.cpp
)

target_link_libraries(fasta_loader
        PRIVATE
          fasta_tensor_loader_core
)