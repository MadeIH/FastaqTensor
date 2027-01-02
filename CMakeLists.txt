cmake_minimum_required(VERSION 3.18)
project(FastaTensorLoader LANGUAGES CXX)
include(GNUInstallDirs)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(FASTA_BUILD_PYTHON "Build pybind11 Python extension module" ON)
option(FASTA_BUILD_CLI "Build standalone fasta_loader CLI executable" ON)
option(FASTA_BUILD_TESTS "Build standalone C++ parser unit tests" ON)

set(_FASTA_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(_FASTA_WARN_FLAGS -Wall -Wextra -Wpedantic)
endif()

set(_FASTA_LIBSTDCXX_DIR "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE AND NOT WIN32)
    foreach(_libstdcxx_name libstdc++.so libstdc++.so.6)
        execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=${_libstdcxx_name}
            OUTPUT_VARIABLE _FASTA_LIBSTDCXX_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _FASTA_LIBSTDCXX_RC
        )
        if(_FASTA_LIBSTDCXX_RC EQUAL 0 AND _FASTA_LIBSTDCXX_PATH AND EXISTS "${_FASTA_LIBSTDCXX_PATH}")
            get_filename_component(_FASTA_LIBSTDCXX_REAL "${_FASTA_LIBSTDCXX_PATH}" REALPATH)
            get_filename_component(_FASTA_LIBSTDCXX_DIR "${_FASTA_LIBSTDCXX_REAL}" DIRECTORY)
            break()
        endif()
    endforeach()
endif()

find_package(ZLIB REQUIRED)

if(FASTA_BUILD_PYTHON OR FASTA_BUILD_CLI)
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler" FORCE)
    endif()

    if(NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT DEFINED TORCH_CUDA_ARCH_LIST)
        set(TORCH_CUDA_ARCH_LIST "8.6;8.9" CACHE STRING "CUDA Arch List" FORCE)
    endif()

    # NixOS split CUDA packages place headers/libs across separate store paths.
    find_path(_FASTA_CUDA_RUNTIME_INC NAMES cuda_runtime.h
        HINTS ENV CUDAToolkit_ROOT ENV CUDA_HOME ENV CUDA_PATH
        PATH_SUFFIXES include
    )
    if(_FASTA_CUDA_RUNTIME_INC)
        get_filename_component(_FASTA_CUDART_ROOT "${_FASTA_CUDA_RUNTIME_INC}" DIRECTORY)
        if(NOT DEFINED CUDAToolkit_TARGET_DIR OR NOT EXISTS "${CUDAToolkit_TARGET_DIR}/include/cuda_runtime.h")
            set(CUDAToolkit_TARGET_DIR "${_FASTA_CUDART_ROOT}" CACHE PATH "CUDA target directory" FORCE)
        endif()
        set(CUDA_TOOLKIT_INCLUDE "${_FASTA_CUDA_RUNTIME_INC}" CACHE PATH "CUDA toolkit include directory" FORCE)
    endif()

    find_path(_FASTA_CUBLAS_INC NAMES cublas_v2.h
        HINTS ENV CUDAToolkit_ROOT ENV CUDA_HOME ENV CUDA_PATH
        PATH_SUFFIXES include
    )
    if(_FASTA_CUBLAS_INC)
        set(CUDAToolkit_MATH_INCLUDE_DIR "${_FASTA_CUBLAS_INC}" CACHE PATH "CUDA math include directory" FORCE)
    endif()

    find_library(_FASTA_NVRTC_LIB NAMES nvrtc
        HINTS ENV CUDAToolkit_ROOT ENV CUDA_HOME ENV CUDA_PATH ENV TORCH_LIB_DIR "${Torch_DIR}/../../../lib"
        PATH_SUFFIXES lib lib64
    )
    if(NOT _FASTA_NVRTC_LIB)
        file(GLOB _TORCH_NVRTC_CANDIDATES
            "$ENV{TORCH_LIB_DIR}/libnvrtc.so*"
            "${Torch_DIR}/../../../lib/libnvrtc.so*"
        )
        if(_TORCH_NVRTC_CANDIDATES)
            list(GET _TORCH_NVRTC_CANDIDATES 0 _FASTA_NVRTC_LIB)
        endif()
    endif()
    if(_FASTA_NVRTC_LIB)
        set(CUDA_nvrtc_LIBRARY "${_FASTA_NVRTC_LIB}" CACHE FILEPATH "NVRTC library" FORCE)
        set(CUDA_NVRTC_LIB "${_FASTA_NVRTC_LIB}" CACHE FILEPATH "NVRTC library for Torch" FORCE)
    endif()

    find_package(Torch REQUIRED)
    if(TORCH_LIBRARIES)
        list(FILTER TORCH_LIBRARIES EXCLUDE REGEX ".*-NOTFOUND$")
    endif()

    # Split Nix derivations store libtorch outside TORCH_INSTALL_PREFIX.
    set(_FASTA_TORCH_LIB_DIR "${TORCH_INSTALL_PREFIX}/lib")
    if(TORCH_LIBRARY)
        get_filename_component(_FASTA_TORCH_LIB_DIR "${TORCH_LIBRARY}" DIRECTORY)
    endif()

    set(_FASTA_INSTALL_RPATH "${_FASTA_TORCH_LIB_DIR}")
    if(_FASTA_LIBSTDCXX_DIR AND EXISTS "${_FASTA_LIBSTDCXX_DIR}")
        list(APPEND _FASTA_INSTALL_RPATH "${_FASTA_LIBSTDCXX_DIR}")
    endif()
    list(REMOVE_DUPLICATES _FASTA_INSTALL_RPATH)

    if(NOT DEFINED _GLIBCXX_USE_CXX11_ABI)
        if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=([01])")
            set(PYTORCH_ABI_VALUE ${CMAKE_MATCH_1})
            add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${PYTORCH_ABI_VALUE})
            message(STATUS "Detected _GLIBCXX_USE_CXX11_ABI=${PYTORCH_ABI_VALUE} from TORCH_CXX_FLAGS")
        endif()
    endif()

    add_library(fasta_tensor_loader_core STATIC
        src/fasta_tensor_loader.cpp
    )

    target_include_directories(fasta_tensor_loader_core
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
    )

    target_compile_options(fasta_tensor_loader_core
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${_FASTA_WARN_FLAGS}>
    )

    target_link_libraries(fasta_tensor_loader_core
        PUBLIC
            ${TORCH_LIBRARIES}
        PRIVATE
            ZLIB::ZLIB
    )

    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING
            PATTERN "*.hpp"
            PATTERN "*.h"
            PATTERN "fasta_device_ops.hpp" EXCLUDE
    )

    install(TARGETS fasta_tensor_loader_core
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )

    if(FASTA_BUILD_PYTHON)
        find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
        find_package(pybind11 REQUIRED)
        find_library(TORCH_PYTHON_LIBRARY torch_python
            PATHS "${_FASTA_TORCH_LIB_DIR}" "${TORCH_INSTALL_PREFIX}/lib"
            NO_DEFAULT_PATH
        )
        if(NOT TORCH_PYTHON_LIBRARY)
            message(FATAL_ERROR "Unable to locate libtorch_python in '${_FASTA_TORCH_LIB_DIR}' or '${TORCH_INSTALL_PREFIX}/lib'.")
        endif()

        pybind11_add_module(fasta_tensor_loader MODULE src/Binding.cpp)

        target_compile_options(fasta_tensor_loader
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${_FASTA_WARN_FLAGS}>
        )

        target_link_libraries(fasta_tensor_loader
            PRIVATE
                fasta_tensor_loader_core
                ${TORCH_PYTHON_LIBRARY}
        )

        set_target_properties(fasta_tensor_loader PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "${_FASTA_INSTALL_RPATH}"
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )

        set(FASTA_PYTHON_INSTALL_DIR "" CACHE PATH
            "Install destination for fasta_tensor_loader Python module (relative to CMAKE_INSTALL_PREFIX when unset)")
        if(FASTA_PYTHON_INSTALL_DIR)
            set(_FASTA_PY_DEST "${FASTA_PYTHON_INSTALL_DIR}")
        else()
            set(_FASTA_PY_DEST "lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages")
            if(Python3_SITEARCH)
                execute_process(
                    COMMAND "${Python3_EXECUTABLE}" -c "import sys; print(sys.prefix)"
                    OUTPUT_VARIABLE _FASTA_PY_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET
                    RESULT_VARIABLE _FASTA_PY_PREFIX_RC
                )
                if(_FASTA_PY_PREFIX_RC EQUAL 0 AND _FASTA_PY_PREFIX)
                    file(RELATIVE_PATH _FASTA_PY_REL "${_FASTA_PY_PREFIX}" "${Python3_SITEARCH}")
                    if(_FASTA_PY_REL AND NOT _FASTA_PY_REL MATCHES "^\\.\\.")
                        set(_FASTA_PY_DEST "${_FASTA_PY_REL}")
                    endif()
                endif()
            endif()
        endif()
        install(TARGETS fasta_tensor_loader
            LIBRARY DESTINATION "${_FASTA_PY_DEST}"
            RUNTIME DESTINATION "${_FASTA_PY_DEST}"
        )
    endif()

    if(FASTA_BUILD_CLI)
        add_executable(fasta_loader
            app/main.cpp
        )

        target_compile_options(fasta_loader
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${_FASTA_WARN_FLAGS}>
        )

        target_link_libraries(fasta_loader
            PRIVATE
                fasta_tensor_loader_core
        )

        set_target_properties(fasta_loader PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "${_FASTA_INSTALL_RPATH}"
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )

        install(TARGETS fasta_loader
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
    endif()
endif()

if(FASTA_BUILD_TESTS)
    enable_testing()
    find_package(Threads REQUIRED)
    add_executable(fasta_parser_core_test tests/test_parser_core.cpp)
    target_include_directories(fasta_parser_core_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_options(fasta_parser_core_test
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${_FASTA_WARN_FLAGS}>
    )
    target_link_libraries(fasta_parser_core_test
        PRIVATE
            ZLIB::ZLIB
            Threads::Threads
    )
    if(_FASTA_LIBSTDCXX_DIR)
        set_property(TARGET fasta_parser_core_test APPEND PROPERTY BUILD_RPATH "${_FASTA_LIBSTDCXX_DIR}")
    endif()
    add_test(NAME fasta_parser_core_test COMMAND fasta_parser_core_test)

    if(TARGET fasta_tensor_loader_core)
        add_executable(fasta_cuda_fallback_test tests/test_cuda_fallback.cpp)
        target_compile_options(fasta_cuda_fallback_test
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${_FASTA_WARN_FLAGS}>
        )
        target_link_libraries(fasta_cuda_fallback_test PRIVATE fasta_tensor_loader_core)
        if(_FASTA_LIBSTDCXX_DIR)
            set_property(TARGET fasta_cuda_fallback_test APPEND PROPERTY BUILD_RPATH "${_FASTA_LIBSTDCXX_DIR}")
        endif()
        add_test(NAME fasta_cuda_fallback_test COMMAND fasta_cuda_fallback_test)
    endif()

    if(TARGET fasta_loader)
        foreach(_cli_group flags values errors inputs)
            add_test(NAME fasta_loader_cli_${_cli_group}_test
                COMMAND "${CMAKE_COMMAND}"
                    "-DCLI=$<TARGET_FILE:fasta_loader>"
                    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli_test/${_cli_group}"
                    "-DGROUP=${_cli_group}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.cmake"
            )
        endforeach()
    endif()
endif()
