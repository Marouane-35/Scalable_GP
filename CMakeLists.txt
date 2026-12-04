# HODLR_enhanced_V01 : HODLRlib (SAFRAN-LAB/HODLR, MPL-2.0) + RRQR with error control, orderings,
# Gaussian-process interface (loss, gradients, prediction) and Python module.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#   ./build/test_enhanced            (C++ self-check)
#
# Options: -DBUILD_PYTHON=OFF (no Python module), -DBUILD_ORIGINAL_EXAMPLES=ON (examples of HODLRlib),
#          -DEIGEN_PATH=/path/to/eigen (default: third_party/eigen, shipped with the project)
cmake_minimum_required(VERSION 3.12)
project(HODLR_enhanced CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(BUILD_PYTHON "Build the Python module hodlr_enhanced" ON)
option(BUILD_ORIGINAL_EXAMPLES "Build the examples and test of the original HODLRlib" OFF)

if(NOT EIGEN_PATH)
    if(DEFINED ENV{EIGEN_PATH})
        set(EIGEN_PATH "$ENV{EIGEN_PATH}")
    else()
        set(EIGEN_PATH "${PROJECT_SOURCE_DIR}/third_party/eigen")
    endif()
endif()
if(NOT EXISTS "${EIGEN_PATH}/Eigen/Dense")
    message(FATAL_ERROR "Eigen not found in ${EIGEN_PATH} (set -DEIGEN_PATH=...)")
endif()

find_package(OpenMP)

# No -ffast-math (the original flags): it breaks NaN / Inf checks and the error control.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

set(HODLRlib_SRCS
    ${PROJECT_SOURCE_DIR}/src/HODLR_Matrix.cpp
    ${PROJECT_SOURCE_DIR}/src/LowRank.cpp
    ${PROJECT_SOURCE_DIR}/src/LowRank_RRQR.cpp
    ${PROJECT_SOURCE_DIR}/src/HODLR_Node.cpp
    ${PROJECT_SOURCE_DIR}/src/HODLR.cpp
    ${PROJECT_SOURCE_DIR}/src/HODLR_NonSPD.cpp
    ${PROJECT_SOURCE_DIR}/src/HODLR_SPD.cpp
    ${PROJECT_SOURCE_DIR}/src/KDTree.cpp
    ${PROJECT_SOURCE_DIR}/src/Ordering.cpp
    ${PROJECT_SOURCE_DIR}/src/GP_HODLR.cpp
   )

add_library(hodlr_enhanced_core STATIC ${HODLRlib_SRCS})
target_include_directories(hodlr_enhanced_core PUBLIC "${PROJECT_SOURCE_DIR}/include" "${EIGEN_PATH}")
target_compile_definitions(hodlr_enhanced_core PUBLIC USE_DOUBLE)
if(OpenMP_CXX_FOUND)
    target_link_libraries(hodlr_enhanced_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(test_enhanced tests/test_enhanced.cpp)
target_link_libraries(test_enhanced PRIVATE hodlr_enhanced_core)

if(BUILD_PYTHON)
    # Interpreter: -DPython_EXECUTABLE=... if given, else python3 on the PATH. pybind11 then finds the
    # headers and the extension suffix from this interpreter itself.
    if(NOT Python_EXECUTABLE)
        find_program(Python_EXECUTABLE NAMES python3 python)
    endif()
    set(PYTHON_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Python used for the module" FORCE)
    message(STATUS "Python module: interpreter ${Python_EXECUTABLE}")
    # pybind11 from pip (python -m pybind11 --cmakedir) or from the system (apt install pybind11-dev)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                    OUTPUT_VARIABLE PYBIND11_CMAKEDIR OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE PYBIND11_RES ERROR_VARIABLE PYBIND11_ERR)
    if(PYBIND11_RES EQUAL 0)
        set(pybind11_DIR "${PYBIND11_CMAKEDIR}")
        message(STATUS "Python module: pybind11 config in ${PYBIND11_CMAKEDIR}")
    else()
        message(STATUS "Python module: '${Python_EXECUTABLE} -m pybind11 --cmakedir' failed: ${PYBIND11_ERR}")
    endif()
    find_package(pybind11 CONFIG)
    if(NOT pybind11_FOUND)
        message(FATAL_ERROR "pybind11 not found for ${Python_EXECUTABLE}, so the Python module cannot be built.\n"
                            "Fix: ${Python_EXECUTABLE} -m pip install pybind11, then rm -rf build and reconfigure.\n"
                            "Or -DBUILD_PYTHON=OFF to build only the C++ library.")
    endif()
    pybind11_add_module(hodlr_enhanced python/wrapper/pyhodlr_enhanced.cpp)
    target_link_libraries(hodlr_enhanced PRIVATE hodlr_enhanced_core)
    # the module is written next to the Python files
    set_target_properties(hodlr_enhanced PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/python")
endif()

if(BUILD_ORIGINAL_EXAMPLES)
    include_directories("${EIGEN_PATH}" "include")
    add_compile_definitions(USE_DOUBLE)
    add_subdirectory(examples)
    add_subdirectory(test)
endif()

message(STATUS "Eigen     : ${EIGEN_PATH}")
message(STATUS "OpenMP    : ${OpenMP_CXX_FOUND}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
