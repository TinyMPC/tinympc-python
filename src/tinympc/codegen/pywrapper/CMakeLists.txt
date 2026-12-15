cmake_minimum_required(VERSION 3.15)
project(tinympc_codegen_ext LANGUAGES CXX)

add_library(tinympcstatic STATIC
    src/tiny_data.cpp
    tinympc/admm.cpp
    tinympc/tiny_api.cpp
    tinympc/rho_benchmark.cpp
)
target_compile_features(tinympcstatic PUBLIC cxx_std_17)
set_target_properties(tinympcstatic PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Keep a single copy of the solver headers, next to tiny_data.hpp.
target_include_directories(tinympcstatic PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Eigen"
    "${CMAKE_CURRENT_SOURCE_DIR}/tinympc"
)

add_executable(tiny_codegen_example src/tiny_main.cpp)
target_link_libraries(tiny_codegen_example PRIVATE tinympcstatic)

option(TINY_BUILD_PYTHON "Build the generated Python extension" OFF)
if(TINY_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(tinympcgen bindings.cpp)
    target_link_libraries(tinympcgen PRIVATE tinympcstatic)
endif()
