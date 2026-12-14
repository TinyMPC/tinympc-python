cmake_minimum_required(VERSION 3.15...3.26)
project(ext LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
set(core "${CMAKE_CURRENT_SOURCE_DIR}/tinympc/TinyMPC")
add_subdirectory("${core}" tinympc_build EXCLUDE_FROM_ALL)

pybind11_add_module(ext_tinympc src/bindings.cpp)
target_compile_features(ext_tinympc PRIVATE cxx_std_17)
target_link_libraries(ext_tinympc PRIVATE tinympcstatic)
install(TARGETS ext_tinympc DESTINATION . COMPONENT python)

# Package the exact solver and Eigen sources used to build this extension.
set(runtime codegen/codegen_src)
install(DIRECTORY "${core}/include/Eigen" DESTINATION "${runtime}/include" COMPONENT codegen)
install(DIRECTORY "${core}/src/tinympc" DESTINATION "${runtime}" COMPONENT codegen
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.cpp" PATTERN "codegen.cpp" EXCLUDE)
