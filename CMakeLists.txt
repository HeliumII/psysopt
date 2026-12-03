cmake_minimum_required(VERSION 3.24)
project(PhysOpt VERSION 1.0.0 DESCRIPTION "PhysOpt 1.0 release candidate 1" LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
include(cmake/Dependencies.cmake)

add_library(physopt STATIC
    src/core/types.cpp
    src/verification/report.cpp
    src/verification/finite_difference.cpp
    src/verification/probes.cpp
    src/verification/operator_verifier.cpp
    src/verification/objective_constraint.cpp
    src/verification/problem_verifier.cpp
    src/verification/report_writer.cpp
    src/core/bounds.cpp
    src/core/variable.cpp
    src/core/parameter.cpp
    src/core/operator.cpp
    src/core/objective.cpp
    src/core/constraint.cpp
    src/core/problem.cpp
    src/core/solver.cpp
    src/solvers/solve.cpp
    src/solvers/qp.cpp
    src/solvers/sqp.cpp
    src/graph/ops.cpp
    src/graph/graph.cpp
    src/objectives/basic_objectives.cpp
    src/operators/matrix_operator.cpp
    src/operators/convolution_operator.cpp
    src/operators/nonlinear_operator.cpp
    src/operators/callback_operator.cpp
)
add_library(PhysOpt::physopt ALIAS physopt)
include(cmake/LBFGS.cmake)
target_compile_features(physopt PUBLIC cxx_std_17)
target_include_directories(physopt PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(physopt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
find_package(Threads REQUIRED)
target_link_libraries(physopt PUBLIC Eigen3::Eigen PRIVATE Threads::Threads)

add_executable(physopt_example examples/convolution_example.cpp)
target_link_libraries(physopt_example PRIVATE PhysOpt::physopt)

add_executable(physopt_verify_demo examples/verification/verify_demo.cpp)
target_link_libraries(physopt_verify_demo PRIVATE PhysOpt::physopt)
target_include_directories(physopt_verify_demo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")

add_executable(physopt_solver_benchmark examples/solvers/benchmark.cpp)
target_link_libraries(physopt_solver_benchmark PRIVATE PhysOpt::physopt)
target_include_directories(physopt_solver_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")

add_executable(physopt_graph_inverse examples/graph_inverse_problem.cpp)
target_link_libraries(physopt_graph_inverse PRIVATE PhysOpt::physopt)

option(PHYSOPT_CUDA_EXAMPLE "Enable the installed Python SDK CUDA convolution example target" OFF)
if(PHYSOPT_CUDA_EXAMPLE)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter)
    add_custom_target(physopt_cuda_example
        COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/examples/python/fft_backend.py" --device cuda:0
        VERBATIM)
endif()

option(PHYSOPT_BUILD_C_API "Build the shared C ABI library and native C client" ON)
option(PHYSOPT_BUILD_PYTHON "Build the Python extension" OFF)
if(PHYSOPT_BUILD_C_API OR PHYSOPT_BUILD_PYTHON)
    set_property(TARGET physopt PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()
if(PHYSOPT_BUILD_C_API)
    enable_language(C)
    add_subdirectory(interfaces/c_api)
endif()
if(PHYSOPT_BUILD_PYTHON)
    add_subdirectory(interfaces/python)
endif()

option(PHYSOPT_BUILD_MATLAB "Build the synchronous MATLAB C ABI gateway" OFF)
if(PHYSOPT_BUILD_MATLAB)
    if(NOT PHYSOPT_BUILD_C_API)
        message(FATAL_ERROR "The MATLAB gateway requires PHYSOPT_BUILD_C_API")
    endif()
    add_subdirectory(interfaces/matlab)
endif()


