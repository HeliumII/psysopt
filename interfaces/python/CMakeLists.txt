find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_native MODULE NO_EXTRAS module.cpp models.cpp graph.cpp constrained.cpp)
target_link_libraries(_native PRIVATE PhysOpt::physopt)
install(TARGETS _native
    LIBRARY DESTINATION physopt COMPONENT python
    RUNTIME DESTINATION physopt COMPONENT python)

add_subdirectory("${PROJECT_SOURCE_DIR}/applications" "${PROJECT_BINARY_DIR}/applications")
