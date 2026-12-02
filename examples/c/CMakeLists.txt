cmake_minimum_required(VERSION 3.24)
project(PhysOptCConsumer LANGUAGES C)

find_path(PHYSOPT_C_INCLUDE_DIR physopt_c.h REQUIRED)
find_library(PHYSOPT_C_LIBRARY NAMES physopt_c REQUIRED)
add_executable(bounded_quadratic bounded_quadratic.c)
set_target_properties(bounded_quadratic PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_include_directories(bounded_quadratic PRIVATE "${PHYSOPT_C_INCLUDE_DIR}")
target_link_libraries(bounded_quadratic PRIVATE "${PHYSOPT_C_LIBRARY}")
