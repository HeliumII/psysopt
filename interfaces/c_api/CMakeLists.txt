add_library(physopt_c SHARED physopt_c.cpp)
target_compile_features(physopt_c PRIVATE cxx_std_17)
target_link_libraries(physopt_c PRIVATE PhysOpt::physopt)
target_include_directories(physopt_c PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
target_compile_definitions(physopt_c PRIVATE PHYSOPT_C_BUILD)
set_target_properties(physopt_c PROPERTIES
    VERSION 0.1.0 SOVERSION 0 CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(UNIX AND NOT APPLE)
    # Keep symbols from the statically linked C++ implementation out of the public ABI.
    target_link_options(physopt_c PRIVATE "LINKER:--exclude-libs,ALL")
endif()
include(GNUInstallDirs)
install(TARGETS physopt_c
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT CABI
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT CABI
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT CABI)
install(FILES include/physopt_c.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT CABI)
set(cabi_notices "${CMAKE_INSTALL_DATADIR}/physopt/licenses")
install(FILES THIRD_PARTY.txt DESTINATION "${cabi_notices}" COMPONENT CABI)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/licenses/" DESTINATION "${cabi_notices}"
    COMPONENT CABI FILES_MATCHING PATTERN "Eigen-3.4.0-*.txt")
if(PHYSOPT_WITH_LBFGSPP)
    install(FILES "${PROJECT_SOURCE_DIR}/licenses/LBFGSpp-MIT.txt" DESTINATION "${cabi_notices}" COMPONENT CABI)
endif()
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" DESTINATION "${cabi_notices}" COMPONENT CABI)

add_executable(physopt_c_example "${PROJECT_SOURCE_DIR}/examples/c/bounded_quadratic.c")
target_link_libraries(physopt_c_example PRIVATE physopt_c)
set_target_properties(physopt_c_example PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
