find_package(Matlab REQUIRED)
matlab_add_mex(NAME physopt_mex SRC gateway.cpp LINK_TO physopt_c R2018a)
target_compile_features(physopt_mex PRIVATE cxx_std_17)
if(WIN32)
    add_custom_command(TARGET physopt_mex POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:physopt_c>" "$<TARGET_FILE_DIR:physopt_mex>")
endif()
