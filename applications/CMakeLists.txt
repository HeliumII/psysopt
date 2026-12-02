pybind11_add_module(_app_kernels MODULE NO_EXTRAS bindings.cpp ct/projector.cpp mpc/cartpole.cpp)
target_link_libraries(_app_kernels PRIVATE PhysOpt::physopt)
install(TARGETS _app_kernels
    LIBRARY DESTINATION physopt_apps COMPONENT python
    RUNTIME DESTINATION physopt_apps COMPONENT python)
install(DIRECTORY ./ DESTINATION physopt_apps COMPONENT python
    FILES_MATCHING PATTERN "*.py" PATTERN "*.json" PATTERN "__pycache__" EXCLUDE)
install(FILES ilt/data/sky130_fd_sc_hd__inv_1.gds DESTINATION physopt_apps/ilt/data COMPONENT python)
install(FILES ct/data/skull.npz DESTINATION physopt_apps/ct/data COMPONENT python)
