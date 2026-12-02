include(FetchContent)
option(PHYSOPT_WITH_LBFGSPP "Build the LBFGS++ L-BFGS and L-BFGS-B adapters" ON)
if(PHYSOPT_WITH_LBFGSPP)
    FetchContent_Declare(lbfgspp
        URL https://codeload.github.com/yixuan/LBFGSpp/tar.gz/refs/tags/v0.3.0
        URL_HASH SHA256=490720b9d5acce6459cb0336ca3ae0ffc48677225f0ebfb35c9bef6baefdfc6a
        SOURCE_SUBDIR include
    )
    FetchContent_MakeAvailable(lbfgspp)
    target_include_directories(physopt SYSTEM PRIVATE "${lbfgspp_SOURCE_DIR}/include")
    target_compile_definitions(physopt PRIVATE PHYSOPT_HAS_LBFGSPP=1)
    target_sources(physopt PRIVATE src/solvers/lbfgs.cpp)
endif()
