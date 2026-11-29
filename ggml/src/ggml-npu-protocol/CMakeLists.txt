cmake_minimum_required(VERSION 3.16)
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(npu-protocol LANGUAGES C CXX)
    enable_testing()
    set(_npu_protocol_standalone ON)
endif()

add_library(npu-protocol STATIC codec.c config.c buffer.c runtime.c)
target_include_directories(npu-protocol PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(npu-protocol PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON)
if (CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(npu-protocol PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(NPU_PROTOCOL_BUILD_TESTS "Build standalone protocol behavioral tests"
       ${_npu_protocol_standalone})
if (NPU_PROTOCOL_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    foreach(_test IN ITEMS codec runtime)
        add_executable(npu-protocol-${_test}-test tests/${_test}-test.c)
        target_link_libraries(npu-protocol-${_test}-test PRIVATE npu-protocol)
        set_target_properties(npu-protocol-${_test}-test PROPERTIES
            C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        if (CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(npu-protocol-${_test}-test PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME npu-protocol-${_test} COMMAND npu-protocol-${_test}-test)
    endforeach()
    add_executable(npu-protocol-cxx-test tests/cxx-test.cpp)
    target_link_libraries(npu-protocol-cxx-test PRIVATE npu-protocol)
    target_compile_features(npu-protocol-cxx-test PRIVATE cxx_std_17)
    add_test(NAME npu-protocol-cxx COMMAND npu-protocol-cxx-test)
endif()
