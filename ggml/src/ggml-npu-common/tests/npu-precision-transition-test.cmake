cmake_minimum_required(VERSION 3.19)
# Reconfigure the same cache: derived legacy values must follow each operand
# independently, without changing the physical configuration.
set(_precision_args -DGGML_NPU=GEMMINI -DNPU_API_ONLY=ON -DNPU_PRECISION=INT8
    -DNPU_D=16 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 -DNPU_ACC_BANKS=2
    -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 -DNPU_TRANSPORT=REFERENCE)
set(_precision_build "${WORK_DIR}/precision-transition")
file(REMOVE_RECURSE "${_precision_build}")
foreach(pair "4;8" "8;4" "8;8")
    list(GET pair 0 a)
    list(GET pair 1 w)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${_precision_build}"
        -G "${GENERATOR}" ${_precision_args}
        -DNPU_ACTIVATION_QUANT_BITS=${a} -DNPU_WEIGHT_QUANT_BITS=${w}
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "precision reconfigure A${a}W${w}: ${out}${err}")
    endif()
    file(READ "${_precision_build}/generated/npu_build_manifest.json" manifest)
    string(JSON actual_a GET "${manifest}" software_quantization activation_bits)
    string(JSON actual_w GET "${manifest}" software_quantization weight_bits)
    if(NOT actual_a EQUAL a OR NOT actual_w EQUAL w)
        message(FATAL_ERROR "stale operand precision after cache reconfigure")
    endif()
    file(SHA256 "${_precision_build}/generated/npu_config.json" physical)
    if(DEFINED previous_physical AND NOT physical STREQUAL previous_physical)
        message(FATAL_ERROR "logical precision changed physical configuration")
    endif()
    set(previous_physical "${physical}")
endforeach()

foreach(case activation weight)
    if(case STREQUAL "activation")
        set(args -DNPU_PRECISION=FP32 -DNPU_ACTIVATION_QUANT_BITS=8)
        set(expected "FP32 does not use NPU_ACTIVATION_QUANT_BITS")
    else()
        set(args -DNPU_PRECISION=FP32 -DNPU_WEIGHT_QUANT_BITS=4)
        set(expected "FP32 does not use NPU_WEIGHT_QUANT_BITS")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}"
        -B "${WORK_DIR}/precision-reject-${case}" -G "${GENERATOR}" ${_precision_args} ${args}
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(rc EQUAL 0 OR NOT "${out}${err}" MATCHES "${expected}")
        message(FATAL_ERROR "precision rejection ${case}: ${out}${err}")
    endif()
endforeach()
message(STATUS "NPU_PRECISION_TRANSITION_TEST PASS")
