llama_add_compile_flags()

#
# libraries
#

# llama

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-memory.cpp
            llama-mmap.cpp
            llama-model-loader.cpp
            llama-model-saver.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-sampling.cpp
            llama-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            )

target_include_directories(llama PRIVATE .)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump
target_compile_definitions(llama PRIVATE LOG_CYCLE=${LOG_CYCLE})
if(LOG_CYCLE)
    target_include_directories(llama PRIVATE ../ggml/src)
    target_link_libraries(llama PRIVATE ggml-npu-profiling)
endif()

target_link_libraries(llama PUBLIC ggml)
if(TARGET ggml-gemmini AND GGML_GEMMINI_PB)
    target_compile_definitions(llama PRIVATE GGML_GEMMINI_PB=1 ${_GGML_GEMMINI_PB_BLOCK_TYPE})
    target_include_directories(llama PRIVATE ../ggml/src/ggml-gemmini)
endif()
if(GGML_GEMMINI_ENABLE_A4NKS_ATTENTION)
    target_compile_definitions(llama PRIVATE GGML_GEMMINI_ENABLE_A4NKS_ATTENTION=1)
endif()
if(GGML_NPU_OFFLOAD_ATTENTION AND GGML_GEMMINI)
    target_compile_definitions(llama PRIVATE GGML_GEMMINI_TENSOR_ATTENTION=1)
endif()
if(GGML_NPU_OFFLOAD_ATTENTION AND GGML_POTAL)
    target_compile_definitions(llama PRIVATE GGML_POTAL_ATTENTION=1)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
