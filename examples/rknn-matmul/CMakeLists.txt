cmake_minimum_required(VERSION 3.14)
project(rknn-matmul)

# Optional: when cross-compiling, export TOOLCHAIN_PATH (root of an aarch64 GCC
# toolchain) so that tooling such as clangd finds the libstdc++ headers.
# Native builds on the board need nothing here.
set(RKNN_CROSS_ISYSTEM "")
if(DEFINED ENV{TOOLCHAIN_PATH})
    set(TOOLCHAIN_PATH $ENV{TOOLCHAIN_PATH})
    set(RKNN_CROSS_ISYSTEM
        -isystem ${TOOLCHAIN_PATH}/aarch64-none-linux-gnu/include/c++/11.2.1
        -isystem ${TOOLCHAIN_PATH}/aarch64-none-linux-gnu/include/c++/11.2.1/aarch64-none-linux-gnu)
endif()

set(TARGET rknn-matmul)
add_executable(${TARGET} rknn-matmul.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
target_compile_options(${TARGET} PRIVATE -std=gnu++17)
# Help clangd find libstdc++ headers when using cross compiler
target_compile_options(${TARGET} PRIVATE ${RKNN_CROSS_ISYSTEM})

set(TARGET2 rknn-matmul-int)
add_executable(${TARGET2} rknn-matmul-int.cpp)
install(TARGETS ${TARGET2} RUNTIME)
target_link_libraries(${TARGET2} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET2} PRIVATE cxx_std_17)
target_compile_options(${TARGET2} PRIVATE -std=gnu++17)
target_include_directories(${TARGET2} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
# Help clangd find libstdc++ headers when using cross compiler
target_compile_options(${TARGET2} PRIVATE ${RKNN_CROSS_ISYSTEM})

set(TARGET3 rknn-matmul-many)
add_executable(${TARGET3} rknn-matmul-many.cpp)
install(TARGETS ${TARGET3} RUNTIME)
target_link_libraries(${TARGET3} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET3} PRIVATE cxx_std_17)
target_compile_options(${TARGET3} PRIVATE -std=gnu++17)
target_include_directories(${TARGET3} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
# Help clangd find libstdc++ headers when using cross compiler
target_compile_options(${TARGET3} PRIVATE ${RKNN_CROSS_ISYSTEM})

set(TARGET4 simple-backend-rknn)
add_executable(${TARGET4} simple-backend-rknn.cpp)
install(TARGETS ${TARGET4} RUNTIME)
target_link_libraries(${TARGET4} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET4} PRIVATE cxx_std_17)
target_compile_options(${TARGET4} PRIVATE -std=gnu++17)
target_include_directories(${TARGET4} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
# Help clangd find libstdc++ headers when using cross compiler
target_compile_options(${TARGET4} PRIVATE ${RKNN_CROSS_ISYSTEM})

if (GGML_RKNN)
    add_compile_definitions(GGML_USE_RKNN)

    set(TARGET5 bench-core-contention)
    add_executable(${TARGET5} bench-core-contention.cpp)
    install(TARGETS ${TARGET5} RUNTIME)
    target_link_libraries(${TARGET5} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT} ${CMAKE_SOURCE_DIR}/lib/librknnrt.so)
    target_compile_features(${TARGET5} PRIVATE cxx_std_17)
    target_compile_options(${TARGET5} PRIVATE -std=gnu++17)
    target_include_directories(${TARGET5} PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
        ${CMAKE_SOURCE_DIR}/ggml/src
    )
    target_compile_options(${TARGET5} PRIVATE ${RKNN_CROSS_ISYSTEM})

    set(TARGET6 date27-mm-bench)
    add_executable(${TARGET6} date27-mm-bench.cpp)
    install(TARGETS ${TARGET6} RUNTIME)
    target_link_libraries(${TARGET6} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(${TARGET6} PRIVATE cxx_std_17)
    target_compile_options(${TARGET6} PRIVATE -std=gnu++17)
    target_include_directories(${TARGET6} PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
        ${CMAKE_SOURCE_DIR}/ggml/src
    )
    target_compile_options(${TARGET6} PRIVATE ${RKNN_CROSS_ISYSTEM})
endif()
if (GGML_CPU)
    add_compile_definitions(GGML_USE_CPU)
endif()
