# Native C++20 MLX 0.33.0 Inference Engine for LTX-Compose (Native LTX-2.5 22B Compositing & Relighting) on Apple Silicon.
# Strictly isolated from LTXAlphaGen, LTXSDR2HDR, LTXVFXSuite, and LTXFX bundles.

set(LTXCOMPOSE_MLX_DIR "${LTXAG_MLX_DIR}" CACHE PATH "Path to MLX 0.33.0 SDK directory")

function(_ltxcompose_is_mlx_033 dir out_var)
  set(${out_var} FALSE PARENT_SCOPE)
  if(NOT EXISTS "${dir}/include/mlx/mlx.h"
     OR NOT EXISTS "${dir}/include/mlx/version.h"
     OR NOT EXISTS "${dir}/lib/libmlx.dylib"
     OR NOT EXISTS "${dir}/lib/mlx.metallib")
    return()
  endif()
  file(READ "${dir}/include/mlx/version.h" _vhdr)
  string(REGEX MATCH "#define[ \t]+MLX_VERSION_MAJOR[ \t]+([0-9]+)" _m_maj "${_vhdr}")
  set(_maj "${CMAKE_MATCH_1}")
  string(REGEX MATCH "#define[ \t]+MLX_VERSION_MINOR[ \t]+([0-9]+)" _m_min "${_vhdr}")
  set(_min "${CMAKE_MATCH_1}")
  if("${_maj}" STREQUAL "0" AND "${_min}" STREQUAL "33")
    set(${out_var} TRUE PARENT_SCOPE)
  endif()
endfunction()

if(NOT LTXCOMPOSE_MLX_DIR)
  file(GLOB _cmp_mlx_candidates
    "${CMAKE_BINARY_DIR}/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_SOURCE_DIR}/../build/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_BINARY_DIR}/mlx-runtime/lib/python*/site-packages/mlx"
    "$ENV{HOME}/LTX-2.5/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
  )
  foreach(_cand ${_cmp_mlx_candidates})
    _ltxcompose_is_mlx_033("${_cand}" _ok_033)
    if(_ok_033)
      set(LTXCOMPOSE_MLX_DIR "${_cand}")
      break()
    endif()
  endforeach()
endif()

_ltxcompose_is_mlx_033("${LTXCOMPOSE_MLX_DIR}" _ltxcompose_mlx_ok)
if(NOT _ltxcompose_mlx_ok)
  message(STATUS "ltxcompose_engine: MLX 0.33.x SDK (with mlx.metallib) not found; skipping LTX-Compose C++ engine build")
  return()
endif()

message(STATUS "ltxcompose_engine: using MLX SDK at ${LTXCOMPOSE_MLX_DIR}")

set(LTXCOMPOSE_MLX_INCLUDE_DIR "${LTXCOMPOSE_MLX_DIR}/include")
set(LTXCOMPOSE_MLX_LIB_DIR "${LTXCOMPOSE_MLX_DIR}/lib")
set(LTXCOMPOSE_MLX_DYLIB "${LTXCOMPOSE_MLX_LIB_DIR}/libmlx.dylib")

execute_process(
  COMMAND otool -l "${LTXCOMPOSE_MLX_DYLIB}"
  OUTPUT_VARIABLE _cmp_mlx_otool
  ERROR_QUIET
)
string(REGEX MATCH "minos ([0-9]+\\.[0-9]+)" _cmp_minos_match "${_cmp_mlx_otool}")
if(CMAKE_MATCH_1)
  set(LTXCOMPOSE_ENGINE_MINOS "${CMAKE_MATCH_1}")
else()
  set(LTXCOMPOSE_ENGINE_MINOS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
# Strictly directory-scoped deployment target for C++20 LTX-Compose engine (OFX bundles remain macOS 15.0).
set(CMAKE_OSX_DEPLOYMENT_TARGET "${LTXCOMPOSE_ENGINE_MINOS}")

if(NOT COMPOSE_BUNDLE_DIR)
  set(COMPOSE_BUNDLE_DIR "${CMAKE_BINARY_DIR}/LTXCompose.ofx.bundle")
endif()
if(NOT LTXAG_ARCH_DIR)
  set(LTXAG_ARCH_DIR "MacOS")
endif()

add_library(ltxcompose_mlx_engine STATIC
  src/transport.cpp
  src/metal_kernels.cpp
  src/weights.cpp
  src/harmonizer.cpp
  src/vae_encoder.cpp
  src/dit.cpp
  src/vae_decoder.cpp
  src/pipeline.cpp
  src/server.cpp
)
target_compile_features(ltxcompose_mlx_engine PUBLIC cxx_std_20)
set_target_properties(ltxcompose_mlx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(ltxcompose_mlx_engine
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ltxcompose_mlx_engine SYSTEM
  PUBLIC
    "${LTXCOMPOSE_MLX_INCLUDE_DIR}"
)
target_compile_options(ltxcompose_mlx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxcompose_mlx_engine PUBLIC
  "${LTXCOMPOSE_MLX_DYLIB}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate"
  pthread
)

add_executable(ltxcompose_engine src/main.cpp)
target_compile_features(ltxcompose_engine PRIVATE cxx_std_20)
set_target_properties(ltxcompose_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${COMPOSE_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "@loader_path/../lib"
)
target_compile_options(ltxcompose_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxcompose_engine PRIVATE ltxcompose_mlx_engine)

set(_ltxcompose_bundle_lib_dir "${COMPOSE_BUNDLE_DIR}/Contents/lib")
set(_ltxcompose_mlx_stage_files
  "${LTXCOMPOSE_MLX_LIB_DIR}/libmlx.dylib"
  "${LTXCOMPOSE_MLX_LIB_DIR}/mlx.metallib"
)
if(EXISTS "${LTXCOMPOSE_MLX_LIB_DIR}/libjaccl.dylib")
  list(APPEND _ltxcompose_mlx_stage_files "${LTXCOMPOSE_MLX_LIB_DIR}/libjaccl.dylib")
endif()
add_custom_command(TARGET ltxcompose_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_ltxcompose_bundle_lib_dir}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ltxcompose_mlx_stage_files} "${_ltxcompose_bundle_lib_dir}/"
  COMMENT "Staging MLX 0.33.x runtime into LTXCompose.ofx.bundle/Contents/lib"
)

function(add_compose_engine_test test_name test_src)
  add_executable(${test_name} ${test_src})
  target_compile_features(${test_name} PRIVATE cxx_std_20)
  set_target_properties(${test_name} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "@loader_path/../lib;${LTXCOMPOSE_MLX_LIB_DIR}"
  )
  target_compile_options(${test_name} PRIVATE
    -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
  )
  target_link_libraries(${test_name} PRIVATE ltxcompose_mlx_engine)
endfunction()

add_compose_engine_test(compose_test_schedule_transport tests/test_compose_schedule_transport.cpp)
add_test(NAME compose_schedule_transport COMMAND compose_test_schedule_transport)

add_compose_engine_test(compose_test_metal_kernels tests/test_compose_metal_kernels.cpp)
add_test(NAME compose_metal_kernels COMMAND compose_test_metal_kernels)
