# Native C++20 MLX 0.33.0 Inference Engine for LTX-2.5 Alpha Gen on Apple Silicon.
# Built in isolation from OpenFX 1.4's C++14 support library.

set(LTXAG_MLX_DIR "" CACHE PATH "Path to MLX 0.33.0 package directory containing include/mlx and lib/libmlx.dylib")

# Helper: verify an MLX SDK directory provides MLX 0.33.* headers and libmlx.dylib + mlx.metallib.
function(_ltxag_is_mlx_033 dir out_var)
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

# Auto-discover MLX 0.33.x SDK if not explicitly passed.
if(NOT LTXAG_MLX_DIR)
  file(GLOB _mlx_candidates
    "${CMAKE_BINARY_DIR}/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_SOURCE_DIR}/../build/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_BINARY_DIR}/mlx-runtime/lib/python*/site-packages/mlx"
    "$ENV{HOME}/LTX-2.5/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
  )
  foreach(_cand ${_mlx_candidates})
    _ltxag_is_mlx_033("${_cand}" _ok_033)
    if(_ok_033)
      set(LTXAG_MLX_DIR "${_cand}")
      break()
    endif()
  endforeach()
endif()

_ltxag_is_mlx_033("${LTXAG_MLX_DIR}" _ltxag_mlx_ok)
if(NOT _ltxag_mlx_ok)
  message(STATUS "ltxag_engine: MLX 0.33.x SDK (with mlx.metallib) not found (set -DLTXAG_MLX_DIR=...); skipping C++ engine build")
  return()
endif()

message(STATUS "ltxag_engine: using MLX SDK at ${LTXAG_MLX_DIR}")

set(LTXAG_MLX_INCLUDE_DIR "${LTXAG_MLX_DIR}/include")
set(LTXAG_MLX_LIB_DIR "${LTXAG_MLX_DIR}/lib")
set(LTXAG_MLX_DYLIB "${LTXAG_MLX_LIB_DIR}/libmlx.dylib")

# Detect libmlx.dylib minimum macOS version so ltxag_engine links without minos mismatch warnings,
# while LTXAlphaGen.ofx remains strictly deployed for macOS 15.0.
execute_process(
  COMMAND otool -l "${LTXAG_MLX_DYLIB}"
  OUTPUT_VARIABLE _mlx_otool_out
  ERROR_QUIET
)
string(REGEX MATCH "minos ([0-9]+\\.[0-9]+)" _minos_match "${_mlx_otool_out}")
if(CMAKE_MATCH_1)
  set(LTXAG_ENGINE_MINOS "${CMAKE_MATCH_1}")
else()
  set(LTXAG_ENGINE_MINOS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
message(STATUS "ltxag_engine: libmlx.dylib minos=${LTXAG_ENGINE_MINOS}")
# Directory-scoped deployment target for C++20 engine targets only (parent LTXAlphaGen.ofx stays 15.0).
set(CMAKE_OSX_DEPLOYMENT_TARGET "${LTXAG_ENGINE_MINOS}")

add_library(ltxag_mlx_engine STATIC
  src/transport.cpp
  src/metal_kernels.cpp
  src/weights.cpp
  src/vae_encoder.cpp
  src/dit.cpp
  src/vae_decoder.cpp
  src/guided_filter.cpp
  src/pipeline.cpp
  src/server.cpp
)
target_compile_features(ltxag_mlx_engine PUBLIC cxx_std_20)
set_target_properties(ltxag_mlx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(ltxag_mlx_engine
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ltxag_mlx_engine SYSTEM
  PUBLIC
    "${LTXAG_MLX_INCLUDE_DIR}"
)
target_compile_options(ltxag_mlx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxag_mlx_engine PUBLIC
  "${LTXAG_MLX_DYLIB}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate"
  pthread
)

add_executable(ltxag_engine src/main.cpp)
target_compile_features(ltxag_engine PRIVATE cxx_std_20)
set_target_properties(ltxag_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "@loader_path/../lib"
)
target_compile_options(ltxag_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxag_engine PRIVATE ltxag_mlx_engine)

# Stage MLX 0.33.x runtime libraries + metallib inside Contents/lib so ltxag_engine runs
# standalone via @loader_path/../lib with zero DYLD_LIBRARY_PATH (macOS SIP / Hardened Runtime safe).
set(_ltxag_bundle_lib_dir "${BUNDLE_DIR}/Contents/lib")
set(_ltxag_mlx_stage_files
  "${LTXAG_MLX_LIB_DIR}/libmlx.dylib"
  "${LTXAG_MLX_LIB_DIR}/mlx.metallib"
)
if(EXISTS "${LTXAG_MLX_LIB_DIR}/libjaccl.dylib")
  list(APPEND _ltxag_mlx_stage_files "${LTXAG_MLX_LIB_DIR}/libjaccl.dylib")
endif()
add_custom_command(TARGET ltxag_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_ltxag_bundle_lib_dir}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ltxag_mlx_stage_files} "${_ltxag_bundle_lib_dir}/"
  COMMENT "Staging MLX 0.33.x runtime into Contents/lib"
)

# C++ Engine Unit Tests
function(add_engine_test test_name test_src)
  add_executable(${test_name} ${test_src})
  target_compile_features(${test_name} PRIVATE cxx_std_20)
  set_target_properties(${test_name} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "@loader_path/../lib;${LTXAG_MLX_LIB_DIR}"
  )
  target_compile_options(${test_name} PRIVATE
    -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
  )
  target_link_libraries(${test_name} PRIVATE ltxag_mlx_engine)
endfunction()

add_engine_test(test_engine_transport tests/test_transport.cpp)
add_test(NAME engine_transport COMMAND test_engine_transport)

add_engine_test(test_engine_metal_kernels tests/test_metal_kernels.cpp)
add_engine_test(test_engine_guided_filter tests/test_guided_filter.cpp)
add_engine_test(test_engine_parity tests/test_parity_e2e.cpp)
