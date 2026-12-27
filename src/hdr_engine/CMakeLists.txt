# Native C++20 MLX 0.33.0 Inference Engine for LTX-2.5 SDR-to-HDR on Apple Silicon.
# Strictly isolated from Alpha Gen's LTXAlphaGen.ofx.bundle and from OpenFX 1.4's C++14 support.

set(LTXHDR_MLX_DIR "${LTXAG_MLX_DIR}" CACHE PATH "Path to MLX 0.33.0 SDK directory")

function(_ltxhdr_is_mlx_033 dir out_var)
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

if(NOT LTXHDR_MLX_DIR)
  file(GLOB _hdr_mlx_candidates
    "${CMAKE_BINARY_DIR}/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_SOURCE_DIR}/../build/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_BINARY_DIR}/mlx-runtime/lib/python*/site-packages/mlx"
    "$ENV{HOME}/LTX-2.5/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
  )
  foreach(_cand ${_hdr_mlx_candidates})
    _ltxhdr_is_mlx_033("${_cand}" _ok_033)
    if(_ok_033)
      set(LTXHDR_MLX_DIR "${_cand}")
      break()
    endif()
  endforeach()
endif()

_ltxhdr_is_mlx_033("${LTXHDR_MLX_DIR}" _ltxhdr_mlx_ok)
if(NOT _ltxhdr_mlx_ok)
  message(STATUS "ltxhdr_engine: MLX 0.33.x SDK (with mlx.metallib) not found; skipping HDR C++ engine build")
  return()
endif()

message(STATUS "ltxhdr_engine: using MLX SDK at ${LTXHDR_MLX_DIR}")

set(LTXHDR_MLX_INCLUDE_DIR "${LTXHDR_MLX_DIR}/include")
set(LTXHDR_MLX_LIB_DIR "${LTXHDR_MLX_DIR}/lib")
set(LTXHDR_MLX_DYLIB "${LTXHDR_MLX_LIB_DIR}/libmlx.dylib")

execute_process(
  COMMAND otool -l "${LTXHDR_MLX_DYLIB}"
  OUTPUT_VARIABLE _hdr_mlx_otool
  ERROR_QUIET
)
string(REGEX MATCH "minos ([0-9]+\\.[0-9]+)" _hdr_minos_match "${_hdr_mlx_otool}")
if(CMAKE_MATCH_1)
  set(LTXHDR_ENGINE_MINOS "${CMAKE_MATCH_1}")
else()
  set(LTXHDR_ENGINE_MINOS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
# Directory-scoped deployment target strictly for C++20 HDR engine (OFX bundles remain macOS 15.0).
set(CMAKE_OSX_DEPLOYMENT_TARGET "${LTXHDR_ENGINE_MINOS}")

if(NOT HDR_BUNDLE_DIR)
  set(HDR_BUNDLE_DIR "${CMAKE_BINARY_DIR}/LTXSDR2HDR.ofx.bundle")
endif()

add_library(ltxhdr_mlx_engine STATIC
  src/transport.cpp
  src/metal_kernels.cpp
  src/weights.cpp
  src/vae_encoder.cpp
  src/dit.cpp
  src/vae_decoder.cpp
  src/pipeline.cpp
  src/server.cpp
)
target_compile_features(ltxhdr_mlx_engine PUBLIC cxx_std_20)
set_target_properties(ltxhdr_mlx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(ltxhdr_mlx_engine
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ltxhdr_mlx_engine SYSTEM
  PUBLIC
    "${LTXHDR_MLX_INCLUDE_DIR}"
)
target_compile_options(ltxhdr_mlx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxhdr_mlx_engine PUBLIC
  "${LTXHDR_MLX_DYLIB}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate"
  pthread
)

add_executable(ltxhdr_engine src/main.cpp)
target_compile_features(ltxhdr_engine PRIVATE cxx_std_20)
set_target_properties(ltxhdr_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${HDR_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "@loader_path/../lib"
)
target_compile_options(ltxhdr_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxhdr_engine PRIVATE ltxhdr_mlx_engine)

# Stage MLX 0.33.x runtime libraries + metallib strictly inside LTXSDR2HDR.ofx.bundle/Contents/lib
set(_ltxhdr_bundle_lib_dir "${HDR_BUNDLE_DIR}/Contents/lib")
set(_ltxhdr_mlx_stage_files
  "${LTXHDR_MLX_LIB_DIR}/libmlx.dylib"
  "${LTXHDR_MLX_LIB_DIR}/mlx.metallib"
)
if(EXISTS "${LTXHDR_MLX_LIB_DIR}/libjaccl.dylib")
  list(APPEND _ltxhdr_mlx_stage_files "${LTXHDR_MLX_LIB_DIR}/libjaccl.dylib")
endif()
add_custom_command(TARGET ltxhdr_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_ltxhdr_bundle_lib_dir}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ltxhdr_mlx_stage_files} "${_ltxhdr_bundle_lib_dir}/"
  COMMENT "Staging MLX 0.33.x runtime into LTXSDR2HDR.ofx.bundle/Contents/lib"
)

# C++ HDR Engine Unit Tests
function(add_hdr_engine_test test_name test_src)
  add_executable(${test_name} ${test_src})
  target_compile_features(${test_name} PRIVATE cxx_std_20)
  set_target_properties(${test_name} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "@loader_path/../lib;${LTXHDR_MLX_LIB_DIR}"
  )
  target_compile_options(${test_name} PRIVATE
    -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
  )
  target_link_libraries(${test_name} PRIVATE ltxhdr_mlx_engine)
endfunction()

add_hdr_engine_test(test_hdr_color_math tests/test_color_math.cpp)
add_test(NAME hdr_color_math COMMAND test_hdr_color_math)

add_hdr_engine_test(test_hdr_transport tests/test_transport.cpp)
add_test(NAME hdr_transport COMMAND test_hdr_transport)

add_hdr_engine_test(test_hdr_metal_kernels tests/test_metal_kernels.cpp)
add_test(NAME hdr_metal_kernels COMMAND test_hdr_metal_kernels)

add_hdr_engine_test(test_hdr_lora_fusion tests/test_lora_fusion.cpp)
add_test(NAME hdr_lora_fusion COMMAND test_hdr_lora_fusion)

# Standalone heavy GPU E2E + benchmark + ablation target (excluded from fast ctest)
add_hdr_engine_test(test_hdr_e2e tests/test_hdr_e2e.cpp)
