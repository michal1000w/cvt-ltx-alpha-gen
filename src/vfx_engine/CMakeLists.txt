# Native C++20 MLX 0.33.0 Inference Engine for LTX-2.5 VFX Suite (6 IC-LoRA Tasks) on Apple Silicon.
# Strictly isolated from LTXAlphaGen.ofx.bundle and LTXSDR2HDR.ofx.bundle.

set(LTXVFX_MLX_DIR "${LTXAG_MLX_DIR}" CACHE PATH "Path to MLX 0.33.0 SDK directory")

function(_ltxvfx_is_mlx_033 dir out_var)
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

if(NOT LTXVFX_MLX_DIR)
  file(GLOB _vfx_mlx_candidates
    "${CMAKE_BINARY_DIR}/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_SOURCE_DIR}/../build/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_BINARY_DIR}/mlx-runtime/lib/python*/site-packages/mlx"
    "$ENV{HOME}/LTX-2.5/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
  )
  foreach(_cand ${_vfx_mlx_candidates})
    _ltxvfx_is_mlx_033("${_cand}" _ok_033)
    if(_ok_033)
      set(LTXVFX_MLX_DIR "${_cand}")
      break()
    endif()
  endforeach()
endif()

_ltxvfx_is_mlx_033("${LTXVFX_MLX_DIR}" _ltxvfx_mlx_ok)
if(NOT _ltxvfx_mlx_ok)
  message(STATUS "ltxvfx_engine: MLX 0.33.x SDK (with mlx.metallib) not found; skipping VFX C++ engine build")
  return()
endif()

message(STATUS "ltxvfx_engine: using MLX SDK at ${LTXVFX_MLX_DIR}")

set(LTXVFX_MLX_INCLUDE_DIR "${LTXVFX_MLX_DIR}/include")
set(LTXVFX_MLX_LIB_DIR "${LTXVFX_MLX_DIR}/lib")
set(LTXVFX_MLX_DYLIB "${LTXVFX_MLX_LIB_DIR}/libmlx.dylib")

execute_process(
  COMMAND otool -l "${LTXVFX_MLX_DYLIB}"
  OUTPUT_VARIABLE _vfx_mlx_otool
  ERROR_QUIET
)
string(REGEX MATCH "minos ([0-9]+\\.[0-9]+)" _vfx_minos_match "${_vfx_mlx_otool}")
if(CMAKE_MATCH_1)
  set(LTXVFX_ENGINE_MINOS "${CMAKE_MATCH_1}")
else()
  set(LTXVFX_ENGINE_MINOS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
# Strictly directory-scoped deployment target for C++20 VFX engine (OFX bundles remain macOS 15.0).
set(CMAKE_OSX_DEPLOYMENT_TARGET "${LTXVFX_ENGINE_MINOS}")

if(NOT VFX_BUNDLE_DIR)
  set(VFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/LTXVFXSuite.ofx.bundle")
endif()

add_library(ltxvfx_mlx_engine STATIC
  src/transport.cpp
  src/metal_kernels.cpp
  src/weights.cpp
  src/vae_encoder.cpp
  src/dit.cpp
  src/vae_decoder.cpp
  src/pipeline.cpp
  src/server.cpp
)
target_compile_features(ltxvfx_mlx_engine PUBLIC cxx_std_20)
set_target_properties(ltxvfx_mlx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(ltxvfx_mlx_engine
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ltxvfx_mlx_engine SYSTEM
  PUBLIC
    "${LTXVFX_MLX_INCLUDE_DIR}"
)
target_compile_options(ltxvfx_mlx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxvfx_mlx_engine PUBLIC
  "${LTXVFX_MLX_DYLIB}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate"
  pthread
)

add_executable(ltxvfx_engine src/main.cpp)
target_compile_features(ltxvfx_engine PRIVATE cxx_std_20)
set_target_properties(ltxvfx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${VFX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "@loader_path/../lib"
)
target_compile_options(ltxvfx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxvfx_engine PRIVATE ltxvfx_mlx_engine)

set(_ltxvfx_bundle_lib_dir "${VFX_BUNDLE_DIR}/Contents/lib")
set(_ltxvfx_mlx_stage_files
  "${LTXVFX_MLX_LIB_DIR}/libmlx.dylib"
  "${LTXVFX_MLX_LIB_DIR}/mlx.metallib"
)
if(EXISTS "${LTXVFX_MLX_LIB_DIR}/libjaccl.dylib")
  list(APPEND _ltxvfx_mlx_stage_files "${LTXVFX_MLX_LIB_DIR}/libjaccl.dylib")
endif()
add_custom_command(TARGET ltxvfx_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_ltxvfx_bundle_lib_dir}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ltxvfx_mlx_stage_files} "${_ltxvfx_bundle_lib_dir}/"
  COMMENT "Staging MLX 0.33.x runtime into LTXVFXSuite.ofx.bundle/Contents/lib"
)

# C++ VFX Engine Unit Tests
function(add_vfx_engine_test test_name test_src)
  add_executable(${test_name} ${test_src})
  target_compile_features(${test_name} PRIVATE cxx_std_20)
  set_target_properties(${test_name} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "@loader_path/../lib;${LTXVFX_MLX_LIB_DIR}"
  )
  target_compile_options(${test_name} PRIVATE
    -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
  )
  target_link_libraries(${test_name} PRIVATE ltxvfx_mlx_engine)
endfunction()

add_vfx_engine_test(test_vfx_transport tests/test_vfx_transport.cpp)
add_test(NAME vfx_transport COMMAND test_vfx_transport)

add_vfx_engine_test(test_vfx_metal_kernels tests/test_vfx_metal_kernels.cpp)
add_test(NAME vfx_metal_kernels COMMAND test_vfx_metal_kernels)

add_vfx_engine_test(test_vfx_clean_plate_mask tests/test_vfx_clean_plate_mask.cpp)
add_test(NAME vfx_clean_plate_mask COMMAND test_vfx_clean_plate_mask)

# Standalone heavy GPU E2E + benchmark + hot-swap + 4K < 96GB test target
add_vfx_engine_test(test_vfx_e2e tests/test_vfx_e2e.cpp)
