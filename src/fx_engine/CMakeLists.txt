# Native C++20 MLX 0.33.0 Inference Engine for LTX-FX (Native LTX-2.5 22B Video-to-Video AI VFX) on Apple Silicon.
# Strictly isolated from LTXAlphaGen.ofx.bundle, LTXSDR2HDR.ofx.bundle, and LTXVFXSuite.ofx.bundle.

set(LTXFX_MLX_DIR "${LTXAG_MLX_DIR}" CACHE PATH "Path to MLX 0.33.0 SDK directory")

function(_ltxfx_is_mlx_033 dir out_var)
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

if(NOT LTXFX_MLX_DIR)
  file(GLOB _fx_mlx_candidates
    "${CMAKE_BINARY_DIR}/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_SOURCE_DIR}/../build/mlx-models/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
    "${CMAKE_BINARY_DIR}/mlx-runtime/lib/python*/site-packages/mlx"
    "$ENV{HOME}/LTX-2.5/runtime/ltx2-mlx/.venv/lib/python*/site-packages/mlx"
  )
  foreach(_cand ${_fx_mlx_candidates})
    _ltxfx_is_mlx_033("${_cand}" _ok_033)
    if(_ok_033)
      set(LTXFX_MLX_DIR "${_cand}")
      break()
    endif()
  endforeach()
endif()

_ltxfx_is_mlx_033("${LTXFX_MLX_DIR}" _ltxfx_mlx_ok)
if(NOT _ltxfx_mlx_ok)
  message(STATUS "ltxfx_engine: MLX 0.33.x SDK (with mlx.metallib) not found; skipping LTX-FX C++ engine build")
  return()
endif()

message(STATUS "ltxfx_engine: using MLX SDK at ${LTXFX_MLX_DIR}")

set(LTXFX_MLX_INCLUDE_DIR "${LTXFX_MLX_DIR}/include")
set(LTXFX_MLX_LIB_DIR "${LTXFX_MLX_DIR}/lib")
set(LTXFX_MLX_DYLIB "${LTXFX_MLX_LIB_DIR}/libmlx.dylib")

execute_process(
  COMMAND otool -l "${LTXFX_MLX_DYLIB}"
  OUTPUT_VARIABLE _fx_mlx_otool
  ERROR_QUIET
)
string(REGEX MATCH "minos ([0-9]+\\.[0-9]+)" _fx_minos_match "${_fx_mlx_otool}")
if(CMAKE_MATCH_1)
  set(LTXFX_ENGINE_MINOS "${CMAKE_MATCH_1}")
else()
  set(LTXFX_ENGINE_MINOS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
# Strictly directory-scoped deployment target for C++20 LTX-FX engine (OFX bundles remain macOS 15.0).
set(CMAKE_OSX_DEPLOYMENT_TARGET "${LTXFX_ENGINE_MINOS}")

if(NOT FX_BUNDLE_DIR)
  set(FX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/LTXFX.ofx.bundle")
endif()

add_library(ltxfx_mlx_engine STATIC
  src/transport.cpp
  src/motion_lock.cpp
  src/region_canvas.cpp
  src/metal_kernels.cpp
  src/weights.cpp
  src/vae_encoder.cpp
  src/dit.cpp
  src/vae_decoder.cpp
  src/pipeline.cpp
  src/server.cpp
)
target_compile_features(ltxfx_mlx_engine PUBLIC cxx_std_20)
set_target_properties(ltxfx_mlx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(ltxfx_mlx_engine
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ltxfx_mlx_engine SYSTEM
  PUBLIC
    "${LTXFX_MLX_INCLUDE_DIR}"
)
target_compile_options(ltxfx_mlx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxfx_mlx_engine PUBLIC
  "${LTXFX_MLX_DYLIB}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate"
  pthread
)

add_executable(ltxfx_engine src/main.cpp)
target_compile_features(ltxfx_engine PRIVATE cxx_std_20)
set_target_properties(ltxfx_engine PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${FX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "@loader_path/../lib"
)
target_compile_options(ltxfx_engine PRIVATE
  -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
)
target_link_libraries(ltxfx_engine PRIVATE ltxfx_mlx_engine)

set(_ltxfx_bundle_lib_dir "${FX_BUNDLE_DIR}/Contents/lib")
set(_ltxfx_mlx_stage_files
  "${LTXFX_MLX_LIB_DIR}/libmlx.dylib"
  "${LTXFX_MLX_LIB_DIR}/mlx.metallib"
)
if(EXISTS "${LTXFX_MLX_LIB_DIR}/libjaccl.dylib")
  list(APPEND _ltxfx_mlx_stage_files "${LTXFX_MLX_LIB_DIR}/libjaccl.dylib")
endif()
add_custom_command(TARGET ltxfx_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_ltxfx_bundle_lib_dir}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ltxfx_mlx_stage_files} "${_ltxfx_bundle_lib_dir}/"
  COMMENT "Staging MLX 0.33.x runtime into LTXFX.ofx.bundle/Contents/lib"
)

function(add_fx_engine_test test_name test_src)
  add_executable(${test_name} ${test_src})
  target_compile_features(${test_name} PRIVATE cxx_std_20)
  set_target_properties(${test_name} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "@loader_path/../lib;${LTXFX_MLX_LIB_DIR}"
  )
  target_compile_options(${test_name} PRIVATE
    -Wall -Wextra -Wno-unused-parameter $<$<NOT:$<CONFIG:Debug>>:-O3>
  )
  target_link_libraries(${test_name} PRIVATE ltxfx_mlx_engine)
endfunction()

add_fx_engine_test(fx_test_schedule_transport tests/test_fx_schedule_transport.cpp)
add_test(NAME fx_schedule_transport COMMAND fx_test_schedule_transport)

add_fx_engine_test(fx_test_metal_kernels tests/test_fx_metal_kernels.cpp)
add_test(NAME fx_metal_kernels COMMAND fx_test_metal_kernels)

add_fx_engine_test(fx_test_motion_lock tests/test_fx_motion_lock.cpp)
add_test(NAME fx_motion_lock COMMAND fx_test_motion_lock)

add_fx_engine_test(fx_test_region_canvas tests/test_fx_region_canvas.cpp)
add_test(NAME fx_region_canvas COMMAND fx_test_region_canvas)
