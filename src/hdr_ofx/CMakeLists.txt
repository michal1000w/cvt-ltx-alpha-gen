# Independent DaVinci Resolve / Fusion Studio OpenFX 1.4 Plugin: LTX-SDR-2-HDR
# Strictly C++14 + macOS 15.0 deployment target (isolated from C++20 ltxhdr_engine and Alpha Gen).

set(HDR_BUNDLE_NAME LTXSDR2HDR)
if(NOT HDR_BUNDLE_DIR)
  set(HDR_BUNDLE_DIR "${CMAKE_BINARY_DIR}/${HDR_BUNDLE_NAME}.ofx.bundle")
endif()

set(LTXHDR_VERSION "1.0.0" CACHE STRING "LTX-SDR-2-HDR plugin version")
string(REPLACE "." ";" _hdr_ver_parts "${LTXHDR_VERSION}")
list(GET _hdr_ver_parts 0 LTXHDR_VERSION_MAJOR)
list(GET _hdr_ver_parts 1 LTXHDR_VERSION_MINOR)

add_library(ltxhdr_ofx_core STATIC
  src/hdr_user_config.cpp
  src/hdr_vram_estimate.cpp
  src/hdr_cache.cpp
  src/hdr_transport.cpp
)
target_include_directories(ltxhdr_ofx_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(ltxhdr_ofx_core PRIVATE -Wall -Wextra -fvisibility=hidden)

add_library(${HDR_BUNDLE_NAME} MODULE
  src/hdr_plugin.cpp
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/marker.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/chunk_plan.cpp"
)
target_include_directories(${HDR_BUNDLE_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/Support/Library"
)
target_link_libraries(${HDR_BUNDLE_NAME} PRIVATE
  ofx_support
  ltxhdr_ofx_core
  "-framework Metal"
  "-framework Foundation"
  pthread
)
target_compile_definitions(${HDR_BUNDLE_NAME} PRIVATE
  LTXAG_DEV_BUILD=$<BOOL:${LTXAG_DEV_BUILD}>
  LTXHDR_VERSION="${LTXHDR_VERSION}"
  LTXHDR_VERSION_MAJOR=${LTXHDR_VERSION_MAJOR}
  LTXHDR_VERSION_MINOR=${LTXHDR_VERSION_MINOR}
)
target_compile_options(${HDR_BUNDLE_NAME} PRIVATE
  -Wall -Wextra -Wno-deprecated-declarations -Wno-deprecated -fvisibility=hidden
)
target_link_options(${HDR_BUNDLE_NAME} PRIVATE
  -Wl,-exported_symbols_list,${OFX_DIR}/Support/include/osxSymbols
)
set_target_properties(${HDR_BUNDLE_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".ofx"
  LIBRARY_OUTPUT_DIRECTORY "${HDR_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
)

file(WRITE "${HDR_BUNDLE_DIR}/Contents/Info.plist"
"<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>CFBundleExecutable</key><string>${HDR_BUNDLE_NAME}.ofx</string>
  <key>CFBundleIdentifier</key><string>com.creativevideotips.ltx.sdr2hdr</string>
  <key>CFBundleName</key><string>LTX-SDR-2-HDR</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleVersion</key><string>${LTXHDR_VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${LTXHDR_VERSION}</string>
</dict>
</plist>
")

add_custom_target(hdr_bundle_resources ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${HDR_BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${HDR_BUNDLE_DIR}/Contents/Resources/worker"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/hdr_worker/ltxhdr_worker"
          "${HDR_BUNDLE_DIR}/Contents/Resources/worker/ltxhdr_worker"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/hdr_worker/hdr_job.py"
          "${CMAKE_SOURCE_DIR}/hdr_worker/hdr_dummy_worker.py"
          "${CMAKE_SOURCE_DIR}/hdr_worker/hdr_save_output.py"
          "${HDR_BUNDLE_DIR}/Contents/Resources/worker/"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/hdr_helper"
          "${HDR_BUNDLE_DIR}/Contents/Resources/helper"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.sdr2hdr.png"
          "${HDR_BUNDLE_DIR}/Contents/Resources/com.creativevideotips.ltx.sdr2hdr.png"
  DEPENDS ${HDR_BUNDLE_NAME}
)

# C++14 OFX Unit Tests
add_executable(test_hdr_color_cpu tests/test_hdr_color_cpu.cpp)
target_link_libraries(test_hdr_color_cpu PRIVATE ltxhdr_ofx_core)
add_test(NAME hdr_ofx_color_cpu COMMAND test_hdr_color_cpu)

add_executable(test_hdr_cache tests/test_hdr_cache.cpp)
target_link_libraries(test_hdr_cache PRIVATE ltxhdr_ofx_core)
add_test(NAME hdr_ofx_cache COMMAND test_hdr_cache)

add_executable(test_hdr_vram_estimate tests/test_hdr_vram_estimate.cpp)
target_link_libraries(test_hdr_vram_estimate PRIVATE ltxhdr_ofx_core)
add_test(NAME hdr_ofx_vram_estimate COMMAND test_hdr_vram_estimate)

add_executable(test_hdr_load_bundle tests/test_hdr_load_bundle.cpp)
target_include_directories(test_hdr_load_bundle PRIVATE "${OFX_DIR}/include")
target_link_libraries(test_hdr_load_bundle PRIVATE dl)
add_dependencies(test_hdr_load_bundle ${HDR_BUNDLE_NAME} hdr_bundle_resources)
add_test(NAME hdr_ofx_load_bundle
  COMMAND test_hdr_load_bundle "${HDR_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${HDR_BUNDLE_NAME}.ofx")

# Real OpenFX host E2E test (exercises full lifecycle, staging, hdr_job.py, ACEScg > 1.0, ODTs, View Modes)
add_executable(test_hdr_ofx_e2e
  tests/test_hdr_ofx_e2e.cpp
  "${CMAKE_SOURCE_DIR}/systest/host/ofx_host.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
)
target_include_directories(test_hdr_ofx_e2e PRIVATE
  "${CMAKE_SOURCE_DIR}/systest/host"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/include"
)
target_link_libraries(test_hdr_ofx_e2e PRIVATE "-framework Metal" "-framework Foundation" dl pthread)
add_dependencies(test_hdr_ofx_e2e ${HDR_BUNDLE_NAME} hdr_bundle_resources)
add_test(NAME hdr_ofx_e2e
  COMMAND test_hdr_ofx_e2e
    "${HDR_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${HDR_BUNDLE_NAME}.ofx"
    "${WORKER_TEST_PYTHON}")

# Python HDR worker unit tests
add_test(NAME hdr_worker_python
  COMMAND ${WORKER_TEST_PYTHON} -B -m unittest discover -s "${CMAKE_SOURCE_DIR}/hdr_worker/tests")
