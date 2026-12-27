# Independent DaVinci Resolve / Fusion Studio OpenFX 1.4 Multi-Plugin Bundle: LTX-2.5 VFX Suite (6 Nodes)
# Strictly C++14 + macOS 15.0 deployment target (isolated from C++20 ltxvfx_engine, Alpha Gen, and SDR-to-HDR).

set(VFX_BUNDLE_NAME LTXVFXSuite)
if(NOT VFX_BUNDLE_DIR)
  set(VFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/${VFX_BUNDLE_NAME}.ofx.bundle")
endif()

set(LTXVFX_VERSION "1.0.0" CACHE STRING "LTX-2.5 VFX Suite plugin version")
string(REPLACE "." ";" _vfx_ver_parts "${LTXVFX_VERSION}")
list(GET _vfx_ver_parts 0 LTXVFX_VERSION_MAJOR)
list(GET _vfx_ver_parts 1 LTXVFX_VERSION_MINOR)

add_library(ltxvfx_ofx_core STATIC
  src/vfx_user_config.cpp
  src/vfx_cache.cpp
  src/vfx_transport.cpp
)
target_include_directories(ltxvfx_ofx_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(ltxvfx_ofx_core PRIVATE -Wall -Wextra -fvisibility=hidden)

add_library(${VFX_BUNDLE_NAME} MODULE
  src/vfx_plugin.cpp
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/marker.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/chunk_plan.cpp"
)
target_include_directories(${VFX_BUNDLE_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/Support/Library"
)
target_link_libraries(${VFX_BUNDLE_NAME} PRIVATE
  ofx_support
  ltxvfx_ofx_core
  "-framework Metal"
  "-framework Foundation"
  pthread
)
target_compile_definitions(${VFX_BUNDLE_NAME} PRIVATE
  LTXAG_DEV_BUILD=$<BOOL:${LTXAG_DEV_BUILD}>
  LTXVFX_VERSION="${LTXVFX_VERSION}"
  LTXVFX_VERSION_MAJOR=${LTXVFX_VERSION_MAJOR}
  LTXVFX_VERSION_MINOR=${LTXVFX_VERSION_MINOR}
)
target_compile_options(${VFX_BUNDLE_NAME} PRIVATE
  -Wall -Wextra -Wno-deprecated-declarations -Wno-deprecated -fvisibility=hidden
)
target_link_options(${VFX_BUNDLE_NAME} PRIVATE
  -Wl,-exported_symbols_list,${OFX_DIR}/Support/include/osxSymbols
)
set_target_properties(${VFX_BUNDLE_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".ofx"
  LIBRARY_OUTPUT_DIRECTORY "${VFX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
)

file(WRITE "${VFX_BUNDLE_DIR}/Contents/Info.plist"
"<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>CFBundleExecutable</key><string>${VFX_BUNDLE_NAME}.ofx</string>
  <key>CFBundleIdentifier</key><string>com.creativevideotips.ltx.vfxsuite</string>
  <key>CFBundleName</key><string>LTX-2.5 VFX Suite</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleVersion</key><string>${LTXVFX_VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${LTXVFX_VERSION}</string>
</dict>
</plist>
")

add_custom_target(vfx_bundle_resources ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${VFX_BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${VFX_BUNDLE_DIR}/Contents/Resources/worker"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/vfx_worker/ltxvfx_worker"
          "${VFX_BUNDLE_DIR}/Contents/Resources/worker/ltxvfx_worker"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/vfx_worker/vfx_job.py"
          "${CMAKE_SOURCE_DIR}/vfx_worker/vfx_dummy_worker.py"
          "${VFX_BUNDLE_DIR}/Contents/Resources/worker/"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/vfx_helper"
          "${VFX_BUNDLE_DIR}/Contents/Resources/helper"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.restore.png"
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.decompression.png"
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.deblur.png"
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.refinedetails.png"
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.colorization.png"
          "${CMAKE_CURRENT_SOURCE_DIR}/resources/com.creativevideotips.ltx.cleanplate.png"
          "${VFX_BUNDLE_DIR}/Contents/Resources/"
  DEPENDS ${VFX_BUNDLE_NAME}
)

# C++14 OFX Unit Tests
add_executable(test_vfx_color_cpu tests/test_vfx_color_cpu.cpp)
target_link_libraries(test_vfx_color_cpu PRIVATE ltxvfx_ofx_core)
add_test(NAME vfx_ofx_color_cpu COMMAND test_vfx_color_cpu)

add_executable(test_vfx_cache tests/test_vfx_cache.cpp)
target_link_libraries(test_vfx_cache PRIVATE ltxvfx_ofx_core)
add_test(NAME vfx_ofx_cache COMMAND test_vfx_cache)

add_executable(test_vfx_load_bundle tests/test_vfx_load_bundle.cpp)
target_include_directories(test_vfx_load_bundle PRIVATE "${OFX_DIR}/include")
target_link_libraries(test_vfx_load_bundle PRIVATE dl)
add_dependencies(test_vfx_load_bundle ${VFX_BUNDLE_NAME} vfx_bundle_resources)
add_test(NAME vfx_ofx_load_bundle
  COMMAND test_vfx_load_bundle "${VFX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${VFX_BUNDLE_NAME}.ofx")

add_executable(test_vfx_ofx_e2e
  tests/test_vfx_ofx_e2e.cpp
  "${CMAKE_SOURCE_DIR}/systest/host/ofx_host.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
)
target_include_directories(test_vfx_ofx_e2e PRIVATE
  "${CMAKE_SOURCE_DIR}/systest/host"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/include"
)
target_link_libraries(test_vfx_ofx_e2e PRIVATE "-framework Metal" "-framework Foundation" dl pthread)
add_dependencies(test_vfx_ofx_e2e ${VFX_BUNDLE_NAME} vfx_bundle_resources)
add_test(NAME vfx_ofx_e2e
  COMMAND test_vfx_ofx_e2e
    "${VFX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${VFX_BUNDLE_NAME}.ofx"
    "${WORKER_TEST_PYTHON}")

add_test(NAME vfx_worker_python
  COMMAND ${WORKER_TEST_PYTHON} -B -m unittest discover -s "${CMAKE_SOURCE_DIR}/vfx_worker/tests")
