# Independent DaVinci Resolve / Fusion Studio OpenFX 1.4 Plugin Bundle: LTX-FX
# Strictly C++14 + macOS 15.0 deployment target (isolated from C++20 ltxfx_engine and all existing bundles).

set(FX_BUNDLE_NAME LTXFX)
if(NOT FX_BUNDLE_DIR)
  set(FX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/${FX_BUNDLE_NAME}.ofx.bundle")
endif()

set(LTXFX_VERSION "1.1.0")
string(REPLACE "." ";" _fx_ver_parts "${LTXFX_VERSION}")
list(GET _fx_ver_parts 0 LTXFX_VERSION_MAJOR)
list(GET _fx_ver_parts 1 LTXFX_VERSION_MINOR)

add_library(ltxfx_ofx_core STATIC
  src/fx_user_config.cpp
  src/fx_cache.cpp
  src/fx_transport.cpp
  src/fx_compositor.cpp
)
target_include_directories(ltxfx_ofx_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(ltxfx_ofx_core PRIVATE -Wall -Wextra -fvisibility=hidden)

add_library(${FX_BUNDLE_NAME} MODULE
  src/fx_plugin.cpp
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/marker.cpp"
)
target_include_directories(${FX_BUNDLE_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/Support/Library"
)
target_link_libraries(${FX_BUNDLE_NAME} PRIVATE
  ofx_support
  ltxfx_ofx_core
  "-framework Metal"
  "-framework Foundation"
  pthread
)
target_compile_definitions(${FX_BUNDLE_NAME} PRIVATE
  LTXAG_DEV_BUILD=$<BOOL:${LTXAG_DEV_BUILD}>
  LTXFX_VERSION="${LTXFX_VERSION}"
  LTXFX_VERSION_MAJOR=${LTXFX_VERSION_MAJOR}
  LTXFX_VERSION_MINOR=${LTXFX_VERSION_MINOR}
)
target_compile_options(${FX_BUNDLE_NAME} PRIVATE
  -Wall -Wextra -Wno-deprecated-declarations -Wno-deprecated -fvisibility=hidden
)
target_link_options(${FX_BUNDLE_NAME} PRIVATE
  -Wl,-exported_symbols_list,${OFX_DIR}/Support/include/osxSymbols
)
set_target_properties(${FX_BUNDLE_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".ofx"
  LIBRARY_OUTPUT_DIRECTORY "${FX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
)

file(WRITE "${FX_BUNDLE_DIR}/Contents/Info.plist"
"<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>CFBundleExecutable</key><string>${FX_BUNDLE_NAME}.ofx</string>
  <key>CFBundleIdentifier</key><string>com.creativevideotips.ltx.fx</string>
  <key>CFBundleName</key><string>LTX-FX</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleVersion</key><string>${LTXFX_VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${LTXFX_VERSION}</string>
</dict>
</plist>
")

set(_FX_PROGRESS_BIN "${FX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/ltxfx_progress")
set(_FX_SWIFT_TARGET "arm64-apple-macosx${CMAKE_OSX_DEPLOYMENT_TARGET}")
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(_FX_SWIFT_TARGET "arm64-apple-macosx15.0")
endif()
add_custom_command(
  OUTPUT "${_FX_PROGRESS_BIN}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${FX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  COMMAND /usr/bin/xcrun swiftc -O -target "${_FX_SWIFT_TARGET}"
          -o "${_FX_PROGRESS_BIN}"
          "${CMAKE_SOURCE_DIR}/fx_worker/ltxfx_worker/mac_progress.swift"
  DEPENDS "${CMAKE_SOURCE_DIR}/fx_worker/ltxfx_worker/mac_progress.swift"
  COMMENT "Building LTX-FX native progress bar helper (${_FX_SWIFT_TARGET})"
)

add_custom_target(fx_bundle_resources ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${FX_BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${FX_BUNDLE_DIR}/Contents/Resources/worker"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/fx_worker/ltxfx_worker"
          "${FX_BUNDLE_DIR}/Contents/Resources/worker/ltxfx_worker"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_job.py"
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_prompt.py"
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_enhance_cli.py"
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_encode_cli.py"
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_capture_fusion.py"
          "${CMAKE_SOURCE_DIR}/fx_worker/fx_dummy_worker.py"
          "${FX_BUNDLE_DIR}/Contents/Resources/worker/"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/ofx/resources/com.creativevideotips.ltx.alphagen.png"
          "${FX_BUNDLE_DIR}/Contents/Resources/com.creativevideotips.ltx.fx.png"
  DEPENDS ${FX_BUNDLE_NAME} "${_FX_PROGRESS_BIN}"
)

# C++14 OFX Unit Tests
add_executable(fx_test_cache_composite tests/test_fx_cache_composite.cpp)
target_link_libraries(fx_test_cache_composite PRIVATE ltxfx_ofx_core)
add_test(NAME fx_ofx_cache_composite COMMAND fx_test_cache_composite)

add_executable(fx_test_load_bundle tests/test_fx_load_bundle.cpp)
target_include_directories(fx_test_load_bundle PRIVATE "${OFX_DIR}/include")
target_link_libraries(fx_test_load_bundle PRIVATE dl)
add_dependencies(fx_test_load_bundle ${FX_BUNDLE_NAME} fx_bundle_resources)
add_test(NAME fx_ofx_load_bundle
  COMMAND fx_test_load_bundle "${FX_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${FX_BUNDLE_NAME}.ofx")

add_test(NAME fx_worker_python
  COMMAND ${WORKER_TEST_PYTHON} -B -m unittest discover -s ${CMAKE_SOURCE_DIR}/fx_worker/tests)
