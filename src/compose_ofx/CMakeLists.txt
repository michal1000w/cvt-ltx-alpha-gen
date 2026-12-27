# Independent DaVinci Resolve / Fusion Studio OpenFX 1.4 Plugin Bundle: LTX-Compose
# Strictly C++14 + macOS 15.0 deployment target (isolated from C++20 ltxcompose_engine and all earlier bundles).

set(COMPOSE_BUNDLE_NAME LTXCompose)
if(NOT COMPOSE_BUNDLE_DIR)
  set(COMPOSE_BUNDLE_DIR "${CMAKE_BINARY_DIR}/${COMPOSE_BUNDLE_NAME}.ofx.bundle")
endif()

set(LTXCOMPOSE_VERSION "1.1.0")
string(REPLACE "." ";" _cmp_ver_parts "${LTXCOMPOSE_VERSION}")
list(GET _cmp_ver_parts 0 LTXCOMPOSE_VERSION_MAJOR)
list(GET _cmp_ver_parts 1 LTXCOMPOSE_VERSION_MINOR)

add_library(ltxcompose_ofx_core STATIC
  src/compose_user_config.cpp
  src/compose_cache.cpp
  src/compose_transport.cpp
  src/compose_harmonizer.cpp
)
target_include_directories(ltxcompose_ofx_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(ltxcompose_ofx_core PRIVATE -Wall -Wextra -fvisibility=hidden)

add_library(${COMPOSE_BUNDLE_NAME} MODULE
  src/compose_plugin.cpp
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/platform_macos_metal.mm"
  "${CMAKE_SOURCE_DIR}/ofx/src/process.cpp"
  "${CMAKE_SOURCE_DIR}/ofx/src/marker.cpp"
)
target_include_directories(${COMPOSE_BUNDLE_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/ofx/src"
  "${OFX_DIR}/Support/Library"
)
target_link_libraries(${COMPOSE_BUNDLE_NAME} PRIVATE
  ofx_support
  ltxcompose_ofx_core
  "-framework Metal"
  "-framework Foundation"
  pthread
)
target_compile_definitions(${COMPOSE_BUNDLE_NAME} PRIVATE
  LTXAG_DEV_BUILD=$<BOOL:${LTXAG_DEV_BUILD}>
  LTXCOMPOSE_VERSION="${LTXCOMPOSE_VERSION}"
  LTXCOMPOSE_VERSION_MAJOR=${LTXCOMPOSE_VERSION_MAJOR}
  LTXCOMPOSE_VERSION_MINOR=${LTXCOMPOSE_VERSION_MINOR}
)
target_compile_options(${COMPOSE_BUNDLE_NAME} PRIVATE
  -Wall -Wextra -Wno-deprecated-declarations -Wno-deprecated -fvisibility=hidden
)
target_link_options(${COMPOSE_BUNDLE_NAME} PRIVATE
  -Wl,-exported_symbols_list,${OFX_DIR}/Support/include/osxSymbols
)
set_target_properties(${COMPOSE_BUNDLE_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".ofx"
  LIBRARY_OUTPUT_DIRECTORY "${COMPOSE_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
)

file(WRITE "${COMPOSE_BUNDLE_DIR}/Contents/Info.plist"
"<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>CFBundleExecutable</key><string>${COMPOSE_BUNDLE_NAME}.ofx</string>
  <key>CFBundleIdentifier</key><string>com.creativevideotips.ltx.compose</string>
  <key>CFBundleName</key><string>LTX-Compose</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleVersion</key><string>${LTXCOMPOSE_VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${LTXCOMPOSE_VERSION}</string>
</dict>
</plist>
")

set(_CMP_PROGRESS_BIN "${COMPOSE_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/ltxcompose_progress")
set(_CMP_SWIFT_TARGET "arm64-apple-macosx${CMAKE_OSX_DEPLOYMENT_TARGET}")
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(_CMP_SWIFT_TARGET "arm64-apple-macosx15.0")
endif()
add_custom_command(
  OUTPUT "${_CMP_PROGRESS_BIN}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${COMPOSE_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}"
  COMMAND /usr/bin/xcrun swiftc -O -target "${_CMP_SWIFT_TARGET}"
          -o "${_CMP_PROGRESS_BIN}"
          "${CMAKE_SOURCE_DIR}/compose_worker/ltxcompose_worker/mac_progress.swift"
  DEPENDS "${CMAKE_SOURCE_DIR}/compose_worker/ltxcompose_worker/mac_progress.swift"
  COMMENT "Building LTX-Compose native progress bar helper (${_CMP_SWIFT_TARGET})"
)

add_custom_target(compose_bundle_resources ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${COMPOSE_BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${COMPOSE_BUNDLE_DIR}/Contents/Resources/worker"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/compose_worker/ltxcompose_worker"
          "${COMPOSE_BUNDLE_DIR}/Contents/Resources/worker/ltxcompose_worker"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/compose_worker/compose_job.py"
          "${CMAKE_SOURCE_DIR}/compose_worker/compose_prompt.py"
          "${CMAKE_SOURCE_DIR}/compose_worker/compose_enhance_cli.py"
          "${CMAKE_SOURCE_DIR}/compose_worker/compose_encode_cli.py"
          "${CMAKE_SOURCE_DIR}/compose_worker/compose_dummy_worker.py"
          "${COMPOSE_BUNDLE_DIR}/Contents/Resources/worker/"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${CMAKE_SOURCE_DIR}/ofx/resources/com.creativevideotips.ltx.alphagen.png"
          "${COMPOSE_BUNDLE_DIR}/Contents/Resources/com.creativevideotips.ltx.compose.png"
  DEPENDS ${COMPOSE_BUNDLE_NAME} "${_CMP_PROGRESS_BIN}"
)

# C++14 OFX Unit Tests
add_executable(compose_test_cache_composite tests/test_compose_cache_composite.cpp)
target_link_libraries(compose_test_cache_composite PRIVATE ltxcompose_ofx_core)
add_test(NAME compose_ofx_cache_composite COMMAND compose_test_cache_composite)

add_executable(compose_test_load_bundle tests/test_compose_load_bundle.cpp)
target_include_directories(compose_test_load_bundle PRIVATE "${OFX_DIR}/include")
target_link_libraries(compose_test_load_bundle PRIVATE dl)
add_dependencies(compose_test_load_bundle ${COMPOSE_BUNDLE_NAME} compose_bundle_resources)
add_test(NAME compose_ofx_load_bundle
  COMMAND compose_test_load_bundle "${COMPOSE_BUNDLE_DIR}/Contents/${LTXAG_ARCH_DIR}/${COMPOSE_BUNDLE_NAME}.ofx")

add_test(NAME compose_worker_python
  COMMAND ${WORKER_TEST_PYTHON} -B -m unittest discover -s ${CMAKE_SOURCE_DIR}/compose_worker/tests)
