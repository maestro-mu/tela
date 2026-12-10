target_compile_definitions(h3_volta PRIVATE H3_VOLTA_PIPELINE=1)
add_library(h3_volta_pipeline STATIC
  src/engine/options.cpp
  src/engine/banner.cpp
  src/engine/media.cpp
  src/engine/inpaint.cpp
  src/plan/options.cpp
  src/models/common/fit.cpp
  src/models/h3/options.cpp
  src/models/h3/tokenizer_path.cpp
  src/models/h3/geometry.cpp
  src/models/h3/pack.cpp
  src/models/h3/layout.cpp
  src/models/h3/request.cpp
  src/models/h3/refmod.cpp
  src/models/h3/codecopsd.cpp
  src/models/h3/pipeline_dense.cpp
)
target_include_directories(h3_volta_pipeline SYSTEM PRIVATE third_party)
target_compile_definitions(h3_volta_pipeline PRIVATE H3_STATIC H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
target_link_libraries(h3_volta_pipeline PUBLIC h3_volta_text h3_volta_codecs h3_volta_dit)
h3_apply_warnings(h3_volta_pipeline)

foreach(_target h3_engine h3)
  if(_target STREQUAL "h3")
    add_library(${_target} SHARED src/engine/engine.cpp src/engine/registry_dense.cpp src/engine/c_api.cpp)
    target_compile_definitions(${_target} PRIVATE H3_BUILDING_SHARED)
    set_target_properties(${_target} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    if(UNIX AND NOT APPLE)
      file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/h3.map" "{\n  global: h3_*;\n  local: *;\n};\n")
      target_link_options(${_target} PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/h3.map" "-Wl,--no-undefined")
    endif()
  else()
    add_library(${_target} STATIC src/engine/engine.cpp src/engine/registry_dense.cpp src/engine/c_api.cpp)
    target_compile_definitions(${_target} PUBLIC H3_STATIC)
  endif()
  target_link_libraries(${_target} PRIVATE h3_volta_pipeline)
  target_include_directories(${_target} PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  h3_apply_warnings(${_target})
endforeach()

add_executable(h3-cli
  apps/tela/main.cpp
  apps/tela/render_spec.cpp
  apps/tela/render.cpp
  apps/tela/quantize.cpp
  apps/tela/refmod.cpp
  apps/tela/serve/jobs.cpp
  apps/tela/serve/routes.cpp
  apps/tela/serve/http.cpp
  apps/tela/preview.cpp
)
set_target_properties(h3-cli PROPERTIES OUTPUT_NAME tela)
if(UNIX AND NOT APPLE)
  set_target_properties(h3-cli PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
endif()
target_include_directories(h3-cli PRIVATE apps/tela)
target_include_directories(h3-cli SYSTEM PRIVATE third_party)
target_link_libraries(h3-cli PRIVATE h3_engine httplib::httplib h3_volta_pipeline)
if(MSVC)
  target_sources(h3-cli PRIVATE apps/tela/tela.manifest)
endif()
h3_apply_warnings(h3-cli)
install(TARGETS h3-cli RUNTIME DESTINATION bin)
install(TARGETS h3 RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/h3 DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)
if(UNIX)
  install(CODE "
    file(CREATE_LINK libh3${CMAKE_SHARED_LIBRARY_SUFFIX} \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/libtela${CMAKE_SHARED_LIBRARY_SUFFIX}\" SYMBOLIC)
  ")
elseif(WIN32)
  install(CODE "
    file(COPY_FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/h3.dll\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela.dll\")
  ")
endif()


install(FILES "${PROJECT_SOURCE_DIR}/../LICENSE" "${PROJECT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.txt"
  DESTINATION share/tela/licenses)
install(DIRECTORY "${CMAKE_BINARY_DIR}/notices/" DESTINATION share/tela/licenses)

if(H3_TESTS)
  add_executable(test_volta_pipeline tests/volta/pipeline.cpp)
  target_include_directories(test_volta_pipeline PRIVATE tests)
  target_link_libraries(test_volta_pipeline PRIVATE h3 h3_volta_pipeline)
  h3_apply_warnings(test_volta_pipeline)
endif()
