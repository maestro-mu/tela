add_library(h3_volta STATIC
  src/gpu/profile.cpp
  src/gpu/capability.cpp
  src/kernels/linear/blas.cpp
  src/kernels/linear/compat/a16.cu
  src/kernels/norm/f32.cu
  src/kernels/norm/norm.cu
  src/kernels/common/l2.cu
  src/models/common/vram.cpp
  src/models/common/checkpoint.cpp
)
target_compile_definitions(h3_volta PRIVATE H3_VOLTA_FOUNDATION=1)
target_link_libraries(h3_volta PUBLIC h3_core CUDA::cublasLt)
if(NOT MSVC)
  target_compile_options(h3_volta PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
endif()
add_library(h3_volta_nn STATIC
  src/nn/bounds.cpp
  src/nn/norm_layer.cpp
  src/nn/f32/linear.cpp
  src/nn/f32/norm.cpp
  src/nn/f32/mlp.cpp
)
target_link_libraries(h3_volta_nn PUBLIC h3_volta)
h3_apply_warnings(h3_volta_nn)
set(H3_VOLTA_FMHA_ROOT "" CACHE PATH "Pinned 1Cat H3 kernel checkout (optional full D128 leaf)")
set(H3_VOLTA_CUTLASS_ROOT "" CACHE PATH "Pinned CUTLASS v4.4.2 checkout for Volta FMHA")
if(NOT H3_VOLTA_FMHA_ROOT OR NOT H3_VOLTA_CUTLASS_ROOT)
  message(FATAL_ERROR "SM70 native T2VA requires both pinned H3_VOLTA_FMHA_ROOT and H3_VOLTA_CUTLASS_ROOT; see docs/SM70.md")
endif()
if(H3_VOLTA_FMHA_ROOT OR H3_VOLTA_CUTLASS_ROOT)
  include(cmake/VoltaDense.cmake)
  target_compile_definitions(h3_volta PRIVATE H3_VOLTA_DIT=1)
  add_library(h3_volta_dit STATIC
    src/models/common/graph.cpp
    src/models/h3/dense.cpp
    src/models/h3/trajectory.cpp
    src/models/h3/checkpoint.cpp
    src/models/h3/kernels/dit_embed.cu
    src/models/common/sampler.cu
  )
  target_link_libraries(h3_volta_dit PUBLIC h3_volta_nn)
  add_library(h3_volta_text STATIC
    src/models/qwen3vl/qwen3vl_config.cpp
    src/models/qwen3vl/f32.cpp
    src/models/qwen3vl/qwen3vl_tokens.cpp
    src/models/common/tokenizer.cpp
    src/models/common/tokenizer_load.cpp
    src/models/h3/prompt_format.cpp
  )
  target_link_libraries(h3_volta_text PUBLIC h3_volta_nn)
  target_include_directories(h3_volta_text SYSTEM PRIVATE third_party)
  h3_apply_warnings(h3_volta_text)
  add_executable(tela-volta-text apps/volta/text.cpp)
  target_link_libraries(tela-volta-text PRIVATE h3_volta_text)
  h3_apply_warnings(tela-volta-text)
  h3_apply_warnings(h3_volta_dit)
endif()
h3_apply_warnings(h3_volta)
if(TARGET h3_volta_dit)
  add_executable(tela-volta-trajectory apps/volta/trajectory.cpp)
  target_link_libraries(tela-volta-trajectory PRIVATE h3_volta_dit)
  target_include_directories(tela-volta-trajectory SYSTEM PRIVATE third_party)
  h3_apply_warnings(tela-volta-trajectory)
endif()
add_library(h3_volta_codecs STATIC
  src/kernels/conv/conv1d.cpp
  src/kernels/conv/conv1d.cu
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
target_link_libraries(h3_volta_codecs PUBLIC h3_volta_nn)
h3_apply_warnings(h3_volta_codecs)
if(TARGET h3_volta_dit)
  target_sources(h3_volta_codecs PRIVATE
    src/models/h3/kernels/video_vae_patch.cu
    src/models/h3/video_vae_blend.cpp
    src/models/h3/video_vae_fp16.cpp
    src/models/common/tile.cpp
  )
  add_executable(tela-volta-codecs apps/volta/codecs.cpp)
  target_link_libraries(tela-volta-codecs PRIVATE h3_volta_codecs)
  h3_apply_warnings(tela-volta-codecs)
endif()
if(H3_TESTS)
  enable_testing()
  foreach(_test contract a16)
    add_executable(test_volta_${_test} tests/volta/${_test}.cpp)
    target_include_directories(test_volta_${_test} PRIVATE tests)
    target_include_directories(test_volta_${_test} SYSTEM PRIVATE third_party)
    target_link_libraries(test_volta_${_test} PRIVATE h3_volta)
    h3_apply_warnings(test_volta_${_test})
    add_test(NAME volta_${_test} COMMAND test_volta_${_test})
  endforeach()
  set_tests_properties(volta_contract PROPERTIES LABELS cpu)
  set_tests_properties(volta_a16 PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
  if(H3_VOLTA_FMHA_ROOT)
    add_executable(test_volta_text tests/volta/text.cpp)
    target_include_directories(test_volta_text PRIVATE tests)
    target_link_libraries(test_volta_text PRIVATE h3_volta_text)
    h3_apply_warnings(test_volta_text)
    add_test(NAME volta_text COMMAND test_volta_text)
    set_tests_properties(volta_text PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_video_ops tests/volta/video_ops.cpp)
    target_include_directories(test_volta_video_ops PRIVATE tests)
    target_link_libraries(test_volta_video_ops PRIVATE h3_volta_codecs)
    h3_apply_warnings(test_volta_video_ops)
    add_test(NAME volta_video_ops COMMAND test_volta_video_ops)
    set_tests_properties(volta_video_ops PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_video_plan tests/volta/video_plan.cpp)
    target_include_directories(test_volta_video_plan PRIVATE tests)
    target_link_libraries(test_volta_video_plan PRIVATE h3_volta_codecs)
    h3_apply_warnings(test_volta_video_plan)
    add_test(NAME volta_video_plan COMMAND test_volta_video_plan)
    set_tests_properties(volta_video_plan PROPERTIES LABELS cpu)
    add_executable(test_volta_component tests/volta/component.cpp)
    target_include_directories(test_volta_component PRIVATE tests)
    target_link_libraries(test_volta_component PRIVATE h3_volta)
    h3_apply_warnings(test_volta_component)
    add_test(NAME volta_component COMMAND test_volta_component)
    set_tests_properties(volta_component PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_trajectory_repeat tests/volta/trajectory_repeat.cpp)
    target_include_directories(test_volta_trajectory_repeat PRIVATE tests)
    target_link_libraries(test_volta_trajectory_repeat PRIVATE h3_volta_dit)
    h3_apply_warnings(test_volta_trajectory_repeat)
    add_executable(test_volta_trajectory_api tests/volta/trajectory_api.cpp)
    target_include_directories(test_volta_trajectory_api PRIVATE tests)
    target_link_libraries(test_volta_trajectory_api PRIVATE h3_volta_dit)
    h3_apply_warnings(test_volta_trajectory_api)
    add_executable(test_volta_trajectory tests/volta/trajectory.cpp)
    target_include_directories(test_volta_trajectory PRIVATE tests)
    target_link_libraries(test_volta_trajectory PRIVATE h3_volta_dit)
    h3_apply_warnings(test_volta_trajectory)
    add_test(NAME volta_trajectory COMMAND test_volta_trajectory)
    set_tests_properties(volta_trajectory PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
    add_executable(test_volta_integration tests/volta/integration.cpp)
    target_include_directories(test_volta_integration PRIVATE tests)
    target_link_libraries(test_volta_integration PRIVATE h3_volta_dit)
    h3_apply_warnings(test_volta_integration)
    add_test(NAME volta_integration COMMAND test_volta_integration)
    set_tests_properties(volta_integration PROPERTIES LABELS "l0;volta" RESOURCE_LOCK gpu)
  endif()
endif()
if(TARGET h3_volta_dit)
  include(cmake/VoltaPipeline.cmake)
endif()
message(STATUS "Volta: native Dense pipeline with FP32 text/DiT and native video/audio codecs")
