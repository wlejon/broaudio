cmake_minimum_required(VERSION 3.24)

set(BROAUDIO_API_SOURCES
    api.cpp
    host_audio_context.cpp
    host_audio_nodes.cpp
    host_audio_sources.cpp
    host_audio_script.cpp
    host_audio_kernels_pan.cpp
    host_audio_filters.cpp
    host_audio_effects.cpp
    host_audio_graph.cpp
    host_audio_render.cpp
    host_audio_kernels.cpp
    host_audio_analyser.cpp
    host_audio_param.cpp
    host_audio_live.cpp
    host_audio_media_element.cpp
    host_audio_media_stream.cpp
    host_audio_spatial.cpp
    host_audio_buffer.cpp
    host_audio_dsp.cpp
    host_audio_offline.cpp
    host_audio_synth.cpp
    host_audio_clips.cpp
    host_audio_playback.cpp
    host_audio_voice_ext.cpp
    host_audio_bus_fx.cpp
    host_audio_synth_ext.cpp
    host_audio_sequence_ext.cpp
    host_audio_presets.cpp
    host_audio_io.cpp
    host_audio_decode.cpp
    host_audio_ear.cpp
    host_audio_ear_fit.cpp
    host_audio_ear_fit_job.cpp
    host_audio_ear_reference.cpp
    host_audio_ear_impact.cpp
    host_audio_ear_hearing.cpp
    host_audio_ear_spatial.cpp
    host_audio_ear_quality.cpp
    host_audio_ear_decompose.cpp
    host_audio_synth_graph.cpp
    host_audio_verified_dsp.cpp
    host_audio_worklet.cpp
    host_audio_worklet_realm.cpp
    host_audio_worklet_thread.cpp
    native_mic.cpp
)

add_library(broaudio_api STATIC
    ${BROAUDIO_API_SOURCES}
)

target_include_directories(broaudio_api PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

target_link_libraries(broaudio_api PUBLIC
    broaudio
    bronze_runtime_shared
)

target_compile_features(broaudio_api PUBLIC cxx_std_20)

# bro.ear.readImpact's default reader: the one in this tree's data/.
set_source_files_properties(host_audio_ear_impact.cpp PROPERTIES COMPILE_DEFINITIONS
    BROAUDIO_IMPACT_READER_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/../../data/impact_reader.bin")

if(MSVC)
    target_compile_options(broaudio_api PRIVATE /MP /permissive- /utf-8)
endif()
