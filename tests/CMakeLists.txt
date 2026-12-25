enable_testing()

if(BROAUDIO_COVERAGE OR CMAKE_CXX_FLAGS MATCHES "--coverage" OR CMAKE_C_FLAGS MATCHES "--coverage")
    add_compile_definitions(BROAUDIO_COVERAGE_BUILD=1)
endif()

# Each test is a separate executable that links against broaudio.
# The test harness is header-only (test_harness.h).

set(BROAUDIO_TESTS
    test_oscillator
    test_biquad
    test_fft
    test_spatial
    test_spatial_hrtf
    test_modulation
    test_wavetable
    test_compressor
    test_limiter
    test_delay
    test_reverb
    test_convolution_reverb
    test_chorus
    test_distortion
    test_ring_buffer
    test_rt_protocol_formal
    test_voice_allocator
    test_effect_order
    test_unison
    test_automation
    test_sequence
    test_bus_eq
    test_bus_metering
    test_sidechain
    test_scheduled_events
    test_signal_chain
    test_smoothing
    test_resampler
    test_clock_bridge
    test_audio_file
    test_vorbis
    test_file_stream
    test_audio_tags
    test_audio_tags_matroska
    test_m4a
    test_aac_encoder
    test_serialization
    test_atomic_shared_ptr
    test_clip_playback
    test_engine_spatial
    test_engine_routing
    test_output_stage
    test_engine_presets
    test_engine_offline
    test_mic_tap
    test_audio_device
    test_audio_system
    test_voice_processor
    test_voice_capture
    test_voice_noise
    test_voice_playout
    test_midi_input
    test_ear
    test_ear_fit
    test_ear_transcript
    test_reference_impact
    test_reference_box
    test_reference_bank
    test_reference_chain
    test_reference_reader
    test_ear_cues
    test_ear_check
    test_ear_loudness
    test_ear_spatial
    test_air_absorption
    test_propagation_delay
    test_param_ramps
    test_partitioned_convolver
    test_spatial_chain_cost
    test_playout_clock
    test_voice_jit
    test_voice_jit_cost
    test_synth_graph
    test_synth_excite
    test_synth_batch_jit
    test_synth_impulses
    test_synth_loop
    test_synth_engine
    test_synth_graph_cost
    test_synth_verify
    test_synth_diff
    test_verified_dsp_kernel
)

foreach(test ${BROAUDIO_TESTS})
    add_executable(${test} ${test}.cpp)
    target_link_libraries(${test} PRIVATE broaudio)
    target_include_directories(${test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # Binary fixtures a test cannot build as bytes (an encoder's M4A).
    target_compile_definitions(${test} PRIVATE BROAUDIO_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
    add_test(NAME ${test} COMMAND ${test})
endforeach()
# The box reference's tests reach its internal radiation and panel solver.
target_include_directories(test_reference_box PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(test_verified_dsp_kernel PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Its driver is scripted, through the private interface.
target_include_directories(test_audio_system PRIVATE ${PROJECT_SOURCE_DIR}/src)
# The transform and the reference line behind the voice processor.
target_include_directories(test_voice_processor PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_executable(audio_system_probe audio_system_probe.cpp)
target_link_libraries(audio_system_probe PRIVATE broaudio)

# JIT audio bus pipeline test (requires Brass JIT backend)
if(BROAUDIO_HAS_JIT)
    add_executable(test_jit_pipeline test_jit_pipeline.cpp)
    target_link_libraries(test_jit_pipeline PRIVATE broaudio)
    target_include_directories(test_jit_pipeline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME test_jit_pipeline COMMAND test_jit_pipeline)

    add_executable(test_dsp_mir_gpu test_dsp_mir_gpu.cpp)
    target_link_libraries(test_dsp_mir_gpu PRIVATE broaudio)
    target_include_directories(test_dsp_mir_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_dsp_mir_gpu COMMAND test_dsp_mir_gpu)
endif()

if(BROAUDIO_HAS_BROKERNEL)
    add_executable(test_kernel_dsp test_kernel_dsp.cpp)
    target_link_libraries(test_kernel_dsp PRIVATE broaudio)
    target_include_directories(test_kernel_dsp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME test_kernel_dsp COMMAND test_kernel_dsp)
endif()

# Bronze JavaScript binding (broaudio_api): Web Audio mount points, an
# AudioContext node graph, createBus, TypeErrors on bad arguments. Never
# resumes the context or starts playback.
if(TARGET broaudio_api)
    add_executable(broaudio_test_api test_audio_api.cpp)
    target_link_libraries(broaudio_test_api PRIVATE broaudio_api bronze_runtime_shared)
    # bronze's shared runtime is built into BRONZE_SHARED_RUNTIME_DIR, not
    # beside this executable, and the PE loader only looks beside the .exe
    # (0xc0000135 + a modal "dll was not found" otherwise). Stage it next to
    # the test as a post-build step and put both dirs on ctest's PATH.
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api>
        )
    endif()
    # It runs JavaScript, which brass compiles to machine code for the target;
    # on one brass has no code generator for (BRASS_HOST_BACKEND, decided in
    # brass's CMakeLists; x86_64 and AArch64 have one) that code cannot run. The
    # executable still builds there, which is the check that the embed links;
    # the test is not registered rather than registered to bus-error.
    if(NOT BRASS_HOST_BACKEND)
        message(STATUS "broaudio: broaudio_test_api not registered (brass has no code generator for this target)")
    else()
        add_test(NAME broaudio_test_api COMMAND broaudio_test_api)
        if(WIN32)
            set_tests_properties(broaudio_test_api PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broaudio_test_api>;$ENV{PATH}")
        endif()
    endif()

    # AudioContext argument/result contracts and node-level behaviour: its own
    # headless engine, renderBlock-driven, files through a scratch resolver.
    add_executable(broaudio_test_api_drift test_audio_api_drift.cpp)
    target_link_libraries(broaudio_test_api_drift PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_drift POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_drift>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_drift>
        )
    endif()
    if(BRASS_HOST_BACKEND)
        add_test(NAME broaudio_test_api_drift COMMAND broaudio_test_api_drift)
        if(WIN32)
            set_tests_properties(broaudio_test_api_drift PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broaudio_test_api_drift>;$ENV{PATH}")
        endif()
    endif()

    # The file loaders and savers under the host's access gate (api.h,
    # "Access"): its own headless engine, a fake gate refusing a directory.
    add_executable(broaudio_test_api_gate test_audio_api_gate.cpp)
    target_link_libraries(broaudio_test_api_gate PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_gate POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_gate>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_gate>
        )
    endif()
    if(BRASS_HOST_BACKEND)
        add_test(NAME broaudio_test_api_gate COMMAND broaudio_test_api_gate)
        if(WIN32)
            set_tests_properties(broaudio_test_api_gate PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broaudio_test_api_gate>;$ENV{PATH}")
        endif()
    endif()

    # ctx.destination is a real AudioDestinationNode over AudioNode.prototype.
    add_executable(broaudio_test_destination test_audio_destination.cpp)
    target_link_libraries(broaudio_test_destination PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_destination POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_destination>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_destination>
        )
    endif()
    if(BRASS_HOST_BACKEND)
        add_test(NAME broaudio_test_destination COMMAND broaudio_test_destination)
        if(WIN32)
            set_tests_properties(broaudio_test_destination PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broaudio_test_destination>;$ENV{PATH}")
        endif()
    endif()

    # The binding against embed.h's GC contract: paths that hold a Value
    # across an allocating call, plus the fixes that came with that audit.
    add_executable(broaudio_test_api_gc test_audio_api_gc.cpp)
    target_link_libraries(broaudio_test_api_gc PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_gc POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_gc>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_gc>
        )
    endif()

    # Live params: value sets and automation reaching playing sources, the
    # biquad's detune, buffer-source loop points / duration / onended, and
    # isClipPlaying.
    add_executable(broaudio_test_api_live test_audio_api_live.cpp)
    target_link_libraries(broaudio_test_api_live PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_live POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_live>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_live>
        )
    endif()

    # The binding against its documented contract: units crossing into the
    # engine, what creating a node does to the sound, argument validation.
    add_executable(broaudio_test_api_contract test_audio_api_contract.cpp)
    target_link_libraries(broaudio_test_api_contract PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_contract POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_contract>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_contract>
        )
    endif()

    # OfflineAudioContext: rendered samples against Chromium's, the
    # promise / complete / statechange order, suspend and resume.
    add_executable(broaudio_test_api_offline test_audio_api_offline.cpp)
    target_link_libraries(broaudio_test_api_offline PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_offline POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_offline>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_offline>
        )
    endif()

    # The live graph: the same sound as offline, rewired while it plays, no
    # allocation while it renders.
    add_executable(broaudio_test_api_graph test_audio_api_graph.cpp)
    target_link_libraries(broaudio_test_api_graph PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_graph POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_graph>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_graph>
        )
    endif()

    # What members and constructor options do, and what they refuse.
    add_executable(broaudio_test_api_nodes test_audio_api_nodes.cpp)
    target_link_libraries(broaudio_test_api_nodes PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_nodes POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_nodes>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_nodes>
        )
    endif()

    # AudioWorkletNodes in a graph, live and offline, and on a device.
    add_executable(broaudio_test_api_worklet test_audio_api_worklet.cpp)
    target_link_libraries(broaudio_test_api_worklet PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_worklet POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_worklet>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_worklet>
        )
    endif()

    # Synthesis graphs: SynthGraph construction and validation errors,
    # render() determinism, bro.ear on a render, playSynth / releaseSynth.
    add_executable(broaudio_test_api_synth test_audio_api_synth.cpp)
    target_link_libraries(broaudio_test_api_synth PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_synth POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_synth>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_synth>
        )
    endif()

    # bro.ear.fit: parameter recovery, measurement targets, determinism, a
    # JS scorer and a CLAP-shaped model, onProgress, the async form.
    add_executable(broaudio_test_api_ear_fit test_audio_api_ear_fit.cpp)
    target_link_libraries(broaudio_test_api_ear_fit PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_ear_fit POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_ear_fit>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_ear_fit>
        )
    endif()

    # bro.ear.readImpact with the reader in data/.
    add_executable(broaudio_test_api_ear_impact test_audio_api_ear_impact.cpp)
    target_link_libraries(broaudio_test_api_ear_impact PRIVATE broaudio_api bronze_runtime_shared)
    if(WIN32)
        add_custom_command(TARGET broaudio_test_api_ear_impact POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_ear_impact>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broaudio_test_api_ear_impact>
        )
    endif()

    if(BRASS_HOST_BACKEND)
        foreach(plain_test broaudio_test_api_gc broaudio_test_api_live broaudio_test_api_contract
                           broaudio_test_api_synth broaudio_test_api_ear_fit broaudio_test_api_ear_impact
                           broaudio_test_api_offline broaudio_test_api_graph broaudio_test_api_nodes
                         broaudio_test_api_worklet)
            add_test(NAME ${plain_test} COMMAND ${plain_test})
            if(WIN32)
                set_tests_properties(${plain_test} PROPERTIES
                    ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:${plain_test}>;$ENV{PATH}")
            endif()
        endforeach()

        # Every binding test again under bronze's GC stress oracle: a
        # collection on every allocation, from-space poisoned afterwards, so a
        # Value held across an allocating embed call crashes or reads garbage
        # here instead of passing by luck.
        foreach(api_test broaudio_test_api broaudio_test_api_drift
                         broaudio_test_destination broaudio_test_api_gc
                         broaudio_test_api_live broaudio_test_api_contract
                         broaudio_test_api_synth broaudio_test_api_ear_fit broaudio_test_api_ear_impact
                         broaudio_test_api_offline broaudio_test_api_graph broaudio_test_api_nodes
                         broaudio_test_api_worklet)
            add_test(NAME ${api_test}_gcstress COMMAND ${api_test})
            if(WIN32)
                set_tests_properties(${api_test}_gcstress PROPERTIES
                    ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1;PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:${api_test}>;$ENV{PATH}")
            else()
                set_tests_properties(${api_test}_gcstress PROPERTIES
                    ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1")
            endif()
        endforeach()
        # On a device, in real time: a worklet thread that is kept waiting leaves a gap.
        set_tests_properties(broaudio_test_api_worklet broaudio_test_api_worklet_gcstress PROPERTIES RUN_SERIAL TRUE)
    endif()
endif()
