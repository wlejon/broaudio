# AGENTS.md

## Role & Boundaries

`broaudio` is a C++20 hard-realtime static audio engine library consumed standalone or via `add_subdirectory` (by `bro`, `brosoundml`, etc.). Keep changes general-purpose in the library rather than adding consumer workarounds. `Engine` (`include/broaudio/engine.h`) is the primary entry point.

- `broaudio_api` (`src/api/`) owns the Bronze JavaScript binding (`AudioContext`, `OfflineAudioContext`, `SynthGraph`, `bro.ear`).
- `broaudio_codecs` isolates vendored single-header decoders (`dr_libs`, `stb_vorbis`, `minimp4`) in a separate static target so CodeQL can pre-build them out of the Security tab.
- SDL3 and PipeWire headers are private and confined strictly to `src/device/` (`backend_sdl.cpp`, `backend_pipewire.cpp`, `stream_resampler.cpp`) and `src/log.cpp` — never include them in public headers.

## Build & Test

Linux / macOS (Ninja):
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
SDL_AUDIODRIVER=dummy ctest --test-dir build --output-on-failure
```

Windows (MSVC):
```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
$env:SDL_AUDIODRIVER="dummy"; ctest --test-dir build -C Release --output-on-failure
```

- Set `SDL_AUDIODRIVER=dummy` (or `BROAUDIO_BACKEND=null`) when running tests without an audio device.
- `audio_device_probe` is built with tests (not registered with CTest) for live device diagnostics.
- Tests use the header-only harness in `tests/test_harness.h`; add new tests to `BROAUDIO_TESTS` in `tests/CMakeLists.txt` and prefer `initHeadless()` + `renderBlock()`.

## CMake Targets & Options

**Targets:** `broaudio_codecs`, `broaudio`, `broaudio_api`, `audio_device_probe`, plus per-file test executables (and `broaudio_test_api*` + `_gcstress` when `BRASS_HOST_BACKEND` is enabled).

| Option | Default | Notes |
|---|---|---|
| `BROAUDIO_MIDI` | `ON` | MIDI input via pinned `libremidi` (`BROAUDIO_HAS_MIDI`); auto-disables if unavailable. |
| `BROAUDIO_WITH_OPUS` | `ON` | Ogg Opus decode over `Opus::opus` (`BROAUDIO_HAS_OPUS`); auto-disables if absent. |
| `BROAUDIO_PIPEWIRE` | `ON` | Native Linux PipeWire backend via `libpipewire-0.3` (`BROAUDIO_HAS_PIPEWIRE`); degrades to SDL3. |
| `BROAUDIO_WITH_BROKERNEL` | `OFF` | Optional `brokernel` (`std::dsp`) DSP kernels via `KernelDsp` (`BROAUDIO_HAS_BROKERNEL`). |
| `BROAUDIO_COVERAGE` | `OFF` | GCC/Clang `--coverage -O0` instrumentation (top-level builds only). |
| `BROAUDIO_TESTS` | `ON` | Build tests and `audio_device_probe` (top-level builds only). |

## Directory Map

| Path | Contents |
|---|---|
| `include/broaudio/` | Public C++ headers (mirrors `src/`); headers carry per-call threading/clamping contracts |
| `src/device/` | Device abstraction (`device.cpp`, `backend_pipewire.cpp`, `backend_sdl.cpp`, `backend_null.cpp`, `stream_resampler.cpp`) |
| `src/dsp/`, `src/dsp/jit/` | Effects, `PartitionedConvolver`, `ConvolutionReverb`, Brass JIT bus pipelines |
| `src/spatial/` | 3D listener, ISO 9613-1 air absorption, per-voice chain, `voice_jit` Brass kernels |
| `src/synth/` | Oscillators, wavetable, voice allocator, declarative `SynthGraph` + interpreter + Brass JIT |
| `src/ear/` | Offline audio measurement, comparison, spectrogram PNGs, and `ear::fit` (IPOP CMA-ES) |
| `src/io/`, `src/codec/` | File/stream decode, tag readers (incl. Matroska/WebM), `broaudio_codecs` TUs, platform AAC |
| `src/loopback/` | Platform system-audio capture (WASAPI, CoreAudio, PulseAudio, null) |
| `src/api/` | Bronze JS binding (`broaudio_api`) |
| `third_party/` | Vendored `dr_libs`, `stb_vorbis`, `minimp4`, `nlohmann` |
| `tests/` | Standalone test executables + `test_harness.h` + `audio_device_probe.cpp` |

## Load-Bearing Invariants

- **Hard-RT audio thread:** Zero locks, zero heap allocations, zero I/O, zero blocking on the audio callback path. Scratch buffers are pre-allocated.
- **RCU + writer-only mutexes:** `voiceWriteMutex_`, `busWriteMutex_`, `mediaWriteMutex_`, `fileStreamsMutex_`, and `FileStreamRunner` mutexes serialize non-RT writers only. `Engine::update()` must remain tickable from a non-audio thread to run RCU reclamation and async work.
- **Off-thread producers:** `pushStreamSamples` is single-producer; `addMicTap`/`removeMicTap` are single-writer; mic tap and loopback callbacks must be RT-safe.
- **FP parity:** `src/synth/synth_interp.cpp` compiles with `-ffp-contract=off` on non-MSVC so interpreted `SynthGraph` matches Brass JIT output bit-for-bit.
- **Errors & degradation:** Unsupported backends report `isSupported() == false` and fail cleanly. Core APIs return `-1`/`false` (optionally with `std::string* outError`) without exceptions, except `SynthGraphError` (`std::invalid_argument`) thrown on malformed `SynthGraph` definitions.
- **Ecosystem rules:** Keep every source file strictly `< 1,000` lines. Edit sibling repos in `../<name>`, never under `build/_deps/`. Dependencies resolve via `cmake/bro_deps.cmake` (existing target -> `../<name>` -> GitHub `main` for siblings; pinned commits only for third-party SDL3 and `libremidi`).
