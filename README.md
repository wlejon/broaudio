# broaudio

[![CI](https://github.com/wlejon/broaudio/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/broaudio/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/broaudio/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/broaudio/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A real-time audio engine library in C++20 with a lock-free, audio-thread-safe design. It covers
synthesis (oscillators, wavetables, declarative `SynthGraph` voices, and physical modal/FEM impact
reference synthesis), sample playback, streaming sources, effects (including partitioned
convolution reverb and SMT-verified custom DSP kernels), physical spatial audio (occlusion,
ISO 9613-1 air absorption, propagation delay), MIDI, audio-file decode/encode and tag reading
(including Matroska/WebM), offline measurement, `ear::fit` parameter search and
`bro.ear.readImpact`, system-audio capture, and a hierarchical mixing bus.

`broaudio` is part of the [bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md): [bro](https://github.com/wlejon/bro) exposes it as `AudioContext` / `OfflineAudioContext`, `SynthGraph`, `bro.mic`, and `bro.ear` via `src/api/` (`broaudio_api`), and [brosoundml](https://github.com/wlejon/brosoundml) builds on it.

It depends on [bromath](https://github.com/wlejon/bromath); the JS binding uses [bronze](https://github.com/wlejon/bronze) and [brass](https://github.com/wlejon/brass), and `brass` also JIT-compiles fused bus effect chains, per-voice spatial chains, `SynthGraph` layers, and verified JS/brokernel DSP kernels to native code.

- **Platforms**: CPU-only; built and tested on Windows (MSVC), Linux (GCC/Clang), and macOS (arm64).
- **Device I/O (`include/broaudio/device.h`)**: native PipeWire on Linux, WASAPI on Windows, and CoreAudio on macOS, with SDL3 as fallback across all platforms and a null backend for tests. Backend headers (PipeWire, WASAPI, CoreAudio, SDL3) are private and absent from public headers.
- **System-audio capture**: WASAPI loopback on Windows, CoreAudio process taps on macOS 14.2+, and PulseAudio monitor source on Linux (covering `pipewire-pulse`; no per-app capture on Linux).

## Documentation

| Document | Contents |
|---|---|
| [Features](docs/features.md) | Full capability list by subsystem |
| [Architecture](docs/architecture.md) | Signal flow, threading model, producer paths |
| [Building](docs/building.md) | Requirements, CMake options, tests, coverage |

`Engine` (`include/broaudio/engine.h`) is the primary entry point. Per-call contracts, including
threading rules and clamping, are documented in the headers.

## Quick start

```cpp
#include <broaudio/engine.h>

broaudio::Engine engine;
engine.init();

// Create a voice and play a 440 Hz sine
int voice = engine.createVoice();
engine.setWaveform(voice, broaudio::Waveform::Sine);
engine.setFrequency(voice, 440.0f);
engine.setGain(voice, 0.5f);
engine.startVoice(voice, engine.currentTime());

// Play a sample clip
int clip = engine.createClip(samples, numSamples);
int inst = engine.playClip(clip, 0.8f, /*loop=*/true);

// Route a voice through a reverb bus
int reverbBus = engine.createBus();
engine.setBusReverbEnabled(reverbBus, true);
engine.setBusReverbMix(reverbBus, 0.4f);
engine.setVoiceSend(voice, reverbBus, 0.5f);

// Stream a large file from disk instead of decoding it into RAM
std::string err;
int music = engine.createStreamFromFile("song.flac", &err);
if (music >= 0) engine.setPlaybackGain(music, 0.6f);
```

Call `engine.update()` from your frame loop to run non-realtime maintenance: reaping finished
voices, servicing async work, and reclaiming retired RCU snapshots.

## Build

```bash
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure   # set BROAUDIO_BACKEND=null or SDL_AUDIODRIVER=dummy when headless
```

Requires a C++20 compiler and CMake 3.24+ (no git submodules). Sibling dependencies (`bromath`, `bronze`/`brass` for JIT and `broaudio_api`, and optional `brokernel`) resolve from existing targets, sibling checkouts at `../<name>`, or are fetched at configure time via `cmake/bro_deps.cmake`; third-party `SDL3` (via `find_package(SDL3)` or pinned source) and `libremidi` (pinned commit) are resolved automatically.

To consume `broaudio` from another CMake project:

```cmake
add_subdirectory(broaudio)
target_link_libraries(your_app PRIVATE broaudio)
```

See [docs/building.md](docs/building.md) for options, optional dependencies, and coverage.

## Repository layout

| Path | Contents |
|---|---|
| `include/broaudio/` | Public headers, mirroring `src/` |
| `src/` | Implementation |
| `src/api/` | The bronze JavaScript binding (`broaudio_api`) |
| `tools/` | `broaudio_reference_bank` CLI tool (gated by `BROAUDIO_TOOLS`) |
| `data/` | `impact_reader.bin` default weights for `bro.ear.readImpact` |
| `tests/` | One executable per test, registered with CTest (including `audio_device_probe` and `_gcstress` API runs) |
| `third_party/` | Vendored dr_libs, stb_vorbis, minimp4 (CC0), nlohmann |
| `cmake/bro_deps.cmake` | The ecosystem's dependency helper (`bro_dependency`) |
| `scripts/` | `coverage.ps1`, the Windows coverage report |
| `docs/` | Feature list, architecture, build guide |

## License

[MIT](LICENSE)
