# Building

## Requirements

- C++20 compiler (MSVC 2022, GCC 12+, Clang 15+)
- CMake 3.24+
- Devices: WASAPI (`avrt`) on Windows and CoreAudio (`AudioToolbox`, `CoreAudio`) on macOS are always
  enabled. Linux needs `libpipewire-0.3` (pkg-config); built without it there is no sound.

Everything else is a dependency declared in `CMakeLists.txt` and resolved by
`cmake/bro_deps.cmake`: an existing target in the build, else a working tree beside the
top-level project at `../<name>`, else the head of its main branch (libremidi: a pinned commit), fetched at configure (override any
with `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`). There are no submodules.

- [`bromath`](https://github.com/wlejon/bromath), header-only math
- [bronze](https://github.com/wlejon/bronze) and, through it, [brass](https://github.com/wlejon/brass),
  for the JavaScript binding (`broaudio_api`) and for core `broaudio` JIT compilation (fused bus FX chains, per-voice spatial chains, `SynthGraph` layers, and verified JS/brokernel DSP kernels). They compile inside the build tree, with the same compiler and CRT.
- libremidi, for MIDI input (`BROAUDIO_MIDI`)
- [`brokernel`](https://github.com/wlejon/brokernel), optional (`BROAUDIO_WITH_BROKERNEL=ON`), for `std::dsp` block and scalar kernels (`KernelDsp` and `compileVerifiedBrokernelDsp`)

## Standalone

```bash
cmake -B build
cmake --build build
```

## As a subdirectory

```cmake
add_subdirectory(broaudio)
target_link_libraries(your_app PRIVATE broaudio)
```

If the consumer provides `bromath::bromath` or `bronze`/`brass` targets before `add_subdirectory`, those targets are reused. Otherwise `broaudio` resolves them automatically via `bro_dependency`. Pins declared first by the top-level project win over `broaudio`'s own.

## Options

| Option | Default | Description |
|---|---|---|
| `BROAUDIO_MIDI` | `ON` | MIDI input via libremidi (pinned, fetched at configure). Defines `BROAUDIO_HAS_MIDI`. |
| `BROAUDIO_WITH_OPUS` | `ON` | Ogg Opus decoding (file, memory and disk streaming) through broaudio's own Ogg demuxer over libopus: the consumer's `Opus::opus` target, else `find_package(Opus CONFIG)` (vcpkg `opus`). Defines `BROAUDIO_HAS_OPUS`; auto-off without libopus. |
| (none) | | M4A/AAC: Media Foundation (`mfplat`, `mfuuid`) on Windows and AudioToolbox on macOS are always linked and define `BROAUDIO_HAS_AAC=1`; elsewhere it is 0 and M4A fails with a clear error. |
| `BROAUDIO_PIPEWIRE` | `ON` | Devices on Linux, when `libpipewire-0.3` is found. Defines `BROAUDIO_HAS_PIPEWIRE` (private). |
| `BROAUDIO_WITH_BROKERNEL` | `OFF` | Enable `brokernel` (`std::dsp`) DSP kernel support via `KernelDsp` and `compileVerifiedBrokernelDsp`. Defines `BROAUDIO_HAS_BROKERNEL=1`. |
| `BROAUDIO_COVERAGE` | `OFF` | Instrument `broaudio` for gcov coverage (`--coverage -fprofile-update=atomic -O0 -g -UNDEBUG`, GCC/Clang top-level builds only). |
| `BROAUDIO_TOOLS` | `ON` | Build the `broaudio_reference_bank` CLI tool (standalone builds only). |
| `BROAUDIO_TESTS` | `ON` | Build the test suite and `audio_system_probe` (standalone builds only). |

If MIDI or Opus dependencies are missing, the option auto-disables with a status message rather
than failing the configure.

## Tests

Each test is a standalone executable registered with CTest (there is no aggregate target), built on
the header-only harness in `tests/test_harness.h`.

```bash
cmake --build build
ctest --test-dir build
```

Set `BROAUDIO_BACKEND=null` to run without an audio device (this is what CI does). It accepts `auto`,
`pipewire`, `wasapi`, `coreaudio` or `null` (`dummy`/`none`).

`audio_system_probe` (built with the tests, not registered with CTest) opens real devices. Without
options it lists them; `--mic`, `--monitor GAIN` and `--round-trip` measure and play.
