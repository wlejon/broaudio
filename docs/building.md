# Building

## Requirements

- C++20 compiler (MSVC 2022, GCC 12+, Clang 15+)
- CMake 3.24+
- SDL3: a consumer's target, else an installed package (`find_package`), else the pinned SDL,
  built static in the tree. Linked PRIVATE: it is the device backend on Windows and macOS (and
  the Linux fallback) and the streaming resampler, but no public header includes it.
- Linux, optional: `libpipewire-0.3` (pkg-config) for the native PipeWire device backend. Without
  it the build is SDL-only.

Everything else is a dependency declared in `CMakeLists.txt` and resolved by
`cmake/bro_deps.cmake`: an existing target in the build, else a working tree beside the
top-level project at `../<name>`, else the head of its main branch (SDL and libremidi: a pinned commit), fetched at configure (override any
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

If the consumer provides `SDL3::SDL3` or `SDL3::SDL3-static`, `bromath::bromath`, or `bronze`/`brass` targets before `add_subdirectory`, those targets are reused. Otherwise `broaudio` resolves them automatically via `find_package` or `bro_dependency` (fetching SDL3 at its pinned commit if absent). Pins declared first by the top-level project win over `broaudio`'s own.

## Options

| Option | Default | Description |
|---|---|---|
| `BROAUDIO_MIDI` | `ON` | MIDI input via libremidi (pinned, fetched at configure). Defines `BROAUDIO_HAS_MIDI`. |
| `BROAUDIO_WITH_OPUS` | `ON` | Ogg Opus decoding (file, memory and disk streaming) through broaudio's own Ogg demuxer over libopus: the consumer's `Opus::opus` target, else `find_package(Opus CONFIG)` (vcpkg `opus`). Defines `BROAUDIO_HAS_OPUS`; auto-off without libopus. |
| (none) | | M4A/AAC: Media Foundation (`mfplat`, `mfuuid`) on Windows and AudioToolbox on macOS are always linked and define `BROAUDIO_HAS_AAC=1`; elsewhere it is 0 and M4A fails with a clear error. |
| `BROAUDIO_PIPEWIRE` | `ON` | Native PipeWire device backend on Linux when `libpipewire-0.3` is found. Defines `BROAUDIO_HAS_PIPEWIRE` (private). |
| `BROAUDIO_WITH_BROKERNEL` | `OFF` | Enable `brokernel` (`std::dsp`) DSP kernel support via `KernelDsp` and `compileVerifiedBrokernelDsp`. Defines `BROAUDIO_HAS_BROKERNEL=1`. |
| `BROAUDIO_COVERAGE` | `OFF` | Instrument `broaudio` for gcov coverage (`--coverage -fprofile-update=atomic -O0 -g -UNDEBUG`, GCC/Clang top-level builds only). |
| `BROAUDIO_TESTS` | `ON` | Build the test suite and `audio_device_probe` (standalone builds only). |

If MIDI or Opus dependencies are missing, the option auto-disables with a status message rather
than failing the configure.

## Tests

Each test is a standalone executable registered with CTest (there is no aggregate target), built on
the header-only harness in `tests/test_harness.h`.

```bash
cmake --build build
ctest --test-dir build
```

Set `SDL_AUDIODRIVER=dummy` (or `BROAUDIO_BACKEND=null`) to run without an audio device. That is
what CI does. Any `SDL_AUDIODRIVER` setting selects the SDL backend, so it keeps meaning what it
always did; `BROAUDIO_BACKEND=pipewire|sdl|null` picks a backend explicitly.

`audio_device_probe` (built with the tests, not registered with CTest) opens a real device and
prints, once a second, the backend, device, period, output and input latency, callback and xrun
counts, and any device events: `audio_device_probe --seconds 60 --mic --list`.

## Coverage

CI runs a `RelWithDebInfo` build with `-DBROAUDIO_COVERAGE=ON` (which scopes `--coverage -O0` to `broaudio` while keeping fetched dependencies uninstrumented) through `gcovr` on Linux and uploads an HTML report. On Windows,
`pwsh scripts/coverage.ps1` produces the equivalent via OpenCppCoverage from a Debug build.
