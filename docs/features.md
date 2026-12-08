# Features

Capability list by subsystem. `Engine` (`include/broaudio/engine.h`) is the entry point for
everything below; the headers themselves carry the per-call contracts (threading, clamping,
degradation).

## Synthesis

- **Oscillators**: sine, square, sawtooth, triangle with polyBLEP anti-aliasing.
- **Wavetable**: mipmap-per-octave bank with cubic interpolation. Factory presets (saw, square,
  triangle) plus arbitrary waveform import.
- **Noise**: white, pink (Voss-McCartney), brown.
- **ADSR envelope**: per voice.
- **Per-voice filter**: biquad, 8 types (LP, HP, BP, notch, allpass, peaking, low/high shelf).
- **Pitch bend and pan**: per voice.
- **Unison / supersaw**: 1-8 sub-oscillators per voice with configurable detune spread and stereo
  width, gain-normalized by `1/sqrt(N)`.
- **Declarative synthesis graphs (`SynthGraph`, `include/broaudio/synth/synth_graph.h`)**:
  JSON-described multi-layer procedural voices with per-parameter jitter, overrides, and seamless
  crossfaded/cycle-snapped loops (`SynthLoopOptions`), playable live via `Engine::playSynth` or
  rendered deterministically offline (`renderSynth`). Each layer shape compiles to a shared Brass
  JIT kernel bit-exact with the C++ interpreter.

## Voice management

- **Allocator**: configurable polyphony, 16 voices by default.
- **Steal policies**: oldest, quietest, same-note, or none (drop).
- **Setup callback**: configure waveform, ADSR, bus routing and so on at allocation time.

## Modulation

- **4 LFOs**: sine, triangle, square, saw up/down, sample-and-hold. Per-voice phase with optional
  note-on sync.
- **Modulation matrix**: up to 16 routes.
- **Sources**: LFO 1-4, envelope, velocity, key tracking, mod wheel, aftertouch.
- **Destinations**: pitch, gain, pan, filter frequency, filter Q, pulse width, delay send.

## Effects

Per bus, in a chain whose order is set by `setBusEffectOrder`.

- **Biquad filters**: up to 4 slots per bus, 8 filter types.
- **Delay**: feedback delay with wet/dry mix.
- **Compressor**: threshold, ratio, attack, release, with optional sidechain from another bus.
- **Reverb**: Freeverb-style stereo algorithm (8 comb + 4 allpass).
- **Chorus / flanger**: modulated stereo delay lines.
- **Distortion / waveshaper**: soft clip (tanh), hard clip, foldback, bitcrush, each with drive,
  mix, and output gain.
- **Equalizer**: 7-band parametric (60 Hz to 16 kHz) with presets.
- **Convolution reverb (`EffectSlot::Convolution`, 8th slot)**: uniformly partitioned overlap-save
  FFT convolution (`PartitionedConvolver`, `include/broaudio/dsp/partitioned_convolver.h`, plus
  standalone `ConvolutionReverb` in `convolution_reverb.h`). IRs are prepared off the audio thread
  via `setBusConvolutionImpulse` and RCU-published lock-free.
- **Verified custom DSP kernels (`VerifiedDspProcessor`, `include/broaudio/verified_dsp_kernel.h`)**:
  compiles a statically checked JS DSP subset — or optional `brokernel` (`std::dsp`) scalar kernels
  when `BROAUDIO_WITH_BROKERNEL=ON` — via Brass MIR + superoptimization + SMT proofs (zero-alloc,
  NaN/Inf-free, speaker-protection amplitude clamp) and hot-swaps native kernels onto the audio
  thread lock-free. `KernelDsp` (`include/broaudio/kernel_dsp.h`) also compiles 1D `brokernel`
  block kernels with runtime `@knob` scalars.
- **Master limiter**: lookahead peak limiter on the master bus.

## Mixing

- **Bus hierarchy**: master bus plus dynamically created children.
- **Per-bus controls**: gain, pan, mute.
- **Solo**: `setBusSolo` silences non-soloed bus outputs. Soloed subtrees and the ancestors carrying
  their audio stay audible, mute wins over solo, and sources routed directly to an audible ancestor
  are untouched (Godot semantics).
- **Aux sends**: from voices, clips, or buses to any other bus.
- **Routing**: voices and clips can target any bus.
- **Metering**: per-bus peak and RMS (L/R) for level visualization.

## Audio clips

- **Sample playback**: load from raw float buffers (mono or stereo), play with gain, pan, and rate
  control.
- **Looping and regions**: loop points and sub-region playback.
- **Variable-rate playback**: time-stretching via playback rate.
- **Scheduled start**: `playClipAt` begins a clip when the audio clock reaches a given engine time,
  with no main-thread timer jitter.
- **Seek and position**: `seekPlayback` moves the cursor; `getPlaybackPosition` (normalized) and
  `getPlaybackPositionSeconds` report it.
- **Waveform extraction**: min/max binning for display.
- **Decode from file**: `createClipFromFile` loads WAV/FLAC/MP3/OGG straight into a clip.
  `createClipFromFileEx` reports an actionable error, `createClipFromFileAsync` decodes on a
  background thread, and `setMaxClipDecodedBytes` caps decoded size (default ~200 MB).

## Streaming sources

- **Live PCM streams**: `createStream` returns a persistent playback fed frame-by-frame via
  `pushStreamSamples`. The audio thread reads a ring the producer appends to, so network or voice
  audio plays click-free without per-chunk clip churn.
- **Disk-streamed files**: `createStreamFromFile` plays large files without decoding them into RAM.
  A worker thread decodes and resamples incrementally into the same ring, with configurable ring
  size, prebuffer, and seamless looping.
- **Full playback control**: streaming instances accept every `setPlayback*` and
  `setPlaybackSpatial*` call (gain, pan, bus, sends, 3D position). Disk streams also support
  `seekPlayback`.
- **Ring statistics**: `getStreamStats` reports decoded, played, and buffered frames, plus
  underruns and EOF.

## Audio file I/O

- **Decode**: `loadAudioFile` and `loadAudioFileFromMemory` decode WAV, FLAC, MP3, and OGG to
  interleaved float32 PCM via dr_libs and stb_vorbis. Ogg Opus (48 kHz) decodes through
  broaudio's own Ogg demuxer over libopus when it is linked (`BROAUDIO_WITH_OPUS`), in memory
  and as a seekable disk stream. MP4/M4A AAC (AAC-LC; HE-AAC where the platform decoder takes
  it) demuxes with minimp4 (CC0) and decodes through the platform: Media Foundation on Windows,
  AudioToolbox on macOS (`BROAUDIO_HAS_AAC`). The edit list's priming is trimmed and seeks are
  sample-exact. Linux has no AAC decoder in broaudio: M4A fails there with "M4A/AAC needs a
  platform AAC decoder".
- **Tags**: `readAudioTags` / `readAudioTagsFromMemory` (`broaudio/io/audio_tags.h`) read
  title, artist, album, album artist, track/disc (of total), year, genre, the front cover, and
  the length, rate, channels, bit rate and codec, from ID3v2.2–2.4 + ID3v1 (MP3), FLAC
  comments and pictures, Ogg Vorbis/Opus comments, WAV LIST/INFO and id3 chunks, MP4
  `ilst` atoms, and Matroska/WebM (`Tags`/`SimpleTag`, image attachments, `Segment Info` duration,
  first audio track via `SeekHead` without reading Clusters), without decoding and without reading
  the whole file.
- **Encode**: `saveWav` writes 32-bit float WAV; `exportRecordingToWav` dumps captured output.
- **Offline resampling**: polyphase Kaiser-windowed sinc `resample()` for arbitrary ratios.

## Spatial audio

- **3D listener**: position and orientation (forward and up vectors).
- **Per-source positioning**: on voices and on clip playback instances.
- **Distance models**: linear, inverse, exponential, with configurable ref/max distance and rolloff.
- **Angle-based stereo panning**: projects source direction onto the listener's right vector.
- **Head-shadow and occlusion**: optional HRTF-style ILD plus a per-ear one-pole lowpass for
  front/back and elevation cues, plus per-voice and per-playback occlusion
  (`setVoiceSpatialOcclusion`, `setPlaybackSpatialOcclusion`).
- **ISO 9613-1 air absorption (`spatial/air_absorption.h`)**: distance-dependent atmospheric
  high-frequency attenuation parameterized by temperature, relative humidity, world scale
  (`setSpatialMetresPerUnit`), and strength; a 7-section cascaded filter table is fitted off the
  audio thread and RCU-published for RT-safe per-sample interpolation.
- **Propagation delay and Doppler**: physical propagation delay (`setPlaybackSpatialPropagationDelay`,
  `setSpatialSpeedOfSound`, `setSpatialMaxPropagationDelay`) runs a smoothed 4-point interpolated
  delay line so one-shots arrive delayed by `distance / speedOfSound` and moving loops, clips, and
  streams shift pitch smoothly (Doppler falls naturally out of the delay line, clamped to
  `[0.5, 2.0]`, replacing rate-based Doppler on that playback). Without propagation delay,
  `setDopplerFactor` applies velocity-based Doppler to voices and clips (not streams).
- **Compiled per-voice chains (`spatial/voice_jit.h`)**: Brass JIT compiles SIMD air-absorption lane
  kernels and per-shape chain kernels (delay, gain/pan, head+occlusion, bus/send taps) off the audio
  thread with bit-exact parity against `spatial_chain.h`.

## MIDI

- **Input**: hardware and virtual ports via libremidi.
- **Lock-free delivery**: SPSC ring buffer from the callback to the main thread.
- **VoiceAllocator integration**: automatic note on/off routing.
- **CC mapping**: per-CC callbacks.
- **Pitch bend and aftertouch**: dedicated callbacks.

## Sequencer

- **Beat-based timeline**: note events scheduled at beat positions with duration.
- **Tempo**: configurable BPM and time signature.
- **Transport**: play, stop, pause, resume.
- **Looping**: loop range with automatic wrap-around.
- **Automation lanes**: per-parameter breakpoint envelopes with step, linear, or smooth
  interpolation, applied each `update`.
- **VoiceAllocator integration**: fires noteOn/noteOff at sample-accurate engine time.
- **Main-thread driven**: call `update(engineTime)` from your frame loop.

## Presets and serialization

- **Plain-data structs**: `VoicePreset`, `BusPreset`, `ModPreset`, and `EnginePreset` describe a
  full patch with no atomics.
- **Apply to live objects**: `applyVoicePreset`, `applyBusPreset`, `applyModPreset`,
  `applyEnginePreset`.
- **JSON round-trip**: `toJson` and `*FromJson`, plus `savePresetToFile` and `loadPresetFromFile`.

## Analysis and recording

- **Analysis buffers**: output and mic ring buffers for visualization.
- **FFT spectrum**: Cooley-Tukey, up to 8192 bins.
- **Microphone capture**: monitor gain, mute, and bus routing.
- **Mic taps**: multi-consumer audio-thread mic dispatch. Each tap requests its own target rate
  (polyphase resampled), fixed chunk size, and optional AGC, with per-tap stats. One hook covers
  wake-word detectors, live ASR, and custom analyzers. `injectMicSamples` drives the same tap chain
  from synthetic audio for headless and test use.
- **Output recording**: captures up to 60 seconds of engine output.
- **The ear** (`include/broaudio/ear/ear.h`, `include/broaudio/ear/fit.h`, JS `bro.ear`): offline,
  deterministic judgement and fitting of clips. `measure` reports timing (peak, attack, tail,
  Schroeder T60), loudness (peak, RMS, BS.1770 integrated LUFS), spectral centroid and flatness,
  tonality, and tracked partials with ring times, harmonicity and a ring score; `transcribe` lists
  the clip's events (onsets on a 0.5 ms envelope) with each one's rise time, attack and body
  centroids, energy above 2 kHz in the first 5 ms, energy below 200 Hz, octave-band levels, attack
  shares and Schroeder decays, and partials, plus a one-line text per event; `compare` scores a
  clip against a reference (loudness-normalised, onset-aligned, rate-matched) by envelope, spectrum
  and tonality; `spectrogram` renders clips on shared axes into RGBA with a built-in font and PNG
  writer; `ear::fit` optimizes `SynthGraph` parameters with deterministic multi-threaded IPOP CMA-ES
  against reference clips, measurement/band targets, or an external scorer. `check`
  (`include/broaudio/ear/check.h`) compares one event of a clip with one of a reference, feature by
  feature from their transcripts, each difference scaled by a rough audibility threshold.
  `include/broaudio/ear/hearing.h` (JS `bro.ear.loudness`, `bro.ear.cochleagram`) holds the
  standard hearing models: Zwicker loudness per ISO 532-1 (stationary and time-varying: sone, phon,
  specific loudness over Bark, the loudness envelope, Nmax, N5, per-event peaks with rise and fall
  times), DIN 45692 sharpness in acum, both at a declared full-scale level, and a cochleagram that
  draws specific loudness over Bark and time with the loudness envelope under each clip.
- **The impact reference** (`include/broaudio/reference/impact.h`, JS `bro.ear.reference`): what a
  solid sphere dropped onto a floor sounds like, from physics. Elastic-plastic contact (Hertz, then
  Thornton past the limiting contact pressure, so restitution is predicted) integrated at a
  sub-microsecond step with the sphere's rigid motion and its exact spheroidal modes (Lamb's
  frequency equation); the exact radiation of the rigid stop and of each mode (spherical Hankel
  series), the floor as a rigid mirror. It returns the pressure at an observer with its rigid and
  modal parts, the contact force, each contact and mode, the Hertz closed forms and notes on what
  was assumed. A handbook material table (granite, concrete, steel, glass, oak, aluminium, brick,
  marble, rubber) supplies the constants. `include/broaudio/reference/bank.h` keeps many drops with
  random physics as labels plus features (an onset-aligned grid of critical-band energies over 16
  log-spaced frames, and the absolute level): a clip read against the bank gets its nearest drops'
  physics with spreads and a misfit, and each label gets an identifiability score (how much drops
  that sound alike agree on it). `include/broaudio/reference/chain.h` hears a drop the way a
  recording of a game's mix would: distance and air, early reflections and a reverb tail, pan, head
  shadow or HRTF mixed to mono, EQ, other impacts and noise, a limiter or clip, 44.1/48 kHz and
  16-bit, drawn at random; a heard bank holds drops through such chains.
  `broaudio_reference_bank` generates (clean and heard), scores and reads banks and renders a drop
  through a chain. `include/broaudio/reference/reader.h` (JS `bro.ear.readImpact`) is a small
  network trained on clean and heard banks that reads a clip's features as a drop's physics with
  80% intervals and a misfit percentile.
  `include/broaudio/reference/box.h` (JS `shape: 'box'`) is the drop reference for rectangular solids
  (blocks, beams, slabs, panes) landing flat, on an edge or on a corner: free-free modes by 27-node
  finite elements (one octant, eight parity classes, shift-invert block Lanczos), a 6-DOF body
  touching the floor through Thornton caps at its corners and along its edges, bouncing and rocking
  under gravity, and radiation that blends the compact monopole and dipole (potential flow by
  panels) at low ka with the baffled Rayleigh integral over the faces facing the observer at high ka.

## System-audio capture

`LoopbackCapture` captures what the machine is *playing* (the render side), independent of the
engine's mic path. Frames arrive as FP32 on the capture thread, optionally downmixed to mono and
resampled to a target rate.

- **Modes**: `SystemOutput` (the whole render endpoint), `ProcessInclude` and `ProcessExclude` (one
  application's process tree, or everything but it).
- **Backends**: Windows WASAPI loopback; macOS CoreAudio process taps (14.2+, needs
  `NSAudioCaptureUsageDescription`); Linux PulseAudio monitor source via libpulse, which also
  covers pipewire-pulse; a stub elsewhere.
- **Degradation**: `isSupported()` is false where unavailable, and the process modes report
  unsupported on PulseAudio, which has no public per-app capture API. `enumerateProcesses()` still
  lists apps holding a render session so callers can show a picker.

## Engine control and offline rendering

- **Headless mode**: `initHeadless()` opens no device. `renderBlock(numFrames)` drives the full
  pipeline (voices, clips, bus FX, mix, limiter, metering, recording) on the calling thread.
- **Master pause**: `setMasterPaused` suspends the output clock. The graph stops advancing and
  resumes exactly where it left off rather than muting.
- **Output latency**: `outputLatencySeconds()` estimates device-buffer latency. It is a lower
  bound; OS mixer and DAC latency are not visible.
- **Sample-accurate events**: `scheduleNoteOn` and `scheduleNoteOff` dispatch inside the audio
  callback at a given engine time.
- **Offline effects**: `processEffectsOffline` runs mono samples through a clone of a bus's effect
  chain without touching live audio.
