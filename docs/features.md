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
  JSON-described multi-layer procedural voices with per-parameter jitter, overrides, and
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
  compiles a statically checked JS DSP subset (or optional `brokernel` `std::dsp` scalar kernels
  when `BROAUDIO_WITH_BROKERNEL=ON`) via Brass MIR + superoptimization + SMT proofs (zero-alloc,
  NaN/Inf-free, speaker-protection amplitude clamp) and hot-swaps native kernels onto the audio
  thread lock-free. `KernelDsp` (`include/broaudio/kernel_dsp.h`) also compiles 1D `brokernel`
  block kernels with runtime `@knob` scalars.
- **Output stage (`OutputStage`, `include/broaudio/mix/output_stage.h`)**: listener-side processing
  between the master mix and output: 5 sound groups (`Music`, `Effects`, `Voice`, `Ambience`,
  `Interface`) with per-group volume and EQ, headphone/speaker correction EQ (up to 24 bands),
  tone EQ, per-ear hearing compensation, stereo controls, headphone crossfeed, night mode, loudness
  leveller, output gain, and the final lookahead peak limiter, with input/output metering and
  spectra.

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
  size, prebuffer, and gapless looping.
- **Full playback control**: streaming instances accept every `setPlayback*` and
  `setPlaybackSpatial*` call (gain, pan, bus, sends, 3D position). Disk streams also support
  `seekPlayback`.
- **Ring statistics**: `getStreamStats` reports decoded, played, and buffered frames, plus
  underruns and EOF.

## Audio file I/O

- **Decode**: `loadAudioFile` and `loadAudioFileFromMemory` decode WAV, FLAC, MP3, and OGG to
  interleaved float32 PCM via dr_libs and stb_vorbis. Ogg Opus (48 kHz) decodes through
  broaudio's own Ogg demuxer over libopus when it is linked (`BROAUDIO_WITH_OPUS`), in memory
  and as a seekable disk stream. MP4/M4A AAC demuxes with minimp4 (CC0) and decodes
  through broaudio's own decoder. The encoder's priming (edit list or `iTunSMPB`) is trimmed and seeks are sample-exact.
- **AAC**: `AacDecoder` (`broaudio/codec/aac_decoder.h`) turns the packets of any container into
  sound: AAC-LC, HE-AAC and HE-AAC v2, up to 48 channels, with coupling channels, spelt-out
  channel layouts and band replication at the core's own rate. The Main, LTP, SSR, low delay
  and USAC profiles and 960-sample frames are refused with a reason. A damaged packet is refused
  and the next one decodes.
  `AacEncoder` (`broaudio/codec/aac_encoder.h`) makes AAC-LC packets of one channel or two, at
  AAC's own rates, at an average bitrate: noise is shaped by a model of what the ear hides, short
  windows hold a sudden sound, and mid/side coding is chosen band by band.
- **Tags**: `readAudioTags` / `readAudioTagsFromMemory` (`broaudio/io/audio_tags.h`) read
  title, artist, album, album artist, track/disc (of total), year, genre, the front cover, and
  the length, rate, channels, bit rate and codec, from ID3v2.2-2.4 + ID3v1 (MP3), FLAC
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
- **A head (`computeHrtfParams`)**: a spherical head's interaural delays and its shadow, which
  low sounds go round, the pinna's notch that moves with elevation, and the difference between front
  and back. The engine's `HRTF` panning model, and `PannerNode.panningModel = 'HRTF'` in an
  OfflineAudioContext.
- **Head-shadow and occlusion**: optional ILD plus a per-ear one-pole lowpass for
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
- **The ear** (`include/broaudio/ear/`, JS `bro.ear`): offline, deterministic clip analysis and
  parameter fitting:
  - `measure` (`ear.h`): timing (peak, attack, tail, Schroeder T60), loudness (peak, RMS, BS.1770
    integrated LUFS), spectral centroid/flatness, tonality, and tracked partials with ring times,
    harmonicity, and ring score.
  - `transcribe` (`ear.h`): event list on a 0.5 ms onset envelope (rise time, attack/body centroids,
    `>2 kHz` early energy, `<200 Hz` energy, octave-band levels, Schroeder decays, partials, and a
    one-line summary per event).
  - `compare` (`ear.h`) and `check` (`check.h`): loudness-normalized, onset-aligned, rate-matched
    comparison by envelope, spectrum, and tonality, plus per-event feature-by-feature diff scaled by
    audibility thresholds.
  - `cues` (`cues.h`): perceptual impact cues (partial loss factor for material class, narrow/broad
    resonances and formants, onset pitch glide, bounce timing vs. level physics).
  - `hearing` (`hearing.h`, JS `bro.ear.loudness`, `bro.ear.cochleagram`): ISO 532-1 Zwicker
    loudness (stationary and time-varying sone/phon, specific loudness over Bark, Nmax, N5, event
    peaks), DIN 45692 sharpness (acum), and cochleagram rendering.
  - `spatial` (`spatial.h`, JS `bro.ear.spatial`): stereo/binaural ITD, ILD, IACC, Woodworth
    spherical-head azimuth estimation, and ITD-aligned Mid/Side timbre metrics.
  - `quality` (`quality.h`, JS `bro.ear.quality`): signal-only fault detection (clipping, flat-top
    runs, clicks, DC offset), periodicity/HNR, fold-back aliasing detection, band balance,
    roughness, and plain-text verdicts.
  - `decompose` (`decompose.h`, JS `bro.ear.decompose`): splits a sound into harmonic and noise
    parts and synthesizes a matching `SynthGraph`, scored by ISO 532-1 explained specific loudness.
  - `spectrogram` (`ear.h`): renders clips on shared axes to RGBA/PNG with a built-in font.
  - `ear::fit` (`fit.h`, JS `bro.ear.fit`): deterministic multi-threaded IPOP CMA-ES optimization
    of `SynthGraph` parameters against reference clips, measurement/band targets, or an external
    scorer.
- **Physical impact reference** (`include/broaudio/reference/`, JS `bro.ear.reference`,
  `bro.ear.readImpact`):
  - **Sphere drops (`impact.h`)**: elastic-plastic Hertz/Thornton contact integrated at sub-microsecond
    steps with rigid motion, Lamb spheroidal modes, spherical Hankel radiation, rigid-floor mirror,
    and a handbook material table (granite, concrete, steel, glass, oak, aluminium, brick, marble,
    rubber).
  - **Box drops (`box.h`, JS `shape: 'box'`)**: rectangular solids (blocks, beams, slabs, panes)
    landing flat, on an edge, or on a corner using 27-node FEM free-free modes, 6-DOF Thornton
    corner/edge contact, and blended low-ka compact / high-ka baffled Rayleigh radiation.
  - **Banks, recording chains, and reader (`bank.h`, `chain.h`, `reader.h`)**: random-physics drop
    banks with onset-aligned critical-band features, randomized mix/recording chains (distance, air,
    reverb, pan/HRTF, EQ, noise, limiter, quantization), the `broaudio_reference_bank` CLI tool, and
    the trained `readImpact` network (80% intervals and misfit percentile).

## Devices

`AudioSystem` (`audio_system.h`) lists devices and opens `DeviceStream`s; the engine is one, and
others can run beside it or without an engine.

- **Both directions in one callback**: a stream has an output, an input or both, at its own rate and
  channels whatever the device's. The input crosses to the output's clock through a `ClockBridge` at
  the shortest safe delay, so a microphone is heard in the block it arrives in.
- **Recovery**: streams follow the default device, reopen what was unplugged, and run on a timer
  while there is no output. `pollEvents` tells what happened.
- **Inputs**: a microphone (raw, as the system sets it up, or processed for calls with echo
  cancellation where the system has it), everything the machine plays, one program, or all but one.
  `supports()` says which of them this system can capture; `playingPrograms()` lists candidates.
- **Permission**: every input asks the host's capture gate (`capture_gate.h`), which can take it back.
- **Time**: each block carries when its input was captured and when its output will be heard.

## Engine control and offline rendering

- **Headless mode**: `initHeadless()` opens no device. `renderBlock(numFrames)` drives the full
  pipeline (voices, clips, bus FX, mix, limiter, metering, recording) on the calling thread.
- **Master pause**: `setMasterPaused` suspends the output clock. The graph stops advancing and
  resumes exactly where it left off rather than muting.
- **Latency and playout clock**: `outputLatencySeconds()` and `inputLatencySeconds()` report
  what the devices say now; `totalPlayoutLatencySeconds()` adds limiter lookahead and user-set
  AV-sync offset (`setOutputLatencyOffsetSeconds`); `playoutClockSnapshot()` correlates generated
  samples with `steady_clock`.
- **Sample-accurate events**: `scheduleNoteOn` and `scheduleNoteOff` dispatch inside the audio
  callback at a given engine time.
- **Offline effects**: `processEffectsOffline` runs mono samples through a clone of a bus's effect
  chain without touching live audio.
