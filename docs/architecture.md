# Architecture

## Signal flow

```
Voices / SynthGraph ──┐
Clips               ──┤──▶ [Per-voice chain: source → air → delay → gain/pan → head+occlusion]
Streams             ──┤                                       │
Mic                 ──┘                                       ▼
                                               Bus (child) ──▶ Bus (master) ──▶ OutputStage ──▶ Output
                                                   │                │               │
                                                FX chain         FX chain     (sound groups, EQ,
                                      (filter/delay/comp/chorus/reverb/EQ/     hearing, crossfeed,
                                       dist/convolution + VerifiedDsp)         night/leveller, limiter)
```

Buses form a hierarchy under the master bus. Each bus runs an 8-slot FX chain (filter, delay,
compressor, chorus, reverb, equalizer, distortion, partitioned convolution reverb) in an order set
by `setBusEffectOrder`, plus an optional lock-free `VerifiedDspProcessor` custom DSP stage, and can
send to any other bus. When Brass JIT is available, active bus FX chains, per-voice spatial chains
(`voice_jit`), and `SynthGraph` layers compile to native kernels off the audio thread and swap in
lock-free with bit-exact parity against the C++ reference paths. The master bus feeds `OutputStage`
(sound groups, listener EQ, hearing compensation, stereo/crossfeed, night mode, loudness leveller,
and final lookahead limiter) before output.

## Threading model

The audio callback is hard-realtime. It never locks, allocates, does I/O, or blocks. Scratch
buffers are pre-allocated. Two mechanisms carry data across the boundary.

**RCU snapshots.** Voice, clip, playback, and bus lists (along with compiled JIT pipelines,
`AirFilterTable` tables, `PartitionedConvolver` IRs, propagation delay buffers, and retired
`VerifiedDspProcessor` kernels) live in `AtomicSharedPtr` (`atomic_shared_ptr.h`) over an
`RcuDomain` (`rcu.h`, QSBR). The main thread publishes a new object or list and retires the old one;
the audio thread reads through a wait-free `ReadScope`. Reclamation runs from `Engine::update()`,
which callers must tick from a non-audio thread.

**Atomic parameter structs.** Per-object params (`dsp/params.h`) are `std::atomic` fields with
relaxed ordering, plus a `version` counter so the audio thread can batch-apply a coherent set of
changes.

Mutexes appear in the codebase (`voiceWriteMutex_`, `busWriteMutex_`, `mediaWriteMutex_`,
`fileStreamsMutex_`, and inside `FileStreamRunner`), but only to serialize writers on non-audio
threads, which is the single-writer half of the RCU protocol. The audio thread never touches them.

## Producer paths

Off-thread producers follow the same discipline:

- `pushStreamSamples` is single-producer.
- Mic taps and loopback callbacks run on capture threads and must do realtime-safe work only.
- `addMicTap` and `removeMicTap` are single-writer: call them from one thread, not concurrently.
- The microphone is open while there is a live tap (`MicTapConfig::live`) or a `startMicCapture()`
  without its `stopMicCapture()`. Removing the last live tap closes it.

Streaming sources, both live PCM and disk-streamed files, are fed through a ring the audio thread
drains. File decoding and resampling happen on a dedicated worker, never in the callback.
