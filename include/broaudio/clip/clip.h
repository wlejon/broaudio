#pragma once

#include "broaudio/clip/playback_source.h"
#include "broaudio/dsp/smoother.h"
#include "broaudio/spatial/listener.h"
#include "broaudio/spatial/spatial_chain.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace broaudio {

struct AudioClip {
    int id = 0;
    int channels = 1;              // 1 = mono, 2 = stereo (interleaved)
    std::vector<float> samples;    // length = numFrames * channels

    // Streaming source (live PCM push — voice chat, network audio). When true,
    // `samples` is a fixed-capacity ring of `ringFrames` frames and `writeFrames`
    // is the monotonic count of frames ever pushed. SPSC: the producer (main
    // thread, pushStreamSamples) writes ring slots then release-stores
    // writeFrames; the audio thread acquire-loads writeFrames and reads only
    // slots below it. The mixer outputs silence on underrun and skips ahead on
    // overrun to bound latency.
    bool streaming = false;
    int  ringFrames = 0;
    std::atomic<uint64_t> writeFrames{0};

    // Disk-streamed sources (createStreamFromFile) only:
    // streamEnded — producer sets it (release) once the decoder hit EOF (not
    // looping) and every decoded frame is in the ring, so post-stream silence
    // is not miscounted as starvation. streamUnderrunFrames — audio-thread
    // counter of silent frames emitted because the ring ran dry mid-stream;
    // read from the control plane via Engine::getStreamStats.
    std::atomic<bool> streamEnded{false};
    std::atomic<uint64_t> streamUnderrunFrames{0};

    // Seek support for disk streams (Engine::seekPlayback). The worker cannot
    // rewrite ring history, so a seek is published as a FENCE instead:
    // streamFlushFrames is a monotonic writeFrames value below which the audio
    // thread must not read — on pickup it fast-forwards its cursor past all
    // audio buffered before the seek (lock-free, one acquire load per block).
    // streamPosBaseFrames is the file position (in engine-rate frames) the
    // fence corresponds to, so position queries can report file time:
    //   positionSeconds = (playPos - flushFrames + posBase) / engineRate.
    // Producer-side write order: posBase first, then the fence (release);
    // a torn read only skews a diagnostic position query for one block.
    std::atomic<uint64_t> streamFlushFrames{0};
    std::atomic<int64_t>  streamPosBaseFrames{0};
    // A seek is asynchronous: between Engine::seekPlayback returning and the
    // worker publishing the fence, the ring still holds pre-seek audio, and a
    // mixer that kept reading would play (and advance past) audio the caller
    // just seeked away from. streamSeekRequested counts seekPlayback calls
    // (bumped after the target is stored); the worker stores into
    // streamSeekApplied the request count it has honored, after the fence.
    // While they differ the mixer holds its cursor and emits silence — not
    // counted as underrun. Both stay 0 for live PCM streams.
    std::atomic<uint64_t> streamSeekRequested{0};
    std::atomic<uint64_t> streamSeekApplied{0};
    // The latest seek's target in seconds, stored before streamSeekRequested
    // is bumped: while a seek is outstanding a position query reports it, so
    // a caller reads back the time it just seeked to (as media currentTime
    // does) rather than the pre-seek position the ring still holds.
    std::atomic<double> streamSeekTargetSeconds{0.0};

    // Disk streams: the file's length in seconds, or 0 when the container
    // cannot say. Stored once by createStreamFromFile right after the clip is
    // published (relaxed: a reader that sees 0 just reports "unknown" for a
    // moment). Position queries wrap a looping stream's file time by it.
    std::atomic<double> streamDurationSeconds{0.0};

    // Disk streams: single-writer-per-flag prebuffer gate. pb->playing is owned
    // exclusively by the control plane (starts true for disk streams); this
    // flag is initialized before RCU publish and cleared (release) once by the
    // decode worker when prebuffered or streamEnded. The mixer skips mixing
    // while it is true.
    std::atomic<bool> streamStartPending{false};

    int numFrames() const { return channels > 0 ? static_cast<int>(samples.size()) / channels : 0; }
};

// Append interleaved frames to a streaming clip's ring and release-publish the
// new writeFrames. Single-producer: exactly one thread may call this per clip
// (main thread for live streams, the file-stream worker for disk streams).
// A push larger than the ring keeps only the most recent capacity. Returns
// frames written.
int pushStreamFrames(AudioClip& clip, const float* samples, int numFrames);

struct ClipPlayback {
    int id = 0;
    int clipId = 0;
    std::atomic<int> regionStart{0};
    std::atomic<int> regionEnd{0}; // 0 = full clip
    std::atomic<uint64_t> playPos{0};  // fixed-point: upper bits = sample, lower 16 = fraction
    std::atomic<float> gain{1.0f};
    std::atomic<float> pan{0.0f};
    std::atomic<int> busId{0};           // target mix bus (0 = master)
    // Its SoundGroup (mix/output_stage.h) when it goes straight to master.
    std::atomic<uint8_t> group{1};
    std::atomic<int> sendBusId{-1};      // aux send target (-1 = none)
    std::atomic<float> sendAmount{0.0f}; // aux send level (0-1)
    std::atomic<float> rate{1.0f};
    std::atomic<bool> playing{false};
    std::atomic<bool> looping{false};
    std::atomic<bool> active{true};
    // Sample-accurate scheduled start: absolute engine sample index (cf.
    // Engine::currentTime) at which mixing begins. 0 = start immediately (the
    // plain playClip default). Set by playClipAt so a streamed sequence of
    // clips joins gaplessly on the audio clock instead of via main-thread timers.
    std::atomic<uint64_t> startSample{0};

    // Sample-accurate scheduled stop: absolute engine sample index at which
    // mixing ends and the playback finishes (Engine::stopPlaybackAt, Web
    // Audio's stop(when)). UINT64_MAX = none. A stop at or before the
    // scheduled start finishes the playback without sounding it.
    std::atomic<uint64_t> stopSample{UINT64_MAX};

    // Loop points, in frames relative to the region start (Web Audio
    // loopStart / loopEnd). Used only while `looping`: the cursor plays up to
    // loopEnd and wraps to loopStart. A pair that does not describe a
    // non-empty window inside the region (end <= start, start < 0, or both 0)
    // loops the whole region instead. A cursor that starts past loopEnd wraps
    // into the window on the first frame.
    std::atomic<int> loopStart{0};
    std::atomic<int> loopEnd{0};

    // Content budget: the playback ends once it has consumed this many frames
    // of clip content (16.16 fixed point, counted across loop wraps and scaled
    // by the playback rate, i.e. Web Audio's start() `duration` in frames).
    // UINT64_MAX = no limit. `consumedFixed` is audio-thread state.
    std::atomic<uint64_t> durationFixed{UINT64_MAX};
    uint64_t consumedFixed = 0;

    // Ramp controls for gain (target: `gain`) and the send amount (target:
    // `sendAmount`); see RampControl. Main thread writes.
    RampControl gainRamp;
    RampControl sendRamp;

    // Sub-sample read phase for streaming playbacks at rate != 1. The ring
    // cursor (playPos) stays a whole-frame count so the producer's
    // decoded/played bookkeeping is exact; this carries the fraction between
    // output frames. Audio thread only.
    float streamFrac = 0.0f;

    // Spatial source parameters (main thread writes)
    SpatialSource spatial;
    // Air absorption and propagation delay switches (Engine::
    // setPlaybackSpatialAirAbsorption / setPlaybackSpatialPropagationDelay).
    std::atomic<bool> airAbsorption{false};
    std::atomic<bool> propagationDelay{false};
    // Per-playback HRTF override: -1 = inherit Engine::spatialHrtfEnabled(), 0 = off, 1 = on.
    std::atomic<int8_t> hrtfOverride{-1};
    // Delay memory, owned by the playback. Allocated and replaced on the
    // control thread (the old one is RCU-retired); the audio thread loads it
    // once per block. Freed with the playback, which the RCU list outlives.
    std::atomic<PropagationDelayBuffer*> delayBuffer{nullptr};

    // Seq-locked early reflection taps (control thread writes, audio thread reads).
    std::atomic<uint32_t> reflectionSeq{0};
    int reflectionCount = 0;
    EarlyReflectionTap reflections[kMaxEarlyReflections] = {};

    // The per-voice chain's audio-thread state (air, delay, gain/pan ramps,
    // head filter) — see spatial/spatial_chain.h.
    VoiceChainState chain;
    // Lock-free spatial-chain reset handshake (control increments Req, audio
    // thread resets `chain` & zeroes `delayBuffer` when Req != Seen).
    std::atomic<uint32_t> chainResetReq{0};
    uint32_t chainResetSeen = 0;
    // A one-shot whose source has ended keeps running its chain on silence
    // until the propagation delay has drained (audio thread only).
    bool sourceEnded = false;
    int tailRemaining = 0;

    // A synthesis playback (Engine::playSynth): the voice is the source
    // stage, and there is no clip (clipId 0). Set before publication.
    std::shared_ptr<SynthVoice> synth;
    // A program's own source (Engine::playSource): stereo, and no clip either.
    std::shared_ptr<PlaybackSource> source;

    ClipPlayback() = default;
    ClipPlayback(const ClipPlayback&) = delete;
    ClipPlayback& operator=(const ClipPlayback&) = delete;
    ~ClipPlayback() { delete delayBuffer.load(std::memory_order_relaxed); }
};

} // namespace broaudio
