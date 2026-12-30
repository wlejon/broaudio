#pragma once

#include "broaudio/types.h"
#include "broaudio/atomic_shared_ptr.h"
#include "broaudio/rcu.h"
#include "broaudio/core/ring_buffer.h"
#include "broaudio/dsp/params.h"
#include "broaudio/dsp/biquad.h"
#include "broaudio/dsp/compressor.h"
#include "broaudio/dsp/delay.h"
#include "broaudio/dsp/limiter.h"
#include "broaudio/mix/bus.h"
#include "broaudio/synth/modulation.h"
#include "broaudio/synth/voice.h"
#include "broaudio/synth/wavetable.h"
#include "broaudio/synth/synth_graph.h"
#include "broaudio/clip/clip.h"
#include "broaudio/mic_tap.h"
#include "broaudio/spatial/listener.h"
#include "broaudio/spatial/air_absorption.h"
#include "broaudio/spatial/voice_jit.h"
#include "broaudio/io/audio_file.h"
#include "broaudio/io/serialization.h"
#include "broaudio/dsp/jit/jit_compiler.h"
#include "broaudio/audio_system.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace broaudio {

class FileStreamRunner;
class StreamResampler;   // broaudio/dsp/stream_resampler.h

// Device options for Engine::init. All optional.
struct AudioDeviceConfig {
    AudioApi backend = AudioApi::Auto;
    // Identity shown by the system mixer (PipeWire node / application
    // properties). Empty = "broaudio".
    std::string appId;
    std::string appName;
    // Requested device period in frames at the engine rate (a hint; see
    // DeviceStreamConfig::periodFrames). The engine processes in blocks of up
    // to MAX_SCRATCH_FRAMES regardless.
    int periodFrames = 128;
    // DeviceInfo ids; empty = the system default, followed as it changes.
    std::string outputDevice;
    std::string inputDevice;
    // PipeWire media.role of the output stream; empty = none.
    std::string outputRole;
    // The null device only: how long after the callback a frame counts as heard.
    double simulatedLatencySeconds = 0.0;
};

// Options for createStreamFromFile. Frame counts are at the ENGINE sample
// rate (the ring holds resampled audio).
struct FileStreamOptions {
    // Ring capacity; 0 = ~2 s at the engine rate. Small rings are honored —
    // the decode worker tops the ring up at least whenever it falls below
    // half full — but they leave less slack for a slow disk, so underruns
    // get likelier the smaller this is.
    int   ringFrames = 0;
    int   prebufferFrames = 0;  // decoded before playback starts; 0 = ~500 ms
    bool  loop = false;         // worker rewinds the decoder at EOF (seamless)
    float gain = 1.0f;
};

// Snapshot of a streaming playback's ring state (disk or live PCM streams).
struct StreamStats {
    uint64_t decodedFrames = 0;   // total frames ever pushed into the ring
    uint64_t playedFrames = 0;    // frames consumed by the mixer
    uint64_t bufferedFrames = 0;  // decoded - played (waiting in the ring)
    uint64_t underrunFrames = 0;  // silent frames emitted while starved
    bool finished = false;        // disk stream: EOF reached and ring drained
    bool valid = false;           // false when the id is not a streaming playback
    bool buffering = false;       // disk stream: prebuffering before mixer starts reading
    // Disk stream: the file's length in seconds (0 = unknown, and always 0
    // for live PCM streams). positionSeconds is getPlaybackPositionSeconds.
    double durationSeconds = 0.0;
    double positionSeconds = 0.0;
};

// Master brickwall limiter activity telemetry (read from main thread, written lock-free on audio thread).
struct LimiterStats {
    uint64_t totalFrames = 0;
    uint64_t activeFrames = 0;       // frames where gain reduction was active (< 0.999)
    float    peakReductionDb = 0.0f; // deepest gain reduction observed (negative or 0 dB)
    float    lastReductionDb = 0.0f; // most recent frame's gain reduction (negative or 0 dB)
    double   activeRatio() const {
        return totalFrames > 0 ? static_cast<double>(activeFrames) / static_cast<double>(totalFrames) : 0.0;
    }
};

// Monotonic steady clock in milliseconds, matching bro::util::currentTimeMs()
// (QueryPerformanceCounter on Windows, CLOCK_MONOTONIC on POSIX) so cross-library
// elapsed calculations never suffer clock-epoch skew.
double steadyClockMs() noexcept;

// Torn-free playout clock correlation snapshot published by the audio thread.
struct PlayoutClockSnapshot {
    uint64_t samplePos = 0;
    int      sampleRate = 48000;
    double   steadyTimeMs = 0.0;       // steadyClockMs() when samplePos was produced
    double   totalLatencySeconds = 0.0; // device + limiter lookahead + user offset
    bool     realtime = false;         // true when driven by a device
};

// When what ends at `endSample` left for the device (steadyClockMs()).
struct MonitorBlockMark {
    uint64_t endSample = 0;
    double   steadyMs = 0.0;
};

// A stretch of samples the device took without losing time: sample
// `startSample + i` left for the device at `startMs + i / sampleRate`.
struct MonitorSpan {
    uint64_t startSample = 0;
    double   startMs = 0.0;
};

// The spans behind a run of block marks, oldest first. A callback only ever
// runs late, so the earliest readings give a span's clock and the late ones
// (a busy host, and the burst that catches up) are ignored; a device that
// restarts its clock after a stall starts a new span.
std::vector<MonitorSpan> fitMonitorSpans(const std::vector<MonitorBlockMark>& marks,
                                         uint64_t startSample, int sampleRate);

// Post-limiter playout monitor capture (independent of startRecording()).
// Because samples are captured post-limiter right before output to the device,
// each sample S hits the listener's ear after `deviceLatencySeconds` (device +
// user offset, WITHOUT adding limiterLookaheadSeconds a second time).
struct MonitorCapture {
    std::vector<float> stereo;         // interleaved L, R
    uint64_t startSample = 0;          // absolute engine sample of frame 0
    int      sampleRate = 48000;
    double   deviceLatencySeconds = 0.0;
    PlayoutClockSnapshot clock{};
    std::vector<MonitorSpan> spans;    // realtime captures: the device's clock over the capture

    size_t numFrames() const noexcept { return stereo.size() / 2; }

    double sampleToEarMs(double sampleIndex, bool steppedHeadless = false) const noexcept {
        const double sr = sampleRate > 0 ? static_cast<double>(sampleRate) : 44100.0;
        if (!spans.empty() && !steppedHeadless) {
            size_t k = spans.size() - 1;
            while (k > 0 && sampleIndex < static_cast<double>(spans[k].startSample)) --k;
            return spans[k].startMs +
                   ((sampleIndex - static_cast<double>(spans[k].startSample)) / sr + deviceLatencySeconds) * 1000.0;
        }
        if (clock.realtime && !steppedHeadless) {
            return clock.steadyTimeMs +
                   ((sampleIndex - static_cast<double>(clock.samplePos)) / sr + deviceLatencySeconds) * 1000.0;
        }
        return (sampleIndex / sr + deviceLatencySeconds) * 1000.0;
    }
};

struct EngineMonitorTap {
    uint64_t capacityFrames = 0;
    std::vector<float> ring;           // capacityFrames * 2 floats
    std::vector<MonitorBlockMark> marks; // ring of the latest blocks' marks
    uint64_t markCount = 0;            // marks written since the tap started
    double latencySeconds = 0.0;       // from a block's mark to its being heard
};

// Internal engine-owned structs kept out of engine.h to stay concise.
struct EngineMicTap {
    MicTapId           id          = kInvalidMicTapId;
    MicTapConfig       cfg{};
    MicTapCallback     callback;
    StreamResampler*   resampler   = nullptr;
    int                effectiveRate = 0;
    Agc                agc{};
    std::vector<float> chunkBuf;
    std::vector<float> scratch;
    std::atomic<std::uint64_t> framesDelivered{0};
    std::atomic<std::uint64_t> samplesDelivered{0};
    std::atomic<int>           rollingPeakX10000{0};

    EngineMicTap() = default;
    ~EngineMicTap();
    EngineMicTap(const EngineMicTap&) = delete;
    EngineMicTap& operator=(const EngineMicTap&) = delete;
};

struct EngineRecordTap {
    int channels = 1;
    uint64_t frames = 0;
    std::vector<float> ring;
};

struct EngineScheduledEvent {
    enum class Type : uint8_t { NoteOn, NoteOff };
    Type type;
    int voiceId;
    double when;
};

struct EngineClipPlayOptions {
    float  gain = 1.0f;
    bool   loop = false;
    float  rate = 1.0f;           // clamped like setPlaybackRate
    double when = 0.0;            // engine seconds; <= now plays immediately
    double offsetFrames = 0.0;    // start position; clamped to [0, clip length]
    int    loopStartFrame = 0;    // loop window (see ClipPlayback::loopStart)
    int    loopEndFrame = 0;
    double durationFrames = -1.0; // content to play before ending; < 0 = no limit
};

struct EngineSynthPlayOptions {
    SynthTrigger trigger;
    float gain = 1.0f;
    double when = 0.0;            // engine seconds; <= now plays immediately
    float pan = 0.0f;
    int busId = 0;
    bool spatial = false;         // set before the first block: spatialized at `position`
    float position[3] = {0.0f, 0.0f, 0.0f};
    SynthLoopOptions loop;
    bool persistent = false;      // stays alive across idle gaps for sample-timed excitations
};

// Snapshot of an active spatialized playback (read lock-free from RCU list).
struct SpatialPlaybackInfo {
    int   instanceId = -1;
    int   clipId = 0;
    bool  playing = false;
    bool  looping = false;
    bool  isSynth = false;
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float vel[3] = {0.0f, 0.0f, 0.0f};
    float gain = 1.0f;
    float occlusion = 0.0f;
    float refDistance = 1.0f;
    float maxDistance = 100.0f;
    float rolloff = 1.0f;
    float dopplerRatio = 1.0f;
    bool  hrtf = false;
};

} // namespace broaudio
