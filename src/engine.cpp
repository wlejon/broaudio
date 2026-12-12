// Engine lifecycle (init/headless/renderBlock/shutdown) and the lock-free
// audio thread: the device output callback, per-chunk bus-graph mixdown, voice
// synthesis (generateSamples) and finished-voice reaping.

#include "broaudio/engine.h"
#include "broaudio/capture_gate.h"
#include "broaudio/clip/file_stream.h"
#include "broaudio/log.h"
#include "broaudio/synth/oscillator.h"
#include "broaudio/synth/wavetable.h"
#include "broaudio/dsp/limiter.h"
#include "engine_internal.h"

#include <cmath>
#include <cstring>
#include <algorithm>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <time.h>
#endif

namespace broaudio {

double steadyClockMs() noexcept
{
#ifdef _WIN32
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return static_cast<double>(counter.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
#endif
}

// ---------------------------------------------------------------------------
// Engine lifecycle
// ---------------------------------------------------------------------------

Engine::Engine() = default;

Engine::~Engine()
{
    shutdown();
}

bool Engine::init()
{
    return init(AudioDeviceConfig{});
}

bool Engine::init(const AudioDeviceConfig& config)
{
    if (initialized_) return true;

    deviceConfig_ = config;
    std::string error;
    backend_ = createAudioBackend(config.backend, &error);
    if (!backend_) {
        log(LogLevel::Error, "broaudio: no audio backend: %s", error.c_str());
        return false;
    }

    if (!openOutputStream(&error)) {
        log(LogLevel::Error, "broaudio: Failed to open audio device (%s): %s",
            backend_->name(), error.c_str());
        backend_.reset();
        return false;
    }

    // Create master bus (id 0)
    {
        auto master = std::make_shared<Bus>();
        master->id = MASTER_BUS_ID;
        master->parentId.store(-1, std::memory_order_relaxed);  // no parent
        master->initAudioState(sampleRate_, MAX_SCRATCH_FRAMES);
        master->jitPipeline.setDomain(rcu_);
        master->convolver.setDomain(rcu_);
        master->customDspProcessor.setDomain(rcu_);
        syncBusJitTopology(*master);

        auto list = std::make_shared<BusList>();
        list->push_back(std::move(master));
        buses_.store(std::move(list));
    }

    // Pre-allocate scratch buffers
    outputScratch_.resize(MAX_SCRATCH_FRAMES * 2, 0.0f);
    initDistanceState(MAX_SCRATCH_FRAMES);

    // Initialize master gain smoother
    smoothMasterGain_.init(sampleRate_);
    smoothMasterGain_.snap(masterGain_.load(std::memory_order_relaxed));

    // Start audio *after* all buffers and buses are ready — starting earlier
    // would let the audio callback race with init and corrupt the heap.
    if (!outStream_->start()) {
        log(LogLevel::Error, "broaudio: Failed to start audio device (%s)", backend_->name());
        outStream_.reset();
        backend_.reset();
        return false;
    }

    initialized_ = true;
    AudioStreamInfo info = outStream_->info();
    log(LogLevel::Info, "broaudio: initialized %d Hz stereo via %s (%s)", sampleRate_,
        backend_->name(), info.deviceName.empty() ? "default device" : info.deviceName.c_str());
    return true;
}

bool Engine::openOutputStream(std::string* error)
{
    const AudioDeviceConfig& config = deviceConfig_;
    AudioStreamConfig sc;
    sc.direction = AudioDirection::Playback;
    sc.deviceId = config.outputDevice;
    sc.sampleRate = sampleRate_;
    sc.channels = 2;
    sc.periodFrames = config.periodFrames;
    sc.appId = config.appId;
    sc.appName = config.appName;
    sc.streamName = "Output";
    sc.role = config.outputRole;
    sc.simulatedLatencySeconds = config.simulatedLatencySeconds;
    outStream_ = backend_->openStream(sc, &Engine::outputCallback, this, error);
    return outStream_ != nullptr;
}

// The whole device side again: a new backend (a PipeWire daemon that
// restarted needs a new connection; the old one's streams are dead), the
// output, and the mic if it was capturing. The engine's state (buses,
// voices, clips) is untouched: the output callback just resumes.
bool Engine::reopenDevice()
{
    const bool mic = reopenMic_ || micCapturing_;
    reopenMic_ = mic;  // kept until a reopen succeeds
    stopMicCapture();
    if (outStream_) outStream_->stop();
    outStream_.reset();
    rcu_.reclaim();
    backend_.reset();

    std::string error;
    backend_ = createAudioBackend(deviceConfig_.backend, &error);
    bool ok = backend_ != nullptr;
    if (ok && !openOutputStream(&error)) ok = false;
    if (ok && !outStream_->start()) {
        error = "the output stream did not start";
        ok = false;
    }
    if (!ok) {
        outStream_.reset();
        backend_.reset();
        if (!reopenFailedLogged_) {
            log(LogLevel::Warn, "broaudio: the audio device is gone (%s); retrying every second",
                error.c_str());
            reopenFailedLogged_ = true;
        }
        return false;
    }
    reopenMic_ = false;
    if (mic && !startMicCapture())
        log(LogLevel::Warn, "broaudio: the mic did not reopen after the audio device came back");
    const AudioStreamInfo info = outStream_->info();
    log(LogLevel::Info, "broaudio: audio device reopened via %s (%s)", backend_->name(),
        info.deviceName.empty() ? "default device" : info.deviceName.c_str());
    reopenFailedLogged_ = false;
    return true;
}

double Engine::outputLatencySeconds() const
{
    return outStream_ ? outStream_->info().latencySeconds : 0.0;
}

double Engine::limiterLookaheadSeconds() const
{
    return masterLimiter_.lookAheadSeconds();
}

int Engine::limiterLookaheadFrames() const
{
    return masterLimiter_.lookAheadFrames();
}

void Engine::setOutputLatencyOffsetSeconds(double seconds)
{
    if (!std::isfinite(seconds)) return;
    outputLatencyOffsetSec_.store(std::clamp(seconds, -0.5, 2.0), std::memory_order_relaxed);
}

double Engine::totalPlayoutLatencySeconds() const
{
    return std::max(0.0, outputLatencySeconds() + limiterLookaheadSeconds() + outputLatencyOffsetSeconds());
}

void Engine::publishPlayoutClock(bool realtime) noexcept
{
    const double nowMs = steadyClockMs();
    const uint64_t samples = samplesGenerated_.load(std::memory_order_relaxed);
    const double totalLat = totalPlayoutLatencySeconds();
    const uint32_t seq = clockSeq_.load(std::memory_order_relaxed);
    clockSeq_.store(seq + 1, std::memory_order_release);
    clockSnap_.samplePos = samples;
    clockSnap_.sampleRate = sampleRate_;
    clockSnap_.steadyTimeMs = nowMs;
    clockSnap_.totalLatencySeconds = totalLat;
    clockSnap_.realtime = realtime;
    clockSeq_.store(seq + 2, std::memory_order_release);
}

PlayoutClockSnapshot Engine::playoutClockSnapshot() const
{
    PlayoutClockSnapshot snap{};
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint32_t s1 = clockSeq_.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        snap = clockSnap_;
        const uint32_t s2 = clockSeq_.load(std::memory_order_acquire);
        if (s1 == s2) {
            if (s1 == 0) {
                snap.samplePos = samplesGenerated_.load(std::memory_order_relaxed);
                snap.sampleRate = sampleRate_;
                snap.steadyTimeMs = steadyClockMs();
                snap.totalLatencySeconds = totalPlayoutLatencySeconds();
                snap.realtime = outStream_ != nullptr;
            }
            return snap;
        }
    }
    snap.samplePos = samplesGenerated_.load(std::memory_order_relaxed);
    snap.sampleRate = sampleRate_;
    snap.steadyTimeMs = steadyClockMs();
    snap.totalLatencySeconds = totalPlayoutLatencySeconds();
    snap.realtime = outStream_ != nullptr;
    return snap;
}

LimiterStats Engine::limiterStats() const
{
    LimiterStats s;
    s.totalFrames = masterLimiter_.totalFrames();
    s.activeFrames = masterLimiter_.activeFrames();
    const float minG = std::max(masterLimiter_.minGainObserved(), 1e-6f);
    const float lastG = std::max(masterLimiter_.lastGainObserved(), 1e-6f);
    s.peakReductionDb = 20.0f * std::log10(minG);
    s.lastReductionDb = 20.0f * std::log10(lastG);
    return s;
}

void Engine::resetLimiterStats()
{
    masterLimiter_.resetStats();
}

double Engine::inputLatencySeconds() const
{
    return micStream_ ? micStream_->info().latencySeconds : 0.0;
}

const char* Engine::audioBackendName() const
{
    return backend_ ? backend_->name() : "none";
}

std::vector<AudioDeviceInfo> Engine::audioDevices(AudioDirection direction) const
{
    return backend_ ? backend_->devices(direction) : std::vector<AudioDeviceInfo>{};
}

AudioStreamInfo Engine::outputStreamInfo() const
{
    return outStream_ ? outStream_->info() : AudioStreamInfo{};
}

AudioStreamInfo Engine::inputStreamInfo() const
{
    return micStream_ ? micStream_->info() : AudioStreamInfo{};
}

AudioStreamStats Engine::outputStreamStats() const
{
    return outStream_ ? outStream_->stats() : AudioStreamStats{};
}

AudioStreamStats Engine::inputStreamStats() const
{
    return micStream_ ? micStream_->stats() : AudioStreamStats{};
}

void Engine::setAudioDeviceEventCallback(AudioDeviceEventFn fn)
{
    deviceEventFn_ = std::move(fn);
}

bool Engine::initHeadless()
{
    if (initialized_) return true;

    // Create master bus (id 0) — same as init() but no audio device
    {
        auto master = std::make_shared<Bus>();
        master->id = MASTER_BUS_ID;
        master->parentId.store(-1, std::memory_order_relaxed);
        master->initAudioState(sampleRate_, MAX_SCRATCH_FRAMES);
        master->jitPipeline.setDomain(rcu_);
        master->convolver.setDomain(rcu_);
        master->customDspProcessor.setDomain(rcu_);

        auto list = std::make_shared<BusList>();
        list->push_back(std::move(master));
        buses_.store(std::move(list));
    }

    outputScratch_.resize(MAX_SCRATCH_FRAMES * 2, 0.0f);
    initDistanceState(MAX_SCRATCH_FRAMES);

    // Initialize master gain smoother
    smoothMasterGain_.init(sampleRate_);
    smoothMasterGain_.snap(masterGain_.load(std::memory_order_relaxed));

    initialized_ = true;
    log(LogLevel::Info, "broaudio: initialized headless %d Hz stereo (no audio device)", sampleRate_);
    return true;
}

void Engine::renderBlock(int numFrames)
{
    if (!initialized_ || numFrames <= 0) return;
    // The device's callback is the one driver of a live graph.
    if (outStream_) return;

    // Master pause suspends the offline clock too — the host keeps calling
    // renderBlock on its own cadence, but nothing renders or advances, same
    // freeze-in-place semantics as the realtime callback.
    if (masterPaused_.load(std::memory_order_relaxed)) return;

    // Reader scope for host-driven (no device) rendering — covers
    // renderInternal / generateSamples / processBusEffects transitively.
    RcuDomain::ReadScope rcuScope(rcu_);

    // Process in chunks up to scratch buffer size
    while (numFrames > 0) {
        int chunk = std::min(numFrames, MAX_SCRATCH_FRAMES);
        renderInternal(chunk);
        numFrames -= chunk;
    }
}

void Engine::renderInternal(int numFrames)
{
    // numFrames is bounded by MAX_SCRATCH_FRAMES (renderBlock chunks above
    // us), so outputScratch_ — pre-sized in init — is always large enough.
    float* buffer = outputScratch_.data();

    auto currentBuses = buses_.load();

    for (auto& bus : *currentBuses) {
        int frames = std::min(numFrames, static_cast<int>(bus->buffer.size()) / 2);
        bus->clearBuffer(frames);
    }

    generateSamples(numFrames, *currentBuses);

    // Mix clip playback into target bus buffers
    mixPlaybacks(numFrames, *currentBuses);

    // Locate the master bus for the bus-graph mixdown below. The record tap
    // happens after the master limiter (further down) so it captures voices
    // routed through user-created buses, not just voices that bypassed the
    // bus tree.
    Bus* masterBus = nullptr;
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) { masterBus = bus.get(); break; }
    }

    // Process child buses
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) continue;

        processBusEffects(*bus, numFrames);

        // Solo gate: a silenced bus contributes neither to its parent nor to
        // its aux send (its effect state above still ran, so un-soloing is
        // click-free and tails stay warm).
        bool audible = busAudibleUnderSolo(*currentBuses, *bus);

        int parentId = bus->parentId.load(std::memory_order_relaxed);
        for (auto& parent : *currentBuses) {
            if (parent->id == parentId) {
                if (audible) mixBusIntoParent(*bus, *parent, numFrames);
                break;
            }
        }

        int busSendId = bus->sendBusId.load(std::memory_order_relaxed);
        float busSendAmt = bus->sendAmount.load(std::memory_order_relaxed);
        if (audible && busSendId >= 0 && busSendAmt > 0.0f) {
            for (auto& sendTarget : *currentBuses) {
                if (sendTarget->id == busSendId) {
                    mixBusSend(*bus, *sendTarget, busSendAmt, numFrames);
                    break;
                }
            }
        }
    }

    // Process master bus effects
    if (masterBus) {
        processBusEffects(*masterBus, numFrames);
    }

    // Apply master gain (smoothed) + limiter
    if (masterBus) {
        smoothMasterGain_.set(masterGain_.load(std::memory_order_relaxed));
        for (int i = 0; i < numFrames; i++) {
            float mg = smoothMasterGain_.next();
            buffer[i * 2]     = masterBus->buffer[i * 2]     * mg;
            buffer[i * 2 + 1] = masterBus->buffer[i * 2 + 1] * mg;
        }
        masterLimiter_.process(buffer, static_cast<size_t>(numFrames));
    } else {
        std::memset(buffer, 0, numFrames * 2 * sizeof(float));
    }

    tapRecord(buffer, numFrames);
    {
        const uint64_t blockEnd = samplesGenerated_.load(std::memory_order_relaxed);
        const uint64_t blockStart = blockEnd >= static_cast<uint64_t>(numFrames)
                                        ? blockEnd - static_cast<uint64_t>(numFrames) : 0;
        tapMonitor(buffer, numFrames, blockStart);
    }

    // Mono mixdown to output ring buffer for analysis
    for (int i = 0; i < numFrames; i++) {
        buffer[i] = (buffer[i * 2] + buffer[i * 2 + 1]) * 0.5f;
    }
    outputBuffer_.write(buffer, numFrames);
    publishPlayoutClock(/*realtime=*/false);

    // NOTE: samplesGenerated_ is advanced by generateSamples() above (the single
    // source of truth, shared with the realtime processOutputChunk path). The
    // extra fetch_add that used to live here double-counted the offline clock —
    // currentTime() ran at 2x in headless/renderBlock, and scheduled-event /
    // clip-start times landed at half their intended sample. Removed.
}

void Engine::shutdown()
{
    // Stop disk-stream decode workers before tearing the device down —
    // they hold clip/playback refs and a resampler each.
    stopAllFileStreams();
    stopMicCapture();
    {
        std::lock_guard<std::mutex> lock(tapHoldsMu_);
        for (auto& hold : tapHolds_) releaseCapture(hold.second);
        tapHolds_.clear();
    }
    jitCompiler_.shutdown();
    // Stop before destroying: once stop() returns no callback is running.
    if (outStream_) outStream_->stop();
    outStream_.reset();
    // Drop active mic taps and reclaim retired RCU snapshots (which may own
    // StreamResampler / SDL_AudioStream instances) before tearing down the
    // backend (SdlBackend calls SDL_QuitSubSystem(SDL_INIT_AUDIO)).
    micTaps_.store(std::make_shared<const MicTapList>());
    rcu_.reclaim();
    backend_.reset();
    initialized_ = false;
}

double Engine::currentTime() const
{
    return static_cast<double>(samplesGenerated_.load(std::memory_order_relaxed))
           / static_cast<double>(sampleRate_);
}

// ---------------------------------------------------------------------------
// Output audio callback + synthesis — LOCK-FREE
// ---------------------------------------------------------------------------

void Engine::outputCallback(void* userdata, float* out, int totalFrames)
{
    auto* engine = static_cast<Engine*>(userdata);
    if (totalFrames <= 0) return;

    // Master pause: feed silence without touching the graph or advancing
    // samplesGenerated_ — voices, clips, and scheduled events freeze in
    // place and resume exactly where they stopped.
    if (engine->masterPaused_.load(std::memory_order_relaxed)) {
        std::memset(out, 0, static_cast<size_t>(totalFrames) * 2 * sizeof(float));
        return;
    }

    // Reader scope: brackets every RCU load on the audio thread so writers
    // can safely retire old snapshots without freeing them out from under us.
    RcuDomain::ReadScope rcuScope(engine->rcu_);

    // Chunk to MAX_SCRATCH_FRAMES so we never need to allocate on the audio
    // thread. Bus buffers are sized for MAX_SCRATCH_FRAMES, so this is also
    // a hard ceiling on what the pipeline can process per pass.
    int remaining = totalFrames;
    while (remaining > 0) {
        int chunk = std::min(remaining, MAX_SCRATCH_FRAMES);
        engine->processOutputChunk(out, chunk);
        out += static_cast<size_t>(chunk) * 2;
        remaining -= chunk;
    }
}

void Engine::processOutputChunk(float* out, int numFrames)
{
    auto* engine = this;
    int numFloats = numFrames * 2;
    float* buffer = outputScratch_.data();

    // Load bus list (lock-free RCU read)
    auto currentBuses = engine->buses_.load();

    // Clear all bus buffers
    for (auto& bus : *currentBuses) {
        int frames = std::min(numFrames, static_cast<int>(bus->buffer.size()) / 2);
        bus->clearBuffer(frames);
    }

    // Generate voices into their target bus buffers
    engine->generateSamples(numFrames, *currentBuses);

    // Mix clip playback into target bus buffers
    engine->mixPlaybacks(numFrames, *currentBuses);

    // Mix mic into target bus (if routed)
    int micBusId = engine->micBusId_.load(std::memory_order_relaxed);
    if (micBusId >= 0 && !engine->micMuted_.load(std::memory_order_relaxed)) {
        float micGain = engine->micMonitorGain_.load(std::memory_order_relaxed);
        uint64_t wp = engine->micPlaybackWritePos_.load(std::memory_order_acquire);
        uint64_t rp = engine->micPlaybackReadPos_.load(std::memory_order_relaxed);
        int cap = Engine::MIC_FIFO_SIZE;
        uint64_t available = wp - rp;

        int targetLatency = numFrames;
        if (available > static_cast<uint64_t>(cap - numFrames)) {
            rp = wp - targetLatency;
            available = targetLatency;
        }

        int toRead = static_cast<int>(std::min(available, static_cast<uint64_t>(numFrames)));

        // Find target bus
        Bus* micBus = nullptr;
        for (auto& bus : *currentBuses) {
            if (bus->id == micBusId) { micBus = bus.get(); break; }
        }
        if (micBus) {
            for (int i = 0; i < toRead; i++) {
                int idx = static_cast<int>((rp + i) % cap);
                float s = engine->micPlayback_[idx] * micGain;
                micBus->buffer[i * 2]     += s;
                micBus->buffer[i * 2 + 1] += s;
            }
        }
        engine->micPlaybackReadPos_.store(rp + toRead, std::memory_order_relaxed);
    }

    Bus* masterBus = nullptr;
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) { masterBus = bus.get(); break; }
    }

    // Process child buses: apply effects, then mix into parent + send
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) continue;  // master processed last

        engine->processBusEffects(*bus, numFrames);

        // Solo gate (see renderInternal): silenced buses skip the parent mix
        // and aux send but keep their effect tails running.
        bool audible = engine->busAudibleUnderSolo(*currentBuses, *bus);

        // Find parent and mix into it
        int parentId = bus->parentId.load(std::memory_order_relaxed);
        for (auto& parent : *currentBuses) {
            if (parent->id == parentId) {
                if (audible) engine->mixBusIntoParent(*bus, *parent, numFrames);
                break;
            }
        }

        // Bus-to-bus aux send (post-effects, post-fader)
        int busSendId = bus->sendBusId.load(std::memory_order_relaxed);
        float busSendAmt = bus->sendAmount.load(std::memory_order_relaxed);
        if (audible && busSendId >= 0 && busSendAmt > 0.0f) {
            for (auto& sendTarget : *currentBuses) {
                if (sendTarget->id == busSendId) {
                    mixBusSend(*bus, *sendTarget, busSendAmt, numFrames);
                    break;
                }
            }
        }
    }

    // Process master bus effects
    if (masterBus) {
        engine->processBusEffects(*masterBus, numFrames);
    }

    // Copy master bus to output buffer, apply master gain (smoothed) + limiter
    if (masterBus) {
        engine->smoothMasterGain_.set(engine->masterGain_.load(std::memory_order_relaxed));
        for (int i = 0; i < numFrames; i++) {
            float mg = engine->smoothMasterGain_.next();
            buffer[i * 2]     = masterBus->buffer[i * 2]     * mg;
            buffer[i * 2 + 1] = masterBus->buffer[i * 2 + 1] * mg;
        }
        engine->masterLimiter_.process(buffer, static_cast<size_t>(numFrames));
    } else {
        std::memset(buffer, 0, numFloats * sizeof(float));
    }
    engine->tapRecord(buffer, numFrames);
    {
        const uint64_t blockEnd = engine->samplesGenerated_.load(std::memory_order_relaxed);
        const uint64_t blockStart = blockEnd >= static_cast<uint64_t>(numFrames)
                                        ? blockEnd - static_cast<uint64_t>(numFrames) : 0;
        engine->tapMonitor(buffer, numFrames, blockStart);
    }

    // Mix mic monitor (direct-to-output, only when not routed through a bus)
    if (micBusId < 0 && !engine->micMuted_.load(std::memory_order_relaxed)) {
        float micGain = engine->micMonitorGain_.load(std::memory_order_relaxed);
        uint64_t wp = engine->micPlaybackWritePos_.load(std::memory_order_acquire);
        uint64_t rp = engine->micPlaybackReadPos_.load(std::memory_order_relaxed);
        int cap = Engine::MIC_FIFO_SIZE;
        uint64_t available = wp - rp;

        int targetLatency = numFrames;
        if (available > static_cast<uint64_t>(cap - numFrames)) {
            rp = wp - targetLatency;
            available = targetLatency;
        }

        int toRead = static_cast<int>(std::min(available, static_cast<uint64_t>(numFrames)));
        for (int i = 0; i < toRead; i++) {
            int idx = static_cast<int>((rp + i) % cap);
            float s = engine->micPlayback_[idx] * micGain;
            buffer[i * 2]     += s;
            buffer[i * 2 + 1] += s;
        }
        engine->micPlaybackReadPos_.store(rp + toRead, std::memory_order_relaxed);
    }

    std::memcpy(out, buffer, static_cast<size_t>(numFloats) * sizeof(float));

    // Mono mixdown to output ring buffer for analysis
    for (int i = 0; i < numFrames; i++) {
        buffer[i] = (buffer[i * 2] + buffer[i * 2 + 1]) * 0.5f;
    }
    engine->outputBuffer_.write(buffer, numFrames);
    engine->publishPlayoutClock(/*realtime=*/true);
}

void Engine::update()
{
    if (voiceCleanupNeeded_.exchange(false, std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(voiceWriteMutex_);
        reapFinishedVoicesLocked();
    }
    rcu_.reclaim();

    if (backend_) {
        backend_->pollEvents([this](const AudioDeviceEvent& ev) {
            static const char* const kinds[] = {"added", "removed", "default changed",
                                                "stream moved", "stream lost"};
            log(ev.kind == AudioDeviceEvent::Kind::StreamLost ? LogLevel::Warn : LogLevel::Info,
                "broaudio: %s device %s: %s%s%s",
                ev.direction == AudioDirection::Playback ? "playback" : "capture",
                kinds[static_cast<int>(ev.kind)], ev.deviceId.c_str(),
                ev.name.empty() ? "" : " - ", ev.name.c_str());
            if (ev.kind == AudioDeviceEvent::Kind::StreamLost) deviceLost_ = true;
            if (deviceEventFn_) deviceEventFn_(ev);
        });
    }
    // A lost stream does not come back by itself: reopen everything, now
    // and then every second until the device (the daemon) is back.
    if (deviceLost_ && initialized_) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= nextReopen_) {
            if (reopenDevice()) deviceLost_ = false;
            else nextReopen_ = now + std::chrono::seconds(1);
        }
    }
}

} // namespace broaudio
