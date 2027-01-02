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
    system_ = AudioSystem::create(config.backend, &error);
    if (!system_) {
        log(LogLevel::Error, "broaudio: no audio system: %s", error.c_str());
        return false;
    }
    if (!config.inputDevice.empty()) micInput_.device = config.inputDevice;

    {
        std::lock_guard<std::mutex> lock(micTapGate_->mu);
        micTapGate_->owner = this;
        micTapGate_->shuttingDown = false;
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
        auto createdMaster = master;

        auto list = std::make_shared<BusList>();
        list->push_back(std::move(master));
        buses_.store(std::move(list));
        syncBusJitTopology(*createdMaster);
    }

    // Pre-allocate scratch buffers
    outputScratch_.resize(MAX_SCRATCH_FRAMES * 2, 0.0f);
    initDistanceState(MAX_SCRATCH_FRAMES);

    // Initialize master gain smoother
    smoothMasterGain_.init(sampleRate_);
    smoothMasterGain_.snap(masterGain_.load(std::memory_order_relaxed));
    output_.init(sampleRate_, MAX_SCRATCH_FRAMES, rcu_);

    // Last: the callback may run before open() returns, and needs all of the
    // above.
    DeviceStreamConfig sc;
    sc.output.emplace();
    sc.output->device = config.outputDevice;
    sc.sampleRate = sampleRate_;
    sc.outputChannels = 2;
    sc.periodFrames = config.periodFrames;
    sc.appId = config.appId;
    sc.appName = config.appName;
    sc.streamName = "Output";
    sc.role = config.outputRole;
    sc.simulatedLatencySeconds = config.simulatedLatencySeconds;
    sc.onInputRevoked = [this](const std::string&) { micCapturing_ = micStarted_ = false; };
    stream_ = system_->open(sc, &Engine::deviceCallback, this, &error);
    if (!stream_) {
        log(LogLevel::Error, "broaudio: no output stream (%s): %s", system_->name(), error.c_str());
        system_.reset();
        return false;
    }

    initialized_ = true;
    log(LogLevel::Info, "broaudio: initialized %d Hz stereo via %s", sampleRate_, system_->name());
    return true;
}

double Engine::outputLatencySeconds() const
{
    return stream_ ? stream_->outputLatencySeconds() : 0.0;
}

double Engine::limiterLookaheadSeconds() const
{
    return output_.lookaheadSeconds();
}

int Engine::limiterLookaheadFrames() const
{
    return output_.lookaheadFrames();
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

double Engine::secondsUntilHeard() const noexcept
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return 1e-9 * static_cast<double>(heardNs_ - std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

void Engine::publishPlayoutClock(bool realtime) noexcept
{
    const double nowMs = steadyClockMs();
    const uint64_t samples = samplesGenerated_.load(std::memory_order_relaxed);
    // From now until the last of those samples is heard.
    const double device = heardNs_ ? secondsUntilHeard() : outputLatencySeconds();
    const double totalLat = std::max(0.0, device + limiterLookaheadSeconds() + outputLatencyOffsetSeconds());
    const uint32_t seq = clockSeq_.load(std::memory_order_relaxed);
    clockSeq_.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    clockSnap_.samplePos.store(samples, std::memory_order_relaxed);
    clockSnap_.sampleRate.store(sampleRate_, std::memory_order_relaxed);
    clockSnap_.steadyTimeMs.store(nowMs, std::memory_order_relaxed);
    clockSnap_.totalLatencySeconds.store(totalLat, std::memory_order_relaxed);
    clockSnap_.realtime.store(realtime, std::memory_order_relaxed);
    clockSeq_.store(seq + 2, std::memory_order_release);
}

PlayoutClockSnapshot Engine::playoutClockSnapshot() const
{
    PlayoutClockSnapshot snap{};
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint32_t s1 = clockSeq_.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        snap.samplePos = clockSnap_.samplePos.load(std::memory_order_relaxed);
        snap.sampleRate = clockSnap_.sampleRate.load(std::memory_order_relaxed);
        snap.steadyTimeMs = clockSnap_.steadyTimeMs.load(std::memory_order_relaxed);
        snap.totalLatencySeconds = clockSnap_.totalLatencySeconds.load(std::memory_order_relaxed);
        snap.realtime = clockSnap_.realtime.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s2 = clockSeq_.load(std::memory_order_relaxed);
        if (s1 == s2) {
            if (s1 == 0) {
                snap.samplePos = samplesGenerated_.load(std::memory_order_relaxed);
                snap.sampleRate = sampleRate_;
                snap.steadyTimeMs = steadyClockMs();
                snap.totalLatencySeconds = totalPlayoutLatencySeconds();
                snap.realtime = stream_ != nullptr;
            }
            return snap;
        }
    }
    snap.samplePos = samplesGenerated_.load(std::memory_order_relaxed);
    snap.sampleRate = sampleRate_;
    snap.steadyTimeMs = steadyClockMs();
    snap.totalLatencySeconds = totalPlayoutLatencySeconds();
    snap.realtime = stream_ != nullptr;
    return snap;
}

LimiterStats Engine::limiterStats() const
{
    return output_.limiterStats();
}

void Engine::resetLimiterStats()
{
    output_.resetLimiterStats();
}

double Engine::inputLatencySeconds() const
{
    return stream_ ? stream_->inputLatencySeconds() : 0.0;
}

const char* Engine::audioBackendName() const
{
    return system_ ? system_->name() : "none";
}

std::vector<DeviceInfo> Engine::audioDevices(DeviceFlow flow) const
{
    return system_ ? system_->devices(flow) : std::vector<DeviceInfo>{};
}

StreamSideInfo Engine::outputStreamInfo() const
{
    return stream_ ? stream_->outputInfo() : StreamSideInfo{};
}

StreamSideInfo Engine::inputStreamInfo() const
{
    return stream_ ? stream_->inputInfo() : StreamSideInfo{};
}

DeviceStreamStats Engine::outputStreamStats() const
{
    return stream_ ? stream_->stats() : DeviceStreamStats{};
}

void Engine::setAudioDeviceEventCallback(std::function<void(const DeviceEvent&)> fn)
{
    deviceEventFn_ = std::move(fn);
}

bool Engine::initHeadless()
{
    if (initialized_) return true;

    {
        std::lock_guard<std::mutex> lock(micTapGate_->mu);
        micTapGate_->owner = this;
        micTapGate_->shuttingDown = false;
    }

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
    output_.init(sampleRate_, MAX_SCRATCH_FRAMES, rcu_);

    initialized_ = true;
    log(LogLevel::Info, "broaudio: initialized headless %d Hz stereo (no audio device)", sampleRate_);
    return true;
}

void Engine::renderBlock(int numFrames)
{
    if (!initialized_ || numFrames <= 0) return;
    // The device's callback is the one driver of a live graph.
    if (stream_) return;

    // Master pause suspends the offline clock too — the host keeps calling
    // renderBlock on its own cadence, but nothing renders or advances, same
    // freeze-in-place semantics as the realtime callback.
    if (masterPaused_.load(std::memory_order_relaxed)) return;

    // Process in chunks up to scratch buffer size
    while (numFrames > 0) {
        const int chunk = std::min(numFrames, MAX_SCRATCH_FRAMES);
        // Reader scope for host-driven (no device) rendering.
        RcuDomain::ReadScope rcuScope(rcu_);
        renderChunk(nullptr, chunk);
        numFrames -= chunk;
    }
}

void Engine::addGraphSource(std::shared_ptr<GraphSource> source)
{
    std::lock_guard<std::mutex> lock(graphSourceMutex_);
    auto list = std::make_shared<GraphSourceList>(*graphSources_.load());
    list->push_back(std::move(source));
    graphSources_.store(std::move(list));
}

void Engine::removeGraphSource(const GraphSource* source)
{
    std::lock_guard<std::mutex> lock(graphSourceMutex_);
    auto list = std::make_shared<GraphSourceList>(*graphSources_.load());
    std::erase_if(*list, [&](const auto& s) { return s.get() == source; });
    graphSources_.store(std::move(list));
}

void Engine::mixGraphSources(float* masterBuf, int numFrames)
{
    auto sources = graphSources_.load();
    if (sources->empty()) return;
    // generateSamples has moved the clock past this block.
    const uint64_t end = samplesGenerated_.load(std::memory_order_relaxed);
    float* target = masterTarget(0, masterBuf);
    for (const auto& s : *sources) s->render(target, numFrames, end - static_cast<uint64_t>(numFrames));
}

void Engine::shutdown()
{
    // Stop disk-stream decode workers before tearing the device down —
    // they hold clip/playback refs and a resampler each.
    stopAllFileStreams();
    closeMic();
    {
        std::unique_lock<std::mutex> lock(micTapGate_->mu);
        micTapGate_->shuttingDown = true;
        micTapGate_->owner = nullptr;
        micTapGate_->cv.wait(lock, [this]() { return micTapGate_->inFlight == 0; });
    }
    std::vector<std::pair<MicTapId, uint64_t>> holdsToRelease;
    {
        std::lock_guard<std::mutex> lock(tapHoldsMu_);
        holdsToRelease.swap(tapHolds_);
    }
    for (auto& hold : holdsToRelease) releaseCapture(hold.second);
    jitCompiler_.shutdown();
    // Once this returns the callback is not running.
    stream_.reset();
    heardNs_ = 0;
    // Drop active mic taps and reclaim retired RCU snapshots, which may own
    // resamplers.
    {
        std::lock_guard<std::mutex> lock(micTapWriteMutex_);
        micTaps_.store(std::make_shared<const MicTapList>());
    }
    rcu_.reclaim();
    system_.reset();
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

void Engine::deviceCallback(void* userdata, const AudioBlock& block)
{
    auto* engine = static_cast<Engine*>(userdata);

    // The microphone first: what it says now is in this very block. Its taps
    // go on through a pause.
    if (block.in) engine->processMicSamples(block.in, block.frames);

    // Master pause: feed silence without touching the graph or advancing
    // samplesGenerated_ — voices, clips, and scheduled events freeze in
    // place and resume exactly where they stopped.
    if (engine->masterPaused_.load(std::memory_order_relaxed)) {
        std::memset(block.out, 0, static_cast<size_t>(block.frames) * 2 * sizeof(float));
        return;
    }

    // Reader scope: brackets every RCU load on the audio thread so writers
    // can safely retire old snapshots without freeing them out from under us.
    RcuDomain::ReadScope rcuScope(engine->rcu_);

    // Chunk to MAX_SCRATCH_FRAMES so we never need to allocate on the audio
    // thread. Bus buffers are sized for MAX_SCRATCH_FRAMES, so this is also
    // a hard ceiling on what the pipeline can process per pass.
    for (int done = 0; done < block.frames;) {
        const int chunk = std::min(block.frames - done, MAX_SCRATCH_FRAMES);
        engine->micBlock_ = block.in ? block.in + done : nullptr;
        done += chunk;
        engine->heardNs_ = block.outTimeNs + static_cast<int64_t>(1e9 * done / engine->sampleRate_);
        engine->renderChunk(block.out + static_cast<size_t>(done - chunk) * 2, chunk);
    }
    engine->micBlock_ = nullptr;
}

void Engine::mixMic(float* stereo, int numFrames) const
{
    if (!micBlock_ || micMuted_.load(std::memory_order_relaxed)) return;
    const float gain = micMonitorGain_.load(std::memory_order_relaxed);
    for (int i = 0; i < numFrames; ++i) {
        stereo[i * 2]     += micBlock_[i] * gain;
        stereo[i * 2 + 1] += micBlock_[i] * gain;
    }
}

void Engine::renderChunk(float* out, int numFrames)
{
    // numFrames is at most MAX_SCRATCH_FRAMES, which the scratch and the bus
    // buffers are sized for.
    float* buffer = outputScratch_.data();

    // Load bus list (lock-free RCU read)
    auto currentBuses = buses_.load();

    for (auto& bus : *currentBuses) {
        int frames = std::min(numFrames, static_cast<int>(bus->buffer.size()) / 2);
        bus->clearBuffer(frames);
    }
    output_.beginBlock(numFrames);

    // Voices and clip playbacks into their target bus buffers. This is what
    // moves the clock (samplesGenerated_).
    generateSamples(numFrames, *currentBuses);
    mixPlaybacks(numFrames, *currentBuses);

    // The microphone, into the bus it is routed to
    const int micBusId = micBusId_.load(std::memory_order_relaxed);
    if (out && micBusId >= 0)
        for (auto& bus : *currentBuses)
            if (bus->id == micBusId) mixMic(bus->buffer.data(), numFrames);

    Bus* masterBus = nullptr;
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) { masterBus = bus.get(); break; }
    }

    // Process child buses: apply effects, then mix into parent + send
    for (auto& bus : *currentBuses) {
        if (bus->id == MASTER_BUS_ID) continue;  // master processed last
        processBusEffects(*bus, numFrames);
        mixChildBus(*currentBuses, *bus, numFrames);
    }

    if (masterBus) {
        mixGraphSources(masterBus->buffer.data(), numFrames);
        // The groups' sums into master, then master's own effects
        output_.mixGroups(masterBus->buffer.data(), numFrames);
        processBusEffects(*masterBus, numFrames);

        // Master gain (smoothed), then the output stage
        smoothMasterGain_.set(masterGain_.load(std::memory_order_relaxed));
        for (int i = 0; i < numFrames; i++) {
            float mg = smoothMasterGain_.next();
            buffer[i * 2]     = masterBus->buffer[i * 2]     * mg;
            buffer[i * 2 + 1] = masterBus->buffer[i * 2 + 1] * mg;
        }
        output_.process(buffer, numFrames);
    } else {
        std::memset(buffer, 0, static_cast<size_t>(numFrames) * 2 * sizeof(float));
    }

    tapRecord(buffer, numFrames);
    {
        const uint64_t blockEnd = samplesGenerated_.load(std::memory_order_relaxed);
        const uint64_t blockStart = blockEnd >= static_cast<uint64_t>(numFrames)
                                        ? blockEnd - static_cast<uint64_t>(numFrames) : 0;
        tapMonitor(buffer, numFrames, blockStart);
    }

    if (out) {
        // Routed nowhere the microphone goes straight to the output, past the
        // limiter's lookahead: the least delay.
        if (micBusId < 0) mixMic(buffer, numFrames);
        std::memcpy(out, buffer, static_cast<size_t>(numFrames) * 2 * sizeof(float));
    }

    // Mono mixdown to output ring buffer for analysis
    for (int i = 0; i < numFrames; i++) {
        buffer[i] = (buffer[i * 2] + buffer[i * 2 + 1]) * 0.5f;
    }
    outputBuffer_.write(buffer, numFrames);
    publishPlayoutClock(/*realtime=*/out != nullptr);
}

void Engine::update()
{
    if (voiceCleanupNeeded_.exchange(false, std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(voiceWriteMutex_);
        reapFinishedVoicesLocked();
    }
    rcu_.reclaim();

    if (system_) {
        system_->pollEvents([this](const DeviceEvent& ev) {
            if (deviceEventFn_) deviceEventFn_(ev);
        });
    }
}

} // namespace broaudio
