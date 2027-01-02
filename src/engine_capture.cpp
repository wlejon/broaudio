// Microphone capture, multi-consumer mic
// taps (resample + AGC + chunking), output recording, and spectrum analysis.

#include "broaudio/engine.h"
#include "broaudio/capture_gate.h"
#include "broaudio/log.h"
#include "broaudio/dsp/fft.h"
#include "broaudio/dsp/stream_resampler.h"

#include <cmath>
#include <cstring>
#include <algorithm>

namespace broaudio {

// ---------------------------------------------------------------------------
// Microphone capture
// ---------------------------------------------------------------------------

namespace {

CaptureGate& captureGate() {
    static CaptureGate g;
    return g;
}

struct Holder {
    CaptureHolder hold;
    CaptureReleaser release;
};

Holder& captureHolder() {
    static Holder h;
    return h;
}

} // namespace

void setCaptureGate(CaptureGate gate) { captureGate() = std::move(gate); }

std::string checkCaptureGate(const std::string& what) {
    const CaptureGate& g = captureGate();
    return g ? g(what) : std::string();
}

void setCaptureHolder(CaptureHolder hold, CaptureReleaser release) {
    captureHolder() = Holder{std::move(hold), std::move(release)};
}

uint64_t holdCapture(const std::string& what, CaptureRevoke revoke) {
    const Holder& h = captureHolder();
    return h.hold ? h.hold(what, std::move(revoke)) : 0;
}

void releaseCapture(uint64_t& token) {
    if (token == 0) return;
    const Holder& h = captureHolder();
    if (h.release) h.release(token);
    token = 0;
}

bool Engine::startMicCapture()
{
    micStarted_ = openMic();
    return micStarted_;
}

void Engine::stopMicCapture()
{
    micStarted_ = false;
    closeMicIfUnused();
}

bool Engine::openMic()
{
    if (micCapturing_) return true;
    // A headless engine has no devices, and the mic stays closed: a headless
    // run never claims the machine's sound hardware (offline mic input goes
    // through injectMicSamples).
    if (!stream_) return false;
    if (system_->devices(DeviceFlow::Input).empty()) {
        log(LogLevel::Warn, "broaudio: there is no microphone");
        return false;
    }
    // Before the input, which may be revoked as soon as it is given.
    micCapturing_ = true;
    if (!stream_->setInput(micInput_)) micCapturing_ = false;   // (says why itself)
    return micCapturing_;
}

void Engine::closeMic()
{
    micStarted_ = false;
    if (!micCapturing_.exchange(false)) return;
    if (stream_) stream_->setInput(std::nullopt);
}

void Engine::closeMicIfUnused()
{
    if (micStarted_) return;
    std::shared_ptr<const MicTapList> taps;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        taps = micTaps_.load();
    }
    for (auto& t : *taps)
        if (t->cfg.live) return;
    closeMic();
}

void Engine::setMicInput(const StreamInput& input)
{
    micInput_ = input;
    micInput_.channels = 1;
    if (micCapturing_ && !stream_->setInput(micInput_)) closeMic();
}

void Engine::processMicSamples(const float* buffer, int samplesGot)
{
    if (samplesGot <= 0) return;

    // Fan out to multi-consumer taps first, before the analysis ring, so wake-word and ASR consumers see samples with minimum
    // latency. Runs under one RCU read scope.
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        dispatchMicTaps(buffer, samplesGot);
    }

    // Analysis ring — SPSC-safe via AnalysisBuffer's atomic writePos_.
    micBuffer_.write(buffer, samplesGot);
}

// ---------------------------------------------------------------------------
// Mic taps (multi-consumer dispatch with per-tap resample + AGC + chunking)
// ---------------------------------------------------------------------------

void Engine::injectMicSamples(const float* samples, int numSamples)
{
    if (numSamples <= 0 || !samples) return;
    // Tap dispatch only — no analysis-ring write, so this never
    // races the SPSC publication the device callback relies on. The
    // caller guarantees no live capture is running concurrently (see header).
    RcuDomain::ReadScope rcuScope(rcu_);
    dispatchMicTaps(samples, numSamples);
}

EngineMicTap::~EngineMicTap()
{
    delete resampler;
    resampler = nullptr;
}

MicTapId Engine::addMicTap(const MicTapConfig& cfg, MicTapCallback cb)
{
    if (!cb) return kInvalidMicTapId;
    if (cfg.targetRate < 0 || cfg.chunkFrames < 0) return kInvalidMicTapId;
    // A tap is the microphone's samples, whether the device is open or a
    // headless run injects them.
    if (std::string refused = checkCaptureGate("record from the microphone"); !refused.empty()) {
        log(LogLevel::Warn, "broaudio: microphone tap refused: %s", refused.c_str());
        return kInvalidMicTapId;
    }

    auto tap = std::make_shared<MicTap>();
    tap->cfg      = cfg;
    tap->callback = std::move(cb);
    tap->agc.setConfig(cfg.agcCfg);

    const int engineRate    = sampleRate_;
    const bool needResample =
        (cfg.targetRate > 0 && cfg.targetRate != engineRate);
    tap->effectiveRate = needResample ? cfg.targetRate : engineRate;

    if (needResample) {
        tap->resampler = StreamResampler::create(1, engineRate, cfg.targetRate).release();
        if (!tap->resampler) {
            log(LogLevel::Error, "broaudio: addMicTap: could not create a %d -> %d Hz resampler",
                engineRate, cfg.targetRate);
            return kInvalidMicTapId;
        }
    }

    MicTapId id = kInvalidMicTapId;
    {
        // COW publish: copy the current list, append, store.
        std::lock_guard<std::mutex> lock(micTapWriteMutex_);
        tap->id = nextMicTapId_++;
        id = tap->id;
        auto current = micTaps_.load();
        auto next = std::make_shared<MicTapList>(*current);
        next->push_back(tap);
        micTaps_.store(std::shared_ptr<const MicTapList>(std::move(next)));
    }
    std::weak_ptr<MicTapGate> weakGate = micTapGate_;
    if (uint64_t held = holdCapture("record from the microphone", [weakGate, id](const std::string& refusal) {
            auto gate = weakGate.lock();
            if (!gate) return;
            Engine* owner = nullptr;
            {
                std::lock_guard<std::mutex> lock(gate->mu);
                if (!gate->owner || gate->shuttingDown) return;
                owner = gate->owner;
                ++gate->inFlight;
            }
            owner->revokeMicTap(id, refusal);
            {
                std::lock_guard<std::mutex> lock(gate->mu);
                --gate->inFlight;
            }
            gate->cv.notify_all();
        })) {
        bool keepHold = false;
        {
            std::lock_guard<std::mutex> wlock(micTapWriteMutex_);
            auto current = micTaps_.load();
            bool stillPresent = false;
            for (const auto& t : *current) {
                if (t->id == id) { stillPresent = true; break; }
            }
            bool shuttingDown = false;
            {
                std::lock_guard<std::mutex> glock(micTapGate_->mu);
                shuttingDown = micTapGate_->shuttingDown;
            }
            if (stillPresent && !shuttingDown) {
                std::lock_guard<std::mutex> hlock(tapHoldsMu_);
                tapHolds_.emplace_back(id, held);
                keepHold = true;
            }
        }
        if (!keepHold) {
            releaseCapture(held);
            return kInvalidMicTapId;
        }
    }
    if (cfg.live) openMic();
    return id;
}

void Engine::revokeMicTap(MicTapId id, const std::string& refusal)
{
    {
        std::lock_guard<std::mutex> lock(tapHoldsMu_);
        tapHolds_.erase(std::remove_if(tapHolds_.begin(), tapHolds_.end(),
                                       [id](const auto& h) { return h.first == id; }),
                        tapHolds_.end());
    }
    std::function<void(const std::string&)> onRevoked;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        auto taps = micTaps_.load();
        for (auto& t : *taps)
            if (t->id == id) onRevoked = t->cfg.onRevoked;
    }
    log(LogLevel::Warn, "broaudio: microphone tap removed: %s", refusal.c_str());
    if (onRevoked) onRevoked(refusal);
    removeMicTap(id);
}

void Engine::removeMicTap(MicTapId id)
{
    if (id == kInvalidMicTapId) return;
    uint64_t token = 0;
    {
        std::lock_guard<std::mutex> lock(tapHoldsMu_);
        for (auto it = tapHolds_.begin(); it != tapHolds_.end(); ++it) {
            if (it->first != id) continue;
            token = it->second;
            tapHolds_.erase(it);
            break;
        }
    }
    releaseCapture(token);
    bool removed = false;
    {
        std::lock_guard<std::mutex> lock(micTapWriteMutex_);
        auto current = micTaps_.load();
        auto next = std::make_shared<MicTapList>();
        next->reserve(current->size());
        for (auto& t : *current) {
            if (t->id != id) next->push_back(t);
        }
        if (next->size() != current->size()) {
            micTaps_.store(std::shared_ptr<const MicTapList>(std::move(next)));
            removed = true;
        }
    }
    if (!removed) return;  // not found
    // The removed tap's shared_ptr drops off the list here. Any audio-thread
    // callback that captured an old snapshot still holds it through the
    // ReadScope; once that scope ends and QSBR observes a quiescent state,
    // the MicTap destructor runs and frees the resampler.
    closeMicIfUnused();
}

MicTapStats Engine::getMicTapStats(MicTapId id) const
{
    MicTapStats stats{};
    if (id == kInvalidMicTapId) return stats;
    std::shared_ptr<const MicTapList> list;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        list = micTaps_.load();
    }
    for (auto& t : *list) {
        if (t->id != id) {
            continue;
        }
        stats.framesDelivered  = t->framesDelivered.load(std::memory_order_relaxed);
        stats.samplesDelivered = t->samplesDelivered.load(std::memory_order_relaxed);
        stats.rollingPeak      = t->rollingPeakX10000.load(std::memory_order_relaxed) / 10000.0f;
        break;
    }
    return stats;
}

void Engine::dispatchMicTaps(const float* samples, int numSamples)
{
    auto list = micTaps_.load(std::memory_order_acquire);
    if (!list || list->empty()) return;
    for (auto& tap : *list) {
        deliverTapChunk(*tap, samples, numSamples);
    }
}

void Engine::deliverTapChunk(MicTap& tap, const float* samples, int numSamples)
{
    // Stage 1: resample into a tap-local buffer (or pass-through).
    const float* feed = samples;
    int          feedN = numSamples;

    if (tap.resampler) {
        tap.resampler->put(samples, numSamples);
        const int availSamples = tap.resampler->available();
        if (availSamples <= 0) return;
        if (static_cast<int>(tap.scratch.size()) < availSamples) {
            tap.scratch.resize(static_cast<std::size_t>(availSamples));
        }
        const int got = tap.resampler->get(tap.scratch.data(), availSamples);
        if (got <= 0) return;
        feed = tap.scratch.data();
        feedN = got;
    }

    // Stage 2: AGC (in-place — promote pass-through samples to scratch first
    // so we never mutate the caller's buffer).
    if (tap.cfg.agc) {
        if (feed != tap.scratch.data()) {
            if (static_cast<int>(tap.scratch.size()) < feedN) {
                tap.scratch.resize(static_cast<std::size_t>(feedN));
            }
            std::memcpy(tap.scratch.data(), feed,
                        static_cast<std::size_t>(feedN) * sizeof(float));
            feed = tap.scratch.data();
        }
        tap.agc.apply(tap.scratch.data(), feedN, tap.effectiveRate);
    }

    // Stage 3: dispatch in chunkFrames-sized slices, or one shot.
    auto recordStats = [&tap](const float* s, int n) {
        float p = 0.0f;
        for (int i = 0; i < n; ++i) {
            float a = std::fabs(s[i]);
            if (a > p) p = a;
        }
        int pk = static_cast<int>(p * 10000.0f);
        int prev = tap.rollingPeakX10000.load(std::memory_order_relaxed);
        while (pk > prev &&
               !tap.rollingPeakX10000.compare_exchange_weak(prev, pk)) {}
        tap.framesDelivered.fetch_add(1, std::memory_order_relaxed);
        tap.samplesDelivered.fetch_add(
            static_cast<std::uint64_t>(n), std::memory_order_relaxed);
    };

    if (tap.cfg.chunkFrames <= 0) {
        recordStats(feed, feedN);
        tap.callback(feed, feedN);
        return;
    }

    const int chunk = tap.cfg.chunkFrames;
    // Append to the tap's chunk buffer, then emit complete chunks.
    const std::size_t prevSize = tap.chunkBuf.size();
    tap.chunkBuf.resize(prevSize + static_cast<std::size_t>(feedN));
    std::memcpy(tap.chunkBuf.data() + prevSize, feed,
                static_cast<std::size_t>(feedN) * sizeof(float));

    std::size_t offset = 0;
    while (tap.chunkBuf.size() - offset >= static_cast<std::size_t>(chunk)) {
        const float* p = tap.chunkBuf.data() + offset;
        recordStats(p, chunk);
        tap.callback(p, chunk);
        offset += static_cast<std::size_t>(chunk);
    }
    if (offset > 0) {
        const std::size_t remaining = tap.chunkBuf.size() - offset;
        std::memmove(tap.chunkBuf.data(),
                     tap.chunkBuf.data() + offset,
                     remaining * sizeof(float));
        tap.chunkBuf.resize(remaining);
    }
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

void Engine::startRecording(int channels, double maxSeconds)
{
    channels = channels >= 2 ? 2 : 1;
    if (!(maxSeconds > 0.0)) maxSeconds = 60.0;
    double wantFrames = std::ceil(maxSeconds * static_cast<double>(sampleRate_));
    double capFrames = static_cast<double>(MAX_RECORD_SAMPLES / static_cast<size_t>(channels));
    uint64_t frames = static_cast<uint64_t>(std::max(1.0, std::min(wantFrames, capFrames)));

    recording_.store(false, std::memory_order_release);
    std::shared_ptr<RecordTap> tap;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        tap = recordTap_.load();
    }
    if (!tap || tap->channels != channels || tap->frames != frames) {
        auto fresh = std::make_shared<RecordTap>();
        fresh->channels = channels;
        fresh->frames = frames;
        fresh->ring.assign(static_cast<size_t>(frames) * static_cast<size_t>(channels), 0.0f);
        std::lock_guard<std::mutex> lock(mediaWriteMutex_);
        recordTap_.store(std::move(fresh));
    }
    recordStartPos_.store(recordWritePos_.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
    recording_.store(true, std::memory_order_release);
}

void Engine::tapRecord(const float* stereo, int numFrames)
{
    if (!recording_.load(std::memory_order_relaxed)) return;
    auto tap = recordTap_.load();
    if (!tap || tap->frames == 0) return;
    uint64_t wp = recordWritePos_.load(std::memory_order_relaxed);
    float* ring = tap->ring.data();
    const uint64_t cap = tap->frames;
    if (tap->channels == 2) {
        for (int i = 0; i < numFrames; i++) {
            size_t at = static_cast<size_t>((wp + i) % cap) * 2;
            ring[at] = stereo[i * 2];
            ring[at + 1] = stereo[i * 2 + 1];
        }
    } else {
        for (int i = 0; i < numFrames; i++) {
            ring[static_cast<size_t>((wp + i) % cap)] = (stereo[i * 2] + stereo[i * 2 + 1]) * 0.5f;
        }
    }
    recordWritePos_.store(wp + numFrames, std::memory_order_release);
}

void Engine::stopRecording()
{
    recording_.store(false, std::memory_order_release);

    std::shared_ptr<RecordTap> tap;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        tap = recordTap_.load();
    }
    uint64_t endPos = recordWritePos_.load(std::memory_order_acquire);
    uint64_t startPos = recordStartPos_.load(std::memory_order_relaxed);
    if (!tap || endPos <= startPos) {
        recordOutput_.clear();
        return;
    }
    uint64_t count = endPos - startPos;
    if (count > tap->frames) {
        startPos = endPos - tap->frames;
        count = tap->frames;
    }
    const int ch = tap->channels;
    recordOutputChannels_ = ch;
    recordOutput_.resize(static_cast<size_t>(count) * static_cast<size_t>(ch));
    for (uint64_t i = 0; i < count; i++) {
        size_t from = static_cast<size_t>((startPos + i) % tap->frames) * static_cast<size_t>(ch);
        for (int c = 0; c < ch; c++) recordOutput_[static_cast<size_t>(i) * ch + c] = tap->ring[from + c];
    }
}

void Engine::startMonitorTap(double maxSeconds)
{
    if (!(maxSeconds > 0.0)) maxSeconds = 60.0;
    const double wantFrames = std::ceil(maxSeconds * static_cast<double>(sampleRate_));
    const double capFrames = static_cast<double>(MAX_RECORD_SAMPLES / 2);
    const uint64_t frames = static_cast<uint64_t>(std::max(1.0, std::min(wantFrames, capFrames)));

    monitorActive_.store(false, std::memory_order_release);
    std::shared_ptr<EngineMonitorTap> tap;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        tap = monitorTap_.load();
    }
    if (!tap || tap->capacityFrames != frames) {
        auto fresh = std::make_shared<EngineMonitorTap>();
        fresh->capacityFrames = frames;
        fresh->ring.assign(static_cast<size_t>(frames) * 2, 0.0f);
        // A mark per block, down to blocks of 32 frames.
        fresh->marks.resize(static_cast<size_t>(frames / 32) + 16);
        std::lock_guard<std::mutex> lock(mediaWriteMutex_);
        monitorTap_.store(std::move(fresh));
    } else {
        tap->markCount = 0;
    }
    const uint64_t nowSample = samplesGenerated_.load(std::memory_order_acquire);
    monitorStartSample_.store(nowSample, std::memory_order_relaxed);
    monitorEndSample_.store(nowSample, std::memory_order_relaxed);
    monitorActive_.store(true, std::memory_order_release);
}

void Engine::tapMonitor(const float* stereo, int numFrames, uint64_t blockStart)
{
    if (!monitorActive_.load(std::memory_order_acquire) || numFrames <= 0) return;
    auto tap = monitorTap_.load();
    if (!tap || tap->capacityFrames == 0) return;
    const uint64_t cap = tap->capacityFrames;
    float* ring = tap->ring.data();
    const uint64_t startSample = monitorStartSample_.load(std::memory_order_relaxed);
    const uint64_t blockEnd = blockStart + static_cast<uint64_t>(numFrames);
    if (blockEnd <= startSample) return;
    // If startSample raced slightly behind blockStart on first chunk, snap startSample forward.
    uint64_t curEnd = monitorEndSample_.load(std::memory_order_relaxed);
    if (curEnd == startSample && blockStart > startSample) {
        monitorStartSample_.store(blockStart, std::memory_order_relaxed);
    }
    const uint64_t copyFrom = std::max(blockStart, startSample);
    const int skip = static_cast<int>(copyFrom - blockStart);
    const int count = numFrames - skip;
    for (int i = 0; i < count; ++i) {
        const size_t at = static_cast<size_t>((copyFrom + static_cast<uint64_t>(i)) % cap) * 2;
        ring[at]     = stereo[(skip + i) * 2];
        ring[at + 1] = stereo[(skip + i) * 2 + 1];
    }
    // By when it is heard, which the device tells, not by when we happened to
    // run: less the delay the capture reports beside it.
    double leftMs = steadyClockMs();
    if (heardNs_) {
        const double delay = secondsUntilHeard();
        if (tap->markCount == 0) tap->latencySeconds = delay;
        leftMs += 1e3 * (delay - tap->latencySeconds);
    }
    tap->marks[static_cast<size_t>(tap->markCount++ % tap->marks.size())] = {blockEnd, leftMs};
    monitorEndSample_.store(blockEnd, std::memory_order_release);
}

std::vector<MonitorSpan> fitMonitorSpans(const std::vector<MonitorBlockMark>& marks,
                                         uint64_t startSample, int sampleRate)
{
    // Time the device lost in one go, beyond what reading a block late explains.
    constexpr double kLostMs = 10.0;
    std::vector<MonitorSpan> spans;
    if (marks.empty() || sampleRate <= 0) return spans;
    const double msPerSample = 1000.0 / static_cast<double>(sampleRate);
    // A mark's reading of when sample 0 would have left, had no time been lost.
    auto origin = [&](const MonitorBlockMark& m) {
        return m.steadyMs - static_cast<double>(m.endSample) * msPerSample;
    };

    // Backwards: lateness comes off again by a later mark, lost time never does.
    double at = origin(marks.back());
    for (size_t i = marks.size() - 1; i-- > 0;) {
        const double o = origin(marks[i]);
        if (o < at - kLostMs) {
            const uint64_t from = marks[i].endSample;
            spans.push_back({from, at + static_cast<double>(from) * msPerSample});
            at = o;
        } else {
            at = std::min(at, o);
        }
    }
    spans.push_back({startSample, at + static_cast<double>(startSample) * msPerSample});
    std::reverse(spans.begin(), spans.end());
    return spans;
}

bool Engine::stopMonitorTap(MonitorCapture& out)
{
    out = MonitorCapture{};
    monitorActive_.store(false, std::memory_order_release);

    out.sampleRate = sampleRate_;
    out.clock = playoutClockSnapshot();
    std::shared_ptr<EngineMonitorTap> tap;
    {
        RcuDomain::ReadScope rcuScope(rcu_);
        tap = monitorTap_.load();
    }
    const double device = tap && tap->markCount && out.clock.realtime ? tap->latencySeconds : outputLatencySeconds();
    out.deviceLatencySeconds = std::max(0.0, device + outputLatencyOffsetSeconds());
    const uint64_t endSample = monitorEndSample_.load(std::memory_order_acquire);
    uint64_t startSample = monitorStartSample_.load(std::memory_order_acquire);
    if (!tap || tap->capacityFrames == 0 || endSample <= startSample) {
        out.startSample = startSample;
        return false;
    }
    uint64_t count = endSample - startSample;
    if (count > tap->capacityFrames) {
        startSample = endSample - tap->capacityFrames;
        count = tap->capacityFrames;
    }
    out.startSample = startSample;
    out.stereo.resize(static_cast<size_t>(count) * 2);
    for (uint64_t i = 0; i < count; ++i) {
        const size_t from = static_cast<size_t>((startSample + i) % tap->capacityFrames) * 2;
        out.stereo[static_cast<size_t>(i) * 2]     = tap->ring[from];
        out.stereo[static_cast<size_t>(i) * 2 + 1] = tap->ring[from + 1];
    }
    if (out.clock.realtime) {
        const uint64_t have = std::min<uint64_t>(tap->markCount, tap->marks.size());
        std::vector<MonitorBlockMark> marks;
        marks.reserve(static_cast<size_t>(have));
        for (uint64_t i = tap->markCount - have; i < tap->markCount; ++i) {
            const MonitorBlockMark& m = tap->marks[static_cast<size_t>(i % tap->marks.size())];
            if (m.endSample > startSample && m.endSample <= endSample) marks.push_back(m);
        }
        out.spans = fitMonitorSpans(marks, startSample, out.sampleRate);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Spectrum analysis
// ---------------------------------------------------------------------------

std::vector<float> Engine::getSpectrum(int numBins) const
{
    if (numBins <= 0 || numBins > 8192) return {};

    // numBins is the count of magnitude bins to fill, all spanning
    // [0, Nyquist] — i.e. the Web Audio convention where bin k represents
    // frequency k * sampleRate / fftSize for an FFT of size 2 * numBins.
    // Choose the smallest power-of-2 FFT that yields at least numBins of
    // unique magnitudes.
    int n = 1;
    while (n < numBins * 2) n <<= 1;
    if (n > 16384) n = 16384;

    std::vector<float> real(n, 0.0f);
    std::vector<float> imag(n, 0.0f);

    outputBuffer_.readLatest(real.data(), n);

    // Apply Hann window
    for (int i = 0; i < n; i++) {
        float w = 0.5f * (1.0f - std::cos(2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(n)));
        real[i] *= w;
    }

    fft(real.data(), imag.data(), n);

    int outBins = std::min(n / 2, numBins);
    std::vector<float> result(static_cast<size_t>(numBins), 0.0f);
    // Factor 1/n outside sqrt(re^2 + im^2): saves two multiplies per bin and
    // avoids an MSVC /O2 auto-vectorizer ICE on sqrt((re*invN)^2 + (im*invN)^2).
    const float scale = 2.0f / static_cast<float>(n);
    for (int i = 0; i < outBins; i++) {
        const float re = real[i];
        const float im = imag[i];
        result[i] = std::sqrt(re * re + im * im) * scale;
    }

    return result;
}

} // namespace broaudio
