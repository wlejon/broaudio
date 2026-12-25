#include "broaudio/voice_capture.h"

#include "reference_line.h"

#include "broaudio/core/ring_buffer.h"
#include "broaudio/dsp/stream_resampler.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace broaudio {

namespace {

constexpr int kRate = VoiceProcessor::kSampleRate;
constexpr int kBlockFrames = VoiceProcessor::kBlockFrames;

// Written by one thread, read by any.
class Level {
public:
    void add(const float* x, int frames, int channels)
    {
        float peak = 0.0f, sum = 0.0f;
        const int n = frames * channels;
        for (int i = 0; i < n; ++i) {
            peak = std::max(peak, std::fabs(x[i]));
            sum += x[i] * x[i];
        }
        for (float was = peak_.load(std::memory_order_relaxed);
             peak > was && !peak_.compare_exchange_weak(was, peak, std::memory_order_relaxed);) {}
        if (n == 0) return;
        const float a = std::min(1.0f, static_cast<float>(frames) / (0.1f * kRate));
        const float power = power_.load(std::memory_order_relaxed);
        power_.store(power + a * (sum / static_cast<float>(n) - power), std::memory_order_relaxed);
    }
    float takePeak() { return peak_.exchange(0.0f, std::memory_order_relaxed); }
    float rms() const { return std::sqrt(power_.load(std::memory_order_relaxed)); }

private:
    std::atomic<float> peak_{0.0f}, power_{0.0f};
};

// Blocks with their times, from a device's thread to the capture's.
struct Handover {
    struct Head {
        int64_t timeNs = 0;
        int frames = 0;
    };
    explicit Handover(int channels) : samples(static_cast<size_t>(1 << 15) * channels), heads(1024), channels(channels) {}

    RingBuffer<float> samples;
    RingBuffer<Head> heads;
    const int channels;
    std::atomic<uint64_t> lost{0};

    // Device thread.
    void put(const float* in, int frames, int64_t timeNs)
    {
        const size_t n = static_cast<size_t>(frames) * channels;
        if (samples.availableWrite() < n || heads.availableWrite() < 1) {
            lost.fetch_add(static_cast<uint64_t>(frames), std::memory_order_relaxed);
            return;
        }
        samples.push(in, n);
        heads.push(Head{timeNs, frames});
    }
};

} // namespace

struct VoiceCapture::Impl {
    explicit Impl(const VoiceCaptureConfig& c)
        : channels(c.channels), rate(c.sampleRate), mic(c.channels), played(1), processor(c.settings)
        , ready(static_cast<size_t>(c.sampleRate / 2) * c.channels)
    {
        if (rate != kRate) resampler = StreamResampler::create(channels, kRate, rate);
        block.resize(static_cast<size_t>(kBlockFrames) * channels);
        taken.resize(static_cast<size_t>(kMostTaken) * channels);
        // A block of ours at the highest rate a stream has.
        converted.resize(static_cast<size_t>(kMostTaken) * channels);
        thread = std::thread([this] { run(); });
    }
    ~Impl()
    {
        // (The streams that wake it are gone.)
        ending.store(true, std::memory_order_relaxed);
        wake();
        thread.join();
    }

    static constexpr int kMostTaken = 2048;
    // What was played arrives in periods of up to 10 ms, so the newest of it is
    // not there yet when the microphone's block is. This much older sound is
    // read instead; the processor makes the microphone wait longer than that.
    static constexpr int64_t kBehindNs = 13'000'000;

    const int channels;
    const int rate;
    Handover mic, played;
    std::atomic<uint32_t> signal{0};
    std::atomic<bool> ending{false};

    // The capture's thread.
    VoiceProcessor processor;
    voice::ReferenceLine line;
    std::unique_ptr<StreamResampler> resampler;
    std::vector<float> block, taken, converted;
    int filled = 0;                 // frames in `block`
    int64_t nextNs = 0;             // when the next frame of the microphone was heard

    std::mutex sinksMutex;          // sinks; never a device's thread
    std::vector<std::pair<uint64_t, Sink>> sinks;
    uint64_t nextSink = 1;

    RingBuffer<float> ready;        // for read()
    std::atomic<bool> reading{false}, overrun{false};
    std::atomic<uint64_t> unread{0};

    std::atomic<bool> referred{false};
    Level level;

    std::thread thread;

    // The opener's.
    std::shared_ptr<AudioSystem> system;
    std::unique_ptr<DeviceStream> micStream, playedStream;
    std::string playedFrom;
    StreamInput::Processing processing = StreamInput::Processing::Default;
    bool bySystem = false;          // the system's canceller was asked for

    void wake()
    {
        signal.fetch_add(1, std::memory_order_release);
        signal.notify_one();
    }
    static void hear(void* user, const AudioBlock& b)
    {
        auto* d = static_cast<Impl*>(user);
        if (!b.in) return;
        d->mic.put(b.in, b.frames, b.inTimeNs);
        d->wake();
    }
    static void overhear(void* user, const AudioBlock& b)
    {
        // (Taken along when the microphone's next block is.)
        if (b.in) static_cast<Impl*>(user)->played.put(b.in, b.frames, b.inTimeNs);
    }

    void run()
    {
        while (true) {
            const uint32_t seen = signal.load(std::memory_order_acquire);
            if (ending.load(std::memory_order_relaxed)) return;
            takePlayed();
            takeMic();
            signal.wait(seen, std::memory_order_acquire);
        }
    }

    void takePlayed()
    {
        for (Handover::Head h; played.heads.pop(h);) {
            for (int left = h.frames; left > 0;) {
                const int n = std::min(left, kMostTaken);
                played.samples.pop(converted.data(), static_cast<size_t>(n));
                line.push(converted.data(), n, h.timeNs + (h.frames - left) * int64_t{1000000} / 48);
                left -= n;
            }
        }
    }

    void takeMic()
    {
        for (Handover::Head h; mic.heads.pop(h);) {
            // The times of blocks jitter; the sound does not.
            const int64_t off = h.timeNs - nextNs;
            nextNs = off > 10'000'000 || off < -10'000'000 ? h.timeNs : nextNs + off / 32;
            for (int left = h.frames; left > 0;) {
                const int n = std::min(left, kBlockFrames - filled);
                mic.samples.pop(block.data() + static_cast<size_t>(filled) * channels, static_cast<size_t>(n) * channels);
                filled += n;
                left -= n;
                nextNs += n * int64_t{1000000} / 48;
                if (filled == kBlockFrames) {
                    filled = 0;
                    make(nextNs - kBlockFrames * int64_t{1000000} / 48);
                }
            }
        }
    }

    // One full block, whose first frame was heard at `timeNs`.
    void make(int64_t timeNs)
    {
        const VoiceSettings on = processor.settings();
        if (on.any()) {
            float one[kBlockFrames], other[kBlockFrames];
            if (channels == 1) std::copy_n(block.data(), kBlockFrames, one);
            else for (int i = 0; i < kBlockFrames; ++i) one[i] = 0.5f * (block[2 * i] + block[2 * i + 1]);
            const bool heard = on.echo && line.read(other, kBlockFrames, timeNs - kBehindNs);
            referred.store(heard, std::memory_order_relaxed);
            processor.process(one, heard ? other : nullptr, one);
            for (int i = 0; i < kBlockFrames; ++i)
                for (int c = 0; c < channels; ++c) block[static_cast<size_t>(i) * channels + c] = one[i];
        } else {
            referred.store(false, std::memory_order_relaxed);
        }
        level.add(block.data(), kBlockFrames, channels);
        if (!resampler) {
            give(block.data(), kBlockFrames);
            return;
        }
        resampler->put(block.data(), kBlockFrames);
        while (const int n = resampler->get(converted.data(), kMostTaken)) give(converted.data(), n);
    }

    void give(const float* samples, int frames)
    {
        {
            std::lock_guard lock(sinksMutex);
            for (auto& [id, sink] : sinks) sink(samples, frames, channels, rate);
        }
        if (!reading.load(std::memory_order_acquire)) return;
        const size_t n = static_cast<size_t>(frames) * channels;
        if (ready.availableWrite() >= n) {
            ready.push(samples, n);
        } else {
            overrun.store(true, std::memory_order_release);
            unread.fetch_add(static_cast<uint64_t>(frames), std::memory_order_relaxed);
        }
    }
};

VoiceCapture::VoiceCapture(std::unique_ptr<Impl> impl, VoiceCaptureConfig config)
    : config_(std::move(config)), impl_(std::move(impl))
{
}

VoiceCapture::~VoiceCapture()
{
    impl_->micStream.reset();
    impl_->playedStream.reset();
}

std::unique_ptr<VoiceCapture> VoiceCapture::open(std::shared_ptr<AudioSystem> system, const VoiceCaptureConfig& config,
                                                 std::string* error)
{
    const char* wrong = !system                                                  ? "there is no audio system"
                        : config.channels < 1 || config.channels > 2             ? "a microphone has 1 or 2 channels"
                        : config.sampleRate < 8000 || config.sampleRate > 192000 ? "the rate is out of range"
                                                                                 : nullptr;
    if (wrong) {
        if (error) *error = wrong;
        return nullptr;
    }
    auto impl = std::make_unique<Impl>(config);
    impl->system = std::move(system);
    std::unique_ptr<VoiceCapture> c(new VoiceCapture(std::move(impl), config));
    if (!c->listen(error)) return nullptr;
    return c;
}

bool VoiceCapture::listen(std::string* error)
{
    using Processing = StreamInput::Processing;
    Impl& d = *impl_;
    const VoiceSettings& want = config_.settings;
    d.bySystem = want.echo && d.system->api() == AudioApi::CoreAudio;

    VoiceSettings ours = want;
    // The system's canceller takes the noise down as well.
    if (d.bySystem) ours.echo = ours.noise = false;
    d.processor.setSettings(ours);

    StreamInput in;
    in.device = config_.device;
    in.channels = d.channels;
    in.echoReference = config_.echoDevice;
    in.processing = d.bySystem ? Processing::Voice : want.any() ? Processing::Default : Processing::Raw;
    if (!d.micStream) {
        DeviceStreamConfig sc;
        sc.input = in;
        sc.sampleRate = kRate;
        sc.periodFrames = kBlockFrames;
        sc.appId = config_.appId;
        sc.appName = config_.appName;
        sc.streamName = "Microphone";
        sc.role = "Communication";
        sc.inputGranted = config_.inputGranted;
        sc.onInputRevoked = config_.onRevoked;
        d.micStream = d.system->open(sc, &Impl::hear, &d, error);
        if (!d.micStream) return false;
    } else if (in.processing != d.processing) {
        if (!d.micStream->setInput(in, error)) return false;
    }
    d.processing = in.processing;

    if (ours.echo && d.system->supports(StreamInput::From::System)) {
        StreamInput all;
        all.from = StreamInput::From::System;
        all.device = config_.echoDevice;
        if (!d.playedStream) {
            DeviceStreamConfig sc;
            sc.input = all;
            sc.sampleRate = kRate;
            sc.periodFrames = kBlockFrames;
            sc.appId = config_.appId;
            sc.appName = config_.appName;
            sc.streamName = "Echo reference";
            // It is used up here, to take it out of what the host did allow.
            sc.inputGranted = true;
            d.playedStream = d.system->open(sc, &Impl::overhear, &d);
        } else if (d.playedFrom != config_.echoDevice) {
            d.playedStream->setInput(all);
        }
        d.playedFrom = config_.echoDevice;
    } else {
        d.playedStream.reset();
    }
    return true;
}

void VoiceCapture::setSettings(const VoiceSettings& settings)
{
    if (settings == config_.settings) return;
    config_.settings = settings;
    listen(nullptr);
}

void VoiceCapture::setEchoDevice(const std::string& device)
{
    if (device == config_.echoDevice) return;
    config_.echoDevice = device;
    listen(nullptr);
}

uint64_t VoiceCapture::addSink(Sink sink)
{
    std::lock_guard lock(impl_->sinksMutex);
    impl_->sinks.emplace_back(impl_->nextSink, std::move(sink));
    return impl_->nextSink++;
}

void VoiceCapture::removeSink(uint64_t id)
{
    std::lock_guard lock(impl_->sinksMutex);
    std::erase_if(impl_->sinks, [id](const auto& s) { return s.first == id; });
}

int VoiceCapture::read(float* out, int frames)
{
    Impl& d = *impl_;
    if (!d.reading.load(std::memory_order_relaxed)) {
        d.reading.store(true, std::memory_order_release);
        return 0;
    }
    if (d.overrun.exchange(false, std::memory_order_acquire)) {
        // What is kept is from before the gap: old sound, and late.
        float drop[256];
        for (size_t left = d.ready.availableRead(); left > 0;) {
            const size_t n = d.ready.pop(drop, std::min(left, std::size(drop)));
            if (n == 0) break;
            left -= n;
        }
    }
    const size_t whole = d.ready.availableRead() / d.channels;
    const size_t n = std::min(whole, static_cast<size_t>(std::max(frames, 0)));
    d.ready.pop(out, n * d.channels);
    return static_cast<int>(n);
}

VoiceCaptureInfo VoiceCapture::info()
{
    Impl& d = *impl_;
    const StreamSideInfo s = d.micStream->inputInfo();
    VoiceCaptureInfo i;
    i.open = s.open;
    i.deviceId = s.deviceId;
    i.deviceName = s.deviceName;
    i.error = s.error;
    i.deviceRate = s.sampleRate;
    i.deviceChannels = s.channels;
    i.latencySeconds = s.latencySeconds + static_cast<double>(kBlockFrames) / kRate +
                       (d.processor.settings().any() ? d.processor.latencySeconds() : 0.0);
    i.echoBySystem = d.bySystem && s.echoCancelled;
    i.echoReference = d.referred.load(std::memory_order_relaxed);
    i.peak = d.level.takePeak();
    i.rms = d.level.rms();
    i.lost = d.mic.lost.load(std::memory_order_relaxed) + d.unread.load(std::memory_order_relaxed);
    i.voice = d.processor.stats();
    if (i.voice.echoFound) i.voice.echoDelaySeconds = std::max(0.0, i.voice.echoDelaySeconds + 1e-9 * Impl::kBehindNs);
    return i;
}

// ---------------------------------------------------------------------------
// InputMeter
// ---------------------------------------------------------------------------

struct InputMeter::Levels {
    Level level;
};

InputMeter::~InputMeter() = default;

void InputMeter::hear(void* user, const AudioBlock& block)
{
    if (block.in) static_cast<Levels*>(user)->level.add(block.in, block.frames, 1);
}

std::unique_ptr<InputMeter> InputMeter::open(AudioSystem& system, const std::string& device, std::string* error)
{
    std::unique_ptr<InputMeter> m(new InputMeter);
    m->levels_ = std::make_unique<Levels>();
    DeviceStreamConfig sc;
    sc.input.emplace();
    sc.input->device = device;
    sc.input->processing = StreamInput::Processing::Raw;
    sc.sampleRate = kRate;
    sc.periodFrames = 1024;
    sc.streamName = "Level";
    m->stream_ = system.open(sc, &InputMeter::hear, m->levels_.get(), error);
    if (!m->stream_) return nullptr;
    return m;
}

bool InputMeter::isOpen() const { return stream_->inputInfo().open; }
float InputMeter::peak() { return levels_->level.takePeak(); }
float InputMeter::rms() const { return levels_->level.rms(); }

} // namespace broaudio
