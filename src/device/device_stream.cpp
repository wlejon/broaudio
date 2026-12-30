#include "device_stream.h"

#include "broaudio/capture_gate.h"
#include "broaudio/log.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace broaudio {

using detail::EndpointCallbacks;
using detail::EndpointFormat;
using detail::EndpointSpec;
using detail::steadyNs;

namespace {

constexpr int64_t kRetryNs = 1'000'000'000;
constexpr double  kFadeSeconds = 0.005;    // in on a new device, out of one being left

// From the callback's channels to the device's. One goes to both sides of a
// pair; more than two channels go one to one, and what the device lacks is lost.
void toDevice(const float* in, int inCh, float* out, int outCh, int frames)
{
    for (int i = 0; i < frames; ++i, in += inCh, out += outCh)
        for (int c = 0; c < outCh; ++c)
            out[c] = inCh == 1 ? (c < 2 ? in[0] : 0.0f) : (c < inCh ? in[c] : 0.0f);
    // (A mono device hears both sides of a pair.)
    if (outCh == 1 && inCh == 2) {
        in -= static_cast<ptrdiff_t>(frames) * 2;
        out -= frames;
        for (int i = 0; i < frames; ++i) out[i] = 0.5f * (in[2 * i] + in[2 * i + 1]);
    }
}

void fromDevice(const float* in, int inCh, float* out, int outCh, int first, int frames)
{
    if (!in) {
        std::fill_n(out, static_cast<size_t>(frames) * outCh, 0.0f);
        return;
    }
    if (first < 0 && outCh == 1 && inCh > 1) {
        const float scale = 1.0f / static_cast<float>(inCh);
        for (int i = 0; i < frames; ++i, in += inCh) {
            float sum = 0.0f;
            for (int c = 0; c < inCh; ++c) sum += in[c];
            out[i] = sum * scale;
        }
        return;
    }
    const int from = std::clamp(first, 0, inCh - 1);
    for (int i = 0; i < frames; ++i, in += inCh, out += outCh)
        for (int c = 0; c < outCh; ++c)
            out[c] = in[std::min(from + c, inCh - 1)];
}

} // namespace

DeviceStream::Impl::Impl(std::shared_ptr<AudioSystem::Impl> sys, const DeviceStreamConfig& cfg, AudioBlockFn fn,
                         void* user)
    : config(cfg), system(std::move(sys)), wantOut(cfg.output), wantIn(cfg.input), fn_(fn), user_(user)
{
}

DeviceStream::Impl::~Impl() = default;

// ---------------------------------------------------------------------------
// Control thread
// ---------------------------------------------------------------------------

int64_t DeviceStream::Impl::service(bool devicesChanged)
{
    std::optional<StreamOutput> out;
    std::optional<StreamInput> in;
    uint64_t og, ig;
    {
        std::lock_guard lock(system->mutex);
        out = wantOut;
        in = wantIn;
        og = outGen;
        ig = inGen;
    }
    if (devicesChanged) outRetry_ = inRetry_ = 0;
    bool outputChanged = false;
    serviceOutput(out, og, outputChanged);
    serviceInput(in, ig, outputChanged);

    int64_t next = 0;
    if (out && !output_) next = outRetry_;
    if (in && !input_) next = next ? std::min(next, inRetry_) : inRetry_;
    return next;
}

void DeviceStream::Impl::teardown()
{
    if (output_) {
        gainTarget_.store(0.0f, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::duration<double>(kFadeSeconds + output_->format().periodSeconds));
    }
    output_.reset();
    timer_.reset();
    dropInput();
}

void DeviceStream::Impl::setOutError(const std::string& error)
{
    std::lock_guard lock(system->mutex);
    outInfo = {};
    outInfo.error = error;
}

void DeviceStream::Impl::setInError(const std::string& error)
{
    std::lock_guard lock(system->mutex);
    inInfo = {};
    inInfo.error = error;
}

void DeviceStream::Impl::serviceOutput(const std::optional<StreamOutput>& want, uint64_t gen, bool& changed)
{
    const bool toDefault = want && want->to == StreamOutput::To::Speakers && want->device.empty();
    std::string device;
    if (want && want->to == StreamOutput::To::Speakers)
        device = toDefault ? system->defaultDevice(DeviceFlow::Output) : want->device;

    if (output_) {
        const bool lost = output_->lost();
        const bool moved = toDefault && !device.empty() && device != output_->format().deviceId;
        if (lost || moved || gen != outOpenGen_) {
            if (lost) {
                const EndpointFormat f = output_->format();
                log(LogLevel::Info, "broaudio: output device lost (%s)", f.deviceName.c_str());
                system->event(DeviceEvent::Kind::StreamLost, DeviceFlow::Output, f.deviceId, f.deviceName);
            } else {
                gainTarget_.store(0.0f, std::memory_order_relaxed);
                std::this_thread::sleep_for(
                    std::chrono::duration<double>(kFadeSeconds + output_->format().periodSeconds));
            }
            output_.reset();
            setOutError({});
            outRetry_ = 0;
            changed = true;
        }
    }
    if (gen != outOpenGen_) outRetry_ = 0;

    if (want && !output_ && steadyNs() >= outRetry_) {
        std::string error;
        if (device.empty() && want->to == StreamOutput::To::Speakers) error = "no output device";
        else openOutput(*want, device, &error);
        if (output_) {
            changed = true;
        } else {
            setOutError(error.empty() ? "the output did not open" : error);
            outRetry_ = steadyNs() + kRetryNs;
        }
    }
    if (want && !output_ && !timer_) {
        startTimer();
        changed = true;
    }
    if (!want && timer_) {
        timer_.reset();
        changed = true;
    }
    outOpenGen_ = gen;
    std::lock_guard lock(system->mutex);
    outTried = gen;
}

void DeviceStream::Impl::prepareOutput(int deviceRate, int deviceChannels)
{
    rtRate_ = deviceRate;
    rtChannels_ = deviceChannels;
    rtResampler_ = deviceRate == config.sampleRate
                       ? nullptr
                       : StreamResampler::create(config.outputChannels, config.sampleRate, deviceRate, 4 * kBlock);
    rtMade_.assign(static_cast<size_t>(kBlock) * config.outputChannels, 0.0f);
    rtConverted_.assign(static_cast<size_t>(kBlock) * config.outputChannels, 0.0f);
    rtGain_ = 0.0f;
    gainTarget_.store(1.0f, std::memory_order_relaxed);
}

static EndpointSpec baseSpec(const DeviceStreamConfig& c, DeviceFlow flow, const std::string& device)
{
    EndpointSpec s;
    s.flow = flow;
    s.device = device;
    s.sampleRate = c.sampleRate;
    s.periodSeconds = static_cast<double>(c.periodFrames) / c.sampleRate;
    s.appId = c.appId.empty() ? "broaudio" : c.appId;
    s.appName = c.appName.empty() ? s.appId : c.appName;
    s.streamName = c.streamName;
    s.role = c.role;
    s.simulatedLatencySeconds = c.simulatedLatencySeconds;
    return s;
}

bool DeviceStream::Impl::openOutput(const StreamOutput& want, const std::string& device, std::string* error)
{
    EndpointSpec spec = baseSpec(config, DeviceFlow::Output, device);
    spec.output = want;
    if (want.periodSeconds > 0.0) spec.periodSeconds = want.periodSeconds;
    spec.channels = config.outputChannels;
    EndpointCallbacks cb;
    cb.user = this;
    cb.render = [](void* u, float* out, int n, int64_t t) { static_cast<Impl*>(u)->render(out, n, t); };
    cb.glitches = &outGlitches;
    // (A timer standing in goes on until the device is ready.)
    auto endpoint = system->driver->open(spec, cb, error);
    if (!endpoint) return false;
    timer_.reset();
    const EndpointFormat f = endpoint->format();
    prepareOutput(f.sampleRate, f.channels);
    if (!endpoint->start(error)) return false;
    output_ = std::move(endpoint);
    outClock_ = f.clock;
    log(LogLevel::Info, "broaudio: output on %s: %d Hz, %d channels, period %.2f ms%s", f.deviceName.c_str(),
        f.sampleRate, f.channels, 1e3 * f.periodSeconds, f.exclusive ? ", exclusive" : "");
    {
        std::lock_guard lock(system->mutex);
        outInfo = {};
        outInfo.open = true;
        outInfo.deviceId = f.deviceId;
        outInfo.deviceName = f.deviceName;
        outInfo.sampleRate = f.sampleRate;
        outInfo.channels = f.channels;
        outInfo.periodSeconds = f.periodSeconds;
        outInfo.exclusive = f.exclusive;
    }
    system->event(DeviceEvent::Kind::StreamOpened, DeviceFlow::Output, f.deviceId, f.deviceName);
    return true;
}

void DeviceStream::Impl::startTimer()
{
    EndpointFormat f;
    f.sampleRate = config.sampleRate;
    f.channels = config.outputChannels;
    f.periodSeconds = static_cast<double>(config.periodFrames) / config.sampleRate;
    EndpointCallbacks cb;
    cb.user = this;
    cb.render = [](void* u, float* out, int n, int64_t t) { static_cast<Impl*>(u)->render(out, n, t); };
    outClock_.clear();
    prepareOutput(f.sampleRate, f.channels);
    timer_ = detail::createTimerEndpoint(DeviceFlow::Output, f, cb);
    timer_->start(nullptr);
}

void DeviceStream::Impl::waitCallbackIdle() const
{
    while (renderBusy_.load(std::memory_order_seq_cst) || captureBusy_.load(std::memory_order_seq_cst))
        std::this_thread::sleep_for(std::chrono::microseconds(100));
}

void DeviceStream::Impl::dropInput()
{
    if (!input_) return;
    // The render thread either sees this null or is seen busy.
    liveInput_.store(nullptr, std::memory_order_seq_cst);
    while (renderBusy_.load(std::memory_order_seq_cst))
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    input_.reset();
    inLatency.store(0.0, std::memory_order_relaxed);
}

void DeviceStream::Impl::serviceInput(const std::optional<StreamInput>& want, uint64_t gen, bool outputChanged)
{
    using From = StreamInput::From;
    std::string device;
    bool toDefault = false;
    const bool named = want && (want->from == From::Microphone || want->from == From::System);
    if (named) {
        toDefault = want->device.empty();
        device = toDefault ? system->defaultDevice(want->from == From::System ? DeviceFlow::Output : DeviceFlow::Input)
                           : want->device;
    }

    if (input_) {
        const bool lost = input_->endpoint->lost();
        const bool moved = toDefault && !device.empty() && device != input_->endpoint->format().deviceId;
        // (Another output is another clock: the bridge starts over.)
        if (lost || moved || gen != inOpenGen_ || outputChanged) {
            if (lost) {
                const EndpointFormat f = input_->endpoint->format();
                log(LogLevel::Info, "broaudio: input device lost (%s)", f.deviceName.c_str());
                system->event(DeviceEvent::Kind::StreamLost, DeviceFlow::Input, f.deviceId, f.deviceName);
            }
            dropInput();
            setInError({});
            inRetry_ = 0;
        }
    }
    if (gen != inOpenGen_) inRetry_ = 0;

    if (want && !input_ && steadyNs() >= inRetry_) {
        std::string error;
        if (named && device.empty()) error = want->from == From::System ? "no output device to listen to" : "no input device";
        else openInput(*want, device, gen, &error);
        if (!input_) {
            setInError(error.empty() ? "the input did not open" : error);
            inRetry_ = steadyNs() + kRetryNs;
        }
    }
    inOpenGen_ = gen;
    std::lock_guard lock(system->mutex);
    inTried = gen;
}

bool DeviceStream::Impl::openInput(const StreamInput& want, const std::string& device, uint64_t gen,
                                   std::string* error)
{
    auto side = std::make_unique<InputSide>();
    side->stream = this;
    side->input = want;
    EndpointSpec spec = baseSpec(config, DeviceFlow::Input, device);
    spec.input = want;
    spec.channels = want.channels;
    EndpointCallbacks cb;
    cb.user = side.get();
    cb.capture = [](void* u, const float* in, int n, int64_t t) {
        auto* s = static_cast<InputSide*>(u);
        s->stream->capture(*s, in, n, t);
    };
    cb.glitches = &inGlitches;
    auto endpoint = system->driver->open(spec, cb, error);
    if (!endpoint) return false;
    const EndpointFormat f = endpoint->format();
    side->deviceChannels = f.channels;
    side->deviceRate = f.sampleRate;
    side->heard.assign(static_cast<size_t>(kBlock) * want.channels, 0.0f);
    if (output_ || timer_) {
        ClockBridgeConfig b;
        b.channels = want.channels;
        b.inputRate = f.sampleRate;
        b.outputRate = config.sampleRate;
        // (Of one crystal but not one period, their blocks still shift past each other.)
        const double outPeriod = output_ ? output_->format().periodSeconds : 0.0;
        b.sharedClock = !f.clock.empty() && f.clock == outClock_ && std::fabs(f.periodSeconds - outPeriod) < 1e-6;
        side->bridge = std::make_unique<ClockBridge>(b);
        side->captured.assign(static_cast<size_t>(kLargestPush) * want.channels, 0.0f);
    } else {
        side->converted.assign(static_cast<size_t>(kBlock) * want.channels, 0.0f);
        if (f.sampleRate != config.sampleRate)
            side->resampler = StreamResampler::create(want.channels, f.sampleRate, config.sampleRate, 4 * kBlock);
    }
    side->endpoint = std::move(endpoint);
    {
        // Unless it was taken away again meanwhile.
        std::lock_guard lock(system->mutex);
        if (gen != inGen) return false;
        inputOff.store(false, std::memory_order_seq_cst);
    }
    if (side->bridge) liveInput_.store(side.get(), std::memory_order_seq_cst);
    input_ = std::move(side);
    if (!input_->endpoint->start(error)) {
        dropInput();
        return false;
    }
    log(LogLevel::Info, "broaudio: input from %s: %d Hz, %d channels, period %.2f ms%s%s", f.deviceName.c_str(),
        f.sampleRate, f.channels, 1e3 * f.periodSeconds, f.exclusive ? ", exclusive" : "",
        f.echoCancelled ? ", echo cancelled" : "");
    {
        std::lock_guard lock(system->mutex);
        inInfo = {};
        inInfo.open = true;
        inInfo.deviceId = f.deviceId;
        inInfo.deviceName = f.deviceName;
        inInfo.sampleRate = f.sampleRate;
        inInfo.channels = f.channels;
        inInfo.periodSeconds = f.periodSeconds;
        inInfo.exclusive = f.exclusive;
        inInfo.echoCancelled = f.echoCancelled;
    }
    system->event(DeviceEvent::Kind::StreamOpened, DeviceFlow::Input, f.deviceId, f.deviceName);
    return true;
}

// ---------------------------------------------------------------------------
// Realtime
// ---------------------------------------------------------------------------

void DeviceStream::Impl::call(const AudioBlock& block)
{
    const int64_t begin = steadyNs();
    fn_(user_, block);
    const uint64_t took = static_cast<uint64_t>(steadyNs() - begin);
    if (took > maxCallbackNs.load(std::memory_order_relaxed)) maxCallbackNs.store(took, std::memory_order_relaxed);
    callbacks.fetch_add(1, std::memory_order_relaxed);
    frames.fetch_add(static_cast<uint64_t>(block.frames), std::memory_order_relaxed);
}

void DeviceStream::Impl::produce(float* out, int count, int64_t heardNs)
{
    while (count > 0) {
        AudioBlock b;
        b.frames = std::min(count, kBlock);
        b.out = out;
        b.outTimeNs = heardNs;
        InputSide* side = liveInput_.load(std::memory_order_seq_cst);
        if (side && !inputOff.load(std::memory_order_seq_cst)) {
            side->bridge->pull(side->heard.data(), b.frames, heardNs);
            b.in = side->heard.data();
            const ClockBridgeStats s = side->bridge->stats();
            if (s.latencySeconds != 0.0) {
                b.inTimeNs = heardNs - static_cast<int64_t>(1e9 * s.latencySeconds);
                inLatency.store(1e-9 * static_cast<double>(steadyNs() - b.inTimeNs), std::memory_order_relaxed);
            }
            driftPpm.store(s.driftPpm, std::memory_order_relaxed);
            inUnderruns.store(s.underruns, std::memory_order_relaxed);
        }
        call(b);
        out += static_cast<size_t>(b.frames) * config.outputChannels;
        heardNs += static_cast<int64_t>(1e9 * b.frames / config.sampleRate);
        count -= b.frames;
    }
}

void DeviceStream::Impl::render(float* out, int count, int64_t heardNs)
{
    renderBusy_.store(true, std::memory_order_seq_cst);
    outLatency.store(std::max(0.0, 1e-9 * static_cast<double>(heardNs - steadyNs())), std::memory_order_relaxed);
    const int channels = config.outputChannels;
    float* const begin = out;
    const int total = count;

    if (!rtResampler_ && rtChannels_ == channels) {
        produce(out, count, heardNs);
    } else {
        while (count > 0) {
            const int n = std::min(count, kBlock);
            const float* ready = rtMade_.data();
            if (rtResampler_) {
                for (int have; (have = rtResampler_->available()) < n;) {
                    const int need = std::clamp(static_cast<int>(std::ceil((n - have) * rtResampler_->step())), 1, kBlock);
                    produce(rtMade_.data(), need,
                            heardNs + static_cast<int64_t>(1e9 * rtResampler_->buffered() / config.sampleRate));
                    rtResampler_->put(rtMade_.data(), need);
                }
                rtResampler_->get(rtConverted_.data(), n);
                ready = rtConverted_.data();
            } else {
                produce(rtMade_.data(), n, heardNs);
            }
            toDevice(ready, channels, out, rtChannels_, n);
            out += static_cast<size_t>(n) * rtChannels_;
            heardNs += static_cast<int64_t>(1e9 * n / rtRate_);
            count -= n;
        }
    }

    const float target = gainTarget_.load(std::memory_order_relaxed);
    if (rtGain_ != target || target != 1.0f) {
        const float step = static_cast<float>(1.0 / (kFadeSeconds * rtRate_));
        for (int i = 0; i < total; ++i) {
            rtGain_ = rtGain_ < target ? std::min(target, rtGain_ + step) : std::max(target, rtGain_ - step);
            for (int c = 0; c < rtChannels_; ++c) begin[static_cast<size_t>(i) * rtChannels_ + c] *= rtGain_;
        }
    }
    renderBusy_.store(false, std::memory_order_seq_cst);
}

void DeviceStream::Impl::capture(InputSide& side, const float* in, int count, int64_t capturedNs)
{
    captureBusy_.store(true, std::memory_order_seq_cst);
    const int channels = side.input.channels;
    while (count > 0 && !inputOff.load(std::memory_order_seq_cst)) {
        const int n = std::min(count, kBlock);
        if (side.bridge) {
            // In one push: the bridge learns the device's period from it.
            const int m = std::min(count, kLargestPush);
            fromDevice(in, side.deviceChannels, side.captured.data(), channels, side.input.firstChannel, m);
            side.bridge->push(side.captured.data(), m, capturedNs);
            if (in) in += static_cast<size_t>(m) * side.deviceChannels;
            capturedNs += static_cast<int64_t>(1e9 * m / side.deviceRate);
            count -= m;
            continue;
        }
        fromDevice(in, side.deviceChannels, side.heard.data(), channels, side.input.firstChannel, n);
        AudioBlock b;
        b.in = side.heard.data();
        b.frames = n;
        b.inTimeNs = capturedNs;
        if (!side.resampler) {
            inLatency.store(1e-9 * static_cast<double>(steadyNs() - capturedNs), std::memory_order_relaxed);
            call(b);
        } else {
            b.inTimeNs -= static_cast<int64_t>(1e9 * side.resampler->buffered() / side.deviceRate);
            side.resampler->put(side.heard.data(), n);
            b.in = side.converted.data();
            while ((b.frames = side.resampler->get(side.converted.data(), kBlock)) > 0) {
                inLatency.store(1e-9 * static_cast<double>(steadyNs() - b.inTimeNs), std::memory_order_relaxed);
                call(b);
                b.inTimeNs += static_cast<int64_t>(1e9 * b.frames / config.sampleRate);
            }
        }
        if (in) in += static_cast<size_t>(n) * side.deviceChannels;
        capturedNs += static_cast<int64_t>(1e9 * n / side.deviceRate);
        count -= n;
    }
    captureBusy_.store(false, std::memory_order_seq_cst);
}

} // namespace broaudio
