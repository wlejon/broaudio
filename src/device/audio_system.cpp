// AudioSystem: the control thread, the device lists, and the public face of
// streams (whose workings are device_stream.cpp).

#include "device_stream.h"

#include "broaudio/capture_gate.h"
#include "broaudio/log.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>

namespace broaudio {

const char* audioApiName(AudioApi api)
{
    switch (api) {
        case AudioApi::Auto:      return "auto";
        case AudioApi::PipeWire:  return "pipewire";
        case AudioApi::Wasapi:    return "wasapi";
        case AudioApi::CoreAudio: return "coreaudio";
        case AudioApi::Null:      return "null";
    }
    return "auto";
}

bool parseAudioApi(const char* name, AudioApi* out)
{
    if (!name || !out) return false;
    std::string s;
    for (; *name; ++name) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*name))));
    if (s == "dummy" || s == "none") s = "null";
    for (AudioApi api : {AudioApi::Auto, AudioApi::PipeWire, AudioApi::Wasapi, AudioApi::CoreAudio, AudioApi::Null})
        if (s == audioApiName(api)) {
            *out = api;
            return true;
        }
    return false;
}

// ---------------------------------------------------------------------------
// The control thread
// ---------------------------------------------------------------------------

void AudioSystem::Impl::start()
{
    driver->onChanged([this] { wake(true); });
    thread = std::thread([this] { run(); });
}

void AudioSystem::Impl::quit()
{
    {
        std::lock_guard lock(mutex);
        stopping = true;
    }
    work.notify_all();
    if (thread.joinable()) thread.join();
    // (It may have word of a change on its way to us still.)
    driver->onChanged({});
}

void AudioSystem::Impl::wake(bool devices)
{
    {
        std::lock_guard lock(mutex);
        dirty = true;
        devicesDirty |= devices;
    }
    work.notify_all();
}

void AudioSystem::Impl::event(DeviceEvent::Kind kind, DeviceFlow flow, const std::string& id, const std::string& name)
{
    std::lock_guard lock(mutex);
    // (With nobody polling, the oldest go.)
    if (events.size() >= 256) events.erase(events.begin());
    events.push_back({kind, flow, id, name});
}

std::string AudioSystem::Impl::defaultDevice(DeviceFlow flow) const
{
    std::lock_guard lock(mutex);
    for (const DeviceInfo& d : flow == DeviceFlow::Output ? outputs : inputs)
        if (d.isDefault) return d.id;
    return {};
}

void AudioSystem::Impl::refreshDevices()
{
    using Kind = DeviceEvent::Kind;
    for (DeviceFlow flow : {DeviceFlow::Output, DeviceFlow::Input}) {
        std::vector<DeviceInfo> now = driver->devices(flow);
        std::vector<DeviceInfo> was;
        bool first;
        {
            std::lock_guard lock(mutex);
            auto& list = flow == DeviceFlow::Output ? outputs : inputs;
            was = std::exchange(list, now);
            first = !listed;
        }
        if (first) continue;
        auto find = [](const std::vector<DeviceInfo>& in, const std::string& id) {
            return std::find_if(in.begin(), in.end(), [&](const DeviceInfo& d) { return d.id == id; });
        };
        for (const DeviceInfo& d : was)
            if (find(now, d.id) == now.end()) event(Kind::Removed, flow, d.id, d.name);
        for (const DeviceInfo& d : now) {
            const auto old = find(was, d.id);
            if (old == was.end()) event(Kind::Added, flow, d.id, d.name);
            if (d.isDefault && (old == was.end() || !old->isDefault)) event(Kind::DefaultChanged, flow, d.id, d.name);
        }
    }
    {
        std::lock_guard lock(mutex);
        listed = true;
    }
    done.notify_all();
}

void AudioSystem::Impl::run()
{
    int64_t next = 0;
    std::unique_lock lock(mutex);
    while (true) {
        const auto ready = [this] { return dirty || devicesDirty || stopping; };
        if (next == 0) work.wait(lock, ready);
        else work.wait_until(lock, std::chrono::steady_clock::time_point(std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(next))), ready);
        dirty = false;
        const bool devices = std::exchange(devicesDirty, false);
        const bool ending = stopping;
        auto current = streams;
        lock.unlock();

        if (devices && !ending) refreshDevices();
        next = 0;
        for (auto& s : current) {
            bool closing;
            {
                std::lock_guard guard(mutex);
                closing = s->closing || ending;
            }
            if (closing) {
                s->teardown();
            } else if (const int64_t at = s->service(devices)) {
                next = next ? std::min(next, at) : at;
            }
            std::lock_guard guard(mutex);
            if (closing) {
                s->closed = true;
                std::erase(streams, s);
            }
        }
        current.clear();
        done.notify_all();
        lock.lock();
        if (ending) break;
    }
}

// ---------------------------------------------------------------------------
// AudioSystem
// ---------------------------------------------------------------------------

std::shared_ptr<AudioSystem> detail::makeAudioSystem(std::unique_ptr<Driver> driver)
{
    auto impl = std::make_shared<AudioSystem::Impl>(std::move(driver));
    impl->start();
    return std::make_shared<AudioSystem>(std::move(impl));
}

std::shared_ptr<AudioSystem> AudioSystem::create(AudioApi api, std::string* error)
{
    if (api == AudioApi::Auto) {
        const char* env = std::getenv("BROAUDIO_BACKEND");
        if (env && *env && !parseAudioApi(env, &api))
            log(LogLevel::Warn, "broaudio: ignoring BROAUDIO_BACKEND=%s (want pipewire, wasapi, coreaudio or null)", env);
    }
    std::string why = "not part of this build";
#ifdef _WIN32
    if (api == AudioApi::Auto || api == AudioApi::Wasapi)
        if (auto d = detail::createWasapiDriver(&why)) return detail::makeAudioSystem(std::move(d));
#endif
#ifdef __APPLE__
    if (api == AudioApi::Auto || api == AudioApi::CoreAudio)
        if (auto d = detail::createCoreAudioDriver(&why)) return detail::makeAudioSystem(std::move(d));
#endif
#if BROAUDIO_HAS_PIPEWIRE
    if (api == AudioApi::Auto || api == AudioApi::PipeWire)
        if (auto d = detail::createPipeWireDriver(&why)) return detail::makeAudioSystem(std::move(d));
#endif
    if (api != AudioApi::Auto && api != AudioApi::Null) {
        if (error) *error = std::string(audioApiName(api)) + ": " + why;
        return nullptr;
    }
    if (api == AudioApi::Auto) log(LogLevel::Warn, "broaudio: no audio system (%s): running without sound", why.c_str());
    return detail::makeAudioSystem(detail::createNullDriver());
}

std::shared_ptr<AudioSystem> AudioSystem::shared()
{
    static std::mutex mutex;
    static std::weak_ptr<AudioSystem> current;
    std::lock_guard lock(mutex);
    auto system = current.lock();
    if (!system) current = system = create();
    return system;
}

AudioSystem::~AudioSystem() { impl_->quit(); }

AudioApi AudioSystem::api() const { return impl_->driver->api(); }

std::vector<DeviceInfo> AudioSystem::devices(DeviceFlow flow) const
{
    std::unique_lock lock(impl_->mutex);
    impl_->done.wait(lock, [&] { return impl_->listed || impl_->stopping; });
    return flow == DeviceFlow::Output ? impl_->outputs : impl_->inputs;
}

std::vector<PlayingProgram> AudioSystem::playingPrograms() const { return impl_->driver->playingPrograms(); }
bool AudioSystem::supports(StreamInput::From from) const { return impl_->driver->supports(from); }
bool AudioSystem::supports(StreamOutput::To to) const { return impl_->driver->supports(to); }

static bool check(const AudioSystem::Impl& sys, const StreamInput& in, std::string* error)
{
    const char* wrong = in.channels < 1 || in.channels > 8        ? "an input has 1 to 8 channels"
                        : !sys.driver->supports(in.from)          ? "this system cannot capture that"
                        : (in.from == StreamInput::From::OutputOf || in.from == StreamInput::From::AllBut) && !in.pid
                            ? "which process? (pid)"
                            : nullptr;
    if (wrong && error) *error = wrong;
    return !wrong;
}

static const char* gateName(const StreamInput& in)
{
    return in.from == StreamInput::From::Microphone ? "record from the microphone" : "record other applications' audio";
}

static bool allowed(const StreamInput& in, std::string* error)
{
    const std::string refused = checkCaptureGate(gateName(in));
    if (refused.empty()) return true;
    log(LogLevel::Warn, "broaudio: input refused: %s", refused.c_str());
    if (error) *error = refused;
    return false;
}

static void hold(const std::shared_ptr<DeviceStream::Impl>& s, const StreamInput& in);

static void takeInput(const std::shared_ptr<DeviceStream::Impl>& s, const std::optional<StreamInput>& input)
{
    uint64_t token;
    {
        std::lock_guard lock(s->system->mutex);
        s->wantIn = input;
        ++s->inGen;
        token = std::exchange(s->hold, 0);
        // The old input is not heard from here on; the new one lifts this.
        s->inputOff.store(true, std::memory_order_seq_cst);
        s->system->dirty = true;
    }
    s->system->work.notify_all();
    releaseCapture(token);
    s->waitCallbackIdle();
    if (input) hold(s, *input);
}

static void hold(const std::shared_ptr<DeviceStream::Impl>& s, const StreamInput& in)
{
    if (s->config.inputGranted) return;
    std::weak_ptr<DeviceStream::Impl> weak = s;
    uint64_t token = holdCapture(gateName(in), [weak](const std::string& refusal) {
        auto stream = weak.lock();
        if (!stream) return;
        {
            std::lock_guard lock(stream->system->mutex);
            stream->hold = 0;    // spent
        }
        log(LogLevel::Warn, "broaudio: input stopped: %s", refusal.c_str());
        takeInput(stream, std::nullopt);
        if (stream->config.onInputRevoked) stream->config.onInputRevoked(refusal);
    });
    std::lock_guard lock(s->system->mutex);
    s->hold = token;
}

std::unique_ptr<DeviceStream> AudioSystem::open(const DeviceStreamConfig& config, AudioBlockFn fn, void* user,
                                                std::string* error)
{
    const char* wrong = !fn                                                       ? "no callback"
                        : !config.output && !config.input                         ? "neither an output nor an input"
                        : config.sampleRate < 8000 || config.sampleRate > 384000  ? "the rate is out of range"
                        : config.outputChannels < 1 || config.outputChannels > 8  ? "an output has 1 to 8 channels"
                        : config.periodFrames < 1                                 ? "the period is out of range"
                        : config.output && !impl_->driver->supports(config.output->to)
                            ? "this system cannot make a virtual microphone"
                            : nullptr;
    if (wrong) {
        if (error) *error = wrong;
        return nullptr;
    }
    if (config.input && (!check(*impl_, *config.input, error) || (!config.inputGranted && !allowed(*config.input, error)))) return nullptr;

    auto s = std::make_shared<DeviceStream::Impl>(impl_, config, fn, user);
    if (config.input) hold(s, *config.input);
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopping) {
            s->closed = true;
            return std::unique_ptr<DeviceStream>(new DeviceStream(std::move(s)));
        }
        impl_->streams.push_back(s);
        impl_->dirty = true;
    }
    impl_->work.notify_all();
    return std::unique_ptr<DeviceStream>(new DeviceStream(std::move(s)));
}

void AudioSystem::pollEvents(const std::function<void(const DeviceEvent&)>& fn)
{
    std::vector<DeviceEvent> now;
    {
        std::lock_guard lock(impl_->mutex);
        now.swap(impl_->events);
    }
    for (const DeviceEvent& e : now) fn(e);
}

// ---------------------------------------------------------------------------
// DeviceStream
// ---------------------------------------------------------------------------

DeviceStream::~DeviceStream()
{
    uint64_t token;
    std::unique_lock lock(impl_->system->mutex);
    impl_->closing = true;
    impl_->system->dirty = true;
    token = std::exchange(impl_->hold, 0);
    impl_->system->work.notify_all();
    // (A system that ended has closed it already, and says so.)
    impl_->system->done.wait(lock, [this] { return impl_->closed; });
    lock.unlock();
    releaseCapture(token);
}

bool DeviceStream::setInput(const std::optional<StreamInput>& input, std::string* error)
{
    if (input && (!check(*impl_->system, *input, error) || (!impl_->config.inputGranted && !allowed(*input, error)))) return false;
    takeInput(impl_, input);
    return true;
}

void DeviceStream::setOutput(const std::optional<StreamOutput>& output)
{
    {
        std::lock_guard lock(impl_->system->mutex);
        impl_->wantOut = output;
        ++impl_->outGen;
        impl_->system->dirty = true;
    }
    impl_->system->work.notify_all();
}

StreamSideInfo DeviceStream::outputInfo() const
{
    StreamSideInfo i;
    {
        std::lock_guard lock(impl_->system->mutex);
        i = impl_->outInfo;
    }
    i.latencySeconds = outputLatencySeconds();
    i.glitches = impl_->outGlitches.load(std::memory_order_relaxed);
    return i;
}

StreamSideInfo DeviceStream::inputInfo() const
{
    StreamSideInfo i;
    {
        std::lock_guard lock(impl_->system->mutex);
        i = impl_->inInfo;
    }
    i.latencySeconds = inputLatencySeconds();
    i.glitches = impl_->inGlitches.load(std::memory_order_relaxed) + impl_->inUnderruns.load(std::memory_order_relaxed);
    i.driftPpm = i.open ? impl_->driftPpm.load(std::memory_order_relaxed) : 0.0;
    return i;
}

DeviceStreamStats DeviceStream::stats() const
{
    DeviceStreamStats s;
    s.callbacks = impl_->callbacks.load(std::memory_order_relaxed);
    s.frames = impl_->frames.load(std::memory_order_relaxed);
    s.maxCallbackSeconds = 1e-9 * static_cast<double>(impl_->maxCallbackNs.load(std::memory_order_relaxed));
    return s;
}

double DeviceStream::outputLatencySeconds() const noexcept { return impl_->outLatency.load(std::memory_order_relaxed); }
double DeviceStream::inputLatencySeconds() const noexcept { return impl_->inLatency.load(std::memory_order_relaxed); }

bool DeviceStream::waitOpen(double seconds) const
{
    const Impl& s = *impl_;
    std::unique_lock lock(s.system->mutex);
    s.system->done.wait_for(lock, std::chrono::duration<double>(seconds), [&] {
        return s.closed || (s.outTried == s.outGen && s.inTried == s.inGen);
    });
    return !s.closed && s.outTried == s.outGen && s.inTried == s.inGen && (!s.wantOut || s.outInfo.open) &&
           (!s.wantIn || s.inInfo.open);
}

} // namespace broaudio
