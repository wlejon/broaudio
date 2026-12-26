// The Null driver: devices that are timers (driver_null.cpp), as many as
// null_audio.h was told of, whose inputs can hear its outputs.

#include "driver.h"

#include "broaudio/null_audio.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <numbers>

namespace broaudio {

bool NullDevice::operator==(const NullDevice& o) const
{
    return info.id == o.info.id && info.name == o.info.name && info.flow == o.info.flow &&
           info.isDefault == o.info.isDefault && info.channels == o.info.channels &&
           info.sampleRate == o.info.sampleRate && toneHz == o.toneHz && toneGain == o.toneGain &&
           noiseGain == o.noiseGain && hears == o.hears && hearsGain == o.hearsGain &&
           hearsDelaySeconds == o.hearsDelaySeconds && chirpEverySeconds == o.chirpEverySeconds;
}

namespace detail {
namespace {

// What one stream plays on an output, kept for a while by the time it is heard
// at. Its writer never waits; a reader that is late by more than the ring
// holds hears nothing.
struct Line {
    static constexpr int64_t kFrames = 1 << 16;

    Line() : ring(static_cast<size_t>(kFrames)) {}

    std::vector<std::atomic<float>> ring;
    std::atomic<int64_t> begin{0}, end{0};
    std::atomic<int> rate{48000};
    std::atomic<bool> used{false};

    float at(double seconds) const
    {
        const double where = seconds * rate.load(std::memory_order_relaxed);
        const auto i = static_cast<int64_t>(std::floor(where));
        const int64_t e = end.load(std::memory_order_acquire);
        if (i < begin.load(std::memory_order_relaxed) || i + 1 >= e || e - i >= kFrames) return 0.0f;
        const float a = ring[static_cast<size_t>(i & (kFrames - 1))].load(std::memory_order_relaxed);
        const float b = ring[static_cast<size_t>((i + 1) & (kFrames - 1))].load(std::memory_order_relaxed);
        return a + static_cast<float>(where - static_cast<double>(i)) * (b - a);
    }
};

struct Device {
    explicit Device(NullDevice d) : is(std::move(d)) {}
    ~Device() { for (auto& l : lines) delete l.load(std::memory_order_relaxed); }

    NullDevice is;
    std::atomic<bool> gone{false};
    std::atomic<float> peak{0.0f};
    // Of an output: one for each stream there was at once, made as they open
    // and never taken away, for a reader may be at them.
    std::array<std::atomic<Line*>, 8> lines{};

    Line* take()
    {
        for (auto& slot : lines) {
            Line* l = slot.load(std::memory_order_acquire);
            if (!l) {
                auto fresh = std::make_unique<Line>();
                fresh->used.store(true, std::memory_order_relaxed);
                if (slot.compare_exchange_strong(l, fresh.get(), std::memory_order_acq_rel)) return fresh.release();
            }
            bool was = false;
            if (l->used.compare_exchange_strong(was, true, std::memory_order_acq_rel)) return l;
        }
        return nullptr;     // (The ninth stream on it is heard by nobody.)
    }
    float at(double seconds) const
    {
        float sum = 0.0f;
        for (const auto& slot : lines)
            if (const Line* l = slot.load(std::memory_order_acquire)) sum += l->at(seconds);
        return sum;
    }
};

class NullDriver;

// The devices there are, and the drivers to tell.
struct World {
    std::mutex mutex;                   // the two lists
    std::vector<std::shared_ptr<Device>> devices = standard();
    std::vector<NullDriver*> drivers;
    std::mutex telling;                 // held while a driver's `changed` runs, and while it is set

    static std::vector<std::shared_ptr<Device>> standard()
    {
        std::vector<std::shared_ptr<Device>> d;
        for (DeviceFlow flow : {DeviceFlow::Output, DeviceFlow::Input}) {
            NullDevice n;
            n.info.id = "null";
            n.info.name = flow == DeviceFlow::Output ? "No output" : "No input";
            n.info.flow = flow;
            n.info.isDefault = true;
            d.push_back(std::make_shared<Device>(std::move(n)));
        }
        return d;
    }
    std::shared_ptr<Device> find(DeviceFlow flow, const std::string& id)
    {
        std::lock_guard lock(mutex);
        for (const auto& d : devices)
            if (d->is.info.flow == flow && (id.empty() ? d->is.info.isDefault : d->is.info.id == id)) return d;
        return nullptr;
    }
};

World& world()
{
    static World* w = new World;        // (Never destroyed: a system may end after main does.)
    return *w;
}

class NullEndpoint final : public Endpoint {
public:
    NullEndpoint(std::shared_ptr<Device> device, std::shared_ptr<Device> heard, const EndpointSpec& spec,
                 const EndpointCallbacks& callbacks)
        : device_(std::move(device)), heard_(std::move(heard)), callbacks_(callbacks)
    {
        const NullDevice& is = device_->is;
        EndpointFormat f;
        const bool loopback = spec.flow == DeviceFlow::Input && is.info.flow == DeviceFlow::Output;
        f.sampleRate = is.info.sampleRate > 0 ? is.info.sampleRate : spec.sampleRate;
        f.channels = is.info.channels > 0 ? is.info.channels : spec.channels;
        f.periodSeconds = spec.periodSeconds;
        f.deviceId = is.info.id;
        f.deviceName = is.info.name;
        f.clock = "null";
        if (loopback) {
            hears_ = 1.0f;
        } else if (spec.flow == DeviceFlow::Input) {
            hears_ = heard_ ? is.hearsGain : 0.0f;
            delay_ = is.hearsDelaySeconds;
            tone_ = is.toneHz > 0.0 ? is.toneGain : 0.0f;
            noise_ = is.noiseGain;
            chirp_ = is.chirpEverySeconds;
        }

        EndpointCallbacks cb;
        cb.user = this;
        cb.glitches = callbacks.glitches;
        cb.render = [](void* u, float* out, int n, int64_t t) { static_cast<NullEndpoint*>(u)->render(out, n, t); };
        cb.capture = [](void* u, const float*, int n, int64_t t) { static_cast<NullEndpoint*>(u)->capture(n, t); };
        timer_ = createTimerEndpoint(spec.flow, f, cb, spec.simulatedLatencySeconds);
        format_ = timer_->format();
        if (spec.flow == DeviceFlow::Output) {
            line_ = device_->take();
            if (line_) {
                line_->rate.store(f.sampleRate, std::memory_order_relaxed);
                line_->begin.store(0, std::memory_order_relaxed);
                line_->end.store(0, std::memory_order_release);
            }
        } else {
            const EndpointFormat& made = format_;
            made_.resize(static_cast<size_t>(made.periodSeconds * made.sampleRate + 1.5) * made.channels);
        }
    }
    ~NullEndpoint() override
    {
        timer_.reset();
        if (line_) line_->used.store(false, std::memory_order_release);
    }

    bool start(std::string* error) override { return timer_->start(error); }
    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return device_->gone.load(std::memory_order_acquire); }

private:
    void render(float* out, int frames, int64_t timeNs)
    {
        if (lost()) return;
        callbacks_.render(callbacks_.user, out, frames, timeNs);
        const EndpointFormat& f = format();
        float peak = 0.0f;
        for (int i = 0; i < frames * f.channels; ++i) peak = std::max(peak, std::fabs(out[i]));
        for (float was = device_->peak.load(std::memory_order_relaxed);
             peak > was && !device_->peak.compare_exchange_weak(was, peak, std::memory_order_relaxed);) {}
        if (!line_) return;

        int64_t at = std::llround(1e-9 * static_cast<double>(timeNs) * f.sampleRate);
        const int64_t end = line_->end.load(std::memory_order_relaxed);
        if (std::llabs(at - end) <= 2) at = end;
        else line_->begin.store(at, std::memory_order_relaxed);
        for (int i = 0; i < frames; ++i) {
            float sum = 0.0f;
            for (int c = 0; c < f.channels; ++c) sum += out[i * f.channels + c];
            line_->ring[static_cast<size_t>((at + i) & (Line::kFrames - 1))].store(sum / static_cast<float>(f.channels),
                                                                                   std::memory_order_relaxed);
        }
        line_->end.store(at + frames, std::memory_order_release);
    }

    void capture(int frames, int64_t timeNs)
    {
        if (lost()) return;
        if (hears_ == 0.0f && tone_ == 0.0f && noise_ == 0.0f && chirp_ <= 0.0) {
            callbacks_.capture(callbacks_.user, nullptr, frames, timeNs);
            return;
        }
        const EndpointFormat& f = format();
        const Device* from = heard_ ? heard_.get() : device_.get();
        for (int i = 0; i < frames; ++i) {
            float v = 0.0f;
            if (hears_ != 0.0f) {
                const double t = 1e-9 * static_cast<double>(timeNs) + static_cast<double>(i) / f.sampleRate;
                v += hears_ * from->at(t - delay_);
            }
            if (chirp_ > 0.0) {
                const double t = 1e-9 * static_cast<double>(timeNs) + static_cast<double>(i) / f.sampleRate;
                v += nullChirp(t - std::floor(t / chirp_) * chirp_);
            }
            if (tone_ != 0.0f) {
                v += tone_ * static_cast<float>(std::sin(2.0 * std::numbers::pi * phase_));
                phase_ += device_->is.toneHz / f.sampleRate;
                phase_ -= std::floor(phase_);
            }
            if (noise_ != 0.0f) {
                seed_ = seed_ * 1664525u + 1013904223u;
                v += noise_ * static_cast<float>(static_cast<int32_t>(seed_)) * (1.0f / 2147483648.0f);
            }
            for (int c = 0; c < f.channels; ++c) made_[static_cast<size_t>(i) * f.channels + c] = v;
        }
        callbacks_.capture(callbacks_.user, made_.data(), frames, timeNs);
    }

    std::shared_ptr<Device> device_, heard_;
    EndpointCallbacks callbacks_;
    EndpointFormat format_;             // The timer's own, for its thread still runs while timer_ is let go of.
    std::unique_ptr<Endpoint> timer_;
    Line* line_ = nullptr;
    std::vector<float> made_;
    float hears_ = 0.0f, tone_ = 0.0f, noise_ = 0.0f;
    double delay_ = 0.0, phase_ = 0.0, chirp_ = 0.0;
    uint32_t seed_ = 1;
};

class NullDriver final : public Driver {
public:
    NullDriver()
    {
        World& w = world();
        std::lock_guard lock(w.mutex);
        w.drivers.push_back(this);
    }
    ~NullDriver() override
    {
        World& w = world();
        std::lock_guard telling(w.telling);
        std::lock_guard lock(w.mutex);
        std::erase(w.drivers, this);
    }

    AudioApi api() const override { return AudioApi::Null; }
    void onChanged(std::function<void()> changed) override
    {
        std::lock_guard telling(world().telling);
        changed_ = std::move(changed);
    }
    void tell() { if (changed_) changed_(); }

    std::vector<DeviceInfo> devices(DeviceFlow flow) override
    {
        World& w = world();
        std::lock_guard lock(w.mutex);
        std::vector<DeviceInfo> list;
        for (const auto& d : w.devices)
            if (d->is.info.flow == flow) list.push_back(d->is.info);
        return list;
    }
    bool supports(StreamInput::From from) const override
    {
        return from == StreamInput::From::Microphone || from == StreamInput::From::System;
    }
    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                   std::string* error) override
    {
        const bool loopback = spec.flow == DeviceFlow::Input && spec.input.from == StreamInput::From::System;
        auto device = world().find(loopback ? DeviceFlow::Output : spec.flow, spec.device);
        if (!device) {
            if (error) *error = "there is no null device \"" + spec.device + "\"";
            return nullptr;
        }
        std::shared_ptr<Device> heard;
        if (!device->is.hears.empty() && !loopback) heard = world().find(DeviceFlow::Output, device->is.hears);
        return std::make_unique<NullEndpoint>(std::move(device), std::move(heard), spec, callbacks);
    }

private:
    std::function<void()> changed_;
};

} // namespace

std::unique_ptr<Driver> createNullDriver() { return std::make_unique<NullDriver>(); }

} // namespace detail

void setNullDevices(std::optional<std::vector<NullDevice>> devices)
{
    using detail::Device;
    detail::World& w = detail::world();
    std::lock_guard telling(w.telling);
    std::vector<detail::NullDriver*> drivers;
    {
        std::lock_guard lock(w.mutex);
        std::vector<std::shared_ptr<Device>> now;
        std::vector<NullDevice> wanted;
        if (devices) wanted = std::move(*devices);
        else for (const auto& d : detail::World::standard()) wanted.push_back(d->is);
        for (NullDevice& n : wanted) {
            const auto same = std::find_if(w.devices.begin(), w.devices.end(), [&](const auto& d) { return d->is == n; });
            now.push_back(same != w.devices.end() ? *same : std::make_shared<Device>(std::move(n)));
        }
        for (const auto& d : w.devices)
            if (std::find(now.begin(), now.end(), d) == now.end()) d->gone.store(true, std::memory_order_release);
        w.devices = std::move(now);
        drivers = w.drivers;
    }
    for (detail::NullDriver* d : drivers) d->tell();
}

float nullOutputPeak(const std::string& id)
{
    const auto d = detail::world().find(DeviceFlow::Output, id);
    return d ? d->peak.exchange(0.0f, std::memory_order_relaxed) : 0.0f;
}

double nullClock()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float nullChirp(double seconds)
{
    if (seconds < 0.0 || seconds >= kNullChirpSeconds) return 0.0f;
    constexpr double kFrom = 300.0, kTo = 3000.0;
    const double part = seconds / kNullChirpSeconds;
    const double turns = seconds * (kFrom + 0.5 * (kTo - kFrom) * part);
    const double edge = std::min({1.0, part * 10.0, (1.0 - part) * 10.0});  // 4 ms in and out
    return static_cast<float>(0.5 * edge * std::sin(2.0 * std::numbers::pi * turns));
}

void nullOutputSound(const std::string& id, double from, int sampleRate, float* out, int frames)
{
    const auto d = detail::world().find(DeviceFlow::Output, id);
    for (int i = 0; i < frames; ++i) out[i] = d ? d->at(from + static_cast<double>(i) / sampleRate) : 0.0f;
}

} // namespace broaudio
