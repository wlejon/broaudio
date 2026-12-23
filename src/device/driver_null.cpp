// No device: a timer thread stands in for one. The Null driver is made of these,
// and a stream whose output has no device runs on one meanwhile.

#include "driver.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>

namespace broaudio::detail {
namespace {

class TimerEndpoint final : public Endpoint {
public:
    TimerEndpoint(DeviceFlow flow, const EndpointFormat& format, const EndpointCallbacks& callbacks)
        : flow_(flow), format_(format), callbacks_(callbacks)
        , frames_(std::clamp(static_cast<int>(format.periodSeconds * format.sampleRate + 0.5), 16, 8192))
        , buffer_(static_cast<size_t>(frames_) * format.channels)
    {
        format_.periodSeconds = static_cast<double>(frames_) / format_.sampleRate;
        // For tests of what depends on an output's delay.
        latencyNs_ = static_cast<int64_t>(1e9 * format_.periodSeconds);
        if (const char* ms = std::getenv("BROAUDIO_NULL_LATENCY_MS"); ms && std::atof(ms) > 0.0)
            latencyNs_ = static_cast<int64_t>(1e6 * std::atof(ms));
    }
    ~TimerEndpoint() override
    {
        running_.store(false, std::memory_order_relaxed);
        if (thread_.joinable()) thread_.join();
    }

    bool start(std::string*) override
    {
        running_.store(true, std::memory_order_relaxed);
        thread_ = std::thread([this] { run(); });
        return true;
    }
    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return false; }

private:
    void run()
    {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        auto origin = begin;
        uint64_t periods = 0;
        while (running_.load(std::memory_order_relaxed)) {
            const int64_t due = std::chrono::duration_cast<std::chrono::nanoseconds>(origin.time_since_epoch()).count() +
                                static_cast<int64_t>(1e9 * format_.periodSeconds * static_cast<double>(periods));
            if (flow_ == DeviceFlow::Output)
                callbacks_.render(callbacks_.user, buffer_.data(), frames_, due + latencyNs_);
            else
                callbacks_.capture(callbacks_.user, nullptr, frames_,
                                   due - static_cast<int64_t>(1e9 * format_.periodSeconds));
            ++periods;
            auto next = origin + std::chrono::nanoseconds(
                                     static_cast<int64_t>(1e9 * format_.periodSeconds * static_cast<double>(periods)));
            // Woken late, the periods owed run back to back, so the stream
            // keeps the clock's time. Stopped for longer (a debugger, sleep)
            // it goes on from now instead.
            const auto now = Clock::now();
            if (next < now - std::chrono::milliseconds(100)) {
                next = origin = now;
                periods = 0;
            }
            std::this_thread::sleep_until(next);
        }
    }

    DeviceFlow flow_;
    EndpointFormat format_;
    EndpointCallbacks callbacks_;
    int frames_;
    int64_t latencyNs_ = 0;
    std::vector<float> buffer_;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

class NullDriver final : public Driver {
public:
    AudioApi api() const override { return AudioApi::Null; }
    void onChanged(std::function<void()>) override {}
    std::vector<DeviceInfo> devices(DeviceFlow flow) override
    {
        DeviceInfo d;
        d.id = "null";
        d.name = flow == DeviceFlow::Output ? "No output" : "No input";
        d.flow = flow;
        d.isDefault = true;
        return {d};
    }
    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                   std::string*) override
    {
        EndpointFormat f;
        f.sampleRate = spec.sampleRate;
        f.channels = spec.channels;
        f.periodSeconds = spec.periodSeconds;
        f.deviceId = f.clock = "null";
        f.deviceName = spec.flow == DeviceFlow::Output ? "No output" : "No input";
        return createTimerEndpoint(spec.flow, f, callbacks);
    }
};

} // namespace

std::unique_ptr<Endpoint> createTimerEndpoint(DeviceFlow flow, const EndpointFormat& format,
                                              const EndpointCallbacks& callbacks)
{
    return std::make_unique<TimerEndpoint>(flow, format, callbacks);
}

std::unique_ptr<Driver> createNullDriver() { return std::make_unique<NullDriver>(); }

} // namespace broaudio::detail
