// No device: a timer thread stands in for one. The Null driver is made of these,
// and a stream whose output has no device runs on one meanwhile.

#include "driver.h"

#include <algorithm>
#include <atomic>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace broaudio::detail {
namespace {

// Sleeps to within a fraction of a period. (Windows wakes ordinary sleeps only
// every 15.6 ms, which would run five periods at a time.)
class Sleeper {
public:
    using Clock = std::chrono::steady_clock;
#ifdef _WIN32
    Sleeper() : timer_(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)) {}
    ~Sleeper() { if (timer_) CloseHandle(timer_); }
    void until(Clock::time_point when)
    {
        const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(when - Clock::now()).count();
        if (left <= 0) return;
        LARGE_INTEGER due;
        due.QuadPart = -(left / 100);   // relative, in 100 ns
        if (timer_ && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_, INFINITE);
        else std::this_thread::sleep_until(when);
    }

private:
    HANDLE timer_;
#else
    void until(Clock::time_point when) { std::this_thread::sleep_until(when); }
#endif
};

class TimerEndpoint final : public Endpoint {
public:
    TimerEndpoint(DeviceFlow flow, const EndpointFormat& format, const EndpointCallbacks& callbacks,
                  double latencySeconds)
        : flow_(flow), format_(format), callbacks_(callbacks)
        , frames_(std::clamp(static_cast<int>(format.periodSeconds * format.sampleRate + 0.5), 16, 8192))
        , buffer_(static_cast<size_t>(frames_) * format.channels)
    {
        format_.periodSeconds = static_cast<double>(frames_) / format_.sampleRate;
        latencyNs_ = static_cast<int64_t>(1e9 * (latencySeconds > 0.0 ? latencySeconds : format_.periodSeconds));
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
        Sleeper sleeper;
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
            sleeper.until(next);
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
        return createTimerEndpoint(spec.flow, f, callbacks, spec.simulatedLatencySeconds);
    }
};

} // namespace

std::unique_ptr<Endpoint> createTimerEndpoint(DeviceFlow flow, const EndpointFormat& format,
                                              const EndpointCallbacks& callbacks, double latencySeconds)
{
    return std::make_unique<TimerEndpoint>(flow, format, callbacks, latencySeconds);
}

std::unique_ptr<Driver> createNullDriver() { return std::make_unique<NullDriver>(); }

} // namespace broaudio::detail
