#pragma once

// A DeviceStream's workings: the realtime path from endpoints to the user's
// callback, and the control-thread steps that open, follow and recover them.

#include "driver.h"
#include "broaudio/clock_bridge.h"
#include "broaudio/dsp/stream_resampler.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace broaudio {

struct DeviceStream::Impl {
    Impl(std::shared_ptr<AudioSystem::Impl> system, const DeviceStreamConfig& config, AudioBlockFn fn, void* user);
    ~Impl();

    // --- control thread -----------------------------------------------------
    // Brings the endpoints in line with what is wanted and what exists.
    // Returns when to be called again at the latest (steadyNs), or 0.
    int64_t service(bool devicesChanged);
    void teardown();

    const DeviceStreamConfig config;
    const std::shared_ptr<AudioSystem::Impl> system;

    // --- guarded by the system's mutex --------------------------------------
    std::optional<StreamOutput> wantOut;
    std::optional<StreamInput>  wantIn;
    uint64_t outGen = 1, inGen = 1;          // counts changes to the above
    uint64_t outTried = 0, inTried = 0;      // the last ones acted on
    bool closing = false, closed = false;
    StreamSideInfo outInfo, inInfo;          // but for the live numbers below
    uint64_t hold = 0;                       // capture_gate.h's token

    // --- realtime -> anyone -------------------------------------------------
    std::atomic<uint64_t> callbacks{0}, frames{0}, maxCallbackNs{0};
    std::atomic<double>   outLatency{0.0}, inLatency{0.0}, driftPpm{0.0};
    std::atomic<uint64_t> outGlitches{0}, inGlitches{0}, inUnderruns{0};

    // Set at once when the input is taken away; the endpoint goes later.
    std::atomic<bool> inputOff{false};
    void waitCallbackIdle() const;

private:
    static constexpr int kBlock = 1024;      // most frames per callback
    static constexpr int kLargestPush = 4096;

    struct InputSide {
        Impl* stream = nullptr;
        StreamInput input;
        std::unique_ptr<ClockBridge> bridge;            // with an output
        std::unique_ptr<StreamResampler> resampler;     // without one, where the rates differ
        int deviceChannels = 1, deviceRate = 0;
        std::vector<float> captured;     // what the bridge is given: the capture thread's
        std::vector<float> heard;        // what the callback is given
        std::vector<float> converted;
        std::unique_ptr<detail::Endpoint> endpoint;     // last: it stops first
    };

    // Control thread.
    void serviceOutput(const std::optional<StreamOutput>& want, uint64_t gen, bool& changed);
    void serviceInput(const std::optional<StreamInput>& want, uint64_t gen, bool outputChanged);
    bool openOutput(const StreamOutput& want, const std::string& device, std::string* error);
    bool openInput(const StreamInput& want, const std::string& device, uint64_t gen, std::string* error);
    void startTimer();
    void dropInput();
    void prepareOutput(int deviceRate, int deviceChannels);
    void setOutError(const std::string& error);
    void setInError(const std::string& error);

    // Realtime.
    void render(float* out, int frames, int64_t heardNs);
    void produce(float* out, int frames, int64_t heardNs);
    void capture(InputSide& side, const float* in, int frames, int64_t capturedNs);
    void call(const AudioBlock& block);

    const AudioBlockFn fn_;
    void* const user_;

    // Control thread.
    std::unique_ptr<detail::Endpoint> output_, timer_;
    std::unique_ptr<InputSide> input_;
    uint64_t outOpenGen_ = 0, inOpenGen_ = 0;
    int64_t  outRetry_ = 0, inRetry_ = 0;
    std::string outClock_;

    // The render thread's; set up while none runs.
    int rtRate_ = 0, rtChannels_ = 0;
    std::unique_ptr<StreamResampler> rtResampler_;
    std::vector<float> rtMade_, rtConverted_;
    float rtGain_ = 0.0f;
    std::atomic<float> gainTarget_{1.0f};

    std::atomic<InputSide*> liveInput_{nullptr};
    std::atomic<bool> renderBusy_{false}, captureBusy_{false};
};

struct AudioSystem::Impl : std::enable_shared_from_this<AudioSystem::Impl> {
    explicit Impl(std::unique_ptr<detail::Driver> d) : driver(std::move(d)) {}

    void start();
    void quit();
    void wake(bool devices);
    void event(DeviceEvent::Kind kind, DeviceFlow flow, const std::string& id, const std::string& name);
    // The default device's id for a flow ("" for none), and whether an id exists.
    std::string defaultDevice(DeviceFlow flow) const;

    const std::unique_ptr<detail::Driver> driver;

    mutable std::mutex mutex;
    mutable std::condition_variable work, done;
    bool dirty = false, devicesDirty = true, stopping = false, listed = false;
    std::vector<DeviceInfo> outputs, inputs;
    std::vector<std::shared_ptr<DeviceStream::Impl>> streams;
    std::vector<DeviceEvent> events;
    std::thread thread;

private:
    void run();
    void refreshDevices();
};

} // namespace broaudio
