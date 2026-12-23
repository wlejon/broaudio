#pragma once

// What a platform supplies to the device layer: a list of devices, word that
// it changed, and one device opened in one direction at the device's own
// format. Everything else (defaults, recovery, both directions at once, rates,
// channels, permission) is audio_system.cpp's, once for all of them.
//
// Every Driver and Endpoint call comes from the system's control thread, but
// for devices() and playingPrograms(), which any thread may call.

#include "broaudio/audio_system.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace broaudio::detail {

inline int64_t steadyNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct EndpointSpec {
    DeviceFlow flow = DeviceFlow::Output;
    // A device id, resolved from the default by the system; empty where there
    // is no device to name (a virtual microphone, a program's output).
    std::string device;
    StreamOutput output;       // flow Output
    StreamInput  input;        // flow Input
    double periodSeconds = 0.0;
    int    sampleRate = 48000; // wanted, for a driver that can choose
    int    channels = 2;       // likewise
    std::string appId, appName, streamName, role;
    double simulatedLatencySeconds = 0.0;   // null
};

struct EndpointFormat {
    int sampleRate = 0;
    int channels = 0;
    double periodSeconds = 0.0;
    std::string deviceId, deviceName;
    // Endpoints with the same non-empty clock run on one crystal.
    std::string clock;
    bool exclusive = false;
    bool echoCancelled = false;
};

// Called on the endpoint's realtime thread, interleaved, at its format.
struct EndpointCallbacks {
    void* user = nullptr;
    // Fill `frames`; the first is heard at `timeNs` (steadyNs' clock).
    void (*render)(void* user, float* out, int frames, int64_t timeNs) = nullptr;
    // `in` is null for silence. The first was captured at `timeNs`.
    void (*capture)(void* user, const float* in, int frames, int64_t timeNs) = nullptr;
    // Counted up when the device skipped or was not served in time.
    std::atomic<uint64_t>* glitches = nullptr;
};

class Endpoint {
public:
    // Stops: afterwards no callback runs.
    virtual ~Endpoint() = default;
    virtual bool start(std::string* error) = 0;
    virtual const EndpointFormat& format() const = 0;
    // The device is gone; it calls nobody any more. The driver's `changed`
    // follows.
    virtual bool lost() const = 0;
};

class Driver {
public:
    virtual ~Driver() = default;
    virtual AudioApi api() const = 0;
    // Called from any thread when devices, defaults or an endpoint changed.
    // Set once, before anything is opened, and emptied at the end.
    virtual void onChanged(std::function<void()> changed) = 0;
    virtual std::vector<DeviceInfo> devices(DeviceFlow flow) = 0;
    virtual std::vector<PlayingProgram> playingPrograms() { return {}; }
    virtual bool supports(StreamInput::From from) const { return from == StreamInput::From::Microphone; }
    virtual bool supports(StreamOutput::To to) const { return to == StreamOutput::To::Speakers; }
    // Opened, not started. Null with *error.
    virtual std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                           std::string* error) = 0;
};

// A system over any driver (tests bring their own).
std::shared_ptr<AudioSystem> makeAudioSystem(std::unique_ptr<Driver> driver);

// Never fails.
std::unique_ptr<Driver> createNullDriver();
// A device that is only a timer: calls render or capture (with silence) on the
// steady clock.
std::unique_ptr<Endpoint> createTimerEndpoint(DeviceFlow flow, const EndpointFormat& format,
                                              const EndpointCallbacks& callbacks,
                                              double latencySeconds = 0.0);
#ifdef _WIN32
std::unique_ptr<Driver> createWasapiDriver(std::string* error);
#endif
#ifdef __APPLE__
std::unique_ptr<Driver> createCoreAudioDriver(std::string* error);
#endif
#ifdef __linux__
// Null with *error where no daemon answers.
std::unique_ptr<Driver> createPipeWireDriver(std::string* error);
#endif

} // namespace broaudio::detail
