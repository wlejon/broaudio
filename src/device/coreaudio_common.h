#pragma once

// What the CoreAudio driver's files share: reading properties, being told of
// changes, and what our own streams on one device must agree on. Objective-C++.

#include "driver.h"

#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>

// Process taps: macOS 14.2, and an SDK that knows them.
#if __has_include(<CoreAudio/AudioHardwareTapping.h>)
#  import <CoreAudio/AudioHardwareTapping.h>
#  import <CoreAudio/CATapDescription.h>
#  define BROAUDIO_HAS_AUDIO_TAPS 1
#else
#  define BROAUDIO_HAS_AUDIO_TAPS 0
#endif

#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace broaudio::detail::coreaudio {

// Our own made-up devices, which no list shows.
inline constexpr const char* kPrivatePrefix = "broaudio-";

inline AudioObjectPropertyAddress address(AudioObjectPropertySelector what,
                                          AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal)
{
    return {what, scope, kAudioObjectPropertyElementMain};
}

inline AudioObjectPropertyScope scopeOf(DeviceFlow flow)
{
    return flow == DeviceFlow::Output ? kAudioObjectPropertyScopeOutput : kAudioObjectPropertyScopeInput;
}

template <class T>
T get(AudioObjectID object, AudioObjectPropertySelector what, T otherwise = {},
      AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal)
{
    const AudioObjectPropertyAddress a = address(what, scope);
    T v = otherwise;
    UInt32 size = sizeof v;
    return AudioObjectGetPropertyData(object, &a, 0, nullptr, &size, &v) == noErr ? v : otherwise;
}

std::vector<AudioObjectID> getList(AudioObjectID object, AudioObjectPropertySelector what,
                                   AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal);
std::string getString(AudioObjectID object, AudioObjectPropertySelector what);
AudioDeviceID deviceOf(const std::string& uid);    // kAudioObjectUnknown: not there
std::string deviceName(AudioDeviceID device);
int channelsOf(AudioDeviceID device, DeviceFlow flow);
// From the HAL's time for a frame to its sound: the device's and its stream's.
double latencyFrames(AudioDeviceID device, DeviceFlow flow);
std::string failure(const char* what, OSStatus status);

// steadyNs() for a moment of the host's clock. (They part when the machine
// sleeps: one counts it, the other does not.)
int64_t steadyFromHost(uint64_t hostTime);

// Told of properties that change, on a queue of its own. Once clear() returns
// nothing is being told and nothing will be.
class Listeners {
public:
    Listeners();
    ~Listeners();
    Listeners(const Listeners&) = delete;
    Listeners& operator=(const Listeners&) = delete;
    void add(AudioObjectID object, AudioObjectPropertySelector what, std::function<void()> fn,
             AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal);
    // Calls it once, on the same queue: for what changed before it was added.
    void soon(std::function<void()> fn);
    void clear();

private:
    struct One {
        AudioObjectID object;
        AudioObjectPropertyAddress address;
        AudioObjectPropertyListenerBlock block;
    };
    dispatch_queue_t queue_;
    std::vector<One> all_;
};

// What this process's streams on one device have in common: its buffer, which
// is as short as any of them asked for, and its being ours alone.
class Shares {
public:
    void join(AudioDeviceID device, UInt32 frames);
    void leave(AudioDeviceID device, UInt32 frames);
    bool hog(AudioDeviceID device, std::string* why);
    void unhog(AudioDeviceID device);
    // While we have the default device to ourselves the system names none, or
    // another in its place: still the one it was, until the user chooses.
    AudioDeviceID standardGiven(DeviceFlow flow, AudioDeviceID system);

private:
    struct Use {
        std::multiset<UInt32> frames;
        UInt32 original = 0;
        int hogs = 0;
        bool wasDefault[2] = {};                 // by DeviceFlow
        AudioDeviceID standIn[2] = {};           // what the system named instead
    };
    std::mutex mutex_;
    std::map<AudioDeviceID, Use> uses_;
};

using Changed = std::function<void()>;

bool tapsAvailable();
std::unique_ptr<Endpoint> openHal(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                  std::shared_ptr<Shares> shares, Changed changed, std::string* error);
// The microphone through the system's voice processing.
std::unique_ptr<Endpoint> openVoice(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                    std::shared_ptr<Shares> shares, Changed changed, std::string* error);

// A process tap, and the private device that makes it readable.
class Tap {
public:
    // What `device` plays, or what programs do (spec.input).
    static std::unique_ptr<Tap> create(const EndpointSpec& spec, AudioDeviceID device, std::string* why);
    ~Tap();
    Tap(const Tap&) = delete;
    Tap& operator=(const Tap&) = delete;
    AudioDeviceID device() const { return aggregate_; }
    // Programs come and go: takes in the ones that belong now. False: it
    // could not, and has to be made anew.
    bool followPrograms();
    bool ofPrograms() const { return input_.from != StreamInput::From::System; }

private:
    Tap() = default;
    AudioObjectID tap_ = kAudioObjectUnknown;
    AudioDeviceID aggregate_ = kAudioObjectUnknown;
    StreamInput input_;
    std::vector<AudioObjectID> programs_;
};

} // namespace broaudio::detail::coreaudio
