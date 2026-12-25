#pragma once

// A microphone for a call: one device, on a stream of its own, with its echo,
// noise and loudness seen to (voice_processor.h), at the rate asked for.
//
// Any number can be open at once, on the same device or on others, beside the
// engine's own microphone. Destroying one lets its device go.
//
// The echo is taken out against everything the machine plays, whichever
// program plays it, where the system lets that be listened to
// (AudioSystem::supports(System)); that listening never leaves this class. On
// macOS the system's own canceller is used instead, which needs no such leave.
//
// The device's thread only hands the sound over. A thread of the capture's own
// does the work and calls the sinks, which may lock and allocate.

#include "broaudio/audio_system.h"
#include "broaudio/voice_processor.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace broaudio {

struct VoiceCaptureConfig {
    std::string device;             // a DeviceInfo id; empty: the default, followed as it changes
    VoiceSettings settings;         // none of them: the sound as the device gives it
    int sampleRate = 48000;         // of what comes out
    // 1 or 2. With any of the settings on, both channels are the same.
    int channels = 1;
    std::string echoDevice;         // the output that is heard; empty: the default
    std::string appId, appName;     // in the system's mixer
    bool inputGranted = false;      // DeviceStreamConfig's
    // The host took the microphone back: there is no sound from here on. On
    // the thread that took it.
    std::function<void(const std::string& refusal)> onRevoked;
};

struct VoiceCaptureInfo {
    bool        open = false;       // on a device
    std::string deviceId, deviceName;
    std::string error;              // why it is not open
    int         deviceRate = 0, deviceChannels = 0;
    double      latencySeconds = 0.0;   // from the sound to the sinks
    bool        echoBySystem = false;   // the system takes the echo out, not we
    bool        echoReference = false;  // what the speakers play is being heard
    float       peak = 0.0f;        // the largest sample since info() was last asked
    float       rms = 0.0f;         // over the last tenth of a second or so
    uint64_t    lost = 0;           // frames dropped, nobody having taken them in time
    VoiceStats  voice;
};

class VoiceCapture {
public:
    // Null, with *error, when the host refuses the microphone or the config is
    // impossible; a missing device is waited for.
    static std::unique_ptr<VoiceCapture> open(std::shared_ptr<AudioSystem> system, const VoiceCaptureConfig& config,
                                              std::string* error = nullptr);
    // Afterwards no sink runs.
    ~VoiceCapture();
    VoiceCapture(const VoiceCapture&) = delete;
    VoiceCapture& operator=(const VoiceCapture&) = delete;

    // The thread that opened it, for these two. What the DSP does changes
    // within a block; what the system does reopens the device.
    void setSettings(const VoiceSettings& settings);
    void setEchoDevice(const std::string& device);
    const VoiceSettings& settings() const { return config_.settings; }
    int sampleRate() const { return config_.sampleRate; }
    int channels() const { return config_.channels; }

    // The sound, interleaved, as it comes, on the capture's thread. Neither may
    // be called from a sink.
    using Sink = std::function<void(const float* samples, int frames, int channels, int sampleRate)>;
    uint64_t addSink(Sink sink);
    void removeSink(uint64_t id);       // it is not running when this returns

    // The same sound for one reader who asks: up to `frames`, returns how many.
    // Kept from the first call on, half a second at most.
    int read(float* out, int frames);

    VoiceCaptureInfo info();

private:
    struct Impl;
    VoiceCapture(std::unique_ptr<Impl> impl, VoiceCaptureConfig config);
    bool listen(std::string* error);    // (re)opens the streams for config_
    VoiceCaptureConfig config_;
    std::unique_ptr<Impl> impl_;
};

// How loud a microphone is, and nothing else of it: for a list of devices
// where each shows whether it hears something. Costs its device stream and a
// maximum; takes the device from nobody.
class InputMeter {
public:
    static std::unique_ptr<InputMeter> open(AudioSystem& system, const std::string& device,
                                            std::string* error = nullptr);
    ~InputMeter();
    InputMeter(const InputMeter&) = delete;
    InputMeter& operator=(const InputMeter&) = delete;

    bool  isOpen() const;
    float peak();               // the largest sample since it was last asked
    float rms() const;          // over the last tenth of a second or so

private:
    InputMeter() = default;
    static void hear(void* user, const AudioBlock& block);
    struct Levels;
    std::unique_ptr<Levels> levels_;
    std::unique_ptr<DeviceStream> stream_;      // last: it stops first
};

} // namespace broaudio
