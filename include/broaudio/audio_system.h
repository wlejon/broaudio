#pragma once

// The machine's audio devices: playing, recording, both at once.
//
// An AudioSystem is a connection to the platform's audio (WASAPI, CoreAudio,
// PipeWire, or a timer with no device). A DeviceStream opened on it has an
// output, an input, or both, and one callback that is handed the input and
// fills the output together, at one rate, whatever the devices run at. It
// needs nothing else of broaudio: the Engine is one user of it, a voice link
// or a remote session's audio is another.
//
// Streams outlast devices. A control thread opens them, follows the system's
// defaults as they change, and reopens what was lost, so opening never waits
// for hardware. While a stream's output has no device a timer calls it at the
// same pace, and time goes on. While its input has none, it hears silence.
// (A stream with only an input is called when there is input.)
//
// An input runs on its own clock and reaches the callback through a
// ClockBridge: see clock_bridge.h for the delay that costs.
//
// Threading: the callback runs on a realtime thread, never twice at once for
// a stream; it must not lock, allocate, block or do I/O. Everything else is
// for other threads, and safe from several.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace broaudio {

enum class AudioApi { Auto, PipeWire, Wasapi, CoreAudio, Null };

// "auto", "pipewire", "wasapi", "coreaudio", "null".
const char* audioApiName(AudioApi api);
// The names above, any case ("dummy" and "none" for null). False, leaving
// *out alone, for anything else.
bool parseAudioApi(const char* name, AudioApi* out);

enum class DeviceFlow { Output, Input };

struct DeviceInfo {
    std::string id;           // stable for this machine; pass back as `device`
    std::string name;         // for people
    DeviceFlow  flow = DeviceFlow::Output;
    bool        isDefault = false;
    int         channels = 0;     // 0: not known
    int         sampleRate = 0;   // 0: not known
};

// A program that is playing sound now, for OutputOf / AllBut.
struct PlayingProgram {
    uint32_t    pid = 0;
    std::string name;
};

struct StreamOutput {
    enum class To {
        Speakers,       // `device`, or the default
        VirtualMic,     // a microphone other programs can record from (PipeWire)
    };
    To          to = To::Speakers;
    std::string device;             // empty: the default, followed as it changes
    // The device for ourselves, past the system's mixer: less delay, and no
    // other program is heard on it meanwhile. Shared where it is refused.
    bool        exclusive = false;
    // How often to be called, a wish; 0: the config's periodFrames. Longer
    // ones outlast a busy machine, and are heard later.
    double      periodSeconds = 0.0;
    // VirtualMic: its name in other programs (its id there is the config's
    // streamName, or one made from this), and whether it is the default
    // microphone while it exists.
    std::string micName;
    bool        makeDefault = false;
};

struct StreamInput {
    enum class From {
        Microphone,     // `device`, or the default
        System,         // everything this machine plays
        OutputOf,       // what process `pid` and its children play
        AllBut,         // everything but them
    };
    enum class Processing {
        Default,        // as the system sets the device up
        Raw,            // none, for hearing yourself: the least delay
        Voice,          // for calls: the system's echo cancellation and noise suppression
    };
    From        from = From::Microphone;
    std::string device;             // empty: the default, followed as it changes
    uint32_t    pid = 0;
    int         channels = 1;       // as the callback sees them
    // The device channel that is the callback's first; -1 fits all of them
    // (into one: their average). An interface's first microphone is 0.
    int         firstChannel = -1;
    Processing  processing = Processing::Default;
    // Voice: the output whose sound is the echo to cancel; empty: the default.
    // (macOS is told of none, and cancels what the default plays.)
    std::string echoReference;
    bool        exclusive = false;
};

// One callback's worth. Interleaved floats.
struct AudioBlock {
    const float* in = nullptr;      // null while the stream has no input
    float*       out = nullptr;     // null when the stream has no output; to be filled
    int          frames = 0;
    // On std::chrono::steady_clock, in ns: when the first input frame was
    // captured, and when the first output frame will be heard. 0: not known.
    int64_t      inTimeNs = 0;
    int64_t      outTimeNs = 0;
};
using AudioBlockFn = void (*)(void* user, const AudioBlock& block);

struct DeviceStreamConfig {
    std::optional<StreamOutput> output;
    std::optional<StreamInput>  input;
    int sampleRate = 48000;
    int outputChannels = 2;
    // How often to be called, in frames: a wish. The device decides.
    int periodFrames = 128;
    // Who we are in the system's mixer. Empty: "broaudio".
    std::string appId;
    std::string appName;
    std::string streamName;
    std::string role;               // PipeWire media.role ("Game", "Music", "Communication")
    // The null device only: how long after the callback a frame counts as
    // heard. 0: a period.
    double simulatedLatencySeconds = 0.0;
    // The caller has leave to record already, by a grant of its own that the
    // host asked for: capture_gate.h is not asked, and does not take it back.
    bool inputGranted = false;
    // The host took back the leave to record (capture_gate.h): the input is
    // gone. On the thread that took it back.
    std::function<void(const std::string& refusal)> onInputRevoked;
};

// One side of a stream, as it is now.
struct StreamSideInfo {
    bool        open = false;       // on a device
    std::string deviceId;
    std::string deviceName;
    int         sampleRate = 0;     // the device's own
    int         channels = 0;
    double      periodSeconds = 0.0;
    // Output: from the callback to being heard. Input: from the sound to the
    // callback, the clock bridge included.
    double      latencySeconds = 0.0;
    bool        exclusive = false;
    bool        echoCancelled = false;
    uint64_t    glitches = 0;       // times it ran dry, or the device skipped
    double      driftPpm = 0.0;     // input: how much faster its clock is than the output's
    std::string error;              // why it is not open
};

struct DeviceStreamStats {
    uint64_t callbacks = 0;
    uint64_t frames = 0;
    double   maxCallbackSeconds = 0.0;
};

struct DeviceEvent {
    enum class Kind {
        Added, Removed,       // a device
        DefaultChanged,       // the system's default for `flow` is now this device
        StreamOpened,         // a stream of ours is on this device now
        StreamLost,           // a stream of ours lost its device, and is looking for another
    };
    Kind        kind = Kind::Added;
    DeviceFlow  flow = DeviceFlow::Output;
    std::string deviceId;
    std::string name;
};

class AudioSystem;

class DeviceStream {
public:
    // Stops: once this returns the callback is not running and never will.
    ~DeviceStream();
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;

    // Changes one side while the other goes on. Adding an input asks the
    // host's leave (capture_gate.h) on this thread; false, with *error, when
    // it is refused. An input taken away is not heard again after this returns.
    bool setInput(const std::optional<StreamInput>& input, std::string* error = nullptr);
    void setOutput(const std::optional<StreamOutput>& output);

    StreamSideInfo outputInfo() const;
    StreamSideInfo inputInfo() const;
    DeviceStreamStats stats() const;
    // From the callback to being heard, now. Lock-free: for the callback too.
    double outputLatencySeconds() const noexcept;
    double inputLatencySeconds() const noexcept;

    // Waits until every side asked for is open, or failed to once. False on
    // failure or timeout. For tests and tools: nothing needs to wait.
    bool waitOpen(double seconds) const;

    struct Impl;
private:
    friend class AudioSystem;
    explicit DeviceStream(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
    std::shared_ptr<Impl> impl_;
};

class AudioSystem {
public:
    // Auto: $BROAUDIO_BACKEND when it names one, else the platform's, else
    // Null where that cannot be reached (Linux with no PipeWire). An API asked
    // for by name that is not there gives null, with *error.
    static std::shared_ptr<AudioSystem> create(AudioApi api = AudioApi::Auto, std::string* error = nullptr);
    // One for the whole process, made on first use and gone with its last
    // holder: for a capture that has no engine to ask.
    static std::shared_ptr<AudioSystem> shared();
    // Streams left open are stopped, and stay valid but silent.
    ~AudioSystem();
    AudioSystem(const AudioSystem&) = delete;
    AudioSystem& operator=(const AudioSystem&) = delete;

    AudioApi api() const;
    const char* name() const { return audioApiName(api()); }

    std::vector<DeviceInfo> devices(DeviceFlow flow) const;
    std::vector<PlayingProgram> playingPrograms() const;
    // What can be captured or offered here.
    bool supports(StreamInput::From from) const;
    bool supports(StreamOutput::To to) const;

    // Null, with *error, when the config is not possible or the host refuses
    // the input; never because a device is missing.
    std::unique_ptr<DeviceStream> open(const DeviceStreamConfig& config, AudioBlockFn fn, void* user,
                                       std::string* error = nullptr);

    // Hands over what happened since the last call, on this thread.
    void pollEvents(const std::function<void(const DeviceEvent&)>& fn);

    struct Impl;
    explicit AudioSystem(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
private:
    std::shared_ptr<Impl> impl_;
};

} // namespace broaudio
