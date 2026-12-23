// macOS' devices: the list, the defaults, word of changes, leave to record,
// and which programs are playing. Endpoints are coreaudio_endpoint.mm's (a
// device or a tap) and coreaudio_voice.mm's.

#include "coreaudio_common.h"

#include "broaudio/log.h"

#import <AVFoundation/AVFoundation.h>

#include <libproc.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace broaudio::detail {
namespace coreaudio {

std::vector<AudioObjectID> getList(AudioObjectID object, AudioObjectPropertySelector what,
                                   AudioObjectPropertyScope scope)
{
    const AudioObjectPropertyAddress a = address(what, scope);
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(object, &a, 0, nullptr, &size) != noErr || size == 0) return {};
    std::vector<AudioObjectID> out(size / sizeof(AudioObjectID));
    if (AudioObjectGetPropertyData(object, &a, 0, nullptr, &size, out.data()) != noErr) return {};
    out.resize(size / sizeof(AudioObjectID));
    return out;
}

std::string getString(AudioObjectID object, AudioObjectPropertySelector what)
{
    const CFStringRef s = get<CFStringRef>(object, what, nullptr);
    if (!s) return {};
    std::string out(static_cast<size_t>(CFStringGetMaximumSizeForEncoding(CFStringGetLength(s), kCFStringEncodingUTF8)) + 1,
                    '\0');
    if (!CFStringGetCString(s, out.data(), static_cast<CFIndex>(out.size()), kCFStringEncodingUTF8)) out.clear();
    CFRelease(s);
    out.resize(std::strlen(out.c_str()));
    return out;
}

AudioDeviceID deviceOf(const std::string& uid)
{
    const CFStringRef s = CFStringCreateWithCString(nullptr, uid.c_str(), kCFStringEncodingUTF8);
    if (!s) return kAudioObjectUnknown;
    const AudioObjectPropertyAddress a = address(kAudioHardwarePropertyTranslateUIDToDevice);
    AudioDeviceID device = kAudioObjectUnknown;
    UInt32 size = sizeof device;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, sizeof s, &s, &size, &device) != noErr)
        device = kAudioObjectUnknown;
    CFRelease(s);
    return device;
}

std::string deviceName(AudioDeviceID device)
{
    std::string name = getString(device, kAudioObjectPropertyName);
    return name.empty() ? getString(device, kAudioDevicePropertyDeviceUID) : name;
}

int channelsOf(AudioDeviceID device, DeviceFlow flow)
{
    const AudioObjectPropertyAddress a = address(kAudioDevicePropertyStreamConfiguration, scopeOf(flow));
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(device, &a, 0, nullptr, &size) != noErr || size < sizeof(UInt32)) return 0;
    std::vector<std::byte> memory(std::max<size_t>(size, sizeof(AudioBufferList)));
    auto* list = reinterpret_cast<AudioBufferList*>(memory.data());
    if (AudioObjectGetPropertyData(device, &a, 0, nullptr, &size, list) != noErr) return 0;
    int channels = 0;
    for (UInt32 i = 0; i < list->mNumberBuffers; ++i) channels += static_cast<int>(list->mBuffers[i].mNumberChannels);
    return channels;
}

double latencyFrames(AudioDeviceID device, DeviceFlow flow)
{
    double frames = get<UInt32>(device, kAudioDevicePropertyLatency, 0, scopeOf(flow));
    const auto streams = getList(device, kAudioDevicePropertyStreams, scopeOf(flow));
    if (!streams.empty()) frames += get<UInt32>(streams.front(), kAudioStreamPropertyLatency);
    return frames;
}

std::string failure(const char* what, OSStatus status)
{
    // Most are four letters.
    const auto u = static_cast<uint32_t>(status);
    const char c[5] = {static_cast<char>(u >> 24), static_cast<char>(u >> 16), static_cast<char>(u >> 8),
                       static_cast<char>(u), 0};
    const bool letters = std::all_of(c, c + 4, [](char x) { return x >= ' ' && x <= '~'; });
    char text[160];
    if (letters) std::snprintf(text, sizeof text, "%s failed ('%s')", what, c);
    else std::snprintf(text, sizeof text, "%s failed (%d)", what, static_cast<int>(status));
    return text;
}

int64_t steadyFromHost(uint64_t hostTime)
{
    static const mach_timebase_info_data_t base = [] {
        mach_timebase_info_data_t b;
        mach_timebase_info(&b);
        return b;
    }();
    // Both clocks now; again if we were interrupted between.
    uint64_t least = ~uint64_t{0};
    uint64_t host = 0;
    int64_t steady = 0;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const uint64_t before = mach_absolute_time();
        const int64_t s = steadyNs();
        const uint64_t gap = mach_absolute_time() - before;
        if (gap < least) {
            least = gap;
            host = before + gap / 2;
            steady = s;
        }
        if (gap * base.numer / base.denom < 2000) break;
    }
    const auto ticks = static_cast<int64_t>(hostTime - host);
    return steady + ticks * static_cast<int64_t>(base.numer) / static_cast<int64_t>(base.denom);
}

// ---------------------------------------------------------------------------
// Listeners
// ---------------------------------------------------------------------------

Listeners::Listeners() : queue_(dispatch_queue_create("broaudio.devices", DISPATCH_QUEUE_SERIAL)) {}

Listeners::~Listeners()
{
    clear();
    dispatch_release(queue_);
}

void Listeners::add(AudioObjectID object, AudioObjectPropertySelector what, std::function<void()> fn,
                    AudioObjectPropertyScope scope)
{
    One one{object, address(what, scope), nil};
    one.block = [^(UInt32, const AudioObjectPropertyAddress*) { fn(); } copy];
    if (AudioObjectAddPropertyListenerBlock(object, &one.address, queue_, one.block) == noErr) all_.push_back(one);
    else [one.block release];
}

void Listeners::soon(std::function<void()> fn)
{
    dispatch_async(queue_, ^{ fn(); });
}

void Listeners::clear()
{
    for (One& one : all_) AudioObjectRemovePropertyListenerBlock(one.object, &one.address, queue_, one.block);
    // What was already on its way.
    dispatch_sync(queue_, ^{});
    for (One& one : all_) [one.block release];
    all_.clear();
}

// ---------------------------------------------------------------------------
// Shares
// ---------------------------------------------------------------------------

namespace {

void setBuffer(AudioDeviceID device, UInt32 frames)
{
    const AudioObjectPropertyAddress a = address(kAudioDevicePropertyBufferFrameSize);
    const OSStatus s = AudioObjectSetPropertyData(device, &a, 0, nullptr, sizeof frames, &frames);
    if (s != noErr) log(LogLevel::Warn, "broaudio: %s", failure("setting the device's buffer", s).c_str());
}

AudioDeviceID systemDefault(DeviceFlow flow)
{
    return get<AudioDeviceID>(kAudioObjectSystemObject, flow == DeviceFlow::Output
                                                            ? kAudioHardwarePropertyDefaultOutputDevice
                                                            : kAudioHardwarePropertyDefaultInputDevice);
}

} // namespace

void Shares::join(AudioDeviceID device, UInt32 frames)
{
    std::lock_guard lock(mutex_);
    Use& use = uses_[device];
    if (use.frames.empty()) use.original = get<UInt32>(device, kAudioDevicePropertyBufferFrameSize);
    use.frames.insert(frames);
    setBuffer(device, *use.frames.begin());
}

void Shares::leave(AudioDeviceID device, UInt32 frames)
{
    std::lock_guard lock(mutex_);
    Use& use = uses_[device];
    if (const auto it = use.frames.find(frames); it != use.frames.end()) use.frames.erase(it);
    const UInt32 now = use.frames.empty() ? use.original : *use.frames.begin();
    if (now && now != frames && get<UInt32>(device, kAudioDevicePropertyDeviceIsAlive)) setBuffer(device, now);
    if (use.frames.empty() && use.hogs == 0) uses_.erase(device);
}

bool Shares::hog(AudioDeviceID device, std::string* why)
{
    std::lock_guard lock(mutex_);
    Use& use = uses_[device];
    if (use.hogs == 0) {
        const bool output = device == systemDefault(DeviceFlow::Output);
        const bool input = device == systemDefault(DeviceFlow::Input);
        const AudioObjectPropertyAddress a = address(kAudioDevicePropertyHogMode);
        // (Setting it takes the device if no one has it, and gives it back if
        // we do, whatever is written: so only when it is known to be free.)
        pid_t owner = get<pid_t>(device, kAudioDevicePropertyHogMode, -1);
        OSStatus s = noErr;
        if (owner == -1) {
            owner = getpid();
            s = AudioObjectSetPropertyData(device, &a, 0, nullptr, sizeof owner, &owner);
            owner = get<pid_t>(device, kAudioDevicePropertyHogMode, -1);
        }
        if (owner != getpid()) {
            *why = s != noErr ? failure("taking it", s) : "it was not given";
            return false;
        }
        use.wasDefault[static_cast<int>(DeviceFlow::Output)] = output;
        use.wasDefault[static_cast<int>(DeviceFlow::Input)] = input;
        use.standIn[0] = use.standIn[1] = kAudioObjectUnknown;
    }
    ++use.hogs;
    return true;
}

void Shares::unhog(AudioDeviceID device)
{
    std::lock_guard lock(mutex_);
    Use& use = uses_[device];
    if (use.hogs == 0 || --use.hogs > 0) return;
    const AudioObjectPropertyAddress a = address(kAudioDevicePropertyHogMode);
    pid_t none = -1;
    if (get<pid_t>(device, kAudioDevicePropertyHogMode, -1) == getpid())
        AudioObjectSetPropertyData(device, &a, 0, nullptr, sizeof none, &none);
    if (use.frames.empty()) uses_.erase(device);
}

AudioDeviceID Shares::standardGiven(DeviceFlow flow, AudioDeviceID system)
{
    const int f = static_cast<int>(flow);
    std::lock_guard lock(mutex_);
    for (auto& [device, use] : uses_) {
        if (use.hogs == 0 || !use.wasDefault[f]) continue;
        if (system == kAudioObjectUnknown || system == device) return device;
        if (use.standIn[f] == kAudioObjectUnknown) use.standIn[f] = system;
        if (system == use.standIn[f]) return device;
    }
    return system;
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

namespace {

std::string programName(pid_t pid)
{
    char path[PROC_PIDPATHINFO_MAXSIZE];
    if (proc_pidpath(pid, path, sizeof path) <= 0) return {};
    std::string name = path;
    return name.substr(name.find_last_of('/') + 1);
}

// Who is told of changes; what is still under way when the driver goes keeps it.
class Teller {
public:
    void set(std::function<void()> changed)
    {
        std::lock_guard lock(mutex_);
        changed_ = std::move(changed);
    }
    void tell()
    {
        std::lock_guard lock(mutex_);
        if (changed_) changed_();
    }

private:
    std::mutex mutex_;
    std::function<void()> changed_;
};

// The user's leave to record. Where they were never asked they are asked now,
// while the stream waits: `changed` follows their answer.
class MicrophoneLeave {
public:
    bool granted(const std::shared_ptr<Teller>& teller, std::string* error)
    {
        const AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (status == AVAuthorizationStatusAuthorized) return true;
        if (status != AVAuthorizationStatusNotDetermined) {
            *error = "macOS does not let this program use the microphone "
                     "(System Settings, Privacy & Security, Microphone)";
            return false;
        }
        NSBundle* app = [NSBundle mainBundle];
        if ([app.bundlePath hasSuffix:@".app"] && ![app objectForInfoDictionaryKey:@"NSMicrophoneUsageDescription"]) {
            // macOS ends an app that asks without saying what for.
            *error = "this app's Info.plist has no NSMicrophoneUsageDescription, so macOS will not let it ask "
                     "to use the microphone";
            return false;
        }
        if (!asked_) {
            asked_ = true;
            // (Copies: the answer may come when the driver is long gone.)
            const auto answered = answered_;
            const std::shared_ptr<Teller> told = teller;
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                                     completionHandler:^(BOOL) {
                                         answered->store(true);
                                         told->tell();
                                     }];
        }
        *error = answered_->load() ? "macOS could not ask for leave to use the microphone (is anyone logged in at its screen?)"
                                   : "waiting for leave to use the microphone";
        return false;
    }

private:
    bool asked_ = false;
    std::shared_ptr<std::atomic<bool>> answered_ = std::make_shared<std::atomic<bool>>(false);
};

class CoreAudioDriver final : public Driver {
public:
    ~CoreAudioDriver() override
    {
        listeners_.clear();
        teller_->set({});
    }

    void connect()
    {
        for (AudioObjectPropertySelector what :
             {kAudioHardwarePropertyDevices, kAudioHardwarePropertyDefaultOutputDevice,
              kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyServiceRestarted})
            listeners_.add(kAudioObjectSystemObject, what, [this] { look(); });
        look();
    }

    AudioApi api() const override { return AudioApi::CoreAudio; }
    void onChanged(std::function<void()> changed) override { teller_->set(std::move(changed)); }

    std::vector<DeviceInfo> devices(DeviceFlow flow) override
    {
        const AudioDeviceID standard = shares_->standardGiven(flow, systemDefault(flow));
        std::vector<DeviceInfo> out;
        for (AudioDeviceID device : getList(kAudioObjectSystemObject, kAudioHardwarePropertyDevices)) {
            DeviceInfo d;
            d.channels = channelsOf(device, flow);
            if (d.channels == 0 || get<UInt32>(device, kAudioDevicePropertyIsHidden)) continue;
            d.id = getString(device, kAudioDevicePropertyDeviceUID);
            // Our taps', and the voice processing's.
            if (d.id.empty() || d.id.starts_with(kPrivatePrefix) || d.id.starts_with("VPAUAggregateAudioDevice")) continue;
            d.name = deviceName(device);
            d.flow = flow;
            d.isDefault = device == standard;
            d.sampleRate = static_cast<int>(get<Float64>(device, kAudioDevicePropertyNominalSampleRate) + 0.5);
            out.push_back(std::move(d));
        }
        return out;
    }

    std::vector<PlayingProgram> playingPrograms() override
    {
        std::vector<PlayingProgram> out;
#if BROAUDIO_HAS_AUDIO_TAPS
        if (@available(macOS 14.2, *)) {
            for (AudioObjectID p : getList(kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList)) {
                const pid_t pid = get<pid_t>(p, kAudioProcessPropertyPID, 0);
                if (pid <= 0 || !get<UInt32>(p, kAudioProcessPropertyIsRunningOutput)) continue;
                const auto same = [&](const PlayingProgram& q) { return q.pid == static_cast<uint32_t>(pid); };
                if (std::none_of(out.begin(), out.end(), same))
                    out.push_back({static_cast<uint32_t>(pid), programName(pid)});
            }
        }
#endif
        return out;
    }

    bool supports(StreamInput::From from) const override
    {
        return from == StreamInput::From::Microphone || tapsAvailable();
    }

    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                   std::string* error) override
    {
        std::string why;
        std::unique_ptr<Endpoint> e;
        @autoreleasepool {
            const bool microphone = spec.flow == DeviceFlow::Input && spec.input.from == StreamInput::From::Microphone;
            auto changed = [teller = teller_] { teller->tell(); };
            if (!microphone || leave_.granted(teller_, &why)) {
                const bool voice = microphone && spec.input.processing == StreamInput::Processing::Voice;
                if (voice) {
                    e = openVoice(spec, callbacks, shares_, changed, &why);
                    if (!e) log(LogLevel::Warn, "broaudio: no voice processing (%s)", why.c_str());
                }
                if (!e) e = openHal(spec, callbacks, shares_, changed, &why);
            }
        }
        if (!e && error) *error = why;
        return e;
    }

private:
    // Our own taps come and go as devices too: only a list that reads
    // otherwise is news.
    void look()
    {
        std::lock_guard lock(looking_);
        std::string now;
        for (DeviceFlow flow : {DeviceFlow::Output, DeviceFlow::Input})
            for (const DeviceInfo& d : devices(flow))
                now += d.id + '\n' + d.name + (d.isDefault ? "\n*\n" : "\n \n");
        if (now == seen_) return;
        seen_ = std::move(now);
        teller_->tell();
    }

    std::shared_ptr<Teller> teller_ = std::make_shared<Teller>();
    std::shared_ptr<Shares> shares_ = std::make_shared<Shares>();
    MicrophoneLeave leave_;
    std::mutex looking_;
    std::string seen_;
    Listeners listeners_;
};

} // namespace
} // namespace coreaudio

std::unique_ptr<Driver> createCoreAudioDriver(std::string*)
{
    auto d = std::make_unique<coreaudio::CoreAudioDriver>();
    d->connect();
    return d;
}

} // namespace broaudio::detail
