// The microphone through macOS' voice processing: echo cancellation, noise
// suppression and gain control, in an audio unit that also listens to what
// the default output plays, which is what it takes out.

#include "coreaudio_common.h"

#include "broaudio/log.h"

#import <AudioToolbox/AudioToolbox.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace broaudio::detail::coreaudio {
namespace {

constexpr AudioUnitElement kSpeakers = 0, kMicrophone = 1;

class VoiceEndpoint final : public Endpoint {
public:
    VoiceEndpoint(const EndpointSpec& spec, const EndpointCallbacks& callbacks, std::shared_ptr<Shares> shares,
                  Changed changed)
        : spec_(spec), callbacks_(callbacks), shares_(std::move(shares)), changed_(std::move(changed))
    {
    }

    ~VoiceEndpoint() override
    {
        listeners_.clear();
        running_.store(false, std::memory_order_seq_cst);
        if (unit_) {
            AudioOutputUnitStop(unit_);
            while (busy_.load(std::memory_order_seq_cst)) std::this_thread::sleep_for(std::chrono::microseconds(100));
            AudioUnitUninitialize(unit_);
            AudioComponentInstanceDispose(unit_);
        }
        if (joined_) shares_->leave(device_, wanted_);
    }

    bool open(std::string* why)
    {
        device_ = deviceOf(spec_.device);
        if (device_ == kAudioObjectUnknown) {
            *why = "that device is not there";
            return false;
        }
        format_.deviceId = spec_.device;
        format_.deviceName = deviceName(device_);
        format_.sampleRate = spec_.sampleRate;
        format_.channels = 1;
        deviceRate_ = get<Float64>(device_, kAudioDevicePropertyNominalSampleRate);

        AudioComponentDescription d{};
        d.componentType = kAudioUnitType_Output;
        d.componentSubType = kAudioUnitSubType_VoiceProcessingIO;
        d.componentManufacturer = kAudioUnitManufacturer_Apple;
        const AudioComponent component = AudioComponentFindNext(nullptr, &d);
        if (!component) {
            *why = "there is none";
            return false;
        }
        OSStatus s = AudioComponentInstanceNew(component, &unit_);
        if (s != noErr) return fail("making it", s, why);

        s = set(kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, kMicrophone, device_);
        if (s != noErr) return fail("choosing the microphone", s, why);

        const auto range = get<AudioValueRange>(device_, kAudioDevicePropertyBufferFrameSizeRange, {16.0, 4096.0},
                                                kAudioObjectPropertyScopeInput);
        wanted_ = static_cast<UInt32>(std::clamp(std::round(spec_.periodSeconds * deviceRate_), range.mMinimum,
                                                 std::max(range.mMinimum, range.mMaximum)));
        shares_->join(device_, wanted_);
        joined_ = true;

        AudioStreamBasicDescription f{};
        f.mSampleRate = format_.sampleRate;
        f.mFormatID = kAudioFormatLinearPCM;
        f.mFormatFlags = kAudioFormatFlagsNativeFloatPacked;
        f.mBytesPerPacket = f.mBytesPerFrame = sizeof(float);
        f.mFramesPerPacket = f.mChannelsPerFrame = 1;
        f.mBitsPerChannel = 32;
        s = set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, kMicrophone, f);
        if (s == noErr) s = set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, kSpeakers, f);
        if (s != noErr) return fail("setting its format", s, why);

        // It is a pair of speakers too, of which we use nothing: our output
        // is an endpoint of its own.
        s = set(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, kSpeakers,
                AURenderCallbackStruct{&VoiceEndpoint::silence, this});
        if (s == noErr)
            s = set(kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, kMicrophone,
                    AURenderCallbackStruct{&VoiceEndpoint::input, this});
        if (s != noErr) return fail("setting it up", s, why);

#if BROAUDIO_HAS_AUDIO_TAPS
        // Our listening should not turn every other program down more than it must.
        if (@available(macOS 14.0, *)) {
            AUVoiceIOOtherAudioDuckingConfiguration duck{};
            duck.mEnableAdvancedDucking = false;
            duck.mDuckingLevel = kAUVoiceIOOtherAudioDuckingLevelMin;
            set(kAUVoiceIOProperty_OtherAudioDuckingConfiguration, kAudioUnitScope_Global, 0, duck);
        }
#endif
        s = AudioUnitInitialize(unit_);
        if (s != noErr) return fail("starting it", s, why);

        const UInt32 bypass = read<UInt32>(kAUVoiceIOProperty_BypassVoiceProcessing, kAudioUnitScope_Global, 0, 1);
        format_.echoCancelled = bypass == 0;
        const UInt32 frames = get<UInt32>(device_, kAudioDevicePropertyBufferFrameSize, wanted_);
        format_.periodSeconds = frames / deviceRate_;
        const UInt32 most = read<UInt32>(kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, 4096);
        buffer_.resize(std::max<size_t>(most, 8192));
        const double unit = read<Float64>(kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, 0.0);
        latencyNs_ = static_cast<int64_t>(
            1e9 * (unit + latencyFrames(device_, DeviceFlow::Input) / deviceRate_));
        listen();
        log(LogLevel::Info, "broaudio: coreaudio voice: %d Hz, buffer %u at %.0f Hz, latency %.1f ms (its own %.1f)",
            format_.sampleRate, frames, deviceRate_, 1e-6 * static_cast<double>(latencyNs_), 1e3 * unit);
        return true;
    }

    bool start(std::string* error) override
    {
        running_.store(true, std::memory_order_seq_cst);
        const OSStatus s = AudioOutputUnitStart(unit_);
        if (s == noErr) return true;
        running_.store(false, std::memory_order_seq_cst);
        if (error) *error = failure("starting the voice processing", s);
        return false;
    }

    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return lost_.load(std::memory_order_acquire); }

private:
    template <class T>
    OSStatus set(AudioUnitPropertyID what, AudioUnitScope scope, AudioUnitElement element, const T& value)
    {
        return AudioUnitSetProperty(unit_, what, scope, element, &value, sizeof value);
    }
    template <class T>
    T read(AudioUnitPropertyID what, AudioUnitScope scope, AudioUnitElement element, T otherwise) const
    {
        T v = otherwise;
        UInt32 size = sizeof v;
        return AudioUnitGetProperty(unit_, what, scope, element, &v, &size) == noErr ? v : otherwise;
    }
    static bool fail(const char* what, OSStatus s, std::string* why)
    {
        *why = failure(what, s);
        return false;
    }

    void lose()
    {
        if (!lost_.exchange(true, std::memory_order_acq_rel)) {
            running_.store(false, std::memory_order_seq_cst);
            changed_();
        }
    }

    void listen()
    {
        auto check = [this] {
            if (!get<UInt32>(device_, kAudioDevicePropertyDeviceIsAlive) ||
                get<Float64>(device_, kAudioDevicePropertyNominalSampleRate) != deviceRate_)
                lose();
        };
        listeners_.add(device_, kAudioDevicePropertyDeviceIsAlive, check);
        listeners_.add(device_, kAudioDevicePropertyNominalSampleRate, check);
        // It would go on listening to the speakers there were.
        listeners_.add(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, [this] { lose(); });
        listeners_.add(kAudioObjectSystemObject, kAudioHardwarePropertyServiceRestarted, [this] { lose(); });
    }

    static OSStatus silence(void*, AudioUnitRenderActionFlags* flags, const AudioTimeStamp*, UInt32, UInt32,
                            AudioBufferList* out)
    {
        for (UInt32 i = 0; i < out->mNumberBuffers; ++i)
            std::memset(out->mBuffers[i].mData, 0, out->mBuffers[i].mDataByteSize);
        *flags |= kAudioUnitRenderAction_OutputIsSilence;
        return noErr;
    }

    static OSStatus input(void* user, AudioUnitRenderActionFlags* flags, const AudioTimeStamp* time, UInt32,
                          UInt32 frames, AudioBufferList*)
    {
        auto& self = *static_cast<VoiceEndpoint*>(user);
        self.busy_.store(true, std::memory_order_seq_cst);
        if (self.running_.load(std::memory_order_seq_cst)) self.record(flags, *time, frames);
        self.busy_.store(false, std::memory_order_seq_cst);
        return noErr;
    }

    void record(AudioUnitRenderActionFlags* flags, const AudioTimeStamp& time, UInt32 frames)
    {
        if (frames == 0 || frames > buffer_.size()) return;
        AudioBufferList list{};
        list.mNumberBuffers = 1;
        list.mBuffers[0] = {1, static_cast<UInt32>(frames * sizeof(float)), buffer_.data()};
        const bool heard = AudioUnitRender(unit_, flags, &time, kMicrophone, frames, &list) == noErr;
        bool skipped = !heard;
        if (time.mFlags & kAudioTimeStampSampleTimeValid) {
            skipped |= nextSample_ >= 0.0 && std::fabs(time.mSampleTime - nextSample_) > 1.0;
            nextSample_ = time.mSampleTime + frames;
        }
        if (skipped) callbacks_.glitches->fetch_add(1, std::memory_order_relaxed);
        const int64_t at = time.mFlags & kAudioTimeStampHostTimeValid
                               ? steadyFromHost(time.mHostTime)
                               : steadyNs() - static_cast<int64_t>(1e9 * frames / format_.sampleRate);
        callbacks_.capture(callbacks_.user, heard ? static_cast<const float*>(list.mBuffers[0].mData) : nullptr,
                           static_cast<int>(frames), at - latencyNs_);
    }

    const EndpointSpec spec_;
    const EndpointCallbacks callbacks_;
    const std::shared_ptr<Shares> shares_;
    const Changed changed_;
    EndpointFormat format_;
    AudioDeviceID device_ = kAudioObjectUnknown;
    AudioUnit unit_ = nullptr;
    double deviceRate_ = 0.0;
    int64_t latencyNs_ = 0;
    UInt32 wanted_ = 0;
    bool joined_ = false;
    std::atomic<bool> running_{false}, busy_{false}, lost_{false};

    // The unit's thread's own.
    std::vector<float> buffer_;
    double nextSample_ = -1.0;

    Listeners listeners_;
};

} // namespace

std::unique_ptr<Endpoint> openVoice(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                    std::shared_ptr<Shares> shares, Changed changed, std::string* error)
{
    auto e = std::make_unique<VoiceEndpoint>(spec, callbacks, std::move(shares), std::move(changed));
    if (e->open(error)) return e;
    return nullptr;
}

} // namespace broaudio::detail::coreaudio
