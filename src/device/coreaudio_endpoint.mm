// One CoreAudio device (or a tap of what is played) opened in one direction.
//
// The device calls an IOProc of ours itself, with no audio unit between: at
// its own rate, in floats, every buffer. The buffer is this process's own, so
// asking for a short one costs no other program anything.

#include "coreaudio_common.h"

#include "broaudio/log.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <thread>

namespace broaudio::detail::coreaudio {
namespace {

constexpr int kChunk = 1024;    // frames at a time where they have to be rearranged

class HalEndpoint final : public Endpoint {
public:
    HalEndpoint(const EndpointSpec& spec, const EndpointCallbacks& callbacks, std::shared_ptr<Shares> shares,
                Changed changed)
        : spec_(spec), callbacks_(callbacks), shares_(std::move(shares)), changed_(std::move(changed))
        , output_(spec.flow == DeviceFlow::Output)
    {
    }

    ~HalEndpoint() override
    {
        listeners_.clear();
        running_.store(false, std::memory_order_seq_cst);
        if (proc_) {
            AudioDeviceStop(device_, proc_);
            AudioDeviceDestroyIOProcID(device_, proc_);
            while (busy_.load(std::memory_order_seq_cst)) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (joined_) shares_->leave(device_, wanted_);
        if (format_.exclusive) shares_->unhog(device_);
    }

    bool open(std::string* why)
    {
        using From = StreamInput::From;
        const bool tapped = !output_ && spec_.input.from != From::Microphone;
        AudioDeviceID named = kAudioObjectUnknown;
        if (!spec_.device.empty()) {
            named = deviceOf(spec_.device);
            if (named == kAudioObjectUnknown) {
                *why = "that device is not there";
                return false;
            }
            format_.deviceId = spec_.device;
            format_.deviceName = deviceName(named);
        }
        if (tapped) {
            tap_ = Tap::create(spec_, named, why);
            if (!tap_) return false;
            device_ = tap_->device();
            if (tap_->ofPrograms()) format_.deviceName = "process " + std::to_string(spec_.input.pid);
        } else {
            device_ = named;
            const pid_t owner = get<pid_t>(device_, kAudioDevicePropertyHogMode, -1);
            if (owner != -1 && owner != getpid()) {
                *why = "another program has it for itself";
                return false;
            }
            if (output_ ? spec_.output.exclusive : spec_.input.exclusive) {
                std::string refused;
                format_.exclusive = shares_->hog(device_, &refused);
                if (!format_.exclusive)
                    log(LogLevel::Warn, "broaudio: %s is not to be had exclusively (%s); shared",
                        format_.deviceName.c_str(), refused.c_str());
            }
        }
        format_.sampleRate = static_cast<int>(std::lround(get<Float64>(device_, kAudioDevicePropertyNominalSampleRate)));
        if (format_.sampleRate <= 0) {
            *why = "the device does not tell its rate";
            return false;
        }
        if (!readStreams(why)) return false;
        chooseBuffer();
        readLatency();
        nameClock(named);
        if (!makeProc(why)) return false;
        listen(named);
        log(LogLevel::Info, "broaudio: coreaudio %s: %d Hz, %d of %d channels, buffer %.0f, latency %.1f ms",
            output_ ? "output" : tapped ? "tap" : "input", format_.sampleRate, format_.channels, deviceChannels_,
            format_.periodSeconds * format_.sampleRate, 1e-6 * static_cast<double>(latencyNs_.load()));
        return true;
    }

    bool start(std::string* error) override
    {
        running_.store(true, std::memory_order_seq_cst);
        const OSStatus s = AudioDeviceStart(device_, proc_);
        if (s == noErr) return true;
        running_.store(false, std::memory_order_seq_cst);
        if (error) *error = failure("starting the device", s);
        return false;
    }

    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return lost_.load(std::memory_order_acquire); }

private:
    // One stream of the device is one buffer of the IOProc's.
    struct Part {
        int channels = 0;      // interleaved in it
        bool used = false;
    };
    // Where a channel of ours is.
    struct Place {
        int part = 0, channel = 0;
    };

    bool readStreams(std::string* why)
    {
        std::vector<Place> all;
        for (AudioStreamID s : getList(device_, kAudioDevicePropertyStreams, scopeOf(spec_.flow))) {
            const auto f = get<AudioStreamBasicDescription>(s, kAudioStreamPropertyVirtualFormat);
            if (f.mFormatID != kAudioFormatLinearPCM || !(f.mFormatFlags & kAudioFormatFlagIsFloat) ||
                f.mBitsPerChannel != 32) {
                *why = "the device's format is not one we know";
                return false;
            }
            Part p;
            p.channels = static_cast<int>(f.mChannelsPerFrame);
            for (int c = 0; c < p.channels; ++c) all.push_back({static_cast<int>(parts_.size()), c});
            parts_.push_back(p);
        }
        deviceChannels_ = static_cast<int>(all.size());
        if (all.empty()) {
            *why = output_ ? "the device has no output" : "the device has no input";
            return false;
        }
        places_ = all;
        if (output_ && spec_.channels <= 2 && all.size() > 2) {
            // The pair the device is set to play stereo on.
            struct Pair { UInt32 left, right; };
            const Pair pair = get<Pair>(device_, kAudioDevicePropertyPreferredChannelsForStereo, {1, 2},
                                        kAudioObjectPropertyScopeOutput);
            const bool sound = pair.left >= 1 && pair.right >= 1 && pair.left <= all.size() && pair.right <= all.size();
            places_ = {all[sound ? pair.left - 1 : 0], all[sound ? pair.right - 1 : 1]};
        }
        for (const Place& p : places_) parts_[static_cast<size_t>(p.part)].used = true;
        format_.channels = static_cast<int>(places_.size());
        // As they lie in one buffer: nothing to rearrange.
        direct_ = places_.front().channel == 0 &&
                  parts_[static_cast<size_t>(places_.front().part)].channels == format_.channels;
        for (int c = 0; c < format_.channels; ++c)
            direct_ &= places_[static_cast<size_t>(c)].part == places_.front().part &&
                       places_[static_cast<size_t>(c)].channel == c;
        if (!direct_) scratch_.resize(static_cast<size_t>(kChunk) * places_.size());
        return true;
    }

    void chooseBuffer()
    {
        const auto range = get<AudioValueRange>(device_, kAudioDevicePropertyBufferFrameSizeRange, {16.0, 4096.0},
                                                scopeOf(spec_.flow));
        const double want = std::clamp(std::round(spec_.periodSeconds * format_.sampleRate), range.mMinimum,
                                       std::max(range.mMinimum, range.mMaximum));
        wanted_ = static_cast<UInt32>(want);
        shares_->join(device_, wanted_);
        joined_ = true;
        frames_ = get<UInt32>(device_, kAudioDevicePropertyBufferFrameSize, wanted_, scopeOf(spec_.flow));
        format_.periodSeconds = static_cast<double>(frames_) / format_.sampleRate;
    }

    void readLatency()
    {
        latencyNs_.store(static_cast<int64_t>(1e9 * latencyFrames(device_, spec_.flow) / format_.sampleRate),
                         std::memory_order_relaxed);
    }

    // Blocks on one crystal keep their places only if they are also as long:
    // so rate and buffer are part of the name.
    void nameClock(AudioDeviceID named)
    {
        if (named == kAudioObjectUnknown) return;
        const UInt32 domain = get<UInt32>(named, kAudioDevicePropertyClockDomain);
        const UInt32 rate = static_cast<UInt32>(format_.sampleRate), d = std::gcd(rate, frames_);
        format_.clock = (domain ? "domain " + std::to_string(domain) : format_.deviceId) + " " +
                        std::to_string(frames_ / d) + "/" + std::to_string(rate / d);
    }

    bool makeProc(std::string* why)
    {
        OSStatus s = AudioDeviceCreateIOProcID(device_, &HalEndpoint::io, this, &proc_);
        if (s != noErr || !proc_) {
            *why = failure("setting the device up", s);
            return false;
        }
        // Only what we use: playing on a device that also records is not to
        // open its microphone.
        for (DeviceFlow flow : {DeviceFlow::Output, DeviceFlow::Input}) {
            const size_t n = getList(device_, kAudioDevicePropertyStreams, scopeOf(flow)).size();
            if (n == 0) continue;
            std::vector<std::byte> memory(offsetof(AudioHardwareIOProcStreamUsage, mStreamIsOn) + n * sizeof(UInt32));
            auto* usage = reinterpret_cast<AudioHardwareIOProcStreamUsage*>(memory.data());
            usage->mIOProc = reinterpret_cast<void*>(proc_);
            usage->mNumberStreams = static_cast<UInt32>(n);
            for (size_t i = 0; i < n; ++i)
                usage->mStreamIsOn[i] = flow == spec_.flow && i < parts_.size() && parts_[i].used;
            const AudioObjectPropertyAddress a = address(kAudioDevicePropertyIOProcStreamUsage, scopeOf(flow));
            s = AudioObjectSetPropertyData(device_, &a, 0, nullptr, static_cast<UInt32>(memory.size()), usage);
            if (s != noErr) log(LogLevel::Warn, "broaudio: %s", failure("choosing the device's streams", s).c_str());
        }
        return true;
    }

    void lose()
    {
        if (!lost_.exchange(true, std::memory_order_acq_rel)) {
            running_.store(false, std::memory_order_seq_cst);
            changed_();
        }
    }

    void watch(AudioDeviceID device, DeviceFlow flow)
    {
        const int rate = static_cast<int>(std::lround(get<Float64>(device, kAudioDevicePropertyNominalSampleRate)));
        const int channels = channelsOf(device, flow);
        auto check = [this, device, flow, rate, channels] {
            const pid_t owner = get<pid_t>(device, kAudioDevicePropertyHogMode, -1);
            if (!get<UInt32>(device, kAudioDevicePropertyDeviceIsAlive) || (owner != -1 && owner != getpid()) ||
                static_cast<int>(std::lround(get<Float64>(device, kAudioDevicePropertyNominalSampleRate))) != rate ||
                channelsOf(device, flow) != channels)
                lose();
        };
        listeners_.add(device, kAudioDevicePropertyDeviceIsAlive, check);
        listeners_.add(device, kAudioDevicePropertyNominalSampleRate, check);
        listeners_.add(device, kAudioDevicePropertyStreamConfiguration, check, scopeOf(flow));
        listeners_.add(device, kAudioDevicePropertyHogMode, check);
    }

    void listen(AudioDeviceID named)
    {
        watch(device_, spec_.flow);
        listeners_.add(device_, kAudioDevicePropertyIOStoppedAbnormally, [this] { lose(); });
        listeners_.add(device_, kAudioDevicePropertyLatency, [this] { readLatency(); }, scopeOf(spec_.flow));
        listeners_.add(kAudioObjectSystemObject, kAudioHardwarePropertyServiceRestarted, [this] { lose(); });
#if BROAUDIO_HAS_AUDIO_TAPS
        if (tap_) {
            if (named != kAudioObjectUnknown) watch(named, DeviceFlow::Output);
            if (tap_->ofPrograms()) {
                auto follow = [this] { if (!tap_->followPrograms()) lose(); };
                listeners_.add(kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList, follow);
                listeners_.soon(follow);
            }
        }
#endif
    }

    // --- the device's thread ------------------------------------------------

    static OSStatus io(AudioObjectID, const AudioTimeStamp*, const AudioBufferList* in, const AudioTimeStamp* inTime,
                       AudioBufferList* out, const AudioTimeStamp* outTime, void* user)
    {
        auto& self = *static_cast<HalEndpoint*>(user);
        self.busy_.store(true, std::memory_order_seq_cst);
        // (What is not filled is silent already.)
        if (self.running_.load(std::memory_order_seq_cst)) {
            if (self.output_) self.play(*out, *outTime);
            else self.record(*in, *inTime);
        }
        self.busy_.store(false, std::memory_order_seq_cst);
        return noErr;
    }

    int framesIn(const AudioBufferList& list) const
    {
        const size_t part = static_cast<size_t>(places_.front().part);
        if (part >= list.mNumberBuffers) return 0;
        const AudioBuffer& b = list.mBuffers[part];
        return b.mNumberChannels ? static_cast<int>(b.mDataByteSize / (sizeof(float) * b.mNumberChannels)) : 0;
    }

    // The steady clock's time for the HAL's, having seen that none was skipped.
    int64_t timeOf(const AudioTimeStamp& t, int frames)
    {
        if (t.mFlags & kAudioTimeStampSampleTimeValid) {
            if (nextSample_ >= 0.0 && std::fabs(t.mSampleTime - nextSample_) > 0.5)
                callbacks_.glitches->fetch_add(1, std::memory_order_relaxed);
            nextSample_ = t.mSampleTime + frames;
        }
        if (t.mFlags & kAudioTimeStampHostTimeValid) return steadyFromHost(t.mHostTime);
        const int64_t block = static_cast<int64_t>(1e9 * frames / format_.sampleRate);
        return steadyNs() + (output_ ? block : -block);
    }

    void play(AudioBufferList& out, const AudioTimeStamp& time)
    {
        const int frames = framesIn(out);
        if (frames <= 0) return;
        const int64_t heard = timeOf(time, frames) + latencyNs_.load(std::memory_order_relaxed);
        if (direct_) {
            if (auto* p = static_cast<float*>(out.mBuffers[places_.front().part].mData))
                callbacks_.render(callbacks_.user, p, frames, heard);
            return;
        }
        for (int done = 0; done < frames; done += kChunk) {
            const int n = std::min(kChunk, frames - done);
            callbacks_.render(callbacks_.user, scratch_.data(), n, heard + nsOf(done));
            for (size_t c = 0; c < places_.size(); ++c) {
                const AudioBuffer& b = out.mBuffers[places_[c].part];
                if (!b.mData) continue;
                const size_t step = b.mNumberChannels;
                float* to = static_cast<float*>(b.mData) + static_cast<size_t>(done) * step + places_[c].channel;
                for (int i = 0; i < n; ++i) to[static_cast<size_t>(i) * step] = scratch_[static_cast<size_t>(i) * places_.size() + c];
            }
        }
    }

    void record(const AudioBufferList& in, const AudioTimeStamp& time)
    {
        const int frames = framesIn(in);
        if (frames <= 0) return;
        const int64_t captured = timeOf(time, frames) - latencyNs_.load(std::memory_order_relaxed);
        if (direct_) {
            callbacks_.capture(callbacks_.user, static_cast<const float*>(in.mBuffers[places_.front().part].mData),
                               frames, captured);
            return;
        }
        for (int done = 0; done < frames; done += kChunk) {
            const int n = std::min(kChunk, frames - done);
            for (size_t c = 0; c < places_.size(); ++c) {
                const AudioBuffer& b = in.mBuffers[places_[c].part];
                const size_t step = b.mNumberChannels;
                const float* from = static_cast<const float*>(b.mData);
                if (from) from += static_cast<size_t>(done) * step + places_[c].channel;
                for (int i = 0; i < n; ++i)
                    scratch_[static_cast<size_t>(i) * places_.size() + c] = from ? from[static_cast<size_t>(i) * step] : 0.0f;
            }
            callbacks_.capture(callbacks_.user, scratch_.data(), n, captured + nsOf(done));
        }
    }

    int64_t nsOf(int frames) const { return static_cast<int64_t>(1e9 * frames / format_.sampleRate); }

    const EndpointSpec spec_;
    const EndpointCallbacks callbacks_;
    const std::shared_ptr<Shares> shares_;
    const Changed changed_;
    const bool output_;
    std::unique_ptr<Tap> tap_;
    EndpointFormat format_;
    AudioDeviceID device_ = kAudioObjectUnknown;
    AudioDeviceIOProcID proc_ = nullptr;
    std::vector<Part> parts_;
    std::vector<Place> places_;
    int deviceChannels_ = 0;
    bool direct_ = false, joined_ = false;
    UInt32 wanted_ = 0, frames_ = 0;
    std::atomic<int64_t> latencyNs_{0};
    std::atomic<bool> running_{false}, busy_{false}, lost_{false};

    // The device's thread's own.
    std::vector<float> scratch_;
    double nextSample_ = -1.0;

    Listeners listeners_;
};

} // namespace

std::unique_ptr<Endpoint> openHal(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                  std::shared_ptr<Shares> shares, Changed changed, std::string* error)
{
    auto e = std::make_unique<HalEndpoint>(spec, callbacks, std::move(shares), std::move(changed));
    std::string why;
    if (e->open(&why)) return e;
    if (error) *error = why;
    return nullptr;
}

} // namespace broaudio::detail::coreaudio
