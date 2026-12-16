// Native macOS CoreAudio playback backend (AudioToolbox DefaultOutput AudioUnit)
// with hardware device, stream, safety-offset, and IO buffer latency reporting.

#include "broaudio/device.h"
#include "broaudio/log.h"
#include "backends.h"

#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace broaudio::detail {
namespace {

using Clock = std::chrono::steady_clock;

std::string cfStringToUtf8(CFStringRef s) {
    if (!s) return {};
    const CFIndex len = CFStringGetLength(s);
    const CFIndex maxBytes = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(maxBytes), '\0');
    if (CFStringGetCString(s, out.data(), maxBytes, kCFStringEncodingUTF8)) {
        out.resize(std::strlen(out.c_str()));
        return out;
    }
    return {};
}

double queryOutputDeviceLatency(AudioDeviceID dev, double fallbackRate, int* outBufFrames) {
    if (dev == kAudioObjectUnknown) return 0.0;
    AudioObjectPropertyAddress addr{};
    addr.mScope = kAudioDevicePropertyScopeOutput;
    addr.mElement = kAudioObjectPropertyElementMain;

    Float64 nominalRate = fallbackRate;
    UInt32 sz = sizeof(nominalRate);
    addr.mSelector = kAudioDevicePropertyNominalSampleRate;
    AudioObjectGetPropertyData(dev, &addr, 0, nullptr, &sz, &nominalRate);
    if (nominalRate <= 0.0) nominalRate = fallbackRate;

    UInt32 devLatency = 0, safetyOffset = 0, bufFrames = 0;
    sz = sizeof(devLatency);
    addr.mSelector = kAudioDevicePropertyLatency;
    AudioObjectGetPropertyData(dev, &addr, 0, nullptr, &sz, &devLatency);

    sz = sizeof(safetyOffset);
    addr.mSelector = kAudioDevicePropertySafetyOffset;
    AudioObjectGetPropertyData(dev, &addr, 0, nullptr, &sz, &safetyOffset);

    sz = sizeof(bufFrames);
    addr.mSelector = kAudioDevicePropertyBufferFrameSize;
    AudioObjectGetPropertyData(dev, &addr, 0, nullptr, &sz, &bufFrames);
    if (outBufFrames) *outBufFrames = static_cast<int>(bufFrames);

    UInt32 streamLatency = 0;
    addr.mSelector = kAudioDevicePropertyStreams;
    UInt32 streamsSize = 0;
    if (AudioObjectGetPropertyDataSize(dev, &addr, 0, nullptr, &streamsSize) == noErr && streamsSize >= sizeof(AudioStreamID)) {
        std::vector<AudioStreamID> streams(streamsSize / sizeof(AudioStreamID));
        if (AudioObjectGetPropertyData(dev, &addr, 0, nullptr, &streamsSize, streams.data()) == noErr && !streams.empty()) {
            AudioObjectPropertyAddress sAddr{kAudioStreamPropertyLatency, kAudioObjectPropertyScopeGlobal,
                                             kAudioObjectPropertyElementMain};
            sz = sizeof(streamLatency);
            AudioObjectGetPropertyData(streams[0], &sAddr, 0, nullptr, &sz, &streamLatency);
        }
    }
    return static_cast<double>(devLatency + safetyOffset + bufFrames + streamLatency) / nominalRate;
}

class CoreAudioStream final : public AudioStream {
public:
    CoreAudioStream(const AudioStreamConfig& cfg, AudioProcessFn fn, void* user)
        : cfg_(cfg), fn_(fn), user_(user) {}
    ~CoreAudioStream() override {
        stop();
        if (unit_) {
            AudioUnitUninitialize(unit_);
            AudioComponentInstanceDispose(unit_);
            unit_ = nullptr;
        }
    }

    bool open(std::string* error) {
        if (cfg_.direction != AudioDirection::Playback) {
            if (error) *error = "CoreAudio backend currently supports playback only (capture falls back to SDL)";
            return false;
        }
        AudioComponentDescription desc{};
        desc.componentType = kAudioUnitType_Output;
        desc.componentSubType = kAudioUnitSubType_DefaultOutput;
        desc.componentManufacturer = kAudioUnitManufacturer_Apple;
        AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
        if (!comp || AudioComponentInstanceNew(comp, &unit_) != noErr || !unit_) {
            if (error) *error = "DefaultOutput AudioUnit unavailable";
            return false;
        }

        AudioStreamBasicDescription asbd{};
        asbd.mSampleRate = static_cast<Float64>(cfg_.sampleRate);
        asbd.mFormatID = kAudioFormatLinearPCM;
        asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        asbd.mBytesPerPacket = static_cast<UInt32>(cfg_.channels * sizeof(float));
        asbd.mFramesPerPacket = 1;
        asbd.mBytesPerFrame = asbd.mBytesPerPacket;
        asbd.mChannelsPerFrame = static_cast<UInt32>(cfg_.channels);
        asbd.mBitsPerChannel = 32;
        if (AudioUnitSetProperty(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0,
                                 &asbd, sizeof(asbd)) != noErr) {
            if (error) *error = "CoreAudio StreamFormat failed";
            return false;
        }

        AURenderCallbackStruct cb{};
        cb.inputProc = &CoreAudioStream::renderCallback;
        cb.inputProcRefCon = this;
        if (AudioUnitSetProperty(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0,
                                 &cb, sizeof(cb)) != noErr) {
            if (error) *error = "CoreAudio RenderCallback failed";
            return false;
        }

        if (AudioUnitInitialize(unit_) != noErr) {
            if (error) *error = "AudioUnitInitialize failed";
            return false;
        }

        AudioObjectPropertyAddress defAddr{kAudioHardwarePropertyDefaultOutputDevice,
                                           kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
        UInt32 sz = sizeof(deviceId_);
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &defAddr, 0, nullptr, &sz, &deviceId_);
        if (deviceId_ != kAudioObjectUnknown) {
            CFStringRef name = nullptr;
            AudioObjectPropertyAddress nAddr{kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal,
                                             kAudioObjectPropertyElementMain};
            sz = sizeof(name);
            if (AudioObjectGetPropertyData(deviceId_, &nAddr, 0, nullptr, &sz, &name) == noErr && name) {
                deviceName_ = cfStringToUtf8(name);
                CFRelease(name);
            }
        }
        setDeviceBufferFrames();
        int bufFrames = cfg_.periodFrames;
        double lat = queryOutputDeviceLatency(deviceId_, cfg_.sampleRate, &bufFrames);
        Float64 unitLat = 0.0;
        sz = sizeof(unitLat);
        if (AudioUnitGetProperty(unit_, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0,
                                 &unitLat, &sz) == noErr) {
            lat += unitLat;
        }
        periodFrames_ = bufFrames > 0 ? bufFrames : cfg_.periodFrames;
        latencySeconds_.store(lat, std::memory_order_relaxed);
        return true;
    }

    bool start() override {
        if (!unit_) return false;
        if (running_.exchange(true, std::memory_order_acq_rel)) return true;
        if (AudioOutputUnitStart(unit_) != noErr) {
            running_.store(false, std::memory_order_release);
            return false;
        }
        return true;
    }

    void stop() override {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (unit_) AudioOutputUnitStop(unit_);
    }

    AudioStreamInfo info() const override {
        AudioStreamInfo out;
        out.sampleRate = cfg_.sampleRate;
        out.channels = cfg_.channels;
        out.periodFrames = periodFrames_;
        out.latencySeconds = latencySeconds_.load(std::memory_order_relaxed);
        out.deviceName = deviceName_;
        return out;
    }

    double latencySeconds() const noexcept override {
        return latencySeconds_.load(std::memory_order_relaxed);
    }

    AudioStreamStats stats() const override {
        AudioStreamStats s;
        s.callbacks = callbacks_.load(std::memory_order_relaxed);
        s.frames = frames_.load(std::memory_order_relaxed);
        s.maxCallbackSeconds = static_cast<double>(maxCallbackNs_.load(std::memory_order_relaxed)) * 1e-9;
        return s;
    }

private:
    // The device's I/O buffer as the period asked for (at the device's
    // rate, within the range it allows). The HAL runs a device at the least
    // any of its clients asks for; left alone it is 512 frames (11.6 ms at
    // 44.1 kHz) whatever the period.
    void setDeviceBufferFrames() {
        if (deviceId_ == kAudioObjectUnknown || cfg_.periodFrames <= 0) return;
        AudioObjectPropertyAddress addr{kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal,
                                        kAudioObjectPropertyElementMain};
        Float64 rate = 0.0;
        UInt32 sz = sizeof(rate);
        if (AudioObjectGetPropertyData(deviceId_, &addr, 0, nullptr, &sz, &rate) != noErr || rate <= 0.0)
            rate = cfg_.sampleRate;
        AudioValueRange range{0.0, 0.0};
        addr.mSelector = kAudioDevicePropertyBufferFrameSizeRange;
        sz = sizeof(range);
        const bool ranged = AudioObjectGetPropertyData(deviceId_, &addr, 0, nullptr, &sz, &range) == noErr;
        double want = cfg_.periodFrames * rate / cfg_.sampleRate;
        if (ranged) want = std::clamp(want, range.mMinimum, range.mMaximum);
        UInt32 frames = static_cast<UInt32>(std::lround(want));
        addr.mSelector = kAudioDevicePropertyBufferFrameSize;
        addr.mScope = kAudioDevicePropertyScopeOutput;
        if (AudioObjectSetPropertyData(deviceId_, &addr, 0, nullptr, sizeof(frames), &frames) != noErr)
            log(LogLevel::Warn, "broaudio: coreaudio could not set the device buffer to %u frames", frames);
    }

    static OSStatus renderCallback(void* inRefCon, AudioUnitRenderActionFlags*,
                                   const AudioTimeStamp*, UInt32, UInt32 inNumberFrames,
                                   AudioBufferList* ioData) {
        auto* self = static_cast<CoreAudioStream*>(inRefCon);
        if (!ioData || ioData->mNumberBuffers == 0 || !ioData->mBuffers[0].mData) return noErr;
        const auto t0 = Clock::now();
        auto* dst = static_cast<float*>(ioData->mBuffers[0].mData);
        if (self->running_.load(std::memory_order_acquire)) {
            self->fn_(self->user_, dst, static_cast<int>(inNumberFrames));
        } else {
            std::memset(dst, 0, static_cast<size_t>(inNumberFrames) * self->cfg_.channels * sizeof(float));
        }
        self->callbacks_.fetch_add(1, std::memory_order_relaxed);
        self->frames_.fetch_add(inNumberFrames, std::memory_order_relaxed);
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        if (ns > self->maxCallbackNs_.load(std::memory_order_relaxed)) {
            self->maxCallbackNs_.store(ns, std::memory_order_relaxed);
        }
        return noErr;
    }

    AudioStreamConfig cfg_;
    AudioProcessFn fn_;
    void* user_;
    AudioComponentInstance unit_ = nullptr;
    AudioDeviceID deviceId_ = kAudioObjectUnknown;
    int periodFrames_ = 0;
    std::string deviceName_;
    std::atomic<bool> running_{false};
    std::atomic<double> latencySeconds_{0.0};
    std::atomic<uint64_t> callbacks_{0};
    std::atomic<uint64_t> frames_{0};
    std::atomic<uint64_t> maxCallbackNs_{0};
};

class CoreAudioBackend final : public AudioBackend {
public:
    AudioBackendKind kind() const override { return AudioBackendKind::CoreAudio; }

    std::vector<AudioDeviceInfo> devices(AudioDirection direction) override {
        std::vector<AudioDeviceInfo> out;
        AudioObjectPropertyAddress addr{kAudioHardwarePropertyDevices,
                                        kAudioObjectPropertyScopeGlobal,
                                        kAudioObjectPropertyElementMain};
        UInt32 size = 0;
        if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, nullptr, &size) != noErr || size == 0) {
            return out;
        }
        std::vector<AudioDeviceID> ids(size / sizeof(AudioDeviceID));
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &size, ids.data()) != noErr) {
            return out;
        }
        AudioDeviceID defId = kAudioObjectUnknown;
        AudioObjectPropertyAddress defAddr{
            direction == AudioDirection::Playback ? kAudioHardwarePropertyDefaultOutputDevice
                                                  : kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        UInt32 sz = sizeof(defId);
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &defAddr, 0, nullptr, &sz, &defId);

        for (AudioDeviceID id : ids) {
            AudioObjectPropertyAddress cfgAddr{kAudioDevicePropertyStreamConfiguration,
                                               direction == AudioDirection::Playback ? kAudioDevicePropertyScopeOutput
                                                                                     : kAudioDevicePropertyScopeInput,
                                               kAudioObjectPropertyElementMain};
            UInt32 cfgSz = 0;
            if (AudioObjectGetPropertyDataSize(id, &cfgAddr, 0, nullptr, &cfgSz) != noErr || cfgSz == 0) continue;
            std::vector<uint8_t> buf(cfgSz);
            auto* abl = reinterpret_cast<AudioBufferList*>(buf.data());
            if (AudioObjectGetPropertyData(id, &cfgAddr, 0, nullptr, &cfgSz, abl) != noErr) continue;
            int ch = 0;
            for (UInt32 b = 0; b < abl->mNumberBuffers; ++b) ch += abl->mBuffers[b].mNumberChannels;
            if (ch == 0) continue;

            AudioDeviceInfo info;
            info.id = std::to_string(id);
            info.direction = direction;
            info.isDefault = (id == defId);
            info.channels = ch;
            CFStringRef name = nullptr;
            AudioObjectPropertyAddress nAddr{kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal,
                                             kAudioObjectPropertyElementMain};
            sz = sizeof(name);
            if (AudioObjectGetPropertyData(id, &nAddr, 0, nullptr, &sz, &name) == noErr && name) {
                info.name = cfStringToUtf8(name);
                CFRelease(name);
            }
            if (info.name.empty()) info.name = info.id;
            out.push_back(std::move(info));
        }
        return out;
    }

    std::unique_ptr<AudioStream> openStream(const AudioStreamConfig& config,
                                            AudioProcessFn process, void* user,
                                            std::string* error) override {
        if (!process || config.channels < 1 || config.channels > 8 || config.sampleRate <= 0) {
            if (error) *error = "invalid stream config";
            return nullptr;
        }
        auto s = std::make_unique<CoreAudioStream>(config, process, user);
        if (!s->open(error)) return nullptr;
        return s;
    }

    void pollEvents(const AudioDeviceEventFn&) override {}
};

} // namespace

std::unique_ptr<AudioBackend> createCoreAudioBackend(std::string*) {
    return std::make_unique<CoreAudioBackend>();
}

} // namespace broaudio::detail
#endif
