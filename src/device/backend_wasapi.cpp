// Native Windows WASAPI audio backend: event-driven shared-mode IAudioClient
// with IAudioClock::GetPosition + GetCurrentPadding + GetStreamLatency so
// output latency reflects the Windows audio engine and endpoint buffer rather
// than only SDL's device frame count.

#include "broaudio/device.h"
#include "broaudio/log.h"
#include "backends.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <avrt.h>
#include <functiondiscoverykeys_devpkey.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace broaudio::detail {
namespace {

using Clock = std::chrono::steady_clock;

std::string wideToUtf8(const wchar_t* w) {
    if (!w || !*w) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string out(static_cast<size_t>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), len, nullptr, nullptr);
    return out;
}

std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 1) return {};
    std::wstring out(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
    return out;
}

struct ComInitGuard {
    HRESULT hr = E_FAIL;
    ComInitGuard() { hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
    ~ComInitGuard() {
        if (hr == S_OK || hr == S_FALSE) CoUninitialize();
    }
};

class WasapiStream final : public AudioStream {
public:
    WasapiStream(const AudioStreamConfig& cfg, AudioProcessFn fn, void* user)
        : cfg_(cfg), fn_(fn), user_(user) {}
    ~WasapiStream() override {
        stop();
        releaseCom();
    }

    bool open(std::string* error) {
        ComInitGuard com;
        IMMDeviceEnumerator* enumerator = nullptr;
        HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                      __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
        if (FAILED(hr) || !enumerator) {
            if (error) *error = "MMDeviceEnumerator creation failed";
            return false;
        }

        IMMDevice* dev = nullptr;
        const EDataFlow flow = cfg_.direction == AudioDirection::Playback ? eRender : eCapture;
        if (!cfg_.deviceId.empty()) {
            std::wstring wid = utf8ToWide(cfg_.deviceId);
            hr = enumerator->GetDevice(wid.c_str(), &dev);
        } else {
            hr = enumerator->GetDefaultAudioEndpoint(flow, eConsole, &dev);
        }
        enumerator->Release();
        if (FAILED(hr) || !dev) {
            if (error) *error = "WASAPI endpoint unavailable";
            return false;
        }

        IPropertyStore* props = nullptr;
        if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props) {
            PROPVARIANT pv;
            PropVariantInit(&pv);
            if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR) {
                deviceName_ = wideToUtf8(pv.pwszVal);
            }
            PropVariantClear(&pv);
            props->Release();
        }

        hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client_));
        dev->Release();
        if (FAILED(hr) || !client_) {
            if (error) *error = "IAudioClient activation failed";
            return false;
        }

        WAVEFORMATEXTENSIBLE fmt{};
        fmt.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
        fmt.Format.nChannels = static_cast<WORD>(cfg_.channels);
        fmt.Format.nSamplesPerSec = static_cast<DWORD>(cfg_.sampleRate);
        fmt.Format.wBitsPerSample = 32;
        fmt.Format.nBlockAlign = static_cast<WORD>(cfg_.channels * 4);
        fmt.Format.nAvgBytesPerSec = fmt.Format.nSamplesPerSec * fmt.Format.nBlockAlign;
        fmt.Format.cbSize = 22;
        fmt.Samples.wValidBitsPerSample = 32;
        fmt.dwChannelMask = cfg_.channels == 1 ? SPEAKER_FRONT_CENTER : (SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT);
        fmt.SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

        REFERENCE_TIME defPeriod = 0, minPeriod = 0;
        client_->GetDevicePeriod(&defPeriod, &minPeriod);
        const REFERENCE_TIME reqDur = std::max<REFERENCE_TIME>(
            defPeriod,
            static_cast<REFERENCE_TIME>(static_cast<double>(std::max(cfg_.periodFrames, 16)) * 1e7 / cfg_.sampleRate));
        const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        hr = client_->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, reqDur, 0,
                                 reinterpret_cast<const WAVEFORMATEX*>(&fmt), nullptr);
        if (FAILED(hr)) {
            if (error) *error = "IAudioClient::Initialize failed";
            releaseCom();
            return false;
        }

        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event_ || FAILED(client_->SetEventHandle(event_))) {
            if (error) *error = "WASAPI event handle setup failed";
            releaseCom();
            return false;
        }

        UINT32 bufFrames = 0;
        if (FAILED(client_->GetBufferSize(&bufFrames)) || bufFrames == 0) {
            if (error) *error = "IAudioClient::GetBufferSize failed";
            releaseCom();
            return false;
        }
        bufferFrames_ = bufFrames;
        periodFrames_ = static_cast<int>(std::max<double>(16.0, static_cast<double>(defPeriod) * cfg_.sampleRate * 1e-7 + 0.5));

        REFERENCE_TIME streamLat = 0;
        if (SUCCEEDED(client_->GetStreamLatency(&streamLat)) && streamLat > 0) {
            streamLatencySec_ = static_cast<double>(streamLat) * 1e-7;
        }

        if (cfg_.direction == AudioDirection::Playback) {
            hr = client_->GetService(__uuidof(IAudioRenderClient), reinterpret_cast<void**>(&render_));
        } else {
            hr = client_->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&capture_));
        }
        if (FAILED(hr)) {
            if (error) *error = "WASAPI render/capture service unavailable";
            releaseCom();
            return false;
        }
        client_->GetService(__uuidof(IAudioClock), reinterpret_cast<void**>(&clock_));
        if (clock_) {
            UINT64 freq = 0;
            if (SUCCEEDED(clock_->GetFrequency(&freq))) clockFreq_ = freq;
        }

        latencySeconds_.store(
            streamLatencySec_ + static_cast<double>(bufferFrames_) / static_cast<double>(cfg_.sampleRate),
            std::memory_order_relaxed);
        // (Where an output's delay comes from: this stream's buffer, and what
        // the Windows audio engine and the endpoint add, as Windows says.)
        log(LogLevel::Info, "broaudio: wasapi buffer %u frames (%.1f ms), period %.1f ms (min %.1f), stream latency %.1f ms",
            bufFrames, 1000.0 * bufFrames / cfg_.sampleRate, defPeriod * 1e-4, minPeriod * 1e-4,
            1000.0 * streamLatencySec_);
        return true;
    }

    bool start() override {
        if (!client_) return false;
        if (running_.exchange(true, std::memory_order_acq_rel)) return true;
        if (FAILED(client_->Start())) {
            running_.store(false, std::memory_order_release);
            return false;
        }
        thread_ = std::thread([this] { run(); });
        return true;
    }

    void stop() override {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (event_) SetEvent(event_);
        if (thread_.joinable()) thread_.join();
        if (client_) client_->Stop();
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
        s.xruns = xruns_.load(std::memory_order_relaxed);
        s.maxCallbackSeconds = static_cast<double>(maxCallbackNs_.load(std::memory_order_relaxed)) * 1e-9;
        return s;
    }

private:
    void releaseCom() {
        if (clock_) { clock_->Release(); clock_ = nullptr; }
        if (render_) { render_->Release(); render_ = nullptr; }
        if (capture_) { capture_->Release(); capture_ = nullptr; }
        if (client_) { client_->Release(); client_ = nullptr; }
        if (event_) { CloseHandle(event_); event_ = nullptr; }
    }

    void run() {
        ComInitGuard com;
        DWORD taskIdx = 0;
        HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &taskIdx);
        while (running_.load(std::memory_order_acquire)) {
            DWORD w = WaitForSingleObject(event_, 200);
            if (!running_.load(std::memory_order_acquire)) break;
            if (w != WAIT_OBJECT_0) continue;

            const auto t0 = Clock::now();
            if (cfg_.direction == AudioDirection::Playback && render_) {
                UINT32 padding = 0;
                if (FAILED(client_->GetCurrentPadding(&padding))) {
                    xruns_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const UINT32 avail = bufferFrames_ > padding ? bufferFrames_ - padding : 0;
                if (avail > 0) {
                    BYTE* data = nullptr;
                    if (SUCCEEDED(render_->GetBuffer(avail, &data)) && data) {
                        fn_(user_, reinterpret_cast<float*>(data), static_cast<int>(avail));
                        render_->ReleaseBuffer(avail, 0);
                        callbacks_.fetch_add(1, std::memory_order_relaxed);
                        frames_.fetch_add(avail, std::memory_order_relaxed);
                        // Measure true queued + endpoint latency after writing this chunk.
                        // In WASAPI shared mode IAudioClock::GetPosition reports actual
                        // endpoint playout position, so (writtenSec - playedSec) already
                        // includes postPad + shared-mode engine/endpoint latency without
                        // adding streamLatencySec_ a second time.
                        UINT32 postPad = padding + avail;
                        if (SUCCEEDED(client_->GetCurrentPadding(&postPad))) {
                            const double padSec = static_cast<double>(postPad) / cfg_.sampleRate;
                            double lat = streamLatencySec_ + padSec;
                            if (clock_ && clockFreq_ > 0) {
                                UINT64 pos = 0, qpc = 0;
                                if (SUCCEEDED(clock_->GetPosition(&pos, &qpc)) && pos > 0) {
                                    const double playedSec = static_cast<double>(pos) / static_cast<double>(clockFreq_);
                                    const double writtenSec = static_cast<double>(frames_.load(std::memory_order_relaxed))
                                                              / static_cast<double>(cfg_.sampleRate);
                                    const double clockDiff = writtenSec - playedSec;
                                    if (clockDiff > 0.0 && clockDiff < 2.0) {
                                        lat = std::max(padSec, clockDiff);
                                    }
                                }
                            }
                            latencySeconds_.store(lat, std::memory_order_relaxed);
                        }
                    }
                }
            } else if (cfg_.direction == AudioDirection::Capture && capture_) {
                UINT32 packet = 0;
                while (SUCCEEDED(capture_->GetNextPacketSize(&packet)) && packet > 0) {
                    BYTE* data = nullptr;
                    UINT32 frames = 0;
                    DWORD flags = 0;
                    if (FAILED(capture_->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) break;
                    if (frames > 0) {
                        if (flags & AUDCLNT_BUFFERFLAGS_SILENT) {
                            std::vector<float> zeros(static_cast<size_t>(frames) * cfg_.channels, 0.0f);
                            fn_(user_, zeros.data(), static_cast<int>(frames));
                        } else if (data) {
                            fn_(user_, reinterpret_cast<float*>(data), static_cast<int>(frames));
                        }
                        callbacks_.fetch_add(1, std::memory_order_relaxed);
                        frames_.fetch_add(frames, std::memory_order_relaxed);
                    }
                    capture_->ReleaseBuffer(frames);
                }
            }
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            uint64_t prev = maxCallbackNs_.load(std::memory_order_relaxed);
            if (ns > prev) maxCallbackNs_.store(ns, std::memory_order_relaxed);
        }
        if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
    }

    AudioStreamConfig cfg_;
    AudioProcessFn fn_;
    void* user_;
    IAudioClient* client_ = nullptr;
    IAudioRenderClient* render_ = nullptr;
    IAudioCaptureClient* capture_ = nullptr;
    IAudioClock* clock_ = nullptr;
    UINT64 clockFreq_ = 0;
    HANDLE event_ = nullptr;
    UINT32 bufferFrames_ = 0;
    int periodFrames_ = 0;
    double streamLatencySec_ = 0.0;
    std::string deviceName_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<double> latencySeconds_{0.0};
    std::atomic<uint64_t> callbacks_{0};
    std::atomic<uint64_t> frames_{0};
    std::atomic<uint64_t> xruns_{0};
    std::atomic<uint64_t> maxCallbackNs_{0};
};

class WasapiBackend final : public AudioBackend {
public:
    AudioBackendKind kind() const override { return AudioBackendKind::Wasapi; }

    std::vector<AudioDeviceInfo> devices(AudioDirection direction) override {
        std::vector<AudioDeviceInfo> out;
        ComInitGuard com;
        IMMDeviceEnumerator* enumerator = nullptr;
        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                    __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator)))
            || !enumerator) {
            return out;
        }
        const EDataFlow flow = direction == AudioDirection::Playback ? eRender : eCapture;
        std::string defaultId;
        IMMDevice* defDev = nullptr;
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(flow, eConsole, &defDev)) && defDev) {
            LPWSTR wid = nullptr;
            if (SUCCEEDED(defDev->GetId(&wid)) && wid) {
                defaultId = wideToUtf8(wid);
                CoTaskMemFree(wid);
            }
            defDev->Release();
        }

        IMMDeviceCollection* col = nullptr;
        if (SUCCEEDED(enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &col)) && col) {
            UINT count = 0;
            col->GetCount(&count);
            for (UINT i = 0; i < count; ++i) {
                IMMDevice* dev = nullptr;
                if (FAILED(col->Item(i, &dev)) || !dev) continue;
                AudioDeviceInfo info;
                info.direction = direction;
                LPWSTR wid = nullptr;
                if (SUCCEEDED(dev->GetId(&wid)) && wid) {
                    info.id = wideToUtf8(wid);
                    CoTaskMemFree(wid);
                }
                info.isDefault = !defaultId.empty() && info.id == defaultId;
                IPropertyStore* props = nullptr;
                if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props) {
                    PROPVARIANT pv;
                    PropVariantInit(&pv);
                    if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR) {
                        info.name = wideToUtf8(pv.pwszVal);
                    }
                    PropVariantClear(&pv);
                    props->Release();
                }
                if (info.name.empty()) info.name = info.id;
                dev->Release();
                out.push_back(std::move(info));
            }
            col->Release();
        }
        enumerator->Release();
        return out;
    }

    std::unique_ptr<AudioStream> openStream(const AudioStreamConfig& config,
                                            AudioProcessFn process, void* user,
                                            std::string* error) override {
        if (!process || config.channels < 1 || config.channels > 8 || config.sampleRate <= 0) {
            if (error) *error = "invalid stream config";
            return nullptr;
        }
        auto s = std::make_unique<WasapiStream>(config, process, user);
        if (!s->open(error)) return nullptr;
        return s;
    }

    void pollEvents(const AudioDeviceEventFn&) override {}
};

} // namespace

std::unique_ptr<AudioBackend> createWasapiAudioBackend(std::string* error) {
    ComInitGuard com;
    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
    if (FAILED(hr) || !enumerator) {
        if (error) *error = "WASAPI MMDeviceEnumerator unavailable";
        return nullptr;
    }
    enumerator->Release();
    return std::make_unique<WasapiBackend>();
}

} // namespace broaudio::detail
#endif
