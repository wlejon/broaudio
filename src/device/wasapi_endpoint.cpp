// One Windows device (or program's output) opened in one direction.
//
// Shared: the mixer's own format and the smallest period it offers at or over
// the one asked for (IAudioClient3), often 2.7 ms where the classic stream has
// 10. Exclusive: the device itself, in whatever sample format it takes, at
// about its smallest period. What a machine or a program plays is captured by
// loopback, which only comes in the classic periods.

#include "wasapi_common.h"

#include "broaudio/log.h"

#include <audioclientactivationparams.h>
#include <audiopolicy.h>
#include <avrt.h>
#include <ksmedia.h>
#include <mmreg.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace broaudio::detail::wasapi {
namespace {

constexpr GUID kEchoCancellation = {0x6f64adbe, 0x8211, 0x11e2, {0x8c, 0x70, 0x2c, 0x27, 0xd7, 0xf0, 0x01, 0xfa}};
constexpr double kTicks = 1e7;    // REFERENCE_TIME units in a second

enum class Sample { Float, Int16, Int24, Int32, Other };

Sample sampleOf(const WAVEFORMATEX& f)
{
    bool isFloat = f.wFormatTag == WAVE_FORMAT_IEEE_FLOAT, isInt = f.wFormatTag == WAVE_FORMAT_PCM;
    if (f.wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
        const auto& x = reinterpret_cast<const WAVEFORMATEXTENSIBLE&>(f);
        isFloat = x.SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
        isInt = x.SubFormat == KSDATAFORMAT_SUBTYPE_PCM;
    }
    if (isFloat && f.wBitsPerSample == 32) return Sample::Float;
    if (isInt && f.wBitsPerSample == 16) return Sample::Int16;
    if (isInt && f.wBitsPerSample == 24) return Sample::Int24;
    if (isInt && f.wBitsPerSample == 32) return Sample::Int32;
    return Sample::Other;
}

WAVEFORMATEXTENSIBLE makeFormat(int rate, int channels, DWORD mask, int bits, int validBits, bool isFloat)
{
    WAVEFORMATEXTENSIBLE x{};
    x.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    x.Format.nChannels = static_cast<WORD>(channels);
    x.Format.nSamplesPerSec = static_cast<DWORD>(rate);
    x.Format.wBitsPerSample = static_cast<WORD>(bits);
    x.Format.nBlockAlign = static_cast<WORD>(channels * bits / 8);
    x.Format.nAvgBytesPerSec = x.Format.nSamplesPerSec * x.Format.nBlockAlign;
    x.Format.cbSize = sizeof(x) - sizeof(WAVEFORMATEX);
    x.Samples.wValidBitsPerSample = static_cast<WORD>(validBits);
    x.dwChannelMask = mask;
    x.SubFormat = isFloat ? KSDATAFORMAT_SUBTYPE_IEEE_FLOAT : KSDATAFORMAT_SUBTYPE_PCM;
    return x;
}

void toFloat(const BYTE* in, Sample kind, float* out, size_t n)
{
    switch (kind) {
        case Sample::Int16:
            for (size_t i = 0; i < n; ++i) out[i] = reinterpret_cast<const int16_t*>(in)[i] * (1.0f / 32768.0f);
            break;
        case Sample::Int24:
            for (size_t i = 0; i < n; ++i, in += 3)
                out[i] = static_cast<float>(static_cast<int32_t>((in[0] << 8) | (in[1] << 16) |
                                                                 (static_cast<uint32_t>(in[2]) << 24))) *
                         (1.0f / 2147483648.0f);
            break;
        case Sample::Int32:
            for (size_t i = 0; i < n; ++i)
                out[i] = static_cast<float>(reinterpret_cast<const int32_t*>(in)[i]) * (1.0f / 2147483648.0f);
            break;
        default: std::memcpy(out, in, n * sizeof(float)); break;
    }
}

void fromFloat(const float* in, Sample kind, BYTE* out, size_t n)
{
    // (In double: a float has too few bits to round 32 to.)
    auto level = [&](size_t i, double full) { return std::lround(std::clamp<double>(in[i], -1.0, 1.0) * full); };
    switch (kind) {
        case Sample::Int16:
            for (size_t i = 0; i < n; ++i) reinterpret_cast<int16_t*>(out)[i] = static_cast<int16_t>(level(i, 32767.0));
            break;
        case Sample::Int24:
            for (size_t i = 0; i < n; ++i, out += 3) {
                const long v = level(i, 8388607.0);
                out[0] = static_cast<BYTE>(v);
                out[1] = static_cast<BYTE>(v >> 8);
                out[2] = static_cast<BYTE>(v >> 16);
            }
            break;
        case Sample::Int32:
            // To 24 bits, which is what the converters behind it have.
            for (size_t i = 0; i < n; ++i)
                reinterpret_cast<int32_t*>(out)[i] = static_cast<int32_t>(level(i, 8388607.0) * 256);
            break;
        default: std::memcpy(out, in, n * sizeof(float)); break;
    }
}

// ActivateAudioInterfaceAsync's answer, waited for.
class Activation final : public IActivateAudioInterfaceCompletionHandler {
public:
    Activation() : done_(CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}

    bool wait() { return WaitForSingleObject(done_, 3000) == WAIT_OBJECT_0; }

    STDMETHODIMP ActivateCompleted(IActivateAudioInterfaceAsyncOperation*) override
    {
        SetEvent(done_);
        return S_OK;
    }
    STDMETHODIMP QueryInterface(REFIID id, void** out) override
    {
        if (!out) return E_POINTER;
        // (It refuses a handler that is not agile, a marker with no methods.)
        if (id == __uuidof(IUnknown) || id == __uuidof(IActivateAudioInterfaceCompletionHandler) ||
            id == __uuidof(IAgileObject)) {
            *out = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return ++refs_; }
    STDMETHODIMP_(ULONG) Release() override
    {
        const ULONG n = --refs_;
        if (n == 0) delete this;
        return n;
    }

private:
    ~Activation() { CloseHandle(done_); }
    std::atomic<ULONG> refs_{0};
    HANDLE done_;
};

class WasapiEndpoint final : public Endpoint {
public:
    WasapiEndpoint(const EndpointSpec& spec, const EndpointCallbacks& callbacks, std::function<void()> changed)
        : spec_(spec), callbacks_(callbacks), changed_(std::move(changed))
        , event_(CreateEventW(nullptr, FALSE, FALSE, nullptr))
    {
    }
    ~WasapiEndpoint() override
    {
        running_.store(false, std::memory_order_release);
        SetEvent(event_);
        if (thread_.joinable()) thread_.join();
        if (client_) client_->Stop();
        CloseHandle(event_);
    }

    bool open(IMMDeviceEnumerator* devices, std::string* error)
    {
        using From = StreamInput::From;
        const bool input = spec_.flow == DeviceFlow::Input;
        const bool program = input && (spec_.input.from == From::OutputOf || spec_.input.from == From::AllBut);
        std::string why;
        bool ok;
        if (program) {
            ok = openProgram(&why);
        } else {
            Com<IMMDevice> device;
            const HRESULT hr = devices->GetDevice(toWide(spec_.device).c_str(), device.put());
            if (FAILED(hr)) {
                if (error) *error = "that device is not there";
                return false;
            }
            format_.deviceId = deviceId(device.get());
            format_.deviceName = deviceName(device.get());
            format_.clock = deviceContainer(device.get());
            const bool exclusive = input ? spec_.input.exclusive && spec_.input.from == From::Microphone
                                         : spec_.output.exclusive;
            ok = exclusive && openExclusive(device.get(), &why);
            if (exclusive && !ok)
                log(LogLevel::Warn, "broaudio: %s is not to be had exclusively (%s); shared", format_.deviceName.c_str(),
                    why.c_str());
            if (!ok) ok = openShared(devices, device.get(), input && spec_.input.from == From::System, &why);
        }
        if (ok) ok = openServices(&why);
        if (!ok && error) *error = why;
        return ok;
    }

    bool start(std::string* error) override
    {
        if (!capture_) {
            // Silence for the time until the first callback.
            BYTE* p = nullptr;
            const UINT32 n = format_.exclusive ? bufferFrames_ : periodFrames_;
            if (SUCCEEDED(render_->GetBuffer(n, &p))) {
                render_->ReleaseBuffer(n, AUDCLNT_BUFFERFLAGS_SILENT);
                written_ = n;
            }
        }
        const HRESULT hr = client_->Start();
        if (FAILED(hr)) {
            if (error) *error = failure("starting the device", hr);
            return false;
        }
        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this] { run(); });
        return true;
    }

    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return lost_.load(std::memory_order_acquire); }

private:
    void setFormat(const WAVEFORMATEX& f)
    {
        sample_ = sampleOf(f);
        frameBytes_ = f.nBlockAlign;
        format_.sampleRate = static_cast<int>(f.nSamplesPerSec);
        format_.channels = f.nChannels;
    }

    bool openShared(IMMDeviceEnumerator* devices, IMMDevice* device, bool loopback, std::string* why)
    {
        Com<IAudioClient3> client;
        HRESULT hr = device->Activate(__uuidof(IAudioClient3), CLSCTX_ALL, nullptr, client.putVoid());
        if (FAILED(hr)) return fail("opening the device", hr, why);

        const bool input = spec_.flow == DeviceFlow::Input;
        const auto processing = input ? spec_.input.processing : StreamInput::Processing::Default;
        AudioClientProperties p{};
        p.cbSize = sizeof p;
        p.eCategory = processing == StreamInput::Processing::Voice ? AudioCategory_Communications : AudioCategory_Other;
        p.Options = processing == StreamInput::Processing::Raw ? AUDCLNT_STREAMOPTIONS_RAW : AUDCLNT_STREAMOPTIONS_NONE;
        if (FAILED(client->SetClientProperties(&p)) && p.Options != AUDCLNT_STREAMOPTIONS_NONE) {
            // A driver with nothing to bypass has no raw mode.
            p.Options = AUDCLNT_STREAMOPTIONS_NONE;
            client->SetClientProperties(&p);
        }

        WAVEFORMATEX* mix = nullptr;
        hr = client->GetMixFormat(&mix);
        if (FAILED(hr)) return fail("the mixer's format", hr, why);
        std::unique_ptr<WAVEFORMATEX, decltype(&CoTaskMemFree)> owned(mix, &CoTaskMemFree);
        setFormat(*mix);
        if (sample_ == Sample::Other) {
            *why = "the mixer's format is not one we know";
            return false;
        }

        UINT32 period = 0;
        if (!loopback) {
            UINT32 normal = 0, unit = 0, least = 0, most = 0;
            if (SUCCEEDED(client->GetSharedModeEnginePeriod(mix, &normal, &unit, &least, &most)) && unit > 0) {
                const double want = spec_.periodSeconds * format_.sampleRate;
                period = std::clamp(static_cast<UINT32>(std::ceil(want / unit - 1e-6)) * unit, least, most);
                hr = client->InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK, period, mix, nullptr);
                if (FAILED(hr)) {
                    // Another program may have pinned the mixer's period.
                    WAVEFORMATEX* now = nullptr;
                    UINT32 current = 0;
                    if (SUCCEEDED(client->GetCurrentSharedModeEnginePeriod(&now, &current))) CoTaskMemFree(now);
                    period = current;
                    hr = current ? client->InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK, current, mix,
                                                                       nullptr)
                                 : E_FAIL;
                }
                if (FAILED(hr)) {
                    period = 0;
                    hr = device->Activate(__uuidof(IAudioClient3), CLSCTX_ALL, nullptr, client.putVoid());
                    if (FAILED(hr)) return fail("opening the device", hr, why);
                    client->SetClientProperties(&p);
                }
            }
        }
        if (!period) {
            const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | (loopback ? AUDCLNT_STREAMFLAGS_LOOPBACK : 0);
            // (Room for a capture that is read late; an output is only filled
            // as far as it needs.)
            hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, static_cast<REFERENCE_TIME>(0.04 * kTicks), 0, mix,
                                    nullptr);
            if (FAILED(hr)) return fail("setting the device up", hr, why);
            REFERENCE_TIME normal = 0;
            client->GetDevicePeriod(&normal, nullptr);
            period = static_cast<UINT32>(static_cast<double>(normal) / kTicks * format_.sampleRate + 0.5);
        }
        periodFrames_ = period;
        if (processing == StreamInput::Processing::Voice) setUpVoice(devices, client.get());
        client_ = take(client);
        return client_.get() != nullptr;
    }

    // What to cancel is what the speakers play; and our listening should not
    // turn every other program down.
    void setUpVoice(IMMDeviceEnumerator* devices, IAudioClient3* client)
    {
        Com<IAudioSessionControl> session;
        Com<IAudioSessionControl2> more;
        if (SUCCEEDED(client->GetService(__uuidof(IAudioSessionControl), session.putVoid())) &&
            SUCCEEDED(session->QueryInterface(__uuidof(IAudioSessionControl2), more.putVoid())))
            more->SetDuckingPreference(TRUE);
        Com<IAcousticEchoCancellationControl> echo;
        Com<IMMDevice> speakers;
        if (SUCCEEDED(client->GetService(__uuidof(IAcousticEchoCancellationControl), echo.putVoid())) &&
            SUCCEEDED(spec_.input.echoReference.empty()
                          ? devices->GetDefaultAudioEndpoint(eRender, eConsole, speakers.put())
                          : devices->GetDevice(toWide(spec_.input.echoReference).c_str(), speakers.put())))
            echo->SetEchoCancellationRenderEndpoint(toWide(deviceId(speakers.get())).c_str());
        Com<IAudioEffectsManager> effects;
        AUDIO_EFFECT* list = nullptr;
        UINT32 n = 0;
        if (SUCCEEDED(client->GetService(__uuidof(IAudioEffectsManager), effects.putVoid())) &&
            SUCCEEDED(effects->GetAudioEffects(&list, &n)) && list) {
            for (UINT32 i = 0; i < n; ++i)
                format_.echoCancelled |= list[i].id == kEchoCancellation && list[i].state == AUDIO_EFFECT_STATE_ON;
            CoTaskMemFree(list);
        }
    }

    bool openExclusive(IMMDevice* device, std::string* why)
    {
        Com<IAudioClient> client;
        HRESULT hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, client.putVoid());
        if (FAILED(hr)) return fail("opening the device", hr, why);
        WAVEFORMATEX* mix = nullptr;
        hr = client->GetMixFormat(&mix);
        if (FAILED(hr)) return fail("the mixer's format", hr, why);
        const int rate = static_cast<int>(mix->nSamplesPerSec), channels = mix->nChannels;
        const DWORD mask = mix->wFormatTag == WAVE_FORMAT_EXTENSIBLE
                               ? reinterpret_cast<WAVEFORMATEXTENSIBLE*>(mix)->dwChannelMask
                               : (channels == 1 ? SPEAKER_FRONT_CENTER : KSAUDIO_SPEAKER_STEREO);
        CoTaskMemFree(mix);

        // The rate Windows is set to, in the widest format the device takes.
        const WAVEFORMATEXTENSIBLE formats[] = {
            makeFormat(rate, channels, mask, 32, 24, false), makeFormat(rate, channels, mask, 24, 24, false),
            makeFormat(rate, channels, mask, 32, 32, false), makeFormat(rate, channels, mask, 32, 32, true),
            makeFormat(rate, channels, mask, 16, 16, false)};
        const WAVEFORMATEX* chosen = nullptr;
        for (const auto& f : formats)
            if (!chosen && client->IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, &f.Format, nullptr) == S_OK)
                chosen = &f.Format;
        if (!chosen) {
            *why = "no format in common";
            return false;
        }

        REFERENCE_TIME least = 0;
        client->GetDevicePeriod(nullptr, &least);
        REFERENCE_TIME period = std::max(least, static_cast<REFERENCE_TIME>(spec_.periodSeconds * kTicks));
        for (int attempt = 0; attempt < 2; ++attempt) {
            hr = client->Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, period, period,
                                    chosen, nullptr);
            if (hr != AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED) break;
            // It names a size its hardware can do; ask for that, anew.
            UINT32 frames = 0;
            if (FAILED(client->GetBufferSize(&frames))) break;
            period = static_cast<REFERENCE_TIME>(kTicks * frames / rate + 0.5);
            if (FAILED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, client.putVoid()))) break;
        }
        if (FAILED(hr)) return fail("taking the device", hr, why);
        setFormat(*chosen);
        periodFrames_ = static_cast<UINT32>(static_cast<double>(period) / kTicks * rate + 0.5);
        format_.exclusive = true;
        client_ = std::move(client);
        return true;
    }

    // What one program plays, or everything but it: a device Windows makes up.
    bool openProgram(std::string* why)
    {
        AUDIOCLIENT_ACTIVATION_PARAMS params{};
        params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
        params.ProcessLoopbackParams.TargetProcessId = spec_.input.pid;
        params.ProcessLoopbackParams.ProcessLoopbackMode =
            spec_.input.from == StreamInput::From::OutputOf ? PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
                                                            : PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE;
        PROPVARIANT v{};
        v.vt = VT_BLOB;
        v.blob.cbSize = sizeof params;
        v.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

        auto* activation = new Activation();
        activation->AddRef();
        Com<IActivateAudioInterfaceAsyncOperation> operation;
        HRESULT hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, __uuidof(IAudioClient), &v,
                                                 activation, operation.put());
        Com<IUnknown> made;
        if (SUCCEEDED(hr)) {
            HRESULT result = E_FAIL;
            hr = activation->wait() ? operation->GetActivateResult(&result, made.put()) : HRESULT_FROM_WIN32(WAIT_TIMEOUT);
            if (SUCCEEDED(hr)) hr = result;
        }
        activation->Release();
        if (SUCCEEDED(hr)) hr = made->QueryInterface(__uuidof(IAudioClient), client_.putVoid());
        if (FAILED(hr)) return fail("listening to that program", hr, why);

        // It has no format of its own: it converts to the one given.
        const WAVEFORMATEXTENSIBLE f = makeFormat(spec_.sampleRate, 2, KSAUDIO_SPEAKER_STEREO, 32, 32, true);
        hr = client_->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                 AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                                 static_cast<REFERENCE_TIME>(0.04 * kTicks), 0, &f.Format, nullptr);
        if (FAILED(hr)) return fail("listening to that program", hr, why);
        setFormat(f.Format);
        periodFrames_ = static_cast<UINT32>(spec_.sampleRate / 100);
        format_.deviceName = "process " + std::to_string(spec_.input.pid);
        return true;
    }

    bool openServices(std::string* why)
    {
        HRESULT hr = client_->SetEventHandle(event_);
        if (SUCCEEDED(hr)) hr = client_->GetBufferSize(&bufferFrames_);
        // (A made-up device may not say.)
        if (hr == E_NOTIMPL) hr = S_OK;
        if (SUCCEEDED(hr))
            hr = spec_.flow == DeviceFlow::Input ? client_->GetService(__uuidof(IAudioCaptureClient), capture_.putVoid())
                                                 : client_->GetService(__uuidof(IAudioRenderClient), render_.putVoid());
        if (FAILED(hr)) return fail("setting the device up", hr, why);
        if (render_) {
            UINT64 frequency = 0;
            if (SUCCEEDED(client_->GetService(__uuidof(IAudioClock), clock_.putVoid())) &&
                SUCCEEDED(clock_->GetFrequency(&frequency)))
                clockFrequency_ = static_cast<double>(frequency);
        }
        REFERENCE_TIME latency = 0;
        if (SUCCEEDED(client_->GetStreamLatency(&latency))) latencyNs_ = latency * 100;
        format_.periodSeconds = static_cast<double>(periodFrames_) / format_.sampleRate;
        // Two periods: one the device is taking, one ready. More where that
        // proves too few.
        fillFrames_ = std::min(bufferFrames_, 2 * periodFrames_);
        scratch_.resize(static_cast<size_t>(std::max<UINT32>(bufferFrames_, 8192)) * format_.channels);
        log(LogLevel::Info, "broaudio: wasapi %s %s: %d Hz, %d channels, %u bytes a frame, period %u, buffer %u",
            format_.exclusive ? "exclusive" : "shared", spec_.flow == DeviceFlow::Input ? "input" : "output",
            format_.sampleRate, format_.channels, frameBytes_, periodFrames_, bufferFrames_);
        return true;
    }

    static bool fail(const char* what, HRESULT hr, std::string* why)
    {
        *why = failure(what, hr);
        return false;
    }

    static Com<IAudioClient> take(Com<IAudioClient3>& from)
    {
        Com<IAudioClient> out;
        from->QueryInterface(__uuidof(IAudioClient), out.putVoid());
        return out;
    }

    // --- the endpoint's thread ----------------------------------------------

    void run()
    {
        DWORD task = 0;
        const HANDLE scheduling = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task);
        if (scheduling) AvSetMmThreadPriority(scheduling, AVRT_PRIORITY_CRITICAL);
        while (running_.load(std::memory_order_acquire)) {
            const DWORD woke = WaitForSingleObject(event_, 1000);
            if (!running_.load(std::memory_order_acquire)) break;
            HRESULT hr = S_OK;
            if (capture_) {
                hr = readAll();
            } else if (woke == WAIT_OBJECT_0) {
                hr = format_.exclusive ? writeExclusive() : writeShared();
            } else {
                // An output's device calls every period. It has stopped.
                UINT32 padding = 0;
                hr = client_->GetCurrentPadding(&padding);
                if (SUCCEEDED(hr) && ++silentSeconds_ >= 2) hr = AUDCLNT_E_DEVICE_INVALIDATED;
            }
            if (woke == WAIT_OBJECT_0) silentSeconds_ = 0;
            if (FAILED(hr)) {
                lost_.store(true, std::memory_order_release);
                changed_();
                break;
            }
        }
        if (scheduling) AvRevertMmThreadCharacteristics(scheduling);
    }

    void glitch() { callbacks_.glitches->fetch_add(1, std::memory_order_relaxed); }

    // When the next frame written will be heard.
    int64_t heardAt() const
    {
        UINT64 position = 0, at = 0;
        if (clock_ && clockFrequency_ > 0.0 && SUCCEEDED(clock_->GetPosition(&position, &at)) && position > 0) {
            const double ahead = static_cast<double>(written_) / format_.sampleRate -
                                 static_cast<double>(position) / clockFrequency_;
            if (ahead > 0.0 && ahead < 2.0) return static_cast<int64_t>(at) * 100 + static_cast<int64_t>(1e9 * ahead);
        }
        return steadyNs() + latencyNs_ + static_cast<int64_t>(1e9 * written_ / format_.sampleRate);
    }

    HRESULT write(UINT32 frames)
    {
        BYTE* p = nullptr;
        const int64_t heard = heardAt();
        const HRESULT hr = render_->GetBuffer(frames, &p);
        if (FAILED(hr)) return hr;
        if (sample_ == Sample::Float) {
            callbacks_.render(callbacks_.user, reinterpret_cast<float*>(p), static_cast<int>(frames), heard);
        } else {
            callbacks_.render(callbacks_.user, scratch_.data(), static_cast<int>(frames), heard);
            fromFloat(scratch_.data(), sample_, p, static_cast<size_t>(frames) * format_.channels);
        }
        written_ += frames;
        return render_->ReleaseBuffer(frames, 0);
    }

    HRESULT writeShared()
    {
        UINT32 padding = 0;
        const HRESULT hr = client_->GetCurrentPadding(&padding);
        if (FAILED(hr)) return hr;
        if (padding == 0 && calls_ > 2) {
            glitch();
            fillFrames_ = std::min(bufferFrames_, fillFrames_ + periodFrames_);
        }
        ++calls_;
        return padding < fillFrames_ ? write(fillFrames_ - padding) : S_OK;
    }

    HRESULT writeExclusive()
    {
        // The device has two of these and takes them in turn.
        return write(bufferFrames_);
    }

    HRESULT readAll()
    {
        UINT32 packet = 0;
        HRESULT hr;
        while (SUCCEEDED(hr = capture_->GetNextPacketSize(&packet)) && packet > 0 &&
               running_.load(std::memory_order_acquire)) {
            BYTE* p = nullptr;
            UINT32 frames = 0;
            DWORD flags = 0;
            UINT64 position = 0, at = 0;
            hr = capture_->GetBuffer(&p, &frames, &flags, &position, &at);
            if (FAILED(hr) || hr == AUDCLNT_S_BUFFER_EMPTY) break;
            if ((flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) && calls_ > 2) glitch();
            ++calls_;
            const int64_t captured =
                (flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) || at == 0
                    ? steadyNs() - static_cast<int64_t>(1e9 * frames / format_.sampleRate)
                    : static_cast<int64_t>(at) * 100;
            const float* in = nullptr;
            if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT)) {
                in = reinterpret_cast<const float*>(p);
                const size_t samples = static_cast<size_t>(frames) * format_.channels;
                if (sample_ != Sample::Float && samples <= scratch_.size()) {
                    toFloat(p, sample_, scratch_.data(), samples);
                    in = scratch_.data();
                }
            }
            callbacks_.capture(callbacks_.user, in, static_cast<int>(frames), captured);
            capture_->ReleaseBuffer(frames);
        }
        return hr;
    }

    const EndpointSpec spec_;
    const EndpointCallbacks callbacks_;
    const std::function<void()> changed_;
    EndpointFormat format_;
    Com<IAudioClient> client_;
    Com<IAudioRenderClient> render_;
    Com<IAudioCaptureClient> capture_;
    Com<IAudioClock> clock_;
    double clockFrequency_ = 0.0;
    int64_t latencyNs_ = 0;
    Sample sample_ = Sample::Float;
    UINT32 frameBytes_ = 0, periodFrames_ = 0, bufferFrames_ = 0;
    HANDLE event_;
    std::vector<float> scratch_;

    // The thread's.
    UINT32 fillFrames_ = 0;
    uint64_t written_ = 0, calls_ = 0;
    int silentSeconds_ = 0;

    std::atomic<bool> running_{false}, lost_{false};
    std::thread thread_;
};

} // namespace

std::unique_ptr<Endpoint> openEndpoint(IMMDeviceEnumerator* devices, const EndpointSpec& spec,
                                       const EndpointCallbacks& callbacks, std::function<void()> changed,
                                       std::string* error)
{
    auto e = std::make_unique<WasapiEndpoint>(spec, callbacks, std::move(changed));
    if (!e->open(devices, error)) return nullptr;
    return e;
}

} // namespace broaudio::detail::wasapi
