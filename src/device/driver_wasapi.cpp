// Windows' devices: the list, the defaults, word of changes, and which
// programs are playing. Endpoints are wasapi_endpoint.cpp's.

#include "wasapi_common.h"

#include <audiopolicy.h>
#include <functiondiscoverykeys_devpkey.h>

#include <atomic>
#include <cstdio>
#include <mutex>

namespace broaudio::detail {
namespace wasapi {

std::string toUtf8(const wchar_t* w)
{
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring toWide(const std::string& s)
{
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

std::string failure(const char* what, HRESULT hr)
{
    char text[128];
    std::snprintf(text, sizeof text, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
    return text;
}

std::string deviceId(IMMDevice* device)
{
    LPWSTR id = nullptr;
    if (FAILED(device->GetId(&id)) || !id) return {};
    std::string s = toUtf8(id);
    CoTaskMemFree(id);
    return s;
}

namespace {

// PKEY_AudioEngine_DeviceFormat, which no import library holds.
constexpr PROPERTYKEY kDeviceFormat = {{0xf19f064d, 0x082c, 0x4e27, {0xbc, 0x73, 0x68, 0x82, 0xa1, 0xbb, 0x8e, 0x4c}}, 0};

template <class F>
void property(IMMDevice* device, const PROPERTYKEY& key, F read)
{
    Com<IPropertyStore> store;
    if (FAILED(device->OpenPropertyStore(STGM_READ, store.put()))) return;
    PROPVARIANT v;
    PropVariantInit(&v);
    if (SUCCEEDED(store->GetValue(key, &v))) read(v);
    PropVariantClear(&v);
}

class Watcher final : public IMMNotificationClient {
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

    STDMETHODIMP OnDeviceStateChanged(LPCWSTR, DWORD) override { return told(); }
    STDMETHODIMP OnDeviceAdded(LPCWSTR) override { return told(); }
    STDMETHODIMP OnDeviceRemoved(LPCWSTR) override { return told(); }
    STDMETHODIMP OnDefaultDeviceChanged(EDataFlow, ERole role, LPCWSTR) override
    {
        return role == eConsole ? told() : S_OK;
    }
    STDMETHODIMP OnPropertyValueChanged(LPCWSTR, const PROPERTYKEY) override { return S_OK; }

    STDMETHODIMP QueryInterface(REFIID id, void** out) override
    {
        if (!out) return E_POINTER;
        if (id == __uuidof(IUnknown) || id == __uuidof(IMMNotificationClient)) {
            *out = static_cast<IMMNotificationClient*>(this);
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    // The driver's member: it unregisters before it goes.
    STDMETHODIMP_(ULONG) AddRef() override { return 1; }
    STDMETHODIMP_(ULONG) Release() override { return 1; }

private:
    HRESULT told()
    {
        tell();
        return S_OK;
    }
    std::mutex mutex_;
    std::function<void()> changed_;
};

std::string programName(DWORD pid)
{
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!process) return {};
    wchar_t path[MAX_PATH];
    DWORD n = MAX_PATH;
    std::string name;
    if (QueryFullProcessImageNameW(process, 0, path, &n)) {
        name = toUtf8(path);
        name.erase(0, name.find_last_of("\\/") + 1);
    }
    CloseHandle(process);
    return name;
}

class WasapiDriver final : public Driver {
public:
    ~WasapiDriver() override
    {
        if (devices_) devices_->UnregisterEndpointNotificationCallback(&watcher_);
        devices_.reset();
        if (apartment_) CoDecrementMTAUsage(apartment_);
    }

    bool connect(std::string* error)
    {
        // Every thread that has no apartment of its own is in this one: the
        // control thread and the endpoints' need no setup of theirs.
        HRESULT hr = CoIncrementMTAUsage(&apartment_);
        if (SUCCEEDED(hr))
            hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator),
                                  devices_.putVoid());
        if (FAILED(hr)) {
            if (error) *error = failure("the device enumerator", hr);
            return false;
        }
        devices_->RegisterEndpointNotificationCallback(&watcher_);
        return true;
    }

    AudioApi api() const override { return AudioApi::Wasapi; }
    void onChanged(std::function<void()> changed) override { watcher_.set(std::move(changed)); }

    std::vector<DeviceInfo> devices(DeviceFlow which) override
    {
        const EDataFlow flow = which == DeviceFlow::Output ? eRender : eCapture;
        std::string standard;
        Com<IMMDevice> def;
        if (SUCCEEDED(devices_->GetDefaultAudioEndpoint(flow, eConsole, def.put()))) standard = deviceId(def.get());
        std::vector<DeviceInfo> out;
        Com<IMMDeviceCollection> all;
        UINT count = 0;
        if (FAILED(devices_->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, all.put())) || FAILED(all->GetCount(&count)))
            return out;
        for (UINT i = 0; i < count; ++i) {
            Com<IMMDevice> device;
            if (FAILED(all->Item(i, device.put()))) continue;
            DeviceInfo d;
            d.id = deviceId(device.get());
            d.name = deviceName(device.get());
            d.flow = which;
            d.isDefault = !standard.empty() && d.id == standard;
            property(device.get(), kDeviceFormat, [&](const PROPVARIANT& v) {
                if (v.vt != VT_BLOB || v.blob.cbSize < sizeof(PCMWAVEFORMAT)) return;
                const auto* f = reinterpret_cast<const WAVEFORMATEX*>(v.blob.pBlobData);
                d.channels = f->nChannels;
                d.sampleRate = static_cast<int>(f->nSamplesPerSec);
            });
            out.push_back(std::move(d));
        }
        return out;
    }

    std::vector<PlayingProgram> playingPrograms() override
    {
        std::vector<PlayingProgram> out;
        Com<IMMDevice> device;
        Com<IAudioSessionManager2> manager;
        Com<IAudioSessionEnumerator> sessions;
        int count = 0;
        if (FAILED(devices_->GetDefaultAudioEndpoint(eRender, eConsole, device.put())) ||
            FAILED(device->Activate(__uuidof(IAudioSessionManager2), CLSCTX_ALL, nullptr, manager.putVoid())) ||
            FAILED(manager->GetSessionEnumerator(sessions.put())) || FAILED(sessions->GetCount(&count)))
            return out;
        for (int i = 0; i < count; ++i) {
            Com<IAudioSessionControl> session;
            Com<IAudioSessionControl2> more;
            DWORD pid = 0;
            if (FAILED(sessions->GetSession(i, session.put())) ||
                FAILED(session->QueryInterface(__uuidof(IAudioSessionControl2), more.putVoid())) ||
                FAILED(more->GetProcessId(&pid)) || pid == 0 || more->IsSystemSoundsSession() == S_OK)
                continue;
            bool seen = false;
            for (const PlayingProgram& p : out) seen |= p.pid == pid;
            if (!seen) out.push_back({pid, programName(pid)});
        }
        return out;
    }

    bool supports(StreamInput::From) const override { return true; }

    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                   std::string* error) override
    {
        return openEndpoint(devices_.get(), spec, callbacks, [this] { watcher_.tell(); }, error);
    }

private:
    CO_MTA_USAGE_COOKIE apartment_ = nullptr;
    Com<IMMDeviceEnumerator> devices_;
    Watcher watcher_;
};

} // namespace

std::string deviceName(IMMDevice* device)
{
    std::string name;
    property(device, PKEY_Device_FriendlyName, [&](const PROPVARIANT& v) {
        if (v.vt == VT_LPWSTR) name = toUtf8(v.pwszVal);
    });
    return name.empty() ? deviceId(device) : name;
}

std::string deviceContainer(IMMDevice* device)
{
    std::string container;
    property(device, PKEY_Device_ContainerId, [&](const PROPVARIANT& v) {
        // The computer itself: every built-in and virtual device says this.
        static constexpr GUID kComputer = {0, 0, 0, {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}};
        if (v.vt != VT_CLSID || !v.puuid || *v.puuid == kComputer) return;
        wchar_t text[64];
        if (StringFromGUID2(*v.puuid, text, 64)) container = toUtf8(text);
    });
    return container;
}

} // namespace wasapi

std::unique_ptr<Driver> createWasapiDriver(std::string* error)
{
    auto d = std::make_unique<wasapi::WasapiDriver>();
    if (!d->connect(error)) return nullptr;
    return d;
}

} // namespace broaudio::detail
