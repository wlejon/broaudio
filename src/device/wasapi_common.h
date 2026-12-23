#pragma once

// Shared by driver_wasapi.cpp and wasapi_endpoint.cpp.

#include "driver.h"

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

#include <functional>
#include <memory>
#include <string>

namespace broaudio::detail::wasapi {

template <class T>
class Com {
public:
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    Com(Com&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Com& operator=(Com&& o) noexcept
    {
        if (this != &o) {
            reset();
            p_ = o.p_;
            o.p_ = nullptr;
        }
        return *this;
    }
    ~Com() { reset(); }
    void reset()
    {
        if (p_) p_->Release();
        p_ = nullptr;
    }
    // For the many calls that hand back an interface.
    T** put()
    {
        reset();
        return &p_;
    }
    void** putVoid() { return reinterpret_cast<void**>(put()); }
    T* get() const { return p_; }
    T* operator->() const { return p_; }
    explicit operator bool() const { return p_ != nullptr; }

private:
    T* p_ = nullptr;
};

std::string toUtf8(const wchar_t* w);
std::wstring toWide(const std::string& s);
std::string deviceId(IMMDevice* device);
std::string deviceName(IMMDevice* device);
// What broadly identifies the hardware an endpoint is part of; empty where
// Windows does not know (built-in and virtual devices).
std::string deviceContainer(IMMDevice* device);
std::string failure(const char* what, HRESULT hr);

// Opened, not started. `changed` is called when the endpoint loses its device.
std::unique_ptr<Endpoint> openEndpoint(IMMDeviceEnumerator* devices, const EndpointSpec& spec,
                                       const EndpointCallbacks& callbacks, std::function<void()> changed,
                                       std::string* error);

} // namespace broaudio::detail::wasapi
