// Microphones for calls, on null devices: silent, and on the real clock.

#include "broaudio/bus_output.h"
#include "broaudio/engine.h"
#include "broaudio/null_audio.h"
#include "broaudio/voice_capture.h"
#include "test_harness.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace broaudio;

namespace {

bool until(const std::function<bool()>& pred, double seconds = 5.0)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

NullDevice device(const char* id, DeviceFlow flow, bool isDefault = false)
{
    NullDevice d;
    d.info.id = id;
    d.info.name = std::string("The ") + id;
    d.info.flow = flow;
    d.info.isDefault = isDefault;
    return d;
}

std::vector<NullDevice> desk()
{
    std::vector<NullDevice> d = {device("speakers", DeviceFlow::Output, true), device("headset", DeviceFlow::Output),
                                 device("webcam", DeviceFlow::Input, true), device("boom", DeviceFlow::Input)};
    d[2].toneHz = 440.0;
    d[3].toneHz = 1000.0;
    d[3].toneGain = 0.5f;
    return d;
}

// Hiss that comes and goes, as far as an echo canceller cares a voice.
void hiss(void* user, const AudioBlock& b)
{
    auto* at = static_cast<uint32_t*>(user);
    for (int i = 0; i < b.frames; ++i) {
        at[0] = at[0] * 1664525u + 1013904223u;
        const float envelope = 0.5f + 0.5f * std::sin(6.2832f * 3.1f * static_cast<float>(at[1]++ % 480000) / 48000.0f);
        const float v = 0.4f * envelope * envelope * static_cast<float>(static_cast<int32_t>(at[0])) / 2147483648.0f;
        b.out[2 * i] = b.out[2 * i + 1] = v;
    }
}

} // namespace

TEST(the_null_devices_are_the_tests)
{
    auto sys = AudioSystem::create(AudioApi::Null);
    ASSERT_EQ(sys->devices(DeviceFlow::Input).size(), size_t{1});
    ASSERT_EQ(sys->devices(DeviceFlow::Input)[0].id, std::string("null"));
    setNullDevices(desk());
    ASSERT_TRUE(until([&] { return sys->devices(DeviceFlow::Input).size() == 2; }));
    ASSERT_EQ(sys->devices(DeviceFlow::Output)[1].name, std::string("The headset"));
    bool added = false;
    sys->pollEvents([&](const DeviceEvent& e) { added |= e.kind == DeviceEvent::Kind::Added && e.deviceId == "boom"; });
    ASSERT_TRUE(added);
    setNullDevices(std::nullopt);
    ASSERT_TRUE(until([&] { return sys->devices(DeviceFlow::Input).size() == 1; }));
    PASS();
}

TEST(two_microphones_at_once)
{
    setNullDevices(desk());
    auto sys = AudioSystem::create(AudioApi::Null);
    VoiceCaptureConfig config;
    config.settings = {false, false, false};
    auto webcam = VoiceCapture::open(sys, config);
    config.device = "boom";
    config.sampleRate = 16000;
    config.channels = 2;
    auto boom = VoiceCapture::open(sys, config);
    ASSERT_TRUE(webcam && boom);
    ASSERT_TRUE(until([&] { return webcam->info().rms > 0.15f && boom->info().rms > 0.3f; }));
    ASSERT_EQ(webcam->info().deviceId, std::string("webcam"));
    ASSERT_EQ(boom->info().deviceName, std::string("The boom"));

    // 1000 Hz at 16 kHz comes round every 16 frames, on both channels.
    std::vector<float> got, some(4096);
    ASSERT_TRUE(until([&] {
        const int n = boom->read(some.data(), 2048);
        got.insert(got.end(), some.begin(), some.begin() + 2 * n);
        return got.size() >= 6400;
    }));
    for (size_t i = 400; i < 6000; i += 2) {
        ASSERT_NEAR(got[i], got[i + 32], 0.02);
        ASSERT_NEAR(got[i], got[i + 1], 1e-6);
    }

    std::atomic<int> rate{0};
    const uint64_t id = boom->addSink([&](const float*, int, int, int r) { rate = r; });
    ASSERT_TRUE(until([&] { return rate == 16000; }));
    boom->removeSink(id);
    setNullDevices(std::nullopt);
    PASS();
}

TEST(an_unplugged_microphone_is_told_and_comes_back)
{
    setNullDevices(desk());
    auto sys = AudioSystem::create(AudioApi::Null);
    VoiceCaptureConfig config;
    config.device = "boom";
    auto boom = VoiceCapture::open(sys, config);
    ASSERT_TRUE(until([&] { return boom->info().open; }));
    auto less = desk();
    less.pop_back();
    setNullDevices(less);
    ASSERT_TRUE(until([&] { return !boom->info().open; }));
    setNullDevices(desk());
    ASSERT_TRUE(until([&] { return boom->info().open; }, 10.0));
    setNullDevices(std::nullopt);
    PASS();
}

TEST(what_the_speakers_play_is_not_heard)
{
    auto devices = desk();
    devices[2].toneHz = 0.0;
    devices[2].hears = "speakers";
    devices[2].hearsGain = 0.5f;
    devices[2].hearsDelaySeconds = 0.05;
    setNullDevices(devices);
    auto sys = AudioSystem::create(AudioApi::Null);
    DeviceStreamConfig play;
    play.output.emplace();
    uint32_t state[2] = {1, 0};
    auto speakers = sys->open(play, &hiss, state);

    VoiceCaptureConfig config;
    config.settings = {false, false, false};
    auto plain = VoiceCapture::open(sys, config);
    ASSERT_TRUE(until([&] { return plain->info().rms > 0.02f; }));
    config.settings = {true, false, false};
    auto voice = VoiceCapture::open(sys, config);
    ASSERT_TRUE(until([&] { return voice->info().echoReference && voice->info().rms < 0.1f * plain->info().rms; }, 10.0));
    // (The delay is a guess until the filter has it.)
    const bool found = until([&] { const VoiceStats s = voice->info().voice; return s.echoFound && s.echoLossDb > 6.0f; }, 10.0);
    const VoiceStats stats = voice->info().voice;
    std::printf("  echo: delay %.1f ms, the filter takes off %.1f dB\n", 1e3 * stats.echoDelaySeconds, stats.echoLossDb);
    ASSERT_TRUE(found);
    ASSERT_NEAR(voice->info().voice.echoDelaySeconds, 0.05, 0.015);
    voice->setSettings({false, false, false});
    ASSERT_TRUE(until([&] { return voice->info().rms > 0.02f; }));
    setNullDevices(std::nullopt);
    PASS();
}

TEST(a_meter_beside_a_capture)
{
    setNullDevices(desk());
    auto sys = AudioSystem::create(AudioApi::Null);
    auto one = InputMeter::open(*sys, "boom");
    auto two = InputMeter::open(*sys, "boom");
    ASSERT_TRUE(one && two);
    ASSERT_TRUE(until([&] { return one->rms() > 0.3f && two->rms() > 0.3f; }));
    ASSERT_NEAR(one->peak(), 0.5, 0.01);
    setNullDevices(std::nullopt);
    PASS();
}

TEST(a_bus_on_its_own_device)
{
    setNullDevices(desk());
    Engine engine;
    AudioDeviceConfig config;
    config.backend = AudioApi::Null;
    ASSERT_TRUE(engine.init(config));
    auto headset = BusOutput::open(engine, *engine.audioSystem(), "headset");
    ASSERT_TRUE(headset != nullptr);
    const int voice = engine.createVoice();
    engine.setFrequency(voice, 440.0f);
    engine.setGain(voice, 1.0f);
    engine.setVoiceBus(voice, headset->bus());
    engine.startVoice(voice, 0.0);
    ASSERT_TRUE(until([&] { return nullOutputPeak("headset") > 0.01f; }));
    nullOutputPeak("speakers");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ASSERT_LT(nullOutputPeak("speakers"), 1e-4f);
    ASSERT_LT(headset->latencySeconds(), 0.15);
    headset.reset();
    ASSERT_TRUE(until([&] { return nullOutputPeak("speakers") > 0.01f; }));
    engine.shutdown();
    setNullDevices(std::nullopt);
    PASS();
}

int main() { return runAllTests(); }
