// The Engine on its devices (audio_system.h), through the null system, which
// runs the realtime path on a timer thread with no sound hardware: the callback
// advancing the clock and producing audio, the microphone in that same
// callback, stream info and stats, and shutdown stopping it all.

#include "test_harness.h"
#include "broaudio/engine.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <thread>

using namespace broaudio;

static void waitMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

static bool waitUntil(const std::function<bool()>& done)
{
    for (int i = 0; i < 2000; ++i) {
        if (done()) return true;
        waitMs(1);
    }
    return done();
}

static AudioDeviceConfig nullConfig()
{
    AudioDeviceConfig cfg;
    cfg.backend = AudioApi::Null;
    cfg.appId = "org.broaudio.test";
    return cfg;
}

TEST(engine_init_on_null_devices) {
    Engine e;
    ASSERT_TRUE(e.init(nullConfig()));
    ASSERT_TRUE(std::strcmp(e.audioBackendName(), "null") == 0);
    ASSERT_EQ(e.sampleRate(), 48000);

    int v = e.createVoice();
    e.setFrequency(v, 440.0f);
    e.setGain(v, 1.0f);
    e.startVoice(v, 0.0);

    double outLat = 0.0;
    ASSERT_TRUE(waitUntil([&] {
        outLat = e.outputLatencySeconds();
        return e.currentTime() > 0.05 && outLat > 0.0;
    }));   // the callback drives the clock
    ASSERT_GT(outLat, 0.0);
    ASSERT_GT(e.getBusPeakL(Engine::MASTER_BUS_ID), 0.001f);
    ASSERT_GT(static_cast<int>(e.outputStreamStats().callbacks), 3);
    ASSERT_TRUE(e.outputStreamInfo().open);
    ASSERT_EQ(static_cast<int>(e.audioDevices(DeviceFlow::Input).size()), 1);

    // The microphone; the null one is silence.
    std::atomic<int> tapSamples{0};
    MicTapId tap = e.addMicTap({}, [&](const float*, int n) { tapSamples.fetch_add(n); });
    waitMs(20);
    ASSERT_EQ(tapSamples.load(), 0);
    ASSERT_TRUE(e.startMicCapture());
    ASSERT_TRUE(e.isMicCapturing());
    ASSERT_TRUE(waitUntil([&] { return tapSamples.load() > 1000 && e.inputLatencySeconds() > 0.0; }));

    // Its taps go on while the graph is paused.
    e.setMasterPaused(true);
    waitMs(10);
    const double paused = e.currentTime();
    const int heard = tapSamples.load();
    ASSERT_TRUE(waitUntil([&] { return tapSamples.load() > heard + 1000; }));
    ASSERT_TRUE(e.currentTime() == paused);
    e.setMasterPaused(false);

    e.stopMicCapture();
    const int after = tapSamples.load();   // nothing more once that returned
    waitMs(20);
    ASSERT_EQ(tapSamples.load(), after);
    ASSERT_TRUE(waitUntil([&] { return e.inputLatencySeconds() == 0.0; }));
    e.removeMicTap(tap);

    // Open while anyone listens: the last to leave closes it, and nobody
    // closes it for another.
    MicTapConfig live;
    live.live = true;
    MicTapId one = e.addMicTap(live, [](const float*, int) {});
    ASSERT_TRUE(e.isMicCapturing());
    MicTapId two = e.addMicTap(live, [](const float*, int) {});
    e.stopMicCapture();
    e.removeMicTap(one);
    ASSERT_TRUE(e.isMicCapturing());
    e.removeMicTap(two);
    ASSERT_FALSE(e.isMicCapturing());
    ASSERT_TRUE(e.startMicCapture());
    one = e.addMicTap(live, [](const float*, int) {});
    e.removeMicTap(one);
    ASSERT_TRUE(e.isMicCapturing());
    e.stopMicCapture();
    ASSERT_FALSE(e.isMicCapturing());

    e.update();
    e.shutdown();
    const double t = e.currentTime();
    waitMs(20);
    ASSERT_TRUE(e.currentTime() == t);   // no callbacks after shutdown
    ASSERT_TRUE(std::strcmp(e.audioBackendName(), "none") == 0);
    PASS();
}

TEST(engine_on_an_api_that_is_not_there) {
    Engine e;
    AudioDeviceConfig cfg;
#ifdef _WIN32
    cfg.backend = AudioApi::CoreAudio;
#else
    cfg.backend = AudioApi::Wasapi;
#endif
    ASSERT_FALSE(e.init(cfg));
    ASSERT_TRUE(e.initHeadless());
    PASS();
}

TEST(headless_engine_has_no_devices) {
    Engine e;
    ASSERT_TRUE(e.initHeadless());
    ASSERT_TRUE(std::strcmp(e.audioBackendName(), "none") == 0);
    ASSERT_TRUE(e.audioSystem() == nullptr);
    ASSERT_TRUE(e.outputLatencySeconds() == 0.0);
    ASSERT_TRUE(e.audioDevices(DeviceFlow::Output).empty());
    ASSERT_FALSE(e.startMicCapture());   // headless never claims the mic
    ASSERT_FALSE(e.isMicCapturing());
    PASS();
}

int main() { return runAllTests(); }
