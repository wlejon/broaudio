#include "test_harness.h"
#include "broaudio/engine.h"

#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

using namespace broaudio;

TEST(playout_clock_headless_and_limiter_stats) {
    Engine e;
    ASSERT_TRUE(e.initHeadless());
    // Existing Web Audio contract: outputLatencySeconds() is 0.0 with no open device.
    ASSERT_TRUE(e.outputLatencySeconds() == 0.0);
    // Master limiter lookahead is ~5 ms when enabled.
    ASSERT_GT(e.limiterLookaheadSeconds(), 0.004);
    ASSERT_LT(e.limiterLookaheadSeconds(), 0.006);
    ASSERT_NEAR(e.totalPlayoutLatencySeconds(), e.limiterLookaheadSeconds(), 1e-6);

    e.setOutputLatencyOffsetSeconds(0.012);
    ASSERT_NEAR(e.totalPlayoutLatencySeconds(), e.limiterLookaheadSeconds() + 0.012, 1e-6);
    e.setOutputLatencyOffsetSeconds(0.0);

    // Drive a loud clip to trigger the master limiter and verify telemetry.
    std::vector<float> loud(2048, 2.5f);
    int clip = e.createClip(loud.data(), static_cast<int>(loud.size()), 1);
    ASSERT_GT(clip, 0);
    e.setMasterGain(1.0f);
    e.playClip(clip, 1.0f, false);
    e.renderBlock(1024);

    LimiterStats ls = e.limiterStats();
    ASSERT_EQ(ls.totalFrames, 1024u);
    ASSERT_GT(ls.activeFrames, 0u);
    ASSERT_LT(ls.peakReductionDb, -1.0f);

    PlayoutClockSnapshot snap = e.playoutClockSnapshot();
    ASSERT_EQ(snap.samplePos, 1024u);
    ASSERT_EQ(snap.sampleRate, e.sampleRate());
    ASSERT_TRUE(!snap.realtime);
    ASSERT_GT(snap.steadyTimeMs, 0.0);

    e.resetLimiterStats();
    ASSERT_EQ(e.limiterStats().totalFrames, 0u);
    e.shutdown();
}

TEST(playout_clock_null_simulated_latency) {
    Engine e;
    AudioDeviceConfig cfg;
    cfg.backend = AudioBackendKind::Null;
    cfg.periodFrames = 128;
    cfg.simulatedLatencySeconds = 0.024;
    ASSERT_TRUE(e.init(cfg));
    ASSERT_NEAR(e.outputLatencySeconds(), 0.024, 1e-6);
    ASSERT_NEAR(e.totalPlayoutLatencySeconds(), 0.024 + e.limiterLookaheadSeconds(), 1e-6);

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    PlayoutClockSnapshot snap = e.playoutClockSnapshot();
    ASSERT_TRUE(snap.realtime);
    ASSERT_GT(snap.samplePos, 0u);
    ASSERT_NEAR(snap.totalLatencySeconds, 0.024 + e.limiterLookaheadSeconds(), 1e-6);
    e.shutdown();
}

int main() {
    return runAllTests();
}
