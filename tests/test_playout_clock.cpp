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
    PASS();
}

TEST(playout_clock_null_simulated_latency) {
    Engine e;
    AudioDeviceConfig cfg;
    cfg.backend = AudioApi::Null;
    cfg.periodFrames = 128;
    cfg.simulatedLatencySeconds = 0.024;
    ASSERT_TRUE(e.init(cfg));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    // As measured in the callback, which on a busy machine runs late.
    ASSERT_GT(e.outputLatencySeconds(), 0.0);
    ASSERT_LT(e.outputLatencySeconds(), 0.0245);
    PlayoutClockSnapshot a = e.playoutClockSnapshot();
    ASSERT_TRUE(a.realtime);
    ASSERT_GT(a.samplePos, 0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    PlayoutClockSnapshot b = e.playoutClockSnapshot();
    ASSERT_GT(b.samplePos, a.samplePos);
    // When a sample is heard does not depend on when the callback ran.
    auto heardMs = [](const PlayoutClockSnapshot& s) {
        return s.steadyTimeMs + 1e3 * s.totalLatencySeconds - 1e3 * static_cast<double>(s.samplePos) / s.sampleRate;
    };
    ASSERT_NEAR(heardMs(a), heardMs(b), 0.05);
    e.shutdown();
    PASS();
}

// Late callbacks and the bursts that catch up leave the capture's clock alone;
// time the device lost moves only what came after it.
TEST(monitor_spans_ignore_late_blocks_and_split_at_lost_time) {
    constexpr int kRate = 48000;
    constexpr uint64_t kBlock = 480;   // 10 ms
    std::vector<MonitorBlockMark> marks;
    for (uint64_t i = 1; i <= 100; ++i) {
        double late = 0.2 * static_cast<double>(i % 4);
        if (i >= 20 && i < 25) late += 50.0 - 10.0 * static_cast<double>(i - 20);  // a stall, then the burst
        const double lost = i > 60 ? 200.0 : 0.0;
        marks.push_back({i * kBlock, 1000.0 + 10.0 * static_cast<double>(i) + late + lost});
    }
    const std::vector<MonitorSpan> spans = fitMonitorSpans(marks, 0, kRate);
    ASSERT_EQ(spans.size(), size_t{2});
    ASSERT_EQ(spans[0].startSample, uint64_t{0});
    ASSERT_NEAR(spans[0].startMs, 1000.0, 1e-6);
    ASSERT_EQ(spans[1].startSample, uint64_t{60} * kBlock);
    ASSERT_NEAR(spans[1].startMs, 1800.0, 1e-6);

    MonitorCapture cap;
    cap.sampleRate = kRate;
    cap.deviceLatencySeconds = 0.005;
    cap.clock.realtime = true;
    cap.spans = spans;
    ASSERT_NEAR(cap.sampleToEarMs(30.0 * kBlock), 1305.0, 1e-6);
    ASSERT_NEAR(cap.sampleToEarMs(70.0 * kBlock), 1905.0, 1e-6);
    ASSERT_TRUE(fitMonitorSpans({}, 0, kRate).empty());
    PASS();
}

// The null device keeps the steady clock's time, so a capture is one span.
TEST(null_backend_monitor_capture_is_one_span) {
    Engine e;
    AudioDeviceConfig cfg;
    cfg.backend = AudioApi::Null;
    cfg.periodFrames = 128;
    ASSERT_TRUE(e.init(cfg));
    e.startMonitorTap(1.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    MonitorCapture cap;
    ASSERT_TRUE(e.stopMonitorTap(cap));
    ASSERT_GT(cap.spans.size(), size_t{0});
    ASSERT_EQ(cap.spans[0].startSample, cap.startSample);
    e.shutdown();
    PASS();
}

int main() {
    return runAllTests();
}
