#include "test_harness.h"
#include "broaudio/engine.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace broaudio;

namespace {

const char* kBellExciteGraph = R"({
    "nodes": {
        "ex": { "type": "excite", "channel": "impact", "attack": 0.0, "decay": 0.0 },
        "sl": { "type": "excite", "channel": "slide", "attack": 0.002, "decay": 0.02 },
        "n":  { "type": "noise", "color": "pink", "gain": "sl" },
        "src": { "type": "mix", "inputs": ["ex", { "node": "n", "weight": 0.3 }] },
        "res": { "type": "resonator", "input": "src", "freq": 520, "modes": [
            { "ratio": 1.0, "decay": 0.25, "gain": 0.7 },
            { "ratio": 2.756, "decay": 0.14, "gain": 0.35 }
        ] }
    },
    "output": "res"
})";

} // namespace

TEST(excite_interp_vs_jit_bit_exact) {
    auto g = SynthGraph::fromJson(kBellExciteGraph);
    ASSERT_TRUE(g != nullptr);

    SynthRenderOptions opts;
    opts.sampleRate = 48000;
    opts.maxSeconds = 0.35;
    opts.trigger.seed = 42;
    opts.trigger.jitter = false;
    opts.excitations = {
        { 0.010, 0, SynthExciteMode::Impulse, 1.0f },
        { 0.060, 0, SynthExciteMode::Impulse, 0.8f },
        { 0.110, 0, SynthExciteMode::Impulse, 0.9f },
        { 0.150, 1, SynthExciteMode::Continuous, 0.4f },
        { 0.220, 1, SynthExciteMode::Continuous, 0.0f },
    };

    opts.compiled = false;
    const auto interp = renderSynth(g, opts);
    opts.compiled = true;
    const auto jit = renderSynth(g, opts);

    ASSERT_EQ(interp.size(), jit.size());
    ASSERT_TRUE(interp.size() > 10000);
    float maxDiff = 0.0f;
    float peak = 0.0f;
    for (size_t i = 0; i < interp.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(interp[i] - jit[i]));
        peak = std::max(peak, std::fabs(jit[i]));
    }
    ASSERT_TRUE(peak > 0.2f);
    ASSERT_TRUE(maxDiff == 0.0f);
}

TEST(excite_three_knocks_superposition_and_idle_sleep) {
    auto g = SynthGraph::fromJson(kBellExciteGraph);
    SynthVoice voice(g, 48000, SynthTrigger{7, false, {}}, /*persistent=*/true);
    ASSERT_TRUE(voice.persistent());
    ASSERT_TRUE(voice.idleSleeping());

    std::vector<float> buf(128, 0.0f);
    // While idle-sleeping and no events, output is strictly 0.
    voice.renderAt(buf.data(), 128, 0, true);
    for (float s : buf) ASSERT_EQ(s, 0.0f);
    ASSERT_TRUE(voice.idleSleeping());

    // Queue 3 sample-timed knocks on 1 persistent voice.
    ASSERT_TRUE(voice.pushExcitation({ 200, 0, SynthExciteMode::Impulse, 0.8f }));
    ASSERT_TRUE(voice.pushExcitation({ 200 + 2400, 0, SynthExciteMode::Impulse, 0.8f }));
    ASSERT_TRUE(voice.pushExcitation({ 200 + 4800, 0, SynthExciteMode::Impulse, 0.8f }));

    std::vector<float> wave;
    for (uint64_t t = 128; t < 48000; t += 128) {
        voice.renderAt(buf.data(), 128, t, true);
        wave.insert(wave.end(), buf.begin(), buf.end());
    }
    // Check 3 distinct peaks near knock times (shifted by -128 since wave starts at t=128).
    auto localPeak = [&](size_t start, size_t len) {
        float p = 0.0f;
        for (size_t i = start; i < std::min(wave.size(), start + len); ++i)
            p = std::max(p, std::fabs(wave[i]));
        return p;
    };
    const float p1 = localPeak(72, 256);
    const float p2 = localPeak(72 + 2400, 256);
    const float p3 = localPeak(72 + 4800, 256);
    ASSERT_TRUE(p1 > 0.2f);
    ASSERT_TRUE(p2 > 0.2f);
    ASSERT_TRUE(p3 > 0.2f);

    // By 1.0 s (well past 0.25 s decay), the persistent voice should auto-sleep again.
    ASSERT_TRUE(voice.idleSleeping());
    ASSERT_FALSE(voice.finished());
}

TEST(excite_seed_energy_and_reconfigure) {
    auto g = SynthGraph::fromJson(kBellExciteGraph);
    SynthVoice voice(g, 48000, SynthTrigger{1, false, {}}, /*persistent=*/true);
    ASSERT_TRUE(voice.idleSleeping());
    ASSERT_TRUE(voice.seedEnergy(0, 0.5f));

    std::vector<float> buf(256, 0.0f);
    voice.renderAt(buf.data(), 256, 0, true);
    float peak = 0.0f;
    for (float s : buf) peak = std::max(peak, std::fabs(s));
    ASSERT_TRUE(peak > 0.1f);
    ASSERT_FALSE(voice.idleSleeping());

    // Hot-reconfigure resonator frequency without resetting state.
    SynthTrigger re;
    re.jitter = false;
    re.overrides.push_back({ g->paramIndex("res.freq"), 880.0f });
    voice.reconfigure(re);
    voice.renderAt(buf.data(), 256, 256, true);
    float peakAfter = 0.0f;
    for (float s : buf) peakAfter = std::max(peakAfter, std::fabs(s));
    ASSERT_TRUE(peakAfter > 0.05f);
}

TEST(excite_engine_live_and_shape_costs) {
    Engine eng;
    ASSERT_TRUE(eng.initHeadless());
    auto g = SynthGraph::fromJson(kBellExciteGraph);
    ASSERT_TRUE(g->precompile());

    eng.startRecording(1, 2.0f);
    Engine::SynthPlayOptions po;
    po.persistent = true;
    po.trigger.seed = 3;
    po.trigger.jitter = false;
    const int pb = eng.playSynth(g, po);
    ASSERT_TRUE(pb > 0);
    ASSERT_TRUE(eng.exciteSynth(pb, { 64, 0, SynthExciteMode::Impulse, 1.0f }));

    for (int i = 0; i < 16; ++i) eng.renderBlock(128);
    eng.stopRecording();
    const auto out = eng.getRecordBuffer();
    float peak = 0.0f;
    for (float s : out) peak = std::max(peak, std::fabs(s));
    ASSERT_TRUE(peak > 0.02f);

    const auto costs = eng.synthShapeStats();
    ASSERT_TRUE(!costs.empty());
    bool foundCompiled = false;
    for (const auto& c : costs) {
        if (c.compiled && c.blocks > 0) foundCompiled = true;
    }
    ASSERT_TRUE(foundCompiled);
    eng.stopPlayback(pb);
    eng.shutdown();
}

TEST(pooled_voice_reset_snaps_delay_and_gain) {
    Engine eng;
    ASSERT_TRUE(eng.initHeadless());
    eng.setMasterGain(1.0f);
    eng.setSpatialSpeedOfSound(343.0f);
    eng.setListenerPosition(0.0f, 0.0f, 0.0f);
    auto g = SynthGraph::fromJson(kBellExciteGraph);
    ASSERT_TRUE(g->precompile());

    // Spawn a pooled persistent voice at a far distance (34.3 m = 100 ms delay),
    // and let it prime on the audio thread at gain 0.
    Engine::SynthPlayOptions po;
    po.persistent = true;
    po.spatial = true;
    po.gain = 0.0f;
    po.position[0] = 34.3f;
    po.trigger.seed = 7;
    po.trigger.jitter = false;
    const int pb = eng.playSynth(g, po);
    ASSERT_TRUE(pb > 0);
    eng.setPlaybackSpatialPropagationDelay(pb, true);
    for (int i = 0; i < 8; ++i) eng.renderBlock(128);

    // Now reassign the pooled voice to a near emitter (3.43 m = 10 ms delay),
    // reset spatial+synth state, snap gain to 1.0, and fire an impulse at sample `emitSample`.
    const uint64_t emitSample = static_cast<uint64_t>(std::llround(eng.currentTime() * eng.sampleRate())) + 64;
    eng.setPlaybackSpatialPosition(pb, 3.43f, 0.0f, 0.0f);
    eng.resetPlaybackSpatialState(pb, true);
    eng.setPlaybackGain(pb, 1.0f, 0.0f);
    ASSERT_TRUE(eng.exciteSynth(pb, { emitSample, 0, SynthExciteMode::Impulse, 1.0f }));

    eng.startMonitorTap(2.0);
    // Also verify user recording stays completely independent.
    ASSERT_FALSE(eng.isRecording());
    for (int i = 0; i < 64; ++i) eng.renderBlock(128);
    MonitorCapture cap;
    ASSERT_TRUE(eng.stopMonitorTap(cap));
    ASSERT_FALSE(eng.isRecording());
    ASSERT_TRUE(cap.numFrames() >= 64 * 128);

    // Find first sample where post-limiter stereo output exceeds 0.02.
    const int sr = cap.sampleRate;
    const int limDelay = eng.limiterLookaheadFrames();
    int firstHitFrame = -1;
    for (size_t i = 0; i < cap.numFrames(); ++i) {
        const float a = std::max(std::fabs(cap.stereo[i * 2]), std::fabs(cap.stereo[i * 2 + 1]));
        if (a > 0.02f) { firstHitFrame = static_cast<int>(i); break; }
    }
    ASSERT_TRUE(firstHitFrame >= 0);
    const double actualDelayMs =
        (static_cast<double>(cap.startSample + static_cast<uint64_t>(firstHitFrame)) -
         static_cast<double>(emitSample) - static_cast<double>(limDelay)) * 1000.0 / sr;
    // Must snap cleanly to ~10.0 ms (not 100 ms from the previous far emitter!).
    ASSERT_TRUE(actualDelayMs >= 8.5 && actualDelayMs <= 12.5);

    eng.stopPlayback(pb);
    eng.shutdown();
}

TEST(continuous_excite_unity_steady_state) {
    // Verify Continuous excitation settles at unity DC (0 dB), NOT 1/(1-decayMul) (+55 dB)!
    const char* kContGraph = R"({
        "nodes": {
            "sl": { "type": "excite", "channel": "slide", "attack": 0.015, "decay": 0.08 }
        },
        "output": "sl"
    })";
    auto g = SynthGraph::fromJson(kContGraph);
    ASSERT_TRUE(g != nullptr);
    SynthVoice v(g, 48000, SynthTrigger{1, false, {}}, /*persistent=*/true);
    ASSERT_TRUE(v.pushExcitation({ 0, 1, SynthExciteMode::Continuous, 0.5f }));

    std::vector<float> buf(256, 0.0f);
    float peak = 0.0f;
    float last = 0.0f;
    for (int b = 0; b < 60; ++b) {
        v.renderAt(buf.data(), 256, static_cast<uint64_t>(b) * 256, true);
        for (float s : buf) {
            peak = std::max(peak, std::fabs(s));
            last = s;
        }
    }
    // Must converge tightly to 0.50 (never > 0.55 or 277.0!).
    ASSERT_TRUE(peak <= 0.55f);
    ASSERT_TRUE(last >= 0.45f && last <= 0.52f);
}

int main() {
    return runAllTests();
}
