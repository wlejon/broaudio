// Differentiable SynthGraph rendering: the gradients of the compiled MIR VJP against the
// central differences a layer without a compiled VJP gets (`finiteDifference`), over a
// two-layer graph whose parameters include envelope segment times, levels, feeds and
// layer gains; and both against central differences taken here.

#include "test_harness.h"
#include "broaudio/synth/synth_diff.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace broaudio;

namespace {

const char* kTwoLayers = R"({"layers": {
  "body": {"gain": 0.7, "nodes": {
      "s": {"type": "osc", "wave": "saw", "freq": 220, "gain": "e"},
      "e": {"type": "env", "attack": 0.004, "decay": 0.03, "sustain": 0.2, "release": 0.03, "gate": 0.05},
      "f": {"type": "filter", "mode": "lowpass", "input": "s", "cutoff": 950, "q": 1.2}
    }, "output": "f"},
  "harm": {"gain": 0.4, "nodes": {
      "o": {"type": "osc", "wave": "sine", "freq": 660, "gain": "h"},
      "h": {"type": "env", "attack": 0.002, "decay": 0.02, "sustain": 0.5, "release": 0.02, "gate": 0.04}
    }, "output": "o"}
  }, "duration": 0.1})";

const char* kChecked[] = {"e.attack", "e.decay", "e.sustain", "s.freq", "f.cutoff", "body.gain",
                          "h.decay", "h.sustain", "o.freq", "harm.gain"};

// Segment lengths are whole samples, so the render is a step function of an envelope time:
// central differences of it depend on the step, and agree with each other only in sign and
// scale. (Before the fallback listed segment times, it gave them no gradient at all.)
bool isTime(const std::string& n) { return n == "e.attack" || n == "e.decay" || n == "h.decay"; }

SynthDiffOptions baseOptions() {
    SynthDiffOptions o;
    o.sampleRate = 16000;
    o.numSamples = 1600;
    o.trigger.jitter = false;
    return o;
}

std::vector<float> weights(int n) {
    std::vector<float> w(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) w[static_cast<size_t>(i)] = 0.3f * std::sin(2.0f * 3.14159265f * 240.0f * static_cast<float>(i) / 16000.0f);
    return w;
}

double dotAt(const std::shared_ptr<const SynthGraph>& g, int param, float value) {
    SynthDiffOptions o = baseOptions();
    const auto& ps = g->params();
    for (size_t k = 0; k < ps.size(); ++k) {
        o.trigger.overrides.emplace_back(static_cast<int>(k), static_cast<int>(k) == param ? value : ps[k].value);
    }
    std::vector<float> audio;
    renderSynthForwardForDiff(g, o, audio);
    const std::vector<float> w = weights(o.numSamples);
    double d = 0.0;
    for (size_t i = 0; i < std::min(audio.size(), w.size()); ++i) d += static_cast<double>(audio[i]) * w[i];
    return d;
}

}  // namespace

TEST(vjp_and_finite_difference_agree) {
    const auto g = SynthGraph::fromJson(kTwoLayers);
    const SynthDiffOptions o = baseOptions();
    const std::vector<float> w = weights(o.numSamples);

    const SynthDiffResult vjp = renderSynthDiff(g, o, w.data(), w.size());
    SynthDiffOptions fdOpt = o;
    fdOpt.finiteDifference = true;
    const SynthDiffResult fd = renderSynthDiff(g, fdOpt, w.data(), w.size());
    ASSERT_TRUE(vjp.ok);
    ASSERT_TRUE(fd.ok);
    ASSERT_FALSE(fd.usedMirVjp);
    // The forward audio does not depend on how it is differentiated.
    ASSERT_EQ(vjp.audio.size(), fd.audio.size());
    for (size_t i = 0; i < vjp.audio.size(); ++i) ASSERT_TRUE(vjp.audio[i] == fd.audio[i]);

    double maxMag = 0.0;
    for (const char* name : kChecked) {
        const int p = g->paramIndex(name);
        ASSERT_TRUE(p >= 0);
        maxMag = std::max({maxMag, std::abs(static_cast<double>(fd.paramGrads[static_cast<size_t>(p)]))});
    }
    ASSERT_GT(maxMag, 1e-6);
    for (const char* name : kChecked) {
        const int p = g->paramIndex(name);
        const double gf = fd.paramGrads[static_cast<size_t>(p)];
        // Central differences taken here, with a step of its own.
        const float v0 = g->params()[static_cast<size_t>(p)].value;
        const float eps = std::max(2e-4f, std::abs(v0) * 2e-3f);
        const double ref = (dotAt(g, p, v0 + eps) - dotAt(g, p, v0 - eps)) / (2.0 * static_cast<double>(eps));
        const double gv = vjp.paramGrads[static_cast<size_t>(p)];
        std::printf("  %-10s finiteDifference %12.6g  here %12.6g  vjp %12.6g\n", name, gf, ref, gv);
        if (isTime(name)) {
            ASSERT_TRUE(std::abs(gf) > 0.0 && (gf > 0.0) == (ref > 0.0));
            ASSERT_TRUE(std::abs(gf) > 0.5 * std::abs(ref) && std::abs(gf) < 2.0 * std::abs(ref));
            if (vjp.usedMirVjp) ASSERT_TRUE((gv > 0.0) == (gf > 0.0));
            continue;
        }
        const double denom = std::max(std::abs(gf), std::abs(ref));
        ASSERT_TRUE(std::abs(gf - ref) / denom <= 3e-2);
        if (vjp.usedMirVjp) ASSERT_TRUE(std::abs(gv - gf) / std::max(std::abs(gv), std::abs(gf)) <= 3e-2);
    }
    std::printf("  usedMirVjp=%d, max |grad| %.4g\n", vjp.usedMirVjp ? 1 : 0, maxMag);
    PASS();
}

int main() { return runAllTests(); }
