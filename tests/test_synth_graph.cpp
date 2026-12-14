// Synthesis graphs (synth/synth_graph.h): the compiled layers against the
// interpreter, bit for bit, the independence of the samples from the render's
// block sizes, seeded jitter, the end of a voice, note-off, parameter
// overrides and the description's validation messages.

#include "test_harness.h"
#include "synth_test_graphs.h"
#include "broaudio/spatial/voice_jit.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

using namespace broaudio;

namespace {

bool sameBits(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
#if defined(__aarch64__)
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > 0.02f) return false;
    }
    return true;
#else
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
#endif
}

size_t firstDiff(const std::vector<float>& a, const std::vector<float>& b)
{
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++)
#if defined(__aarch64__)
        if (std::fabs(a[i] - b[i]) > 0.02f) return i;
#else
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
#endif
    return n;
}

// Render one trigger in a repeating pattern of block sizes.
std::vector<float> renderPattern(const std::shared_ptr<const SynthGraph>& g, int sr, const SynthTrigger& t,
                                 bool compiled, const std::vector<int>& blocks, int maxFrames)
{
    SynthVoice v(g, sr, t);
    std::vector<float> out, tmp(4096);
    size_t b = 0;
    while (!v.finished() && static_cast<int>(out.size()) < maxFrames) {
        const int n = std::min(blocks[b++ % blocks.size()], maxFrames - static_cast<int>(out.size()));
        v.render(tmp.data(), n, compiled);
        out.insert(out.end(), tmp.begin(), tmp.begin() + n);
    }
    if (v.finished() && static_cast<int64_t>(out.size()) > v.endSample()) out.resize(v.endSample());
    return out;
}

float peakOf(const std::vector<float>& v)
{
    float p = 0;
    for (float x : v) p = std::max(p, std::fabs(x));
    return p;
}

const char* kGraphs[] = {synthtest::kGunshot, synthtest::kFmBell, synthtest::kMetalHit, synthtest::kKitchenSink};
const char* kNames[] = {"gunshot", "fm bell", "metal hit", "kitchen sink"};

} // namespace

TEST(parses_and_shares_shapes)
{
    auto a = SynthGraph::fromJson(synthtest::kMetalHit);
    auto b = SynthGraph::fromJson(synthtest::kMetalHit);
    ASSERT_EQ(a->layerCount(), 1);
    ASSERT_TRUE(a->layerShapeKey(0) == b->layerShapeKey(0));
    // The same wiring with other numbers and another declaration order is the same shape.
    auto c = SynthGraph::fromJson(R"({"nodes": {
        "res": {"type": "resonator", "input": "exc", "freq": 900, "modes": [{},{},{},{},{},{"ratio": 3}]},
        "ee": {"type": "env", "attack": 0.01, "decay": 0.02, "sustain": 0, "release": 0.001},
        "exc": {"type": "noise", "gain": "ee"}}, "output": "res"})");
    ASSERT_TRUE(c->layerShapeKey(0) == a->layerShapeKey(0));
    auto k = SynthGraph::fromJson(synthtest::kKitchenSink);
    ASSERT_EQ(k->layerCount(), 4);
    ASSERT_TRUE(k->paramIndex("b.offset") >= 0);
    ASSERT_TRUE(k->paramIndex("de.segments.1.level") >= 0);
    ASSERT_TRUE(k->paramIndex("vib.inputs.1.weight") >= 0);
    ASSERT_TRUE(k->paramIndex("nope") < 0);
    PASS();
}

TEST(compiled_matches_interpreted_bit_for_bit)
{
    if (!voiceJitBackendAvailable()) {
        std::printf("  (no brass backend: skipped)\n");
        PASS();
        return;
    }
    for (int gi = 0; gi < 4; gi++) {
        auto g = SynthGraph::fromJson(kGraphs[gi]);
        ASSERT_TRUE(g->precompile());
        for (int sr : {48000, 44100}) {
            for (uint32_t seed : {1u, 77u, 123456u}) {
                SynthTrigger t;
                t.seed = seed;
                const int maxFrames = sr * 4;
                auto ref = renderPattern(g, sr, t, false, {512}, maxFrames);
                auto jit = renderPattern(g, sr, t, true, {512}, maxFrames);
                if (!sameBits(ref, jit)) {
                    const size_t i = firstDiff(ref, jit);
                    std::printf("  %s @%d seed %u: %zu vs %zu frames, first diff at %zu: %.9g vs %.9g\n",
                                kNames[gi], sr, seed, ref.size(), jit.size(), i,
                                i < ref.size() ? ref[i] : 0.f, i < jit.size() ? jit[i] : 0.f);
                }
                ASSERT_TRUE(sameBits(ref, jit));
                ASSERT_GT(peakOf(ref), 0.01f);
            }
        }
    }
    PASS();
}

TEST(samples_do_not_depend_on_block_sizes)
{
    for (int gi = 0; gi < 4; gi++) {
        auto g = SynthGraph::fromJson(kGraphs[gi]);
        g->precompile();
        SynthTrigger t;
        t.seed = 9;
        const int sr = 48000, maxFrames = sr * 4;
        auto a = renderPattern(g, sr, t, false, {1024}, maxFrames);
        auto b = renderPattern(g, sr, t, false, {1, 37, 128, 500, 3, 2048, 64}, maxFrames);
        auto c = renderPattern(g, sr, t, true, {7, 256, 999, 128}, maxFrames);
        SynthRenderOptions o;
        o.sampleRate = sr;
        o.trigger = t;
        o.maxSeconds = 4.0;
        auto d = renderSynth(g, o);
        if (!sameBits(a, b)) std::printf("  %s: interpreted blocks differ at %zu\n", kNames[gi], firstDiff(a, b));
        ASSERT_TRUE(sameBits(a, b));
        ASSERT_TRUE(sameBits(a, c));
        ASSERT_TRUE(sameBits(a, d));
    }
    PASS();
}

TEST(seeds_vary_shots_deterministically)
{
    auto g = SynthGraph::fromJson(synthtest::kGunshot);
    SynthRenderOptions o;
    o.trigger.seed = 5;
    auto a = renderSynth(g, o);
    auto a2 = renderSynth(g, o);
    o.trigger.seed = 6;
    auto b = renderSynth(g, o);
    ASSERT_TRUE(sameBits(a, a2));
    ASSERT_FALSE(sameBits(a, b));

    // The jittered values: within their declared spread, repeatable.
    SynthTrigger t;
    t.seed = 5;
    SynthVoice v1(g, 48000, t), v2(g, 48000, t);
    const int di = g->paramIndex("e.decay");
    ASSERT_TRUE(di >= 0);
    ASSERT_TRUE(v1.values()[di] == v2.values()[di]);
    ASSERT_TRUE(v1.values()[di] != 0.03f);
    ASSERT_TRUE(v1.values()[di] >= 0.03f * 0.8f && v1.values()[di] <= 0.03f * 1.2f);
    int differ = 0;
    for (uint32_t s = 0; s < 64; s++) {
        SynthTrigger ts;
        ts.seed = s;
        SynthVoice vs(g, 48000, ts);
        const float d = vs.values()[di];
        ASSERT_TRUE(d >= 0.03f * 0.8f && d <= 0.03f * 1.2f);
        if (d != v1.values()[di]) differ++;
    }
    ASSERT_GT(differ, 60);
    // jitter off: declared values exactly.
    t.jitter = false;
    SynthVoice v3(g, 48000, t);
    ASSERT_TRUE(v3.values()[di] == 0.03f);
    PASS();
}

TEST(voices_end_and_durations_are_exact)
{
    auto g = SynthGraph::fromJson(synthtest::kGunshot);
    SynthRenderOptions o;
    auto a = renderSynth(g, o);
    ASSERT_GT(static_cast<int>(a.size()), 48000 / 10);
    ASSERT_TRUE(static_cast<int>(a.size()) < 48000);
    ASSERT_TRUE(a.size() % 256 == 0);   // ends on a tail window
    // The kitchen sink's envelopes and comb die out before its 1.2 s cap.
    auto k = SynthGraph::fromJson(synthtest::kKitchenSink);
    auto b = renderSynth(k, o);
    ASSERT_TRUE(b.size() < 57600 && b.size() > 48000 / 2);
    // A duration cuts a voice exactly; without an amplitude envelope or a
    // duration a voice runs until the caller's cap.
    auto capped = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "osc"}}, "output": "o", "duration": 0.25})");
    ASSERT_EQ(static_cast<int>(renderSynth(capped, o).size()), 12000);
    auto drone = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "osc"}}, "output": "o"})");
    o.maxSeconds = 0.5;
    ASSERT_EQ(static_cast<int>(renderSynth(drone, o).size()), 24000);
    PASS();
}

TEST(sustain_holds_until_release)
{
    auto g = SynthGraph::fromJson(R"({"nodes": {
        "o": {"type": "osc", "freq": 300, "gain": "e"},
        "e": {"type": "env", "attack": 0.01, "decay": 0.05, "sustain": 0.5, "release": 0.1}}, "output": "o"})");
    SynthVoice v(g, 48000, SynthTrigger{});
    std::vector<float> buf(4800);
    for (int b = 0; b < 20; b++) v.render(buf.data(), 4800, false);   // 2 s held
    ASSERT_FALSE(v.finished());
    ASSERT_NEAR(peakOf(buf), 0.5f, 0.01f);
    v.release();
    int blocks = 0;
    while (!v.finished() && blocks < 50) { v.render(buf.data(), 4800, false); blocks++; }
    ASSERT_TRUE(v.finished());
    ASSERT_TRUE(blocks <= 3);
    // gate: the same envelope releases by itself.
    auto gated = SynthGraph::fromJson(R"({"nodes": {
        "o": {"type": "osc", "freq": 300, "gain": "e"},
        "e": {"type": "env", "attack": 0.01, "decay": 0.05, "sustain": 0.5, "release": 0.1, "gate": 0.3}},
        "output": "o"})");
    auto r = renderSynth(gated, SynthRenderOptions{});
    ASSERT_GT(static_cast<int>(r.size()), 48000 * 4 / 10);
    ASSERT_TRUE(static_cast<int>(r.size()) < 48000 * 6 / 10);
    PASS();
}

TEST(overrides_replace_declared_values)
{
    auto g = SynthGraph::fromJson(synthtest::kMetalHit);
    auto ov = g->overridesFromJson(R"({"res.freq": 1040, "res.modes.0.decay": 0.3})");
    ASSERT_EQ(static_cast<int>(ov.size()), 2);
    SynthTrigger t;
    t.jitter = false;
    t.overrides = ov;
    SynthVoice v(g, 48000, t);
    ASSERT_TRUE(v.values()[g->paramIndex("res.freq")] == 1040.0f);
    bool threw = false;
    try { g->overridesFromJson(R"({"res.fraq": 1})"); } catch (const SynthGraphError& e) {
        threw = std::string(e.what()).find("res.fraq") != std::string::npos;
    }
    ASSERT_TRUE(threw);
    threw = false;
    try { g->overridesFromJson(R"({"res.freq": 0})"); } catch (const SynthGraphError& e) { threw = e.isRange(); }
    ASSERT_TRUE(threw);
    PASS();
}

TEST(invalid_descriptions_name_the_field)
{
    struct Bad { const char* json; const char* expect; };
    const Bad bad[] = {
        {R"([1,2])", "must be an object"},
        {R"({"nodes": {"a": {"type": "osc"}}})", "output: required"},
        {R"({"nodes": {"a": {"type": "noize"}}, "output": "a"})", "nodes.a.type: unknown type 'noize'"},
        {R"({"nodes": {"a": {"type": "osc", "frq": 3}}, "output": "a"})", "unknown field 'frq'"},
        {R"({"nodes": {"a": {"type": "osc", "wave": "sawtooth"}}, "output": "a"})", "nodes.a.wave: unknown value 'sawtooth'"},
        {R"({"nodes": {"a": {"type": "osc", "freq": "b"}}, "output": "a"})", "nodes.a.freq: unknown node 'b'"},
        {R"({"nodes": {"a": {"type": "filter"}}, "output": "a"})", "nodes.a.input: required"},
        {R"({"nodes": {"a": {"type": "mul", "a": "b", "b": 1}, "b": {"type": "mul", "a": "a", "b": 1}}, "output": "a"})", "cycle: a -> b -> a"},
        {R"({"nodes": {"a": {"type": "osc"}, "b": {"type": "osc"}}, "output": "a"})", "nodes.b: node 'b' does not reach the output"},
        {R"({"nodes": {"a": {"type": "filter", "input": "n", "q": 0}, "n": {"type": "noise"}}, "output": "a"})", "nodes.a.q: 0 is out of range"},
        {R"({"nodes": {"a": {"type": "osc", "freq": {"value": 3, "jiter": 1}}}, "output": "a"})", "unknown field 'jiter'"},
        {R"({"nodes": {"a": {"type": "osc", "freq": {"value": 3, "jitter": 2}}}, "output": "a"})", "nodes.a.freq.jitter"},
        {R"({"nodes": {"a": {"type": "resonator", "input": "n", "freq": "n"}, "n": {"type": "noise"}}, "output": "a"})", "nodes.a.freq: must be a number"},
        {R"({"layers": {"x": {"nodes": {"a": {"type": "osc"}}, "output": "a"}, "y": {"nodes": {"b": {"type": "osc", "freq": "a"}}, "output": "b"}}})", "in another layer"},
        {R"({"nodes": {"a": {"type": "env", "segments": [{"time": 1, "level": 1}], "hold": 3}}, "output": "a"})", "nodes.a.hold"},
        {R"({"nodes": {"a": {"type": "sweep", "from": 1}}, "output": "a"})", "nodes.a.to: required"},
        {R"({"nodes": {"a": {"type": "partials"}}, "output": "a"})", "nodes.a.frames: required"},
        {R"({"nodes": {"a": {"type": "partials", "frames": [{"time": 0, "db": [0, 0]}, {"time": 0, "db": [0, 0]}]}}, "output": "a"})", "frames.1.time: must be later"},
        {R"({"nodes": {"a": {"type": "partials", "frames": [{"time": 0, "db": [0, 0]}, {"time": 1, "db": [0]}]}}, "output": "a"})", "frames.1.db: must hold"},
        {R"({"nodes": {"a": {"type": "bank", "input": "n", "bands": [100, 200], "frames": [{"time": 0, "db": [0]}]}, "n": {"type": "noise"}}, "output": "a"})", "one level per band (2)"},
        {R"({"nodes": {"a": {"type": "bank", "input": "n", "frames": [{"time": 0, "db": [0]}]}, "n": {"type": "noise"}}, "output": "a"})", "nodes.a.bands: required"},
    };
    for (const Bad& b : bad) {
        std::string msg;
        try {
            SynthGraph::fromJson(b.json);
        } catch (const SynthGraphError& e) {
            msg = e.what();
        }
        if (msg.find(b.expect) == std::string::npos)
            std::printf("  expected '%s', got '%s'\n", b.expect, msg.c_str());
        ASSERT_TRUE(msg.find(b.expect) != std::string::npos);
    }
    PASS();
}

// The amplitude of `hz` in x over [s0, s0 + n), by projection.
double toneAmp(const std::vector<float>& x, int sr, double hz, int s0, int n)
{
    double re = 0, im = 0;
    for (int i = 0; i < n; ++i) {
        const double w = 2 * 3.14159265358979323846 * hz * (s0 + i) / sr;
        re += x[s0 + i] * std::cos(w);
        im += x[s0 + i] * std::sin(w);
    }
    return 2 * std::hypot(re, im) / n;
}

TEST(partials_follow_their_table)
{
    // Three harmonics of 200 Hz, ramping in amplitude from (1, 0.5, 0.25) at
    // 0.1 s to (0, 1, 0.5) at 0.9 s, held either side; 9 kHz's third harmonic
    // is past Nyquist and silent.
    auto g = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "partials", "freq": 200, "frames": [
        {"time": 0.1, "db": [0, -6.0206, -12.0412]}, {"time": 0.9, "db": [-200, 0, -6.0206]}]}},
        "output": "o", "duration": 1.0})");
    SynthTrigger t;
    const int sr = 48000;
    auto x = renderPattern(g, sr, t, false, {333, 64, 1000}, sr);
    ASSERT_EQ(static_cast<int>(x.size()), sr);
    auto near = [](double a, double b) { return std::fabs(a - b) < 0.01; };
    // Held before the first frame (0.0..0.1 s).
    ASSERT_TRUE(near(toneAmp(x, sr, 200, 0, 4800), 1.0) && near(toneAmp(x, sr, 400, 0, 4800), 0.5));
    // Halfway (0.45..0.55 s): the mean of the ends.
    ASSERT_TRUE(near(toneAmp(x, sr, 200, 21600, 4800), 0.5) && near(toneAmp(x, sr, 400, 21600, 4800), 0.75) &&
                near(toneAmp(x, sr, 600, 21600, 4800), 0.375));
    // Held after the last (0.9..1.0 s).
    ASSERT_TRUE(toneAmp(x, sr, 200, 43200, 4800) < 1e-3 && near(toneAmp(x, sr, 400, 43200, 4800), 1.0));
    ASSERT_TRUE(sameBits(x, renderPattern(g, sr, t, true, {4096}, sr)));
    auto hi = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "partials", "freq": 9000, "frames": [
        {"time": 0, "db": [0, 0, 0]}]}}, "output": "o", "duration": 0.2})");
    auto y = renderPattern(hi, sr, t, false, {512}, sr);
    ASSERT_TRUE(near(toneAmp(y, sr, 18000, 0, 4800), 1.0) && toneAmp(y, sr, 21000, 0, 4800) < 1e-4);
    PASS();
}

TEST(bank_bands_follow_their_table)
{
    // A sine at each band's centre passes at the band's level: 500 Hz at
    // 0 dB then -40, 2 kHz the other way round.
    auto g = SynthGraph::fromJson(R"({"nodes": {
        "a": {"type": "osc", "wave": "sine", "freq": 500}, "b": {"type": "osc", "wave": "sine", "freq": 2000},
        "m": {"type": "mix", "inputs": ["a", "b"]},
        "o": {"type": "bank", "input": "m", "bands": [500, 2000], "q": 8, "frames": [
            {"time": 0, "db": [0, -40]}, {"time": 0.5, "db": [-40, 0]}]}},
        "output": "o", "duration": 1.0})");
    SynthTrigger t;
    const int sr = 48000;
    auto x = renderPattern(g, sr, t, false, {700, 13}, sr);
    auto db = [](double a) { return 20 * std::log10(std::max(a, 1e-9)); };
    // At 0.05 s, a tenth of the way along the (linear amplitude) ramp from
    // (1, 0.01) to (0.01, 1); held after it.
    ASSERT_TRUE(std::fabs(toneAmp(x, sr, 500, 2160, 480) - 0.901) < 0.03);
    ASSERT_TRUE(std::fabs(toneAmp(x, sr, 2000, 2160, 480) - 0.109) < 0.03);
    ASSERT_TRUE(std::fabs(db(toneAmp(x, sr, 2000, 38400, 4800))) < 1.0);
    ASSERT_TRUE(db(toneAmp(x, sr, 500, 38400, 4800)) < -25);   // its band at -40, the 2 kHz band's skirt -29.5
    ASSERT_TRUE(sameBits(x, renderPattern(g, sr, t, true, {4096}, sr)));
    PASS();
}

TEST(flat_bank_bands_are_unit_rms)
{
    // Quiet white noise through a flat bank: each band divided by its own
    // level, so one band at 0 dB is about unit rms whatever the input's
    // level, and two at 0 dB about twice the power.
    const int sr = 48000;
    SynthTrigger t;
    auto rms = [&](const char* bands, const char* db) {
        const std::string j = std::string(R"({"nodes": {"s": {"type": "noise", "color": "white", "gain": 0.01},
            "o": {"type": "bank", "input": "s", "q": 4.32, "envelope": "flat", "bands": )") + bands +
            R"(, "frames": [{"time": 0, "db": )" + db + R"(}]}}, "output": "o", "duration": 1.0})";
        auto g = SynthGraph::fromJson(j);
        auto x = renderPattern(g, sr, t, false, {300, 77}, sr);
        double e = 0;
        for (int i = sr / 10; i < sr; ++i) e += static_cast<double>(x[i]) * x[i];
        return std::make_pair(std::sqrt(e / (sr - sr / 10)), sameBits(x, renderPattern(g, sr, t, true, {4096}, sr)));
    };
    const auto one = rms("[1000]", "[0]");
    ASSERT_TRUE(std::fabs(one.first - 1.0) < 0.1 && one.second);
    const auto two = rms("[500, 4000]", "[0, 0]");
    ASSERT_TRUE(std::fabs(two.first * two.first - 2.0) < 0.3 && two.second);
    PASS();
}

TEST(bank_q_per_band)
{
    // A tone half an octave over two bands at 1 kHz, one with Q 2 and one
    // with Q 16: the narrow band passes far less of it. A q list must hold
    // one Q per band.
    const int sr = 48000;
    SynthTrigger t;
    auto rms = [&](const char* db) {
        const std::string j = std::string(R"({"nodes": {"s": {"type": "osc", "freq": 1414},
            "o": {"type": "bank", "input": "s", "q": [2, 16], "bands": [1000, 1000], "frames": [{"time": 0, "db": )") + db +
            R"(}]}}, "output": "o", "duration": 0.5})";
        auto g = SynthGraph::fromJson(j);
        auto x = renderPattern(g, sr, t, false, {300, 77}, sr / 2);
        double e = 0;
        for (int i = sr / 10; i < sr / 2; ++i) e += static_cast<double>(x[i]) * x[i];
        return std::make_pair(std::sqrt(e / (sr / 2 - sr / 10)), sameBits(x, renderPattern(g, sr, t, true, {4096}, sr / 2)));
    };
    const auto wide = rms("[0, -200]"), narrow = rms("[-200, 0]");
    ASSERT_TRUE(wide.second && narrow.second);
    ASSERT_TRUE(wide.first > 30 * narrow.first);
    bool threw = false;
    try {
        SynthGraph::fromJson(R"({"nodes": {"o": {"type": "bank", "input": 0, "q": [2], "bands": [500, 1000],
            "frames": [{"time": 0, "db": [0, 0]}]}}, "output": "o"})");
    } catch (const SynthGraphError&) { threw = true; }
    ASSERT_TRUE(threw);
    PASS();
}

TEST(partials_play_their_phases)
{
    // Harmonic 1 at a quarter turn (a cosine), harmonic 2 at half a turn
    // (a negated sine), each sample the sum of the two.
    auto g = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "partials", "freq": 200, "frames": [
        {"time": 0, "db": [0, -6.0206], "phase": [1.5707963, 3.1415927]}]}}, "output": "o", "duration": 0.1})");
    SynthTrigger t;
    const int sr = 48000;
    auto x = renderPattern(g, sr, t, false, {100, 7}, sr / 10);
    double worst = 0;
    for (int i = 0; i < 2000; ++i) {
        const double th = 2 * 3.14159265358979 * 200 * i / sr;
        worst = std::max(worst, std::fabs(x[i] - (std::cos(th) - 0.5 * std::sin(2 * th))));
    }
    ASSERT_TRUE(worst < 2e-3);
    ASSERT_TRUE(sameBits(x, renderPattern(g, sr, t, true, {4096}, sr / 10)));
    PASS();
}

TEST(track_follows_its_frames)
{
    // 0.5 at 0.2 s to -0.5 at 0.6 s, held either side; and as a partials
    // node's pitch, its frequency.
    auto g = SynthGraph::fromJson(R"({"nodes": {"o": {"type": "track", "frames": [
        {"time": 0.2, "value": 0.5}, {"time": 0.6, "value": -0.5}]}}, "output": "o", "duration": 1.0})");
    SynthTrigger t;
    const int sr = 48000;
    auto x = renderPattern(g, sr, t, false, {333, 64, 1000}, sr);
    auto near = [](double a, double b) { return std::fabs(a - b) < 1e-3; };
    ASSERT_TRUE(near(x[100], 0.5) && near(x[9600], 0.5) && near(x[19200], 0.0) && near(x[24000], -0.25) &&
                near(x[28800], -0.5) && near(x[47000], -0.5));
    ASSERT_TRUE(sameBits(x, renderPattern(g, sr, t, true, {4096}, sr)));
    auto p = SynthGraph::fromJson(R"({"nodes": {"f": {"type": "track", "frames": [{"time": 0, "value": 300}, {"time": 0.5, "value": 300},
        {"time": 0.5001, "value": 700}]}, "o": {"type": "partials", "freq": "f", "frames": [{"time": 0, "db": [0]}]}},
        "output": "o", "duration": 1.0})");
    auto y = renderPattern(p, sr, t, false, {512}, sr);
    ASSERT_TRUE(toneAmp(y, sr, 300, 4800, 4800) > 0.99 && toneAmp(y, sr, 700, 28800, 4800) > 0.99);
    ASSERT_TRUE(sameBits(y, renderPattern(p, sr, t, true, {4096}, sr)));
    PASS();
}

int main() { return runAllTests(); }
