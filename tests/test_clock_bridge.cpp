// StreamResampler and ClockBridge: purity, exact lengths, drift, mixed periods,
// jitter, stalls, and no allocation once running. Time is simulated.

#include "test_harness.h"
#include "broaudio/clock_bridge.h"
#include "broaudio/dsp/stream_resampler.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <numbers>
#include <random>
#include <vector>

using namespace broaudio;

static std::atomic<long> g_allocations{0};
void* operator new(std::size_t n)
{
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static constexpr double kTau = 2.0 * std::numbers::pi;

// How far x is from a pure sine at hz: the rest's level against it, in dB.
static double impurityDb(const std::vector<float>& x, size_t from, size_t n, double hz, double rate)
{
    double ss = 0, cc = 0, sc = 0, xs = 0, xc = 0;
    for (size_t i = 0; i < n; ++i) {
        const double s = std::sin(kTau * hz * i / rate), c = std::cos(kTau * hz * i / rate), v = x[from + i];
        ss += s * s; cc += c * c; sc += s * c; xs += v * s; xc += v * c;
    }
    const double det = ss * cc - sc * sc;
    const double a = (xs * cc - xc * sc) / det, b = (xc * ss - xs * sc) / det;
    double rest = 0, total = 0;
    for (size_t i = 0; i < n; ++i) {
        const double fit = a * std::sin(kTau * hz * i / rate) + b * std::cos(kTau * hz * i / rate);
        rest += (x[from + i] - fit) * (x[from + i] - fit);
        total += fit * fit;
    }
    return 10.0 * std::log10(rest / total + 1e-30);
}

static std::vector<float> convert(const std::vector<float>& in, int from, int to, int chunk, double* rms = nullptr)
{
    auto r = StreamResampler::create(1, from, to);
    std::vector<float> out;
    float block[4096];
    auto drain = [&] {
        while (const int n = r->get(block, 4096)) out.insert(out.end(), block, block + n);
    };
    for (size_t i = 0; i < in.size(); i += chunk) {
        r->put(in.data() + i, static_cast<int>(std::min<size_t>(chunk, in.size() - i)));
        drain();
    }
    r->flush();
    drain();
    if (rms) {
        double s = 0;
        for (size_t i = out.size() / 4; i < out.size() * 3 / 4; ++i) s += double(out[i]) * out[i];
        *rms = std::sqrt(s / (out.size() / 2));
    }
    return out;
}

static std::vector<float> sine(double hz, int rate, int frames)
{
    std::vector<float> x(frames);
    for (int i = 0; i < frames; ++i) x[i] = 0.5f * static_cast<float>(std::sin(kTau * hz * i / rate));
    return x;
}

TEST(equal_rates_pass_through_exactly)
{
    auto in = sine(997.0, 48000, 20000);
    auto out = convert(in, 48000, 48000, 333);
    ASSERT_EQ(out.size(), in.size());
    for (size_t i = 0; i < in.size(); ++i) ASSERT_EQ(out[i], in[i]);
    PASS();
}

TEST(conversions_are_clean_and_exact_in_length)
{
    const int rates[][2] = {{44100, 48000}, {48000, 44100}, {48000, 16000}, {16000, 48000}, {96000, 48000}};
    for (auto& r : rates) {
        auto out = convert(sine(1000.0, r[0], r[0]), r[0], r[1], 441);
        const double db = impurityDb(out, r[1] / 4, r[1] / 2, 1000.0, r[1]);
        std::printf("  %d -> %d: %zu frames, impurity %.1f dB\n", r[0], r[1], out.size(), db);
        ASSERT_EQ(static_cast<int>(out.size()), r[1]);
        ASSERT_LT(db, -80.0);
        // In place, not delayed: compare against the sine itself.
        for (int i = r[1] / 4; i < r[1] / 2; ++i)
            ASSERT_NEAR(out[i], 0.5 * std::sin(kTau * 1000.0 * i / r[1]), 2e-4);
    }
    PASS();
}

TEST(what_the_lower_rate_cannot_hold_is_removed)
{
    double pass = 0, stop = 0;
    convert(sine(6400.0, 48000, 48000), 48000, 16000, 480, &pass);
    convert(sine(9000.0, 48000, 48000), 48000, 16000, 480, &stop);
    std::printf("  48k -> 16k: 6.4 kHz %.2f dB, 9 kHz %.1f dB\n", 20 * std::log10(pass / 0.35355),
                20 * std::log10(stop / 0.35355 + 1e-12));
    ASSERT_NEAR(20 * std::log10(pass / 0.35355), 0.0, 0.1);
    ASSERT_LT(20 * std::log10(stop / 0.35355 + 1e-12), -70.0);
    PASS();
}

// ---------------------------------------------------------------------------
// The bridge, between a producer and a consumer on clocks of their own.
// ---------------------------------------------------------------------------

struct Run {
    ClockBridgeConfig cfg;
    double seconds = 60.0;
    int pushFrames = 128, pullFrames = 128;
    double ppm = 0.0;                            // producer's clock against the consumer's
    std::function<double(double t)> late = {};   // when a push finished at t arrives: seconds after
};

struct Result {
    std::vector<float> out;                      // one channel
    ClockBridgeStats end;
    uint64_t underrunsAfterSettling = 0;
    double lowestLatency = 1e9, highestLatency = 0;  // after settling
    long allocations = 0;
};

static int64_t g_nowNs = 0;

static Result simulate(const Run& run, double settle = 10.0, double hz = 1000.0)
{
    Result res;
    ClockBridgeConfig cfg = run.cfg;
    cfg.nowNs = [] { return g_nowNs; };
    ClockBridge bridge(cfg);
    const int ch = run.cfg.channels;
    const double inRate = run.cfg.inputRate * (1.0 + run.ppm * 1e-6);
    const double outRate = run.cfg.outputRate;
    std::vector<float> in(run.pushFrames * ch), out(run.pullFrames * ch);
    res.out.reserve(static_cast<size_t>(run.seconds * outRate) + run.pullFrames);
    uint64_t pushed = 0, pulled = 0, settledUnderruns = 0;
    double lastArrival = 0.0;
    bool settled = false;
    const long before = g_allocations.load();
    auto arrival = [&] {
        const double done = (pushed + run.pushFrames) / inRate;
        return std::max(lastArrival, done + (run.late ? run.late(done) : 0.0));
    };
    double nextPush = arrival();
    while (pulled / outRate < run.seconds) {
        const double nextPull = pulled / outRate + 0.00037;
        if (nextPush <= nextPull) {
            for (int i = 0; i < run.pushFrames; ++i)
                for (int c = 0; c < ch; ++c)
                    in[i * ch + c] = 0.5f * static_cast<float>(std::sin(kTau * hz * ((pushed + i) / inRate)));
            g_nowNs = static_cast<int64_t>((nextPush + 1.0) * 1e9);
            bridge.push(in.data(), run.pushFrames, static_cast<int64_t>((pushed / inRate + 1.0) * 1e9));
            pushed += run.pushFrames;
            lastArrival = nextPush;
            nextPush = arrival();
            continue;
        }
        g_nowNs = static_cast<int64_t>((nextPull + 1.0) * 1e9);
        bridge.pull(out.data(), run.pullFrames, static_cast<int64_t>((nextPull + 1.0) * 1e9));
        for (int i = 0; i < run.pullFrames; ++i) res.out.push_back(out[i * ch]);
        pulled += run.pullFrames;
        if (nextPull > settle) {
            const auto s = bridge.stats();
            if (!settled) { settled = true; settledUnderruns = s.underruns; }
            res.lowestLatency = std::min(res.lowestLatency, s.latencySeconds);
            res.highestLatency = std::max(res.highestLatency, s.latencySeconds);
        }
    }
    res.allocations = g_allocations.load() - before;
    res.end = bridge.stats();
    res.underrunsAfterSettling = res.end.underruns - settledUnderruns;
    return res;
}

static void tell(const char* what, const Result& r)
{
    std::printf("  %-28s latency %.2f..%.2f ms, margin %.2f (cushion %.2f), drift %.0f ppm, underruns %llu (%llu late), skipped %llu\n",
                what, r.lowestLatency * 1e3, r.highestLatency * 1e3, r.end.marginSeconds * 1e3,
                r.end.cushionSeconds * 1e3, r.end.driftPpm, (unsigned long long)r.end.underruns,
                (unsigned long long)r.underrunsAfterSettling, (unsigned long long)r.end.skippedFrames);
}

TEST(drifting_clocks_hold_a_steady_short_delay)
{
    for (double ppm : {0.0, 50.0, -50.0, 300.0, -300.0}) {
        Run run;
        run.ppm = ppm;
        run.cfg.sharedClock = ppm == 0.0;
        run.seconds = 150.0;      // long enough for the blocks to cross at 50 ppm
        const Result r = simulate(run, 20.0);
        char what[32];
        std::snprintf(what, sizeof what, "128/128 at %+.0f ppm", ppm);
        tell(what, r);
        ASSERT_EQ(r.underrunsAfterSettling, 0ull);
        ASSERT_LT(r.highestLatency, ppm == 0.0 ? 0.0055 : 0.0085);
        ASSERT_NEAR(r.end.driftPpm, ppm, 25.0);
        // The tone comes out on the consumer's clock, clean.
        const double db = impurityDb(r.out, 40 * 48000, 1200, 1000.0, 48000);
        ASSERT_LT(db, -70.0);
        ASSERT_EQ(r.allocations, 0l);
    }
    PASS();
}

TEST(any_pair_of_periods)
{
    const int pairs[][2] = {{480, 128}, {128, 480}, {480, 512}, {441, 144}, {1024, 64}};
    for (auto& p : pairs) {
        Run run;
        run.pushFrames = p[0];
        run.pullFrames = p[1];
        run.ppm = 80.0;
        const Result r = simulate(run, 20.0);
        char what[32];
        std::snprintf(what, sizeof what, "%d into %d", p[0], p[1]);
        tell(what, r);
        ASSERT_EQ(r.underrunsAfterSettling, 0ull);
        // The two periods, the cushion and a little: nothing piles up.
        ASSERT_LT(r.highestLatency, (p[0] + p[1]) / 48000.0 + 0.0055);
    }
    PASS();
}

TEST(rates_convert_across_the_bridge)
{
    Run run;
    run.cfg.inputRate = 44100;
    run.cfg.channels = 2;
    run.ppm = -120.0;
    const Result r = simulate(run, 20.0);
    tell("44.1k into 48k", r);
    ASSERT_EQ(r.underrunsAfterSettling, 0ull);
    ASSERT_LT(impurityDb(r.out, 40 * 48000, 1200, 1000.0, 48000), -70.0);
    ASSERT_LT(r.highestLatency, 0.0085);
    PASS();
}

TEST(a_jittery_network_finds_its_own_depth)
{
    Run run;
    run.cfg.windowSeconds = 3.0;
    run.cfg.cushionSeconds = 0.002;
    run.cfg.maxDelaySeconds = 0.2;
    run.pushFrames = 240;
    run.ppm = 60.0;
    run.seconds = 120.0;
    auto rng = std::make_shared<std::mt19937>(7);
    run.late = [rng](double) {
        return 0.001 + std::uniform_real_distribution<double>(0.0, 0.008)(*rng);
    };
    const Result r = simulate(run, 40.0);
    tell("5 ms packets, 8 ms jitter", r);
    ASSERT_TRUE(r.underrunsAfterSettling <= 1);
    ASSERT_LT(r.highestLatency, 0.030);
    PASS();
}

TEST(a_stall_recovers_to_the_short_delay)
{
    Run run;
    run.cfg.maxDelaySeconds = 0.1;
    run.seconds = 40.0;
    // Everything from second 15 arrives together at 15.4.
    run.late = [](double t) { return t > 15.0 && t < 15.4 ? 15.4 - t : 0.0; };
    const Result r = simulate(run, 20.0);
    tell("400 ms stall", r);
    ASSERT_EQ(r.end.underruns, 1ull);
    // (7.2 ms is where it settles; five seconds on it is still easing back.)
    ASSERT_LT(r.highestLatency, 0.009);
    PASS();
}

TEST(nothing_clicks)
{
    // Across start, an underrun and a skip, no step is far beyond the sine's own.
    Run run;
    run.seconds = 20.0;
    run.late = [](double t) { return t > 5.0 && t < 5.2 ? 5.2 - t : 0.0; };
    const Result r = simulate(run, 10.0, 200.0);
    float worst = 0.0f;
    for (size_t i = 1; i < r.out.size(); ++i) worst = std::max(worst, std::fabs(r.out[i] - r.out[i - 1]));
    std::printf("  largest step %.4f (the sine's own %.4f)\n", worst, 0.5 * kTau * 200.0 / 48000.0);
    ASSERT_LT(worst, 0.035f);
    PASS();
}

int main() { return runAllTests(); }
