// ear::transcribe (include/broaudio/ear/ear.h) against synthetic events with
// known answers: a click into a fast-decaying 3 kHz sine has a sub-ms rise
// and its energy high in the attack; a 5 ms swell of 100 Hz-lowpassed noise
// has a slow rise and no click; repeated hits are separate events, a ring
// is one; octave decays match sines of known decay at the band centres.

#include "test_harness.h"

#include <broaudio/ear/ear.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>

using namespace broaudio::ear;

namespace {

constexpr int kRate = 48000;
constexpr double kPi = std::numbers::pi;

Clip silence(double seconds) {
    Clip c;
    c.sampleRate = kRate;
    c.samples.assign(static_cast<size_t>(seconds * kRate), 0.0f);
    return c;
}

// A raised-cosine pulse `width` seconds long starting at `t0`.
void addClick(Clip& c, double t0, double width, double amp) {
    const size_t a = static_cast<size_t>(t0 * kRate);
    const size_t len = static_cast<size_t>(width * kRate);
    for (size_t i = 0; i <= len && a + i < c.samples.size(); ++i) {
        c.samples[a + i] += static_cast<float>(amp * (0.5 - 0.5 * std::cos(2.0 * kPi * i / len)));
    }
}

// A decaying sine from `t0` (zero phase), its first `fade` seconds raised-cosine faded in.
void addRing(Clip& c, double t0, double freq, double amp, double tau, double fade = 0.0) {
    const size_t a = static_cast<size_t>(t0 * kRate);
    for (size_t i = 0; a + i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate;
        double g = amp * std::exp(-t / tau);
        if (t < fade) g *= 0.5 - 0.5 * std::cos(kPi * t / fade);
        c.samples[a + i] += static_cast<float>(g * std::sin(2.0 * kPi * freq * t));
    }
}

// The defect: a `width`-second Hann swell of 100 Hz-lowpassed noise at t0, peak `amp`.
void addSwell(Clip& c, double t0, double width, double amp) {
    // White noise through four 2nd-order Butterworth low-passes at 100 Hz,
    // run for 0.5 s first so the filter has settled.
    const size_t len = static_cast<size_t>(width * kRate);
    const size_t warm = kRate / 2;
    std::vector<double> x(warm + len);
    uint32_t state = 0x2468ace1u;
    for (double& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (state >> 8) / 8388608.0 - 1.0;
    }
    const double K = std::tan(kPi * 100.0 / kRate), Q = std::sqrt(0.5);
    const double norm = 1.0 / (1.0 + K / Q + K * K);
    const double b0 = K * K * norm, b1 = 2.0 * b0, b2 = b0;
    const double a1 = 2.0 * (K * K - 1.0) * norm, a2 = (1.0 - K / Q + K * K) * norm;
    for (int pass = 0; pass < 4; ++pass) {
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (double& v : x) {
            const double y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = v; y2 = y1; y1 = y;
            v = y;
        }
    }
    std::vector<double> s(len);
    double peak = 0.0;
    for (size_t i = 0; i < len; ++i) {
        s[i] = x[warm + i] * (0.5 - 0.5 * std::cos(2.0 * kPi * i / len));
        peak = std::max(peak, std::fabs(s[i]));
    }
    const size_t a = static_cast<size_t>(t0 * kRate);
    for (size_t i = 0; i < len && a + i < c.samples.size(); ++i) {
        c.samples[a + i] += static_cast<float>(amp * s[i] / peak);
    }
}

double clipEnergy(const Clip& c) {
    double e = 0.0;
    for (float v : c.samples) e += static_cast<double>(v) * v;
    return e;
}

} // namespace

TEST(click_into_sine_reads_sharp_and_bright) {
    // tau = 6 ms: t60 = 6.91 * tau = 41.4 ms, and ~80% of its energy falls
    // inside the 5.5 ms attack window.
    Clip c = silence(0.5);
    addClick(c, 0.1, 0.0003, 0.5);
    addRing(c, 0.1, 3000.0, 0.5, 0.006, 0.0003);
    const Transcript tr = transcribe(c);
    std::printf("  click into sine:\n%s\n", tr.text.c_str());
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    const Event& e = tr.events[0];
    ASSERT_NEAR(e.onsetTime, 0.1, 0.001);
    ASSERT_LT(e.riseTime, 0.001);
    ASSERT_GT(e.attackHighDb, -3.0);
    ASSERT_GT(e.attackCentroidHz, 2000.0);
    ASSERT_EQ(e.bands.size(), static_cast<size_t>(kTranscriptBands));
    ASSERT_NEAR(e.bands[6].centerHz, 4000.0, 1e-9);
    ASSERT_TRUE(!std::isnan(e.bands[6].t60));
    ASSERT_NEAR(e.bands[6].t60, 6.9078 * 0.006, 0.15 * 6.9078 * 0.006);
    ASSERT_TRUE(!e.text.empty());
}

TEST(noise_swell_reads_slow_and_dull) {
    Clip c = silence(0.4);
    addSwell(c, 0.1, 0.005, 0.5);
    const Transcript tr = transcribe(c);
    std::printf("  noise swell:\n%s\n", tr.text.c_str());
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    const Event& e = tr.events[0];
    ASSERT_GT(e.riseTime, 0.0015 - 1e-9);
    ASSERT_LT(e.attackHighDb, -30.0);
    // Near 0 dB: the 5 ms Hann window itself spreads some energy past 200 Hz.
    ASSERT_GT(e.lowShareDb, -3.0);
    ASSERT_LT(e.attackCentroidHz, 400.0);
}

TEST(a_click_45_db_under_a_swell_reads_45_db_down) {
    // The attack spectrum's leakage floor must sit well under the click: a
    // swell alone reads far below -45 dB, the swell plus a 1 ms 5 kHz burst
    // carrying 45 dB less energy reads about -45 dB.
    Clip swell = silence(0.4);
    addSwell(swell, 0.1, 0.005, 0.5);
    const double target = clipEnergy(swell) * std::pow(10.0, -45.0 / 10.0);
    Clip burst = silence(0.4);
    const size_t a = static_cast<size_t>(0.1005 * kRate), len = kRate / 1000;
    for (size_t i = 0; i < len; ++i) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * i / len);
        burst.samples[a + i] = static_cast<float>(w * std::sin(2.0 * kPi * 5000.0 * i / kRate));
    }
    const double g = std::sqrt(target / clipEnergy(burst));
    Clip both = swell;
    for (size_t i = 0; i < both.samples.size(); ++i) both.samples[i] += static_cast<float>(g * burst.samples[i]);

    const Transcript alone = transcribe(swell);
    const Transcript with = transcribe(both);
    ASSERT_EQ(alone.events.size(), static_cast<size_t>(1));
    ASSERT_EQ(with.events.size(), static_cast<size_t>(1));
    ASSERT_LT(alone.events[0].attackHighDb, -55.0);
    ASSERT_NEAR(with.events[0].attackHighDb, -45.0, 3.0);
}

TEST(three_clicks_are_three_events) {
    Clip c = silence(0.7);
    for (double t : {0.05, 0.25, 0.45}) addClick(c, t, 0.0003, 0.8);
    const Transcript tr = transcribe(c);
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(3));
    ASSERT_NEAR(tr.events[0].onsetTime, 0.05, 0.001);
    ASSERT_NEAR(tr.events[1].onsetTime, 0.25, 0.001);
    ASSERT_NEAR(tr.events[2].onsetTime, 0.45, 0.001);
    for (const Event& e : tr.events) ASSERT_LT(e.riseTime, 0.001);
}

TEST(hits_into_a_ring_are_separate_events) {
    // Each hit lands while the previous one still rings (3 kHz, tau 50 ms:
    // ~-35 dB after 0.2 s).
    Clip c = silence(0.8);
    for (double t : {0.05, 0.25, 0.45}) {
        addClick(c, t, 0.0003, 0.4);
        addRing(c, t, 3000.0, 0.4, 0.05, 0.0003);
    }
    const Transcript tr = transcribe(c);
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(3));
    ASSERT_NEAR(tr.events[1].onsetTime, 0.25, 0.001);
    ASSERT_NEAR(tr.events[2].onsetTime, 0.45, 0.001);
}

TEST(a_low_ring_is_one_event) {
    Clip c = silence(1.5);
    addRing(c, 0.0, 100.0, 0.8, 0.3);
    const Transcript tr = transcribe(c);
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    ASSERT_NEAR(tr.events[0].onsetTime, 0.0, 0.002);
    ASSERT_GT(tr.events[0].lowShareDb, -1.0);
}

TEST(a_slow_fade_in_is_found_with_a_long_rise) {
    Clip c = silence(1.0);
    for (size_t i = 0; i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate;
        if (t < 0.1) continue;
        const double g = std::min(1.0, (t - 0.1) / 0.2);
        c.samples[i] = static_cast<float>(0.5 * g * std::sin(2.0 * kPi * 1000.0 * t));
    }
    const Transcript tr = transcribe(c);
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    // 10% -> 90% of a 200 ms linear ramp: 160 ms.
    ASSERT_NEAR(tr.events[0].riseTime, 0.16, 0.01);
    ASSERT_NEAR(tr.events[0].onsetTime, 0.12, 0.002);
}

TEST(silence_has_no_events) {
    const Transcript tr = transcribe(silence(1.0));
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(0));
    ASSERT_TRUE(tr.text.find("0 events") != std::string::npos);
    const Transcript empty = transcribe(Clip{});
    ASSERT_EQ(empty.events.size(), static_cast<size_t>(0));
}

TEST(band_decays_match_sines_at_band_centres) {
    // Sines at alternate band centres, each with its own T60.
    const double freqs[] = {125.0, 500.0, 2000.0, 8000.0};
    const double t60s[] = {1.2, 0.5, 0.8, 0.3};
    const int bandIndex[] = {1, 3, 5, 7};
    Clip c = silence(2.5);
    for (int i = 0; i < 4; ++i) addRing(c, 0.0, freqs[i], 0.2, t60s[i] / 6.9078);
    const Transcript tr = transcribe(c);
    std::printf("  band decays:\n%s\n", tr.text.c_str());
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    const Event& e = tr.events[0];
    for (int i = 0; i < 4; ++i) {
        const BandDecay& b = e.bands[bandIndex[i]];
        ASSERT_TRUE(!std::isnan(b.t60));
        ASSERT_NEAR(b.t60, t60s[i], 0.15 * t60s[i]);
        ASSERT_GT(b.levelDb, -10.0);
    }
    double sum = 0.0;
    for (const BandDecay& b : e.bands) sum += std::pow(10.0, b.levelDb / 10.0);
    ASSERT_NEAR(sum, 1.0, 1e-3);
}

TEST(bands_above_nyquist_are_empty) {
    Clip c;
    c.sampleRate = 16000;
    c.samples.assign(16000, 0.0f);
    for (size_t i = 0; i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / c.sampleRate;
        c.samples[i] = static_cast<float>(0.5 * std::exp(-t / 0.1) * std::sin(2.0 * kPi * 1000.0 * t));
    }
    const Transcript tr = transcribe(c);
    ASSERT_EQ(tr.events.size(), static_cast<size_t>(1));
    const Event& e = tr.events[0];
    ASSERT_EQ(e.bands[8].levelDb, -120.0);
    ASSERT_TRUE(std::isnan(e.bands[8].t60));
    ASSERT_TRUE(e.text.find(" 16k:") == std::string::npos);
    ASSERT_TRUE(e.text.find(" 8k:") != std::string::npos);  // its lower edge (5.7 kHz) is under Nyquist
}

TEST(transcribe_is_deterministic) {
    Clip c = silence(0.5);
    addClick(c, 0.1, 0.0003, 0.5);
    addRing(c, 0.1, 3000.0, 0.5, 0.05, 0.0003);
    ASSERT_EQ(transcribe(c).text, transcribe(c).text);
}

int main() { return runAllTests(); }
