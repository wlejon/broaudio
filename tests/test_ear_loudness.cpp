// loudness() and sharpness (include/broaudio/ear/hearing.h) against the
// published references: ISO 532-1:2017 Annex B results for its test signals
// that can be built exactly (third-octave levels, pure tones, tone pulses),
// the closed facts of the sone scale at 1 kHz, and DIN 45692's reference
// sound for 1 acum. Tolerance is the one the Annex B sheets apply: 5% of
// the reference or 0.1 sone, whichever is larger.

#include "test_harness.h"

#include <broaudio/ear/hearing.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <vector>

using namespace broaudio::ear;

namespace {

constexpr int kRate = 48000;
constexpr double kPi = std::numbers::pi;

// Sound pressure amplitude (Pa) of a sine at `db` SPL.
double sineAmp(double db) { return 2e-5 * std::pow(10.0, db / 20.0) * std::sqrt(2.0); }

// A tone in pascals: `lead` s of silence, `on` s of sine at `db` SPL, then
// `tail` s of silence.
Clip tone(double hz, double db, double on, double lead = 0.0, double tail = 0.0) {
    Clip c;
    c.sampleRate = kRate;
    const size_t a = static_cast<size_t>(lead * kRate), n = static_cast<size_t>(on * kRate);
    c.samples.assign(a + n + static_cast<size_t>(tail * kRate), 0.0f);
    const double amp = sineAmp(db);
    for (size_t i = 0; i < n; ++i) c.samples[a + i] = static_cast<float>(amp * std::sin(2 * kPi * hz * i / kRate));
    return c;
}

bool withinTolerance(double value, double ref) {
    const double tol = std::max(0.05 * ref, 0.1);
    return std::fabs(value - ref) <= tol;
}

LoudnessOptions skip(double sec) {
    LoudnessOptions o;
    o.timeSkip = sec;
    o.events = false;
    return o;
}

} // namespace

// ISO 532-1 Annex B.2, test signal 1: stationary loudness from 28 given
// third-octave levels (a broadband spectrum, 25 Hz .. 12.5 kHz).
// Reference N = 83.2957 sone (free field).
TEST(annex_b2_third_octave_levels) {
    const std::array<double, kThirdOctaveBands> levels = {-60, -60, 78, 79, 89, 72, 80, 89, 75, 87,
                                                          85,  79,  86, 80, 71, 70, 72, 71, 72, 74,
                                                          69,  65,  67, 77, 68, 58, 45, 30};
    const LoudnessReport r = loudnessFromThirdOctaveLevels(levels);
    std::printf("  B.2 test signal 1: N %.4f sone (reference 83.2957), LN %.2f phon\n", r.n, r.ln);
    ASSERT_TRUE(withinTolerance(r.n, 83.2957));
    ASSERT_NEAR(r.ln, soneToPhon(r.n), 1e-12);
    ASSERT_EQ(static_cast<int>(r.specific.size()), kBarkBins);
    // The Bark integral of N'(z) is N, up to the 0.1 Bark sampling of the slopes.
    double sum = 0;
    for (float v : r.specific) sum += v * kBarkStep;
    ASSERT_TRUE(std::fabs(sum - r.n) < 0.01 * r.n);
    PASS();
}

// ISO 532-1 Annex B.3, test signals 2-4: pure tones, stationary method
// (time skip 0.2 s as the Annex A.4 program is run on them). References:
// 250 Hz 80 dB 14.6545 sone, 1 kHz 60 dB 4.0192 sone, 4 kHz 40 dB 1.5494 sone.
TEST(annex_b3_pure_tones) {
    struct Case {
        double hz, db, ref;
    };
    for (const Case& c : {Case{250, 80, 14.6545}, Case{1000, 60, 4.0192}, Case{4000, 40, 1.5494}}) {
        const LoudnessReport r = loudness(tone(c.hz, c.db, 2.0), skip(0.2));
        std::printf("  B.3 %g Hz %g dB: N %.4f sone (reference %.4f), LN %.2f phon\n", c.hz, c.db, r.n, c.ref, r.ln);
        ASSERT_TRUE(withinTolerance(r.n, c.ref));
    }
    PASS();
}

// The sone scale's definition: a 1 kHz tone at 40 dB SPL (40 phon) is
// 1 sone, and above that loudness doubles every 10 phon.
TEST(one_sone_and_doubling) {
    const LoudnessReport r40 = loudness(tone(1000, 40, 2.0), skip(0.2));
    std::printf("  1 kHz 40 dB: N %.4f sone, LN %.2f phon\n", r40.n, r40.ln);
    ASSERT_TRUE(withinTolerance(r40.n, 1.0));
    ASSERT_NEAR(r40.ln, 40.0, 0.5);
    double prev = r40.n;
    for (double db = 50; db <= 80; db += 10) {
        const LoudnessReport r = loudness(tone(1000, db, 2.0), skip(0.2));
        const double expect = std::pow(2.0, (db - 40) / 10);
        std::printf("  1 kHz %g dB: N %.4f sone (sone scale %g), ratio to -10 dB %.3f, LN %.2f phon\n", db, r.n,
                    expect, r.n / prev, r.ln);
        ASSERT_TRUE(withinTolerance(r.n, expect));
        ASSERT_NEAR(r.ln, db, 1.0);
        prev = r.n;
    }
    PASS();
}

// ISO 532-1 Annex B.4, test signals 10-12: 1 kHz tone pulses at 70 dB,
// 10, 50 and 500 ms long, in 1 s files, time-varying method. Nmax
// references 4.2998, 5.9746 and 8.0772 sone: a short sound is heard as less
// loud. The pulses are rebuilt as the Annex files are made (read off their
// samples): the plateau starts at 15 ms, the duration is between the -3 dB
// points, and each edge is a Gaussian (-3 dB 1 ms from the plateau,
// sigma = 1 / sqrt(ln 2) ms) cut at 5 ms.
Clip annexPulse(double dur) {
    Clip c;
    c.sampleRate = kRate;
    c.samples.assign(kRate, 0.0f);
    const double amp = sineAmp(70);
    const double s2 = 2.0 / std::log(2.0) * 1e-6;  // 2 sigma^2, s^2
    const double p0 = 0.015, p1 = 0.015 + dur - 0.002;
    for (size_t i = 0; i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate;
        const double d = t < p0 ? p0 - t : (t > p1 ? t - p1 : 0.0);
        if (d > 0.005) continue;
        c.samples[i] = static_cast<float>(amp * std::exp(-d * d / s2) * std::sin(2 * kPi * 1000 * t));
    }
    return c;
}

TEST(annex_b4_tone_pulses) {
    struct Case {
        double on, ref;
    };
    double last = 0;
    for (const Case& c : {Case{0.010, 4.2998}, Case{0.050, 5.9746}, Case{0.500, 8.0772}}) {
        const LoudnessReport r = loudness(annexPulse(c.on));
        std::printf("  B.4 1 kHz 70 dB %g ms pulse: Nmax %.4f sone at %.3f s (reference %.4f)\n", c.on * 1000,
                    r.nMax, r.nMaxTime, c.ref);
        ASSERT_TRUE(withinTolerance(r.nMax, c.ref));
        ASSERT_EQ(r.frames, 500);
        ASSERT_EQ(static_cast<int>(r.envelope.size()), 500);
        ASSERT_EQ(static_cast<int>(r.specificTime.size()), 500 * kBarkBins);
        ASSERT_TRUE(r.nMaxTime > 0.01 && r.nMaxTime < 0.015 + c.on + 0.05);
        ASSERT_TRUE(r.nMax > last);
        ASSERT_EQ(static_cast<int>(r.events.size()), 1);
        ASSERT_NEAR(r.events[0].nMax, r.nMax, 1e-9);
        last = r.nMax;
    }
    PASS();
}

// A steady tone: the time-varying loudness settles on the stationary one,
// and N5 of a steady sound is its loudness.
TEST(steady_tone_both_methods_agree) {
    const LoudnessReport r = loudness(tone(1000, 60, 2.0), skip(0.2));
    const double settled = r.envelope[r.envelope.size() - 10];
    std::printf("  1 kHz 60 dB steady: stationary %.4f, time-varying %.4f, N5 %.4f\n", r.n, settled, r.n5);
    ASSERT_TRUE(std::fabs(settled - r.n) < 0.02 * r.n);
    ASSERT_TRUE(std::fabs(r.n5 - r.n) < 0.02 * r.n);
    ASSERT_NEAR(r.ln5, soneToPhon(r.n5), 1e-12);
    PASS();
}

// The level convention: samples are pascals at fullScaleDbSpl 94, and the
// same pressure written at half scale under a 6.02 dB higher fullScaleDbSpl
// is the same sound.
TEST(full_scale_convention) {
    const Clip pa = tone(1000, 60, 1.0);
    Clip half = pa;
    for (float& v : half.samples) v *= 0.5f;
    LoudnessOptions o = skip(0.2);
    const LoudnessReport a = loudness(pa, o);
    o.fullScaleDbSpl = 94.0 + 20.0 * std::log10(2.0);
    const LoudnessReport b = loudness(half, o);
    ASSERT_NEAR(a.n, b.n, 1e-9);
    ASSERT_NEAR(a.thirdOctaveDb[16], 60.0, 0.5);  // the 1 kHz band reads the tone's level
    // A full-scale sine (amplitude 1.0) at the default is 91 dB SPL.
    Clip full = tone(1000, 0, 1.0);
    for (float& v : full.samples) v = static_cast<float>(v / sineAmp(0));
    ASSERT_NEAR(loudness(full, skip(0.2)).thirdOctaveDb[16], 94.0 - 3.01, 0.5);
    // Diffuse field reads differently from free field at 1 kHz.
    o = skip(0.2);
    o.field = SoundField::Diffuse;
    ASSERT_TRUE(std::fabs(loudness(pa, o).n - a.n) > 0.01);
    PASS();
}

// A clip at 44.1 kHz is resampled to the model's 48 kHz.
TEST(other_rates) {
    Clip c;
    c.sampleRate = 44100;
    c.samples.resize(44100 * 2);
    for (size_t i = 0; i < c.samples.size(); ++i) c.samples[i] = static_cast<float>(sineAmp(60) * std::sin(2 * kPi * 1000 * i / 44100.0));
    const LoudnessReport r = loudness(c, skip(0.2));
    ASSERT_TRUE(withinTolerance(r.n, 4.0192));
    ASSERT_EQ(r.frames, 1000);
    PASS();
}

// DIN 45692's reference sound: narrow-band noise one critical band wide
// (920 .. 1080 Hz) at 1 kHz, 60 dB SPL, is 1 acum.
TEST(din45692_reference_is_one_acum) {
    // Flat-magnitude, pseudo-random-phase partials every 0.5 Hz across the
    // band (a 2 s periodic noise), scaled to 60 dB SPL.
    Clip c;
    c.sampleRate = kRate;
    c.samples.assign(static_cast<size_t>(2 * kRate), 0.0f);
    std::vector<double> acc(c.samples.size(), 0.0);
    uint32_t seed = 12345;
    int parts = 0;
    for (double f = 920.0; f <= 1080.0 + 1e-9; f += 0.5, ++parts) {
        seed = seed * 1664525u + 1013904223u;
        const double ph = 2 * kPi * (seed >> 8) / 16777216.0;
        const double w = 2 * kPi * f / kRate;
        for (size_t i = 0; i < acc.size(); ++i) acc[i] += std::sin(w * i + ph);
    }
    double ms = 0;
    for (double v : acc) ms += v * v;
    ms /= acc.size();
    const double gain = 2e-5 * 1000.0 / std::sqrt(ms);
    for (size_t i = 0; i < acc.size(); ++i) c.samples[i] = static_cast<float>(acc[i] * gain);
    const LoudnessReport r = loudness(c, skip(0.2));
    std::printf("  DIN 45692 reference noise: S %.4f acum (stationary), N %.3f sone; S(Nmax) %.4f\n", r.sharpness, r.n,
                r.sharpnessAtMax);
    ASSERT_NEAR(r.sharpness, 1.0, 0.05);
    PASS();
}

// Sharpness rises with the frequency of the energy.
TEST(sharpness_orders_by_frequency) {
    const double s250 = loudness(tone(250, 60, 1.0), skip(0.2)).sharpness;
    const double s1k = loudness(tone(1000, 60, 1.0), skip(0.2)).sharpness;
    const double s4k = loudness(tone(4000, 60, 1.0), skip(0.2)).sharpness;
    std::printf("  sharpness 250 Hz %.3f, 1 kHz %.3f, 4 kHz %.3f acum\n", s250, s1k, s4k);
    ASSERT_TRUE(s250 < s1k && s1k < s4k);
    std::vector<float> silent(kBarkBins, 0.0f);
    ASSERT_TRUE(std::isnan(sharpnessDin45692(silent.data())));
    PASS();
}

// A swell and a hard stop, as events: a tone that rises 40 dB over 400 ms
// reads a long riseTime, one that starts dead a short one; one that stops
// dead falls to half loudness in ~30 ms and decays near the model's floor,
// while one that rings down (tau 0.3 s) takes far longer.
TEST(swell_versus_hard_stop) {
    auto shaped = [](double riseSec, double ringTau) {
        Clip c;
        c.sampleRate = kRate;
        c.samples.assign(static_cast<size_t>(1.5 * kRate), 0.0f);
        const double amp = sineAmp(70);
        const size_t a = static_cast<size_t>(0.1 * kRate), stop = static_cast<size_t>(0.7 * kRate);
        for (size_t i = a; i < c.samples.size(); ++i) {
            const double t = static_cast<double>(i - a) / kRate;
            double env = t < riseSec ? std::pow(10.0, -40.0 * (1 - t / riseSec) / 20.0) : 1.0;  // 40 dB swell
            if (i >= stop) env = ringTau > 0 ? std::exp(-static_cast<double>(i - stop) / kRate / ringTau) : 0.0;
            c.samples[i] = static_cast<float>(amp * env * std::sin(2 * kPi * 1000 * t));
        }
        return c;
    };
    const LoudnessReport swell = loudness(shaped(0.4, 0));
    const LoudnessReport hard = loudness(shaped(0.0, 0));
    const LoudnessReport ring = loudness(shaped(0.0, 0.3));
    ASSERT_EQ(static_cast<int>(swell.events.size()), 1);
    ASSERT_EQ(static_cast<int>(hard.events.size()), 1);
    ASSERT_EQ(static_cast<int>(ring.events.size()), 1);
    const LoudnessEvent& s = swell.events[0];
    const LoudnessEvent& h = hard.events[0];
    const LoudnessEvent& g = ring.events[0];
    std::printf("  swell rise %.4f fall %.4f decay %.4f | hard rise %.4f fall %.4f decay %.4f | ring fall %.4f decay %.4f s\n",
                s.riseTime, s.fallTime, s.decayTime, h.riseTime, h.fallTime, h.decayTime, g.fallTime, g.decayTime);
    ASSERT_TRUE(s.riseTime > 0.1);
    ASSERT_TRUE(h.riseTime < 0.02);
    ASSERT_TRUE(h.fallTime < 0.05);
    ASSERT_TRUE(h.decayTime < 0.2);
    ASSERT_TRUE(g.fallTime > 0.2);
    ASSERT_TRUE(std::isnan(g.decayTime) || g.decayTime > 2 * h.decayTime);
    ASSERT_TRUE(hard.text.find("event t=0.1") != std::string::npos);
    PASS();
}

// The Bark axis: monotonic, invertible, 1 kHz near 8.5 Bark.
TEST(bark_axis) {
    ASSERT_NEAR(hzToBark(1000), 8.5, 0.1);
    ASSERT_NEAR(barkToHz(0), 22.39, 0.01);
    ASSERT_NEAR(barkToHz(24), 15500, 1e-6);
    double prev = 0;
    for (double z = 0.05; z < 24; z += 0.1) {
        const double hz = barkToHz(z);
        ASSERT_TRUE(hz > prev);
        ASSERT_NEAR(hzToBark(hz), z, 1e-9);
        prev = hz;
    }
    PASS();
}

TEST(empty_and_silent) {
    const LoudnessReport e = loudness(Clip{});
    ASSERT_TRUE(std::isnan(e.n) && e.envelope.empty() && e.events.empty());
    Clip s;
    s.sampleRate = kRate;
    s.samples.assign(kRate / 2, 0.0f);
    const LoudnessReport r = loudness(s);
    ASSERT_NEAR(r.n, 0.0, 1e-12);
    ASSERT_NEAR(r.nMax, 0.0, 1e-12);
    ASSERT_TRUE(std::isnan(r.sharpness));
    ASSERT_TRUE(r.events.empty());
    // A time skip past the clip leaves no stationary value (and no image breaks on a tiny clip).
    const LoudnessReport skipped = loudness(tone(1000, 60, 0.3), skip(0.5));
    ASSERT_TRUE(std::isnan(skipped.n) && std::isnan(skipped.ln) && skipped.nMax > 0);
    Clip tiny;
    tiny.sampleRate = kRate;
    tiny.samples.assign(48, 0.1f);
    CochleagramOptions o;
    o.timeScale = TimeScale::Log;
    ASSERT_EQ(static_cast<int>(cochleagram({&tiny}, {}, o).panels.size()), 1);
    PASS();
}

// cochleagram(): a tone's brightest row sits at its Bark position, and the
// Hz labels' axis agrees with it; panels share the scales; it is
// deterministic; a shorter clip is hatched past its end.
TEST(cochleagram_places_tones) {
    const Clip a = tone(250, 70, 0.6, 0.1, 0.1), b = tone(1000, 70, 0.6, 0.1, 0.1), c = tone(4000, 70, 0.4, 0.1, 0.1);
    CochleagramOptions o;
    o.width = 300;
    const CochleagramImage img = cochleagram({&a, &b, &c}, {"250 Hz", "1 kHz"}, o);
    ASSERT_EQ(static_cast<int>(img.panels.size()), 3);
    ASSERT_TRUE(img.panels[1].label == "1 kHz" && img.panels[2].label == "clip 3");
    ASSERT_EQ(static_cast<int>(img.rgba.size()), img.width * img.height * 4);
    ASSERT_NEAR(img.duration, 0.8, 1e-9);
    const double hz[3] = {250, 1000, 4000};
    for (int i = 0; i < 3; ++i) {
        const CochleagramPanel& p = img.panels[i];
        // The model spreads a tone's core loudness evenly over the critical
        // band it falls in, so the brightest rows (by red + green) in the
        // column at 0.4 s are a plateau one band wide that must hold the
        // tone's position on the labelled axis.
        const int x = p.x + static_cast<int>(0.4 / img.duration * p.width);
        int best = -1;
        for (int y = p.y; y < p.y + p.height; ++y) {
            const uint8_t* px = img.rgba.data() + (static_cast<size_t>(y) * img.width + x) * 4;
            best = std::max(best, px[0] + px[1]);
        }
        double zLo = 99, zHi = -1;
        for (int y = p.y; y < p.y + p.height; ++y) {
            const uint8_t* px = img.rgba.data() + (static_cast<size_t>(y) * img.width + x) * 4;
            if (px[0] + px[1] < best - 2) continue;
            const double z = 24.0 * (p.y + p.height - 0.5 - y) / p.height;
            zLo = std::min(zLo, z);
            zHi = std::max(zHi, z);
        }
        std::printf("  cochleagram %g Hz: brightest %.2f .. %.2f Bark, axis puts it at %.2f\n", hz[i], zLo, zHi,
                    hzToBark(hz[i]));
        ASSERT_TRUE(zLo - 0.15 <= hzToBark(hz[i]) && hzToBark(hz[i]) <= zHi + 0.15);
        ASSERT_TRUE(zHi - zLo < 2.0);
        ASSERT_TRUE(p.nMax > 0 && p.envelopeY > p.y + p.height);
    }
    // Past the 4 kHz clip's end (0.6 s) its panel is hatched, not drawn black.
    {
        const CochleagramPanel& p = img.panels[2];
        const int x = p.x + static_cast<int>(0.75 / img.duration * p.width);
        bool grey = true;
        for (int y = p.y; y < p.y + 8; ++y) {
            const uint8_t* px = img.rgba.data() + (static_cast<size_t>(y) * img.width + x) * 4;
            if (!(px[0] == px[1] && px[2] > px[0] && px[0] >= 30)) grey = false;
        }
        ASSERT_TRUE(grey);
    }
    const CochleagramImage again = cochleagram({&a, &b, &c}, {"250 Hz", "1 kHz"}, o);
    ASSERT_TRUE(again.rgba == img.rgba);
    o.timeScale = TimeScale::Log;
    o.stacked = false;
    const CochleagramImage side = cochleagram({&a, &b}, {}, o);
    ASSERT_EQ(side.panels[0].y, side.panels[1].y);
    ASSERT_TRUE(side.panels[1].x > side.panels[0].x + side.panels[0].width);
    if (const char* dir = std::getenv("BROAUDIO_TEST_PNG_DIR")) {
        writePng(std::string(dir) + "/cochleagram.png", img.rgba.data(), img.width, img.height);
        writePng(std::string(dir) + "/cochleagram_log.png", side.rgba.data(), side.width, side.height);
    }
    PASS();
}

int main() { return runAllTests(); }
