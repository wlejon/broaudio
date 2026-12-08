// cues() (include/broaudio/ear/cues.h) on signals whose answers are known: a
// struck bar's partials with a set loss factor give that loss factor back; a
// few separate ringing tones read as resonant and a decaying noise burst as a
// continuum; a falling chirp glides by its octaves and a steady tone does not;
// hits spaced as a ball bouncing under gravity give its restitution back, and
// their levels match their speeds only when they fall with them.

#include "test_harness.h"

#include <broaudio/ear/cues.h>

#include <cmath>
#include <numbers>
#include <random>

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

// Adds a struck partial at `start`: amplitude a, decaying with loss factor eta.
void addPartial(Clip& c, double start, double hz, double a, double eta) {
    const double t60 = 2.2 / (eta * hz);
    const double tau = t60 / 6.9078;
    for (size_t i = static_cast<size_t>(start * kRate); i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate - start;
        c.samples[i] += static_cast<float>(a * std::exp(-t / tau) * std::sin(2 * kPi * hz * t));
    }
}

} // namespace

TEST(loss_factor_comes_back) {
    for (double eta : {0.0005, 0.005, 0.04}) {
        Clip c = silence(2.5);
        addPartial(c, 0.1, 520, 0.5, eta);
        addPartial(c, 0.1, 1430, 0.3, eta);
        addPartial(c, 0.1, 2800, 0.2, eta);
        const Cues q = cues(c);
        ASSERT_GT(q.partials.size(), static_cast<size_t>(0));
        ASSERT_NEAR(std::log(q.lossFactor), std::log(eta), std::log(1.3));
    }
    PASS();
}

TEST(resonant_vs_continuum) {
    Clip bands = silence(0.6);
    for (double hz : {180.0, 610.0, 1700.0, 4300.0}) addPartial(bands, 0.1, hz, 0.25, 0.01);
    Clip noise = silence(0.6);
    std::mt19937 g(3);
    std::normal_distribution<double> n(0, 0.2);
    for (size_t i = static_cast<size_t>(0.1 * kRate); i < noise.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate - 0.1;
        noise.samples[i] = static_cast<float>(n(g) * std::exp(-t / 0.03));
    }
    const Cues qb = cues(bands), qn = cues(noise);
    ASSERT_GT(qb.resonantShare, 0.6);
    ASSERT_EQ(qb.resonanceBands, 4);
    ASSERT_LT(qn.resonantShare, 0.2);
    ASSERT_EQ(qn.formants.size(), static_cast<size_t>(0));
    PASS();
}

TEST(formants_of_a_cavity) {
    // Decaying noise through two broad resonators (Q 4 at 300 Hz and 1.5 kHz,
    // two-pole bandpasses): two formants near those, none narrow enough to be modes.
    Clip c = silence(0.6);
    std::mt19937 g(5);
    std::normal_distribution<double> n(0, 0.2);
    struct Bp { double b0, a1, a2, y1 = 0, y2 = 0; };
    std::vector<Bp> bps;
    for (double hz : {300.0, 1500.0}) {
        const double w = 2 * kPi * hz / kRate, r = 1 - w / (2 * 4.0);
        bps.push_back({1 - r, -2 * r * std::cos(w), r * r});
    }
    for (size_t i = static_cast<size_t>(0.1 * kRate); i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate - 0.1;
        const double x = n(g) * std::exp(-t / 0.04);
        double y = 0;
        for (Bp& b : bps) {
            const double v = b.b0 * x - b.a1 * b.y1 - b.a2 * b.y2;
            b.y2 = b.y1;
            b.y1 = v;
            y += v;
        }
        c.samples[i] = static_cast<float>(y);
    }
    const Cues q = cues(c);
    ASSERT_GT(q.formants.size(), static_cast<size_t>(1));
    bool near300 = false, near1500 = false;
    for (const Formant& f : q.formants) {
        near300 = near300 || std::fabs(std::log2(f.freqHz / 300)) < 0.25;
        near1500 = near1500 || std::fabs(std::log2(f.freqHz / 1500)) < 0.25;
    }
    ASSERT_TRUE(near300 && near1500);
    ASSERT_LT(q.resonantShare, 0.3);
    PASS();
}

TEST(glide) {
    Clip chirp = silence(0.5), steady = silence(0.5);
    double phase = 0;
    for (size_t i = static_cast<size_t>(0.1 * kRate); i < chirp.samples.size(); ++i) {
        const double t = static_cast<double>(i) / kRate - 0.1;
        const double hz = 1600.0 * std::exp2(-t / 0.08);  // one octave down every 80 ms
        phase += 2 * kPi * hz / kRate;
        chirp.samples[i] = static_cast<float>(0.5 * std::exp(-t / 0.2) * std::sin(phase));
    }
    addPartial(steady, 0.1, 900, 0.5, 0.003);
    const Cues qc = cues(chirp), qs = cues(steady);
    ASSERT_LT(qc.glideOctaves, -0.6);
    ASSERT_GT(qc.glideOctaves, -1.1);
    ASSERT_LT(std::fabs(qs.glideOctaves), 0.05);
    PASS();
}

TEST(bounces) {
    // A ball leaving at 3 m/s with restitution 0.6: hits at the ends of flights 2v/g.
    const double e = 0.6, g = 9.81;
    auto make = [&](bool levelsFollowSpeed) {
        Clip c = silence(3.0);
        double t = 0.1, v = 3.0 / e;  // speed into the first hit
        for (int k = 0; k < 5; ++k) {
            addPartial(c, t, 700, 0.5 * (levelsFollowSpeed ? v / (3.0 / e) : 1.0), 0.05);
            v *= e;
            t += 2 * v / g;
        }
        return cues(c);
    };
    const Cues follow = make(true), flat = make(false);
    ASSERT_EQ(follow.bounces.size(), static_cast<size_t>(5));
    ASSERT_NEAR(follow.impliedRestitution, e, 0.02);
    ASSERT_NEAR(follow.bounces[1].impliedSpeed, 3.0, 0.05);
    ASSERT_LT(follow.bounceMismatchDb, 1.0);
    ASSERT_GT(flat.bounceMismatchDb, 3.0);
    PASS();
}

int main() { return runAllTests(); }
