// The reference bank (include/broaudio/reference/bank.h): features put a
// tone burst in its critical band and frame whatever its start time; a bank
// survives a save and load; an entry read against the bank finds itself; the
// draw for an index is the same every time.

#include "test_harness.h"

#include <broaudio/reference/bank.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

using namespace broaudio::reference;

namespace {

std::vector<float> burst(double startSec, double hz, double tau, int rate = 48000, double seconds = 1.0) {
    std::vector<float> s(static_cast<size_t>(seconds * rate), 0.0f);
    const size_t a = static_cast<size_t>(startSec * rate);
    for (size_t i = a; i < s.size(); ++i) {
        const double t = static_cast<double>(i - a) / rate;
        s[i] = static_cast<float>(std::exp(-t / tau) * std::sin(2 * std::numbers::pi * hz * t));
    }
    return s;
}

} // namespace

TEST(tone_lands_in_its_band_wherever_it_starts) {
    const auto a = burst(0.1, 1000, 0.05), b = burst(0.6, 1000, 0.05);
    const ImpactFeatures fa = impactFeatures(a.data(), a.size(), 48000);
    const ImpactFeatures fb = impactFeatures(b.data(), b.size(), 48000);
    ASSERT_TRUE(fa.ok && fb.ok);
    // 1 kHz lies in the critical band 920 .. 1080 Hz (index 8).
    int best = 0;
    for (int c = 0; c < kFeatureCells; ++c) {
        if (fa.grid[static_cast<size_t>(c)] > fa.grid[static_cast<size_t>(best)]) best = c;
    }
    ASSERT_EQ(best % kFeatureBands, 8);
    ASSERT_LT(featureDistance(fa, fb), 0.01);
    ASSERT_NEAR(fa.levelDb, fb.levelDb, 0.01);
    PASS();
}

TEST(save_load_and_self_reading) {
    BankPrior prior;
    prior.radiusMax = 0.1;  // small, quick drops
    prior.duration = 0.3;
    const Bank made = generate(prior, 24, 7, 2);
    ASSERT_GT(made.entries.size(), static_cast<size_t>(15));
    const std::string path = "test_reference_bank.tmp";
    ASSERT_TRUE(saveBank(made, path));
    Bank bank;
    ASSERT_TRUE(loadBank(path, bank));
    std::remove(path.c_str());
    ASSERT_EQ(bank.entries.size(), made.entries.size());
    for (size_t i = 0; i < bank.entries.size(); ++i) {
        for (int l = 0; l < kLabelCount; ++l) ASSERT_EQ(bank.entries[i].labels[l], made.entries[i].labels[l]);
        ASSERT_LT(featureDistance(bank.entries[i].features, made.entries[i].features), 1e-9);
    }
    const BankReading r = query(bank, bank.entries[3].features, 1);
    ASSERT_EQ(r.nearest[0], 3);
    ASSERT_LT(r.distances[0], 1e-9);
    ASSERT_NEAR(r.labels[kLogRadius].median, bank.entries[3].labels[kLogRadius], 1e-6);
    PASS();
}

TEST(draws_repeat) {
    BankPrior prior;
    SphereDrop a, b;
    float la[kLabelCount] = {}, lb[kLabelCount] = {};
    const bool ka = drawDrop(prior, 42, 17, a, la), kb = drawDrop(prior, 42, 17, b, lb);
    ASSERT_EQ(ka, kb);
    for (int l = 0; l < kLabelCount; ++l) ASSERT_EQ(la[l], lb[l]);
    ASSERT_EQ(a.radius, b.radius);
    PASS();
}

int main() { return runAllTests(); }
