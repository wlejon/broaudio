// Listening chains (include/broaudio/reference/chain.h): a chain with every
// stage off only rescales the drop; distance and air take the highs first;
// sounds before the drop leave its onset where it was; draws and renders
// repeat; a heard bank holds each drop's variants and keeps its flag through
// a save and load.

#include "test_harness.h"

#include <broaudio/reference/bank.h>
#include <broaudio/reference/chain.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

using namespace broaudio::reference;

namespace {

// A click and two damped modes, starting 5 ms in: an impact-like test sound.
std::vector<float> knock(int rate = 48000) {
    std::vector<float> s(static_cast<size_t>(0.5 * rate), 0.0f);
    const size_t a = static_cast<size_t>(0.005 * rate);
    for (size_t i = a; i < s.size(); ++i) {
        const double t = static_cast<double>(i - a) / rate;
        s[i] = static_cast<float>(std::exp(-t / 0.03) * std::sin(2 * std::numbers::pi * 700 * t) +
                                  0.5 * std::exp(-t / 0.01) * std::sin(2 * std::numbers::pi * 11000 * t));
    }
    return s;
}

HeardChain plain() {
    HeardChain c;
    c.air = false;
    c.peakDbfs = -12;
    c.outputRate = 48000;
    return c;
}

float peakOf(const std::vector<float>& x) {
    float p = 0;
    for (float v : x) p = std::max(p, std::fabs(v));
    return p;
}

// Mean grid level of bands [from, to) over the first `frames` frames.
double bandMean(const ImpactFeatures& f, int from, int to, int frames = 10) {
    double s = 0;
    for (int w = 0; w < frames; ++w) {
        for (int b = from; b < to; ++b) s += f.grid[static_cast<size_t>(w * kFeatureBands + b)];
    }
    return s / (frames * (to - from));
}

} // namespace

TEST(plain_chain_only_rescales) {
    const auto x = knock();
    const auto y = hear(plain(), x.data(), x.size(), 48000);
    ASSERT_EQ(y.size(), x.size() + static_cast<size_t>(0.05 * 48000));
    ASSERT_NEAR(20 * std::log10(peakOf(y)), -12.0, 0.01);
    const float g = peakOf(y) / peakOf(x);
    for (size_t i = 0; i < x.size(); ++i) ASSERT_NEAR(y[i], g * x[i], 1e-6);
    PASS();
}

TEST(distance_and_air_take_the_highs) {
    const auto x = knock();
    HeardChain far = plain();
    far.distance = 15;
    far.air = true;
    const auto y = hear(far, x.data(), x.size(), 48000);
    const ImpactFeatures fx = impactFeatures(x.data(), x.size(), 48000);
    const ImpactFeatures fy = impactFeatures(y.data(), y.size(), 48000);
    // 15 m of air (ISO 9613-1, 20 C, 50%): about 2 dB off the 11 kHz mode (band 22,
    // 9.5 .. 12 kHz) against the 700 Hz one (band 6), in the first frames.
    const double before = bandMean(fx, 22, 23, 6) - bandMean(fx, 6, 7, 6);
    const double after = bandMean(fy, 22, 23, 6) - bandMean(fy, 6, 7, 6);
    ASSERT_LT(after, before - 1.0);
    ASSERT_GT(after, before - 4.0);
    PASS();
}

TEST(sounds_before_the_drop_leave_its_onset) {
    const auto x = knock();
    HeardChain c = plain();
    c.leadMs = 200;
    c.others = 1;
    c.other[0].delayMs = -150;
    c.other[0].peakDb = -46;
    for (int m = 0; m < kChainOtherModes; ++m) {
        c.other[0].modeHz[m] = 300.0 * (m + 1);
        c.other[0].decayMs[m] = 40;
    }
    c.noise = HeardChain::kPink;
    c.noiseDb = -60;
    const ImpactFeatures fx = impactFeatures(x.data(), x.size(), 48000);
    {
        const auto y = hear(c, x.data(), x.size(), 48000);
        const ImpactFeatures fy = impactFeatures(y.data(), y.size(), 48000);
        // The grid still starts at the knock: its loud early cells line up.
        ASSERT_NEAR(bandMean(fy, 0, 24, 6), bandMean(fx, 0, 24, 6), 3.0);
    }
    // Clipped 15 dB past full scale, with the lead's sounds at the ceilings
    // drawChain leaves them under that drive.
    c.limit = HeardChain::kHardClip;
    c.driveDb = 15;
    c.other[0].peakDb = -46 - c.driveDb;
    c.noise = HeardChain::kWhite;
    c.noiseDb = -55 - c.driveDb;
    const auto y = hear(c, x.data(), x.size(), 48000);
    const ImpactFeatures fy = impactFeatures(y.data(), y.size(), 48000);
    std::printf("    clipped: first frames %.1f dB, clean %.1f dB\n", bandMean(fy, 0, 24, 6), bandMean(fx, 0, 24, 6));
    ASSERT_NEAR(bandMean(fy, 0, 24, 6), bandMean(fx, 0, 24, 6), 6.0);  // the knock's first frames, not the lead's
    PASS();
}

TEST(drawn_chains_keep_the_lead_under_the_onset_line) {
    const ChainPrior prior;
    int limited = 0;
    for (int i = 0; i < 400; ++i) {
        const HeardChain c = drawChain(prior, 11, i);
        limited += c.limit != HeardChain::kNoLimit;
        if (c.noise != HeardChain::kNoNoise) ASSERT_TRUE(c.noiseDb <= prior.noiseMaxDb - c.driveDb + 1e-9);
        for (int k = 0; k < c.others; ++k) {
            if (c.other[k].delayMs < 0) ASSERT_TRUE(c.other[k].peakDb <= -46 - c.driveDb + 1e-9);
        }
    }
    ASSERT_GT(limited, 100);
    PASS();
}

TEST(draws_and_renders_repeat) {
    const ChainPrior prior;
    const auto x = knock();
    for (int i = 0; i < 6; ++i) {
        const HeardChain a = drawChain(prior, 3, i), b = drawChain(prior, 3, i);
        ASSERT_EQ(a.distance, b.distance);
        ASSERT_EQ(a.tail, b.tail);
        const auto ya = hear(a, x.data(), x.size(), 48000), yb = hear(b, x.data(), x.size(), 48000);
        ASSERT_EQ(ya.size(), yb.size());
        ASSERT_TRUE(std::equal(ya.begin(), ya.end(), yb.begin()));
        const ImpactFeatures f = impactFeatures(ya.data(), ya.size(), a.outputRate);
        ASSERT_TRUE(f.ok);
        for (float v : f.grid) ASSERT_TRUE(std::isfinite(v));
    }
    PASS();
}

TEST(heard_bank_holds_the_variants) {
    BankPrior prior;
    prior.radiusMax = 0.1;
    prior.duration = 0.3;
    HeardOptions opts;
    opts.variants = 2;
    Bank heard;
    const Bank clean = generate(prior, 12, 5, 2, {}, &opts, &heard);
    ASSERT_FALSE(clean.heard);
    ASSERT_TRUE(heard.heard);
    ASSERT_EQ(heard.entries.size(), 2 * clean.entries.size());
    for (size_t i = 0; i < clean.entries.size(); ++i) {
        for (int l = 0; l < kLabelCount; ++l) {
            ASSERT_EQ(heard.entries[2 * i].labels[l], clean.entries[i].labels[l]);
            ASSERT_EQ(heard.entries[2 * i + 1].labels[l], clean.entries[i].labels[l]);
        }
    }
    const std::string path = "test_reference_chain.tmp";
    ASSERT_TRUE(saveBank(heard, path));
    Bank back;
    ASSERT_TRUE(loadBank(path, back));
    std::remove(path.c_str());
    ASSERT_TRUE(back.heard);
    ASSERT_EQ(back.entries.size(), heard.entries.size());
    ASSERT_TRUE(std::equal(back.entries[3].features.grid.begin(), back.entries[3].features.grid.end(),
                           heard.entries[3].features.grid.begin()));
    PASS();
}

int main() { return runAllTests(); }
