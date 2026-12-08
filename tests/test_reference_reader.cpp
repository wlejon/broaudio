// The impact reader (include/broaudio/reference/reader.h): a reader survives
// a save and load in float and in half precision; the shipped reader
// (data/impact_reader.bin) reads freshly simulated drops (a seed no bank it
// was trained or calibrated on used) close to their truth for the labels
// sounds pin down, with most truths inside the 80% intervals; it reads drops
// heard through fresh listening chains near their radius and contact time,
// most of them as ordinary drops; a steady tone
// reads as unlike any drop; speed and energy appear only with a trusted level.

#include "test_harness.h"

#include <broaudio/reference/reader.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>

using namespace broaudio::reference;

namespace {

const std::string kShipped = std::string(BROAUDIO_TEST_FIXTURES) + "/../../data/impact_reader.bin";

ImpactReader tinyReader() {
    ImpactReader r;
    r.layers = {kFeatureCells + 2, 6, 4, 4};
    r.labels = {"logRadius", "restitution"};
    r.needsLevel = {0, 0};
    r.logit = {0, 1};
    std::mt19937_64 g(3);
    std::normal_distribution<float> n(0.0f, 0.3f);
    for (size_t i = 0; i + 1 < r.layers.size(); ++i) {
        std::vector<float> w(static_cast<size_t>(r.layers[i] * r.layers[i + 1])), b(static_cast<size_t>(r.layers[i + 1]));
        for (float& v : w) v = n(g);
        for (float& v : b) v = n(g);
        r.weights.push_back(w);
        r.biases.push_back(b);
    }
    r.inputMean.assign(static_cast<size_t>(r.layers[0]), -40.0f);
    r.inputSd.assign(static_cast<size_t>(r.layers[0]), 20.0f);
    r.labelMean = {-3.0f, 1.0f};
    r.labelSd = {1.0f, 2.0f};
    r.intervalScale = {1.0f, 1.0f};
    r.embedMean.assign(4, 0.1f);
    r.embedPrecision.assign(16, 0.0f);
    for (int i = 0; i < 4; ++i) r.embedPrecision[static_cast<size_t>(i * 5)] = 1.0f;
    for (int q = 0; q < 100; ++q) r.misfitTable.push_back(0.05f * static_cast<float>(q));
    r.inputComponents = 1;
    r.inputCenter.assign(static_cast<size_t>(r.layers[0]), 0.5f);
    r.inputBasis.assign(static_cast<size_t>(r.layers[0]), 0.0f);
    r.inputBasis[3] = 1.0f;
    for (int q = 0; q < 50; ++q) r.inputTable.push_back(10.0f * static_cast<float>(q));
    for (int q = 0; q < 50; ++q) r.combinedTable.push_back(2.0f * static_cast<float>(q));
    return r;
}

double b0residual(const ImpactReader& r, const ImpactFeatures& f) {
    std::vector<float> x(static_cast<size_t>(r.layers[0]));
    readerInput(r, f, false, x.data());
    return readerInputResidual(r, x.data());
}

std::vector<float> tone(double hz, double seconds, int rate = 48000) {
    std::vector<float> s(static_cast<size_t>(seconds * rate));
    for (size_t i = 0; i < s.size(); ++i) s[i] = 0.1f * static_cast<float>(std::sin(2 * std::numbers::pi * hz * static_cast<double>(i) / rate));
    return s;
}

} // namespace

TEST(reader_survives_save_and_load_in_float_and_half) {
    const ImpactReader r = tinyReader();
    const auto x = tone(1000, 0.3);
    const ImpactFeatures f = impactFeatures(x.data(), x.size(), 48000);
    const ImpactReading a = readImpact(r, f, false);
    for (bool half : {false, true}) {
        ImpactReader w = r;
        w.halfWeights = half;
        const std::string path = std::string("test_reference_reader_") + (half ? "f16" : "f32") + ".bin";
        std::string err;
        ASSERT_TRUE(saveImpactReader(w, path, &err));
        ImpactReader back;
        ASSERT_TRUE(loadImpactReader(path, back, &err));
        std::remove(path.c_str());
        ASSERT_EQ(back.labels.size(), r.labels.size());
        ASSERT_EQ(back.labels[1], std::string("restitution"));
        ASSERT_TRUE(back.logit[1] == 1 && back.logit[0] == 0);
        ASSERT_EQ(back.misfitTable.size(), r.misfitTable.size());
        ASSERT_EQ(back.inputComponents, 1);
        ASSERT_EQ(back.inputBasis[3], 1.0f);
        ASSERT_EQ(back.combinedTable.size(), r.combinedTable.size());
        ASSERT_NEAR(b0residual(back, f), b0residual(r, f), 1e-6);
        const ImpactReading b = readImpact(back, f, false);
        for (size_t l = 0; l < a.labels.size(); ++l) {
            ASSERT_NEAR(b.labels[l].mean, a.labels[l].mean, half ? 0.02 : 1e-6);
        }
        ASSERT_TRUE(b.labels[1].mean > 0 && b.labels[1].mean < 1);  // a logit label reads as a share
        ASSERT_NEAR(b.misfitPercentile, a.misfitPercentile, half ? 2.0 : 1e-6);
    }
    PASS();
}

TEST(shipped_reader_reads_fresh_drops_near_truth) {
    ImpactReader r;
    std::string err;
    if (!loadImpactReader(kShipped, r, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        ASSERT_TRUE(false);
    }
    // The labels sounds pin down, and how far off a reading may be on average
    // (natural-log units; a few times what the reader averages on these drops).
    struct Check {
        const char* label;
        int bank;
        double meanAbsMax;
    };
    const Check checks[] = {{"logLowestMode", kLogLowestMode, 0.2}, {"logContact", kLogContact, 0.2},
                            {"logRadius", kLogRadius, 0.25},        {"logWaveSpeed", kLogWaveSpeed, 0.35}};
    BankPrior prior;
    double absErr[4] = {}, inside[4] = {};
    int counts[4] = {};
    int drops = 0;
    for (int i = 0; drops < 10 && i < 60; ++i) {
        SphereDrop d;
        float labels[kLabelCount];
        ImpactReference out;
        if (!drawDrop(prior, 5550123, i, d, labels) || !sphereDrop(d, out) || out.contacts.empty()) continue;
        labels[kLogContact] = static_cast<float>(std::log(out.contacts[0].duration));
        const bool hasMode = out.predictions.lowestModeHz > 0;
        labels[kLogLowestMode] = static_cast<float>(std::log(hasMode ? out.predictions.lowestModeHz : 1.0));
        const ImpactFeatures f = impactFeatures(out.pressure.data(), out.pressure.size(), out.sampleRate);
        if (!f.ok) continue;
        const ImpactReading rd = readImpact(r, f, false);
        ++drops;
        for (int c = 0; c < 4; ++c) {
            if (checks[c].bank == kLogLowestMode && !hasMode) continue;
            for (const ImpactEstimate& e : rd.labels) {
                if (e.label != checks[c].label) continue;
                const double truth = labels[checks[c].bank];
                absErr[c] += std::fabs(e.mean - truth);
                inside[c] += truth >= e.low && truth <= e.high ? 1 : 0;
                ++counts[c];
            }
        }
    }
    ASSERT_TRUE(drops >= 8);
    for (int c = 0; c < 4; ++c) {
        ASSERT_TRUE(counts[c] >= 5);
        const double mae = absErr[c] / counts[c], cover = inside[c] / counts[c];
        std::printf("    %-14s mean |error| %.3f over %d drops, %.0f%% inside the 80%% interval\n", checks[c].label, mae,
                    counts[c], 100 * cover);
        ASSERT_TRUE(mae < checks[c].meanAbsMax);
        ASSERT_TRUE(cover >= 0.5);
    }
    PASS();
}

TEST(shipped_reader_reads_drops_heard_through_chains) {
    // Fresh drops heard through fresh listening chains (seeds no bank used):
    // the radius and contact time stay close, and most read as ordinary drops.
    ImpactReader r;
    ASSERT_TRUE(loadImpactReader(kShipped, r));
    BankPrior prior;
    double errRadius = 0, errContact = 0;
    int drops = 0, typical = 0;
    for (int i = 0; drops < 10 && i < 60; ++i) {
        SphereDrop d;
        float labels[kLabelCount];
        ImpactReference out;
        if (!drawDrop(prior, 7770321, i, d, labels) || !sphereDrop(d, out) || out.contacts.empty()) continue;
        const HeardChain chain = drawChain(ChainPrior{}, 7770321, i);
        const std::vector<float> pcm = hear(chain, out.pressure.data(), out.pressure.size(), out.sampleRate);
        const ImpactFeatures f = impactFeatures(pcm.data(), pcm.size(), chain.outputRate);
        if (!f.ok) continue;
        const ImpactReading rd = readImpact(r, f, false);
        ++drops;
        typical += rd.misfitPercentile < 95 ? 1 : 0;
        for (const ImpactEstimate& e : rd.labels) {
            if (e.label == "logRadius") errRadius += std::fabs(e.mean - labels[kLogRadius]);
            if (e.label == "logContact") errContact += std::fabs(e.mean - std::log(out.contacts[0].duration));
        }
    }
    ASSERT_TRUE(drops >= 8);
    std::printf("    heard drops: radius mean |error| %.3f, contact %.3f, %d of %d under misfit 95\n", errRadius / drops,
                errContact / drops, typical, drops);
    ASSERT_TRUE(errRadius / drops < 0.4);
    ASSERT_TRUE(errContact / drops < 0.4);
    ASSERT_TRUE(typical >= drops * 7 / 10);
    PASS();
}

TEST(shipped_reader_flags_a_steady_tone_and_gates_level_labels) {
    ImpactReader r;
    ASSERT_TRUE(loadImpactReader(kShipped, r));
    const auto x = tone(1000, 0.5);
    const ImpactFeatures f = impactFeatures(x.data(), x.size(), 48000);
    const ImpactReading untrusted = readImpact(r, f, false);
    ASSERT_TRUE(untrusted.misfitPercentile > 95);
    const ImpactReading trusted = readImpact(r, f, true);
    ASSERT_TRUE(trusted.levelUsed && !untrusted.levelUsed);
    for (size_t l = 0; l < r.labels.size(); ++l) {
        if (!r.needsLevel[l]) continue;
        ASSERT_TRUE(trusted.labels[l].reported);
        ASSERT_TRUE(!untrusted.labels[l].reported);
    }
    ASSERT_TRUE(trusted.text.find("impact speed") != std::string::npos);
    ASSERT_TRUE(untrusted.text.find("impact speed") == untrusted.text.find("impact speed and energy need"));
    PASS();
}

int main() { return runAllTests(); }
