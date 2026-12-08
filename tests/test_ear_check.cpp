// check() (include/broaudio/ear/check.h): a clip checked against itself
// has nothing audible; a slower leading edge and a darker body are found and
// point the right way; a quiet band ringing longer (40 dB under the event)
// is not reported as an audible decay difference.

#include "test_harness.h"

#include <broaudio/ear/check.h>

#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>

using namespace broaudio::ear;

namespace {

constexpr int kRate = 48000;
constexpr double kPi = std::numbers::pi;

// A hit at 0.1 s: a raised-cosine rise of `riseSec` into decaying sines.
struct Part {
    double freq, amp, tau;
};
Clip hit(double riseSec, const std::vector<Part>& parts, double seconds = 0.6) {
    Clip c;
    c.sampleRate = kRate;
    c.samples.assign(static_cast<size_t>(seconds * kRate), 0.0f);
    const size_t start = static_cast<size_t>(0.1 * kRate);
    for (size_t i = start; i < c.samples.size(); ++i) {
        const double t = static_cast<double>(i - start) / kRate;
        const double env = t < riseSec ? 0.5 - 0.5 * std::cos(kPi * t / riseSec) : 1.0;
        double v = 0;
        for (const Part& p : parts) v += p.amp * std::exp(-t / p.tau) * std::sin(2 * kPi * p.freq * t);
        c.samples[i] = static_cast<float>(env * v);
    }
    return c;
}

const Finding* find(const CheckReport& r, const std::string& feature) {
    for (const Finding& f : r.findings) {
        if (f.feature == feature) return &f;
    }
    return nullptr;
}

} // namespace

TEST(self_has_nothing_audible) {
    const Clip a = hit(0.0003, {{800, 0.5, 0.03}, {2500, 0.3, 0.02}});
    const CheckReport r = check(a, a);
    ASSERT_EQ(r.audible, 0);
    ASSERT_TRUE(r.text == "no audible difference found\n");
    ASSERT_TRUE(!r.findings.empty());
    PASS();
}

TEST(slow_dark_hit_is_found) {
    const Clip ref = hit(0.0003, {{800, 0.5, 0.03}, {2500, 0.3, 0.02}});
    const Clip slowDark = hit(0.006, {{150, 0.8, 0.03}, {400, 0.2, 0.03}});
    const CheckReport r = check(slowDark, ref);
    ASSERT_GT(r.audible, 2);
    const Finding* rise = find(r, "rise");
    ASSERT_TRUE(rise != nullptr);
    ASSERT_GT(rise->severity, 1.0);  // slower
    const Finding* body = find(r, "bodyCentroid");
    ASSERT_TRUE(body != nullptr);
    ASSERT_LT(body->severity, -1.0);  // darker
    ASSERT_TRUE(r.text.find("slower") != std::string::npos);
    PASS();
}

TEST(quiet_band_decay_is_not_audible) {
    // The same hit, plus an 8 kHz ring 40 dB down that lasts 10x longer in one of them.
    const Clip a = hit(0.0003, {{800, 0.5, 0.03}, {8000, 0.005, 0.02}});
    const Clip b = hit(0.0003, {{800, 0.5, 0.03}, {8000, 0.005, 0.2}});
    const CheckReport r = check(b, a);
    for (const Finding& f : r.findings) {
        if (f.feature == "t60_8k") ASSERT_LT(std::fabs(f.severity), 1.0);
    }
    ASSERT_TRUE(r.text.find("8k Hz octave rings") == std::string::npos);
    PASS();
}

TEST(no_events) {
    Clip silent;
    silent.sampleRate = kRate;
    silent.samples.assign(kRate / 2, 0.0f);
    const CheckReport r = check(silent, hit(0.0003, {{800, 0.5, 0.03}}));
    ASSERT_TRUE(r.text.find("no event") != std::string::npos);
    PASS();
}

int main() { return runAllTests(); }
