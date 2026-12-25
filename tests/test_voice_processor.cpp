// The voice chain on made sound: a far voice through a made room, a voice
// here, and noise. Needs the private headers (src) on the include path.

#include "broaudio/voice_processor.h"
#include "test_harness.h"
#include "voice/real_fft.h"
#include "voice/reference_line.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using namespace broaudio;

namespace {

constexpr int kRate = VoiceProcessor::kSampleRate;
constexpr int kB = VoiceProcessor::kBlockFrames;

struct Random {
    uint32_t seed;
    float next()
    {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(seed)) / 2147483648.0f;
    }
};

// Something like speech: syllables of a buzz through two resonances, with
// hisses and pauses between. `rms` is that of its loud parts, about.
std::vector<float> speak(double seconds, uint32_t seed, float rms, double pitch)
{
    Random r{seed};
    std::vector<float> out(static_cast<size_t>(seconds * kRate));
    double phase = 0.0;
    size_t at = 0;
    float y1[2] = {}, y2[2] = {};
    while (at < out.size()) {
        const int length = static_cast<int>(kRate * (0.09 + 0.12 * std::fabs(r.next())));
        const bool pause = r.next() > 0.6f, hiss = r.next() > 0.5f;
        const double f0 = pitch * (1.0 + 0.2 * r.next());
        const double formant[2] = {500.0 + 300.0 * r.next(), 1700.0 + 700.0 * r.next()};
        for (int i = 0; i < length && at < out.size(); ++i, ++at) {
            phase += f0 / kRate;
            if (phase >= 1.0) phase -= 1.0;
            const float source = hiss ? 0.3f * r.next() : static_cast<float>(1.0 - 2.0 * phase);
            float sum = 0.0f;
            for (int k = 0; k < 2; ++k) {
                const double w = 2.0 * 3.141592653589793 * formant[k] / kRate, q = 0.985;
                const float y = 0.05f * source + static_cast<float>(2.0 * q * std::cos(w)) * y1[k] - static_cast<float>(q * q) * y2[k];
                y2[k] = y1[k];
                y1[k] = y;
                sum += y;
            }
            const double envelope = std::sin(3.141592653589793 * i / length);
            out[at] = pause ? 0.0f : sum * static_cast<float>(envelope);
        }
    }
    double power = 0.0;
    size_t n = 0;
    for (float v : out)
        if (v != 0.0f) {
            power += v * v;
            ++n;
        }
    const float scale = rms / static_cast<float>(std::sqrt(power / static_cast<double>(std::max<size_t>(n, 1)) + 1e-20));
    for (float& v : out) v *= scale;
    return out;
}

// `far` as a microphone hears it: `delay` later, `gain` as loud, with 120 ms
// of room.
std::vector<float> echoOf(const std::vector<float>& far, double delay, float gain, uint32_t seed)
{
    Random r{seed};
    std::vector<std::pair<int, float>> way = {{static_cast<int>(delay * kRate), gain}};
    for (int i = 0; i < 60; ++i) {
        const double t = 0.002 + 0.118 * std::fabs(r.next());
        way.emplace_back(static_cast<int>((delay + t) * kRate), 0.4f * gain * r.next() * static_cast<float>(std::exp(-t / 0.03)));
    }
    std::vector<float> out(far.size(), 0.0f);
    for (auto [lag, g] : way)
        for (size_t i = static_cast<size_t>(lag); i < far.size(); ++i) out[i] += g * far[i - static_cast<size_t>(lag)];
    return out;
}

std::vector<float> run(VoiceProcessor& p, const std::vector<float>& mic, const std::vector<float>* far)
{
    std::vector<float> out(mic.size() / kB * kB);
    for (size_t at = 0; at + kB <= mic.size(); at += kB)
        p.process(mic.data() + at, far ? far->data() + at : nullptr, out.data() + at);
    return out;
}

double db(const std::vector<float>& x, double from, double to)
{
    double sum = 0.0;
    size_t n = 0;
    for (auto i = static_cast<size_t>(from * kRate); i < std::min(x.size(), static_cast<size_t>(to * kRate)); ++i, ++n) sum += x[i] * x[i];
    return 10.0 * std::log10(sum / static_cast<double>(std::max<size_t>(n, 1)) + 1e-14);
}

} // namespace

TEST(real_fft_there_and_back)
{
    static voice::RealFft fft;
    Random r{3};
    float x[voice::kFft], y[voice::kFft], re[voice::kBins], im[voice::kBins];
    for (float& v : x) v = r.next();
    fft.forward(x, re, im);
    // One bin by hand.
    double wantRe = 0.0, wantIm = 0.0;
    for (int i = 0; i < voice::kFft; ++i) {
        const double a = 2.0 * 3.141592653589793 * 37 * i / voice::kFft;
        wantRe += x[i] * std::cos(a);
        wantIm -= x[i] * std::sin(a);
    }
    ASSERT_NEAR(re[37], wantRe, 1e-3);
    ASSERT_NEAR(im[37], wantIm, 1e-3);
    fft.inverse(re, im, y);
    float worst = 0.0f;
    for (int i = 0; i < voice::kFft; ++i) worst = std::max(worst, std::fabs(x[i] - y[i]));
    ASSERT_LT(worst, 1e-5f);
    PASS();
}

TEST(reference_is_read_by_time)
{
    voice::ReferenceLine line;
    // A ramp of time itself, in blocks of 480, with a pause of 100 ms in it.
    const int64_t t0 = 5'000'000'000;
    std::vector<float> block(480);
    for (int b = 0; b < 60; ++b) {
        if (b >= 20 && b < 30) continue;
        for (int i = 0; i < 480; ++i) block[static_cast<size_t>(i)] = static_cast<float>(b * 480 + i) * 1e-4f;
        line.push(block.data(), 480, t0 + b * 10'000'000);
    }
    float out[256];
    ASSERT_TRUE(line.read(out, 256, t0 + 400'000'000));
    ASSERT_NEAR(out[0], 40 * 480 * 1e-4, 1e-3);
    ASSERT_NEAR(out[255], (40 * 480 + 255) * 1e-4, 1e-3);
    ASSERT_TRUE(line.read(out, 256, t0 + 250'000'000));     // in the pause: silence
    ASSERT_NEAR(out[100], 0.0, 1e-6);
    ASSERT_FALSE(line.read(out, 256, t0 + 700'000'000));    // not played yet
    PASS();
}

TEST(echo_goes_at_any_delay)
{
    for (double delay : {0.003, 0.06, 0.31}) {
        VoiceProcessor p({.echo = true, .noise = false, .gain = false});
        const auto far = speak(12.0, 7, 0.1f, 120.0);
        const auto mic = echoOf(far, delay, 0.5f, 11);
        const auto out = run(p, mic, &far);
        ASSERT_GT(db(mic, 8.0, 12.0) - db(out, 8.0, 12.0), 35.0);
        ASSERT_TRUE(p.stats().echoFound);
        ASSERT_NEAR(p.stats().echoDelaySeconds, delay, 0.012);
        ASSERT_GT(p.stats().echoLossDb, 10.0f);
    }
    PASS();
}

TEST(speaking_over_the_echo_is_heard)
{
    VoiceProcessor p({.echo = true, .noise = false, .gain = false});
    const auto far = speak(16.0, 7, 0.1f, 120.0);
    const auto here = speak(16.0, 23, 0.1f, 210.0);
    auto mic = echoOf(far, 0.05, 0.5f, 11);
    for (size_t i = 10 * kRate; i < 14 * kRate; ++i) mic[i] += here[i];
    const auto out = run(p, mic, &far);
    // Neither lost while both speak, nor the echo back when that is over.
    std::vector<float> alone(here.begin(), here.end());
    ASSERT_GT(db(out, 10.2, 14.0), db(alone, 10.2, 14.0) - 5.0);
    ASSERT_GT(db(mic, 14.3, 16.0) - db(out, 14.3, 16.0), 30.0);
    PASS();
}

TEST(a_moved_microphone_is_learnt_again)
{
    VoiceProcessor p({.echo = true, .noise = false, .gain = false});
    const auto far = speak(16.0, 7, 0.1f, 120.0);
    auto mic = echoOf(far, 0.05, 0.5f, 11);
    const auto moved = echoOf(far, 0.056, 0.3f, 12);
    std::copy(moved.begin() + 8 * kRate, moved.end(), mic.begin() + 8 * kRate);
    const auto out = run(p, mic, &far);
    ASSERT_GT(db(mic, 12.0, 16.0) - db(out, 12.0, 16.0), 30.0);
    PASS();
}

TEST(noise_goes_down_and_speech_stays)
{
    VoiceProcessor p({.echo = false, .noise = true, .gain = false});
    Random r{5};
    auto mic = speak(10.0, 9, 0.1f, 140.0);
    const auto clean = mic;
    std::fill(mic.begin(), mic.begin() + 3 * kRate, 0.0f);
    for (float& v : mic) v += 0.01f * r.next();
    const auto out = run(p, mic, nullptr);
    // Where the voice loses, if it does: low is what wind is taken for.
    const auto below = [](std::vector<float> x, float share) {
        float a = 0.0f, b = 0.0f;
        for (float& v : x) {
            a += share * (v - a);
            b += share * (a - b);
            v = b;
        }
        return x;
    };
    std::printf("  voice: all %.1f dB, was %.1f; under 300 Hz %.1f, was %.1f\n", db(out, 4.0, 10.0), db(clean, 4.0, 10.0),
                db(below(out, 0.039f), 4.0, 10.0), db(below(clean, 0.039f), 4.0, 10.0));
    ASSERT_GT(db(mic, 1.5, 3.0) - db(out, 1.5, 3.0), 14.0);
    ASSERT_NEAR(db(out, 4.0, 10.0), db(clean, 4.0, 10.0), 2.0);
    PASS();
}

TEST(quiet_and_loud_voices_come_out_alike)
{
    double level[2];
    int i = 0;
    for (float rms : {0.01f, 0.4f}) {
        VoiceProcessor p({.echo = false, .noise = false, .gain = true});
        Random r{5};
        auto mic = speak(16.0, 9, rms, 140.0);
        std::fill(mic.begin(), mic.begin() + kRate / 2, 0.0f);
        for (float& v : mic) v = std::clamp(v + 1e-4f * r.next(), -1.0f, 1.0f);
        const auto out = run(p, mic, nullptr);
        for (float v : out) ASSERT_TRUE(std::fabs(v) <= 0.95f);
        level[i++] = db(out, 12.0, 16.0);
        std::printf("  voice at %.2f: gain %.1f dB, out %.1f dB\n", rms, p.stats().gainDb, level[i - 1]);
    }
    ASSERT_NEAR(level[0], level[1], 5.0);
    ASSERT_NEAR(level[0], -23.0, 6.0);
    PASS();
}

TEST(all_off_is_the_same_sound_later)
{
    VoiceProcessor p({.echo = false, .noise = false, .gain = false});
    // (Quiet enough that the limiter, which is never off, has nothing to do.)
    auto mic = speak(3.0, 9, 0.03f, 140.0);
    for (float v : mic) ASSERT_LT(std::fabs(v), 0.8f);
    const auto out = run(p, mic, nullptr);
    // Nor is the high-pass at 60 Hz, which turns a voice's fundamental by some
    // 25 degrees: the output is compared with what that makes of the input.
    float was = 0.0f, high = 0.0f;
    for (float& v : mic) {
        high = 0.99218f * (high + v - was);
        was = v;
        v = high;
    }
    const auto late = static_cast<size_t>(std::lround(p.latencySeconds() * kRate));
    double off = 0.0, all = 0.0;
    for (size_t i = kRate; i + late < out.size(); ++i) {
        off += (out[i + late] - mic[i]) * (out[i + late] - mic[i]);
        all += mic[i] * mic[i];
    }
    ASSERT_LT(off, 1e-6 * all);
    PASS();
}

int main() { return runAllTests(); }
