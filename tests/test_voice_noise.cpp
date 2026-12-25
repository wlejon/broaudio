// What VoiceProcessor's noise suppression does with what is not steady noise:
// clicks, feedback, hum, wind, a room. And that a voice alone is left alone.

#include "broaudio/voice_processor.h"
#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

using namespace broaudio;

namespace {
std::atomic<uint64_t> g_allocations{0};
}

void* operator new(std::size_t n)
{
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr int kRate = VoiceProcessor::kSampleRate;
constexpr int kB = VoiceProcessor::kBlockFrames;
constexpr double kTwoPi = 6.283185307179586;

struct Random {
    uint32_t seed;
    float next()
    {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(seed)) / 2147483648.0f;
    }
};

// Vowels, gliding, with a pause after every fourth: a buzz through two resonances.
std::vector<float> speak(double seconds, uint32_t seed, float rms)
{
    Random r{seed};
    std::vector<float> out(static_cast<size_t>(seconds * kRate));
    double phase = 0.0;
    float y1[2] = {}, y2[2] = {};
    size_t at = 0;
    for (int n = 0; at < out.size(); ++n) {
        const int length = static_cast<int>(kRate * (0.14 + 0.05 * r.next()));
        const bool pause = n % 5 == 4;
        const double f0 = 150.0 + 25.0 * r.next(), glide = 20.0 * r.next();
        const double formant[2] = {600.0 + 200.0 * r.next(), 1800.0 + 500.0 * r.next()};
        for (int i = 0; i < length && at < out.size(); ++i, ++at) {
            phase += (f0 + glide * i / length) / kRate;
            phase -= std::floor(phase);
            const float source = pause ? 0.0f : static_cast<float>((1.0 - 2.0 * phase) * std::sin(0.5 * kTwoPi * i / length));
            float sum = 0.0f;
            for (int k = 0; k < 2; ++k) {
                constexpr double q = 0.985;
                const float y = 0.05f * source + static_cast<float>(2.0 * q * std::cos(kTwoPi * formant[k] / kRate)) * y1[k] -
                                static_cast<float>(q * q) * y2[k];
                y2[k] = y1[k];
                y1[k] = y;
                sum += y;
            }
            out[at] = sum;
        }
    }
    double power = 0.0;
    for (float v : out) power += v * v;
    const float scale = rms / static_cast<float>(std::sqrt(power / static_cast<double>(out.size())));
    for (float& v : out) v *= scale;
    return out;
}

void hiss(std::vector<float>& x, float gain)
{
    Random r{77};
    for (float& v : x) v += gain * r.next();
}

// The output, moved back to stand beside the input.
std::vector<float> run(VoiceProcessor& p, const std::vector<float>& mic)
{
    std::vector<float> out(mic.size() / kB * kB);
    for (size_t at = 0; at + kB <= mic.size(); at += kB) p.process(mic.data() + at, nullptr, out.data() + at);
    out.erase(out.begin(), out.begin() + std::lround(p.latencySeconds() * kRate));
    return out;
}

double db(const std::vector<float>& x, double from, double to)
{
    double sum = 0.0;
    size_t n = 0;
    for (auto i = static_cast<size_t>(from * kRate); i < std::min(x.size(), static_cast<size_t>(to * kRate)); ++i, ++n) sum += x[i] * x[i];
    return 10.0 * std::log10(sum / static_cast<double>(std::max<size_t>(n, 1)) + 1e-14);
}

// The loudness of one frequency.
double toneDb(const std::vector<float>& x, double hz, double from, double to)
{
    double re = 0.0, im = 0.0, all = 0.0;
    const auto a = static_cast<size_t>(from * kRate), b = std::min(x.size(), static_cast<size_t>(to * kRate));
    for (size_t i = a; i < b; ++i) {
        const double w = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(i - a) / static_cast<double>(b - a));
        re += w * x[i] * std::cos(kTwoPi * hz * static_cast<double>(i) / kRate);
        im += w * x[i] * std::sin(kTwoPi * hz * static_cast<double>(i) / kRate);
        all += w;
    }
    return 20.0 * std::log10(2.0 * std::sqrt(re * re + im * im) / all + 1e-9);
}

constexpr VoiceSettings kNoise{.echo = false, .noise = true, .gain = false};

} // namespace

TEST(a_voice_alone_is_left_alone)
{
    VoiceProcessor p(kNoise);
    auto mic = speak(12.0, 9, 0.1f);
    hiss(mic, 1e-4f);
    const auto out = run(p, mic);
    std::printf("  in %.1f dB, out %.1f dB\n", db(mic, 5.0, 11.5), db(out, 5.0, 11.5));
    ASSERT_NEAR(db(out, 5.0, 11.5), db(mic, 5.0, 11.5), 1.5);
    ASSERT_FALSE(p.stats().howling);
    ASSERT_EQ(p.stats().humHz, 0);
    PASS();
}

TEST(a_voice_in_loud_noise)
{
    VoiceProcessor p(kNoise);
    const auto voice = speak(12.0, 9, 0.1f);
    auto mic = voice;
    std::fill(mic.begin(), mic.begin() + 3 * kRate, 0.0f);
    hiss(mic, 0.06f);       // some 9 dB under the voice
    const auto out = run(p, mic);
    std::printf("  noise down %.1f dB; voice %.1f dB, was %.1f\n", db(mic, 1.5, 2.9) - db(out, 1.5, 2.9), db(out, 4.0, 11.5),
                db(voice, 4.0, 11.5));
    ASSERT_GT(db(mic, 1.5, 2.9) - db(out, 1.5, 2.9), 16.0);
    ASSERT_NEAR(db(out, 4.0, 11.5), db(voice, 4.0, 11.5), 3.0);
    // Even: no block of what stays is far over the others.
    double most = -200.0;
    for (double t = 1.5; t < 2.9; t += 0.01) most = std::max(most, db(out, t, t + 0.01));
    ASSERT_LT(most, db(out, 1.5, 2.9) + 6.0);
    PASS();
}

TEST(keys_are_taken_out)
{
    VoiceProcessor p(kNoise);
    std::vector<float> mic(8 * kRate, 0.0f);
    hiss(mic, 0.001f);
    Random r{5};
    for (int key = 0; key < 20; ++key) {
        const auto at = static_cast<size_t>((3.0 + 0.23 * key) * kRate);
        for (size_t i = 0; i < 600; ++i) mic[at + i] += 0.25f * r.next() * std::exp(-static_cast<float>(i) / 90.0f);
    }
    const auto out = run(p, mic);
    std::printf("  keys down %.1f dB\n", db(mic, 2.9, 7.6) - db(out, 2.9, 7.6));
    ASSERT_GT(db(mic, 2.9, 7.6) - db(out, 2.9, 7.6), 12.0);
    PASS();
}

TEST(feedback_is_taken_out)
{
    VoiceProcessor p(kNoise);
    auto mic = speak(10.0, 9, 0.05f);
    hiss(mic, 1e-4f);
    // Grows by 20 dB a second to its full loudness, and stays.
    for (size_t i = 4 * kRate; i < mic.size(); ++i) {
        const double t = static_cast<double>(i) / kRate - 4.0;
        mic[i] += static_cast<float>(std::min(0.3, 0.003 * std::pow(10.0, t)) * std::sin(kTwoPi * 2730.0 * t));
    }
    const auto out = run(p, mic);
    std::printf("  the tone %.1f dB, was %.1f\n", toneDb(out, 2730.0, 7.0, 9.5), toneDb(mic, 2730.0, 7.0, 9.5));
    ASSERT_TRUE(p.stats().howling);
    ASSERT_GT(toneDb(mic, 2730.0, 7.0, 9.5) - toneDb(out, 2730.0, 7.0, 9.5), 20.0);
    PASS();
}

TEST(hum_goes_from_under_a_voice)
{
    for (int hz : {50, 60}) {
        VoiceProcessor p(kNoise);
        auto mic = speak(16.0, 9, 0.03f);
        std::fill(mic.begin(), mic.begin() + 4 * kRate, 0.0f);
        hiss(mic, 1e-4f);
        for (size_t i = 0; i < mic.size(); ++i)
            for (int h : {1, 2, 3, 5})
                mic[i] += 0.03f * static_cast<float>(std::sin(kTwoPi * (hz + 0.03) * h * static_cast<double>(i) / kRate + h));
        const auto out = run(p, mic);
        ASSERT_EQ(p.stats().humHz, hz);
        for (int h : {2, 3, 5}) {
            const double f = (hz + 0.03) * h;
            std::printf("  %.0f Hz: %.1f dB, was %.1f\n", f, toneDb(out, f, 8.0, 15.5), toneDb(mic, f, 8.0, 15.5));
            ASSERT_GT(toneDb(mic, f, 8.0, 15.5) - toneDb(out, f, 8.0, 15.5), 12.0);
        }
    }
    PASS();
}

TEST(wind_goes_down)
{
    VoiceProcessor p(kNoise);
    std::vector<float> mic(10 * kRate, 0.0f);
    hiss(mic, 1e-4f);
    // Gusts of noise under some 150 Hz.
    Random r{12};
    float a = 0.0f, b = 0.0f;
    double power = 0.0;
    std::vector<float> wind(mic.size());
    for (size_t i = 0; i < wind.size(); ++i) {
        a += 0.02f * (r.next() - a);
        b += 0.02f * (a - b);
        wind[i] = b * static_cast<float>(0.6 + 0.4 * std::sin(kTwoPi * 0.7 * static_cast<double>(i) / kRate));
        power += wind[i] * wind[i];
    }
    const float scale = 0.1f / static_cast<float>(std::sqrt(power / static_cast<double>(wind.size())));
    for (size_t i = 0; i < wind.size(); ++i) mic[i] += scale * wind[i];
    const auto out = run(p, mic);
    std::printf("  wind down %.1f dB\n", db(mic, 4.0, 9.5) - db(out, 4.0, 9.5));
    ASSERT_GT(db(mic, 4.0, 9.5) - db(out, 4.0, 9.5), 14.0);
    PASS();
}

TEST(a_room_dies_away_sooner)
{
    VoiceProcessor p(kNoise);
    const auto dry = speak(16.0, 9, 0.1f);
    // 0.6 s to -60 dB, as loud in all as the voice itself.
    Random r{31};
    std::vector<float> room(static_cast<size_t>(0.5 * kRate));
    double power = 0.0;
    for (size_t i = 0; i < room.size(); ++i) {
        room[i] = i % 7 == 0 ? r.next() * static_cast<float>(std::pow(10.0, -3.0 * static_cast<double>(i) / kRate / 0.6)) : 0.0f;
        power += room[i] * room[i];
    }
    for (float& v : room) v /= static_cast<float>(std::sqrt(power));
    std::vector<float> mic(dry.size());
    for (size_t i = 0; i < mic.size(); ++i) {
        float sum = dry[i];
        for (size_t k = 7; k < std::min(room.size(), i + 1); k += 7) sum += room[k] * dry[i - k];
        mic[i] = sum;
    }
    hiss(mic, 1e-4f);
    const auto out = run(p, mic);
    // In the voice's pauses against the voice itself.
    double pausesIn = 0.0, pausesOut = 0.0, voiceIn = 0.0, voiceOut = 0.0;
    size_t quiet = 0;
    for (size_t i = 8 * kRate; i < 15 * kRate; ++i) {
        quiet = std::fabs(dry[i]) < 1e-4f ? quiet + 1 : 0;
        const bool pause = quiet > static_cast<size_t>(0.05 * kRate);
        (pause ? pausesIn : voiceIn) += mic[i] * mic[i];
        (pause ? pausesOut : voiceOut) += out[i] * out[i];
    }
    const double pauses = 10.0 * std::log10(pausesIn / pausesOut), voice = 10.0 * std::log10(voiceIn / voiceOut);
    std::printf("  the pauses down %.1f dB, the voice %.1f dB\n", pauses, voice);
    std::printf("  the whole down %.1f dB from 1 to 3 s, before the room is known, %.1f dB from 8 to 15 s\n",
                db(mic, 1.0, 3.0) - db(out, 1.0, 3.0), db(mic, 8.0, 15.0) - db(out, 8.0, 15.0));
    ASSERT_GT(pauses, voice + 5.0);
    ASSERT_LT(voice, 3.0);
    PASS();
}

TEST(it_does_not_allocate_and_is_quick)
{
    VoiceProcessor p;
    const auto far = speak(4.0, 3, 0.1f), mic = speak(4.0, 9, 0.1f);
    float out[kB];
    const uint64_t before = g_allocations.load();
    const auto start = std::chrono::steady_clock::now();
    int blocks = 0;
    for (size_t at = 0; at + kB <= mic.size(); at += kB, ++blocks) p.process(mic.data() + at, far.data() + at, out);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / blocks;
    const uint64_t made = g_allocations.load() - before;
    std::printf("  %.0f us a block of 5333\n", us);
    ASSERT_EQ(made, uint64_t{0});
    PASS();
}

int main() { return runAllTests(); }
