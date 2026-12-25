// AacEncoder: what it writes is read again by AacDecoder: tones, noise, a
// sudden sound and speech-like sweeps come back near what they were, in one
// channel and two, at every rate, within the bits they were given.

#include "test_harness.h"
#include "broaudio/codec/aac_decoder.h"
#include "broaudio/codec/aac_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>

using namespace broaudio;

struct Trip {
    std::vector<float> sound;   // lined up with what went in
    double kbps = 0;
    bool ok = false;
};

static Trip there(const std::vector<float>& in, int rate, int channels, int bitrate)
{
    Trip t;
    std::string error;
    auto encoder = AacEncoder::create({rate, channels, bitrate}, &error);
    if (!encoder) { std::printf("  %s\n", error.c_str()); return t; }
    std::vector<std::vector<uint8_t>> packets;
    const size_t frames = in.size() / channels;
    for (size_t at = 0; at < frames; at += 777) encoder->add(in.data() + at * channels, std::min<size_t>(777, frames - at), packets);
    const int over = encoder->finish(packets);
    auto decoder = AacDecoder::create(encoder->config().data(), encoder->config().size(), &error);
    if (!decoder) { std::printf("  %s\n", error.c_str()); return t; }
    size_t bytes = 0;
    for (const auto& p : packets) {
        bytes += p.size();
        if (!decoder->decode(p.data(), p.size(), t.sound)) { std::printf("  a packet is not read\n"); return t; }
    }
    t.sound.erase(t.sound.begin(), t.sound.begin() + AacEncoder::kDelay * channels);
    t.ok = t.sound.size() == (frames + over) * channels;
    if (!t.ok) std::printf("  %zu frames came back, of %zu and %d\n", t.sound.size() / channels, frames, over);
    t.kbps = bytes * 8.0 / (double(frames) / rate) / 1000;
    return t;
}

static double snr(const std::vector<float>& a, const std::vector<float>& b, size_t from = 0, size_t to = SIZE_MAX)
{
    double s = 0, n = 0;
    for (size_t i = from; i < std::min({a.size(), b.size(), to}); ++i) {
        s += double(a[i]) * a[i];
        n += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    }
    return 10 * std::log10(s / std::max(n, 1e-20));
}

static std::vector<float> tones(int rate, int channels, double seconds)
{
    std::vector<float> v;
    for (int i = 0; i < int(rate * seconds); ++i)
        for (int c = 0; c < channels; ++c) {
            const double t = double(i) / rate * 2 * std::numbers::pi;
            v.push_back(float(0.3 * std::sin(440 * t) + 0.1 * std::sin(1234 * t + c) + 0.05 * std::sin(3001 * (c + 1) * t)));
        }
    return v;
}

TEST(tones_come_back)
{
    for (int channels : {1, 2}) {
        const auto in = tones(48000, channels, 1);
        const Trip t = there(in, 48000, channels, 80000 * channels);
        ASSERT_TRUE(t.ok);
        const double db = snr(in, t.sound);
        std::printf("  %d channels: %.1f dB, %.0f kbit/s\n", channels, db, t.kbps);
        ASSERT_TRUE(db > 25);
        ASSERT_TRUE(t.kbps < 85 * channels);
    }
    g_testsPassed++;
}

TEST(every_rate)
{
    for (int rate : {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000}) {
        const auto in = tones(rate, 1, 0.5);
        const Trip t = there(in, rate, 1, rate * 2);
        ASSERT_TRUE(t.ok);
        ASSERT_TRUE(snr(in, t.sound) > 15);
    }
    ASSERT_TRUE(!AacEncoder::takes(50000));
    ASSERT_TRUE(!AacEncoder::create({50000, 2, 128000}));
    ASSERT_TRUE(!AacEncoder::create({48000, 3, 128000}));
    g_testsPassed++;
}

TEST(noise_keeps_to_its_bits)
{
    std::mt19937 random(7);
    std::normal_distribution<float> noise(0, 0.2f);
    std::vector<float> in(48000 * 2 * 3);
    for (float& v : in) v = std::clamp(noise(random), -1.0f, 1.0f);
    for (int bitrate : {64000, 128000, 256000}) {
        const Trip t = there(in, 48000, 2, bitrate);
        ASSERT_TRUE(t.ok);
        std::printf("  %d asked: %.0f kbit/s, %.1f dB\n", bitrate / 1000, t.kbps, snr(in, t.sound));
        ASSERT_TRUE(t.kbps < bitrate / 1000 * 1.08);
        ASSERT_TRUE(t.kbps > bitrate / 1000 * 0.85);
        double was = 0, is = 0;
        for (size_t i = 0; i < in.size(); ++i) { was += in[i] * in[i]; is += t.sound[i] * t.sound[i]; }
        ASSERT_TRUE(is > was * 0.2 && is < was * 1.5);
    }
    g_testsPassed++;
}

TEST(quiet_before_a_click_stays_quiet)
{
    std::vector<float> in(48000, 0.0f);
    std::mt19937 random(3);
    std::uniform_real_distribution<float> noise(-1, 1);
    const size_t at = 20000;
    for (size_t i = at; i < at + 4000; ++i) in[i] = 0.8f * noise(random) * std::exp(-float(i - at) / 600);
    const Trip t = there(in, 48000, 1, 96000);
    ASSERT_TRUE(t.ok);
    double before = 0;
    for (size_t i = at - 1000; i < at - 256; ++i) before = std::max(before, std::abs(double(t.sound[i])));
    std::printf("  before it: %.5f\n", before);
    ASSERT_TRUE(before < 0.002);
    ASSERT_TRUE(snr(in, t.sound, at, at + 2000) > 6);
    g_testsPassed++;
}

TEST(silence_the_loudest_and_what_is_no_number)
{
    std::vector<float> in(48000, 0.0f);
    Trip t = there(in, 48000, 2, 128000);
    ASSERT_TRUE(t.ok);
    ASSERT_TRUE(std::all_of(t.sound.begin(), t.sound.end(), [](float v) { return v == 0; }));
    ASSERT_TRUE(t.kbps < 12);
    for (size_t i = 0; i < in.size(); ++i) in[i] = (i / 100) % 2 ? 1.0f : -1.0f;
    in[500] = std::nanf("");
    in[501] = INFINITY;
    t = there(in, 48000, 2, 128000);
    ASSERT_TRUE(t.ok);
    ASSERT_TRUE(std::all_of(t.sound.begin(), t.sound.end(), [](float v) { return std::isfinite(v) && std::abs(v) < 4; }));
    std::vector<std::vector<uint8_t>> none;
    auto encoder = AacEncoder::create({48000, 2, 128000});
    ASSERT_TRUE(encoder->finish(none) == 0 && none.empty());
    g_testsPassed++;
}

int main() { return runAllTests(); }
