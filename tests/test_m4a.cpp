// MP4/M4A AAC decoding: loadAudioFile, loadAudioFileFromMemory and
// AudioFileStream over tests/fixtures/tone_stereo.m4a — ffmpeg's AAC-LC,
// 0.5 s, 44.1 kHz stereo, L = 440 Hz, R = 880 Hz at 0.5, with an edit list
// that trims the encoder's 1024 priming frames; over tone_he.m4a and
// tone_he_v2.m4a, whose top octave and second channel are made from a few
// numbers a frame; and AacDecoder itself, with what it refuses.

#include "test_harness.h"
#include "broaudio/codec/aac_decoder.h"
#include "broaudio/io/audio_file.h"
#include "broaudio/io/audio_stream.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace broaudio;

static const std::string kPath = std::string(BROAUDIO_TEST_FIXTURES) + "/tone_stereo.m4a";

static std::vector<uint8_t> fileBytes(const std::string& path)
{
    std::vector<uint8_t> out;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        uint8_t buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + n);
        fclose(f);
    }
    return out;
}

static double rms(const std::vector<float>& v, int ch, int offset, size_t from, size_t to)
{
    double s = 0;
    size_t n = 0;
    for (size_t i = from; i < to && i * ch + offset < v.size(); ++i, ++n) {
        const double x = v[i * ch + offset];
        s += x * x;
    }
    return n ? std::sqrt(s / n) : 0.0;
}

static double zeroCrossHz(const std::vector<float>& v, int ch, int offset, size_t from, size_t to, int rate)
{
    int c = 0;
    float prev = v[from * ch + offset];
    for (size_t i = from + 1; i < to; ++i) {
        const float x = v[i * ch + offset];
        if ((prev < 0 && x >= 0) || (prev >= 0 && x < 0)) ++c;
        prev = x;
    }
    return c / (2.0 * double(to - from) / rate);
}

static bool checkTone(const AudioFileData& d)
{
    if (!d.valid()) { std::printf("  decode failed: %s\n", d.error.c_str()); return false; }
    if (d.channels != 2 || d.sampleRate != 44100) return false;
    // The edit list trims the priming: exactly the 0.5 s that was encoded.
    if (d.numFrames != 22050) { std::printf("  frames %d\n", d.numFrames); return false; }
    const double l = rms(d.samples, 2, 0, 2000, 20000), r = rms(d.samples, 2, 1, 2000, 20000);
    const double hl = zeroCrossHz(d.samples, 2, 0, 2000, 20000, 44100);
    const double hr = zeroCrossHz(d.samples, 2, 1, 2000, 20000, 44100);
    std::printf("  rms L %.3f R %.3f, pitch L %.1f Hz R %.1f Hz\n", l, r, hl, hr);
    // The tone starts at the first frame: no priming silence left in front.
    const double head = rms(d.samples, 2, 0, 0, 256);
    size_t onset = 0;
    while (onset < size_t(d.numFrames) && std::fabs(d.samples[onset * 2]) < 0.05) ++onset;
    // And it runs to the last frame.
    // The encoder tapers the end: ffmpeg's own decoder reads 0.188 there too
    // (and 0.349 for the first 256), so both ends match it.
    const double tail = rms(d.samples, 2, 0, 22050 - 256, 22050);
    std::printf("  rms of the first 256 frames %.3f (onset at frame %zu), of the last 256 %.3f\n", head, onset, tail);
    return std::fabs(l - 0.3536) < 0.03 && std::fabs(r - 0.3536) < 0.03 &&
           std::fabs(hl - 440) < 5 && std::fabs(hr - 880) < 8 && std::fabs(head - 0.349) < 0.02 && onset < 8 && std::fabs(tail - 0.188) < 0.02;
}

TEST(load_file)
{
    ASSERT_TRUE(checkTone(loadAudioFile(kPath.c_str())));
    g_testsPassed++;
}

TEST(load_memory)
{
    const std::vector<uint8_t> bytes = fileBytes(kPath);
    ASSERT_TRUE(!bytes.empty());
    ASSERT_TRUE(checkTone(loadAudioFileFromMemory(bytes.data(), bytes.size())));
    g_testsPassed++;
}

TEST(stream_and_seek)
{
    const AudioFileData whole = loadAudioFile(kPath.c_str());
    ASSERT_TRUE(whole.valid());

    AudioFileStream s;
    ASSERT_TRUE(s.open(kPath.c_str()));
    ASSERT_EQ(s.channels(), 2);
    ASSERT_EQ(s.sampleRate(), 44100);
    ASSERT_EQ(s.totalFrames(), uint64_t(22050));

    // Streamed in odd-sized chunks, the same samples as the whole decode.
    std::vector<float> got;
    std::vector<float> buf(777 * 2);
    for (;;) {
        const int n = s.readFrames(buf.data(), 777);
        if (n <= 0) break;
        got.insert(got.end(), buf.begin(), buf.begin() + n * 2);
    }
    ASSERT_EQ(got.size(), whole.samples.size());
    double maxDiff = 0;
    for (size_t i = 0; i < got.size(); ++i) maxDiff = std::fmax(maxDiff, std::fabs(got[i] - whole.samples[i]));
    ASSERT_TRUE(maxDiff < 1e-6);

    // A seek lands on the frame asked for (decoded from two packets before it).
    for (uint64_t at : {uint64_t(0), uint64_t(1), uint64_t(5000), uint64_t(11025), uint64_t(22049)}) {
        ASSERT_TRUE(s.seekToFrame(at));
        const int n = s.readFrames(buf.data(), 512);
        ASSERT_EQ(n, static_cast<int>(std::min<uint64_t>(512, 22050 - at)));
        double d = 0;
        for (int i = 0; i < n * 2; ++i) d = std::fmax(d, std::fabs(buf[i] - whole.samples[at * 2 + i]));
        if (d > 2e-3) std::printf("  seek to %llu: max diff %f\n", static_cast<unsigned long long>(at), d);
        ASSERT_TRUE(d < 2e-3);
    }
    ASSERT_FALSE(s.seekToFrame(22051));
    ASSERT_TRUE(s.seekToStart());
    ASSERT_EQ(s.readFrames(buf.data(), 10), 10);
    g_testsPassed++;
}

TEST(not_aac)
{
    // An MP4 that is not one: a clear error, not a crash.
    const std::vector<uint8_t> bytes = {0, 0, 0, 16, 'f', 't', 'y', 'p', 'M', '4', 'A', ' ', 0, 0, 0, 0};
    AudioFileData d = loadAudioFileFromMemory(bytes.data(), bytes.size());
    ASSERT_FALSE(d.valid());
    ASSERT_FALSE(d.error.empty());
    g_testsPassed++;
}

// How strong the sine of `hz` is in one channel.
static double toneAt(const AudioFileData& d, int channel, double hz)
{
    double re = 0, im = 0;
    const int from = 4800, n = 14400;
    for (int i = 0; i < n; ++i) {
        const double a = 2 * 3.14159265358979 * hz * i / d.sampleRate, w = 1 - std::cos(2 * 3.14159265358979 * i / n);
        const double x = w * d.samples[static_cast<size_t>(from + i) * static_cast<size_t>(d.channels) + static_cast<size_t>(channel)];
        re += x * std::cos(a);
        im += x * std::sin(a);
    }
    return 2 * std::hypot(re, im) / n;
}

// Left 440 Hz at 0.4, right 880 Hz at 0.4, and something at 0.1 past what the
// core carries: the replicated octave. Encoded from 0.6 s at 48 kHz.
TEST(high_efficiency)
{
    for (const char* name : {"/tone_he.m4a", "/tone_he_v2.m4a"}) {
        const AudioFileData d = loadAudioFile((std::string(BROAUDIO_TEST_FIXTURES) + name).c_str());
        ASSERT_TRUE(d.valid());
        ASSERT_EQ(d.channels, 2);
        ASSERT_EQ(d.sampleRate, 48000);
        ASSERT_EQ(d.numFrames, 28800);
        const double own[2] = {toneAt(d, 0, 440), toneAt(d, 1, 880)}, others[2] = {toneAt(d, 0, 880), toneAt(d, 1, 440)};
        double top = 0;
        for (int hz = 9500; hz < 14500; hz += 2) top = std::fmax(top, toneAt(d, 0, hz));
        std::printf("  %s: own %.3f %.3f, the other's %.3f %.3f, top %.3f\n", name, own[0], own[1], others[0], others[1], top);
        for (int c = 0; c < 2; ++c) {
            ASSERT_TRUE(std::fabs(own[c] - 0.4) < 0.06);
            ASSERT_TRUE(others[c] < 0.05);
        }
        ASSERT_TRUE(top > 0.003 && top < 0.2);

        // From the middle it is what it was from the start, but for where the
        // replicated noise and sines were in their turn.
        AudioFileStream s;
        ASSERT_TRUE(s.open((std::string(BROAUDIO_TEST_FIXTURES) + name).c_str()));
        ASSERT_TRUE(s.seekToFrame(15000));
        AudioFileData tail = d;
        tail.samples.resize(12000 * 2);
        ASSERT_EQ(s.readFrames(tail.samples.data(), 12000), 12000);
        double apart = 0;
        for (size_t i = 0; i < tail.samples.size(); ++i) apart = std::fmax(apart, std::fabs(tail.samples[i] - d.samples[30000 + i]));
        std::printf("  after a seek: %.4f apart at most\n", apart);
        ASSERT_TRUE(apart < 0.05);
    }
    g_testsPassed++;
}

// Two seconds of a sine from 0, 440 Hz, encoded by macOS, whose padding is a
// remark (iTunSMPB): the sound is where it was, over the core and past the
// delay of its band replication.
TEST(padding_in_a_remark)
{
    const AudioFileData d = loadAudioFile((std::string(BROAUDIO_TEST_FIXTURES) + "/tone_he_padded.m4a").c_str());
    ASSERT_TRUE(d.valid());
    ASSERT_EQ(d.numFrames, 96000);
    double s = 0, c = 0;
    for (int i = 24000; i < 72000; ++i) {
        const double a = 2 * 3.14159265358979 * 440 * i / 48000;
        s += d.samples[static_cast<size_t>(i) * 2] * std::sin(a);
        c += d.samples[static_cast<size_t>(i) * 2] * std::cos(a);
    }
    const double ms = std::atan2(c, s) / (2 * 3.14159265358979 * 0.44);
    std::printf("  %.3f ms out\n", ms);
    ASSERT_TRUE(std::fabs(ms) < 0.1);
    g_testsPassed++;
}

TEST(what_is_refused)
{
    const auto why = [](std::vector<uint8_t> config) {
        std::string error;
        return AacDecoder::create(config.data(), config.size(), &error) ? std::string("made") : error;
    };
    ASSERT_EQ(why({0x12, 0x10}), std::string("made"));                             // LC, 44.1 kHz, stereo
    ASSERT_TRUE(why({0x0a, 0x10}).find("Main") != std::string::npos);
    ASSERT_TRUE(why({0x12, 0x14}).find("960") != std::string::npos);
    ASSERT_TRUE(why({}).find("no AAC configuration") != std::string::npos);

    // A damaged packet gives no sound, says so, and is forgotten.
    const uint8_t config[2] = {0x12, 0x10}, damaged[4] = {0x21, 0xff, 0xff, 0xff};   // a pair that breaks off
    const auto dec = AacDecoder::create(config, 2);
    std::vector<float> out;
    ASSERT_FALSE(dec->decode(damaged, 4, out));
    ASSERT_FALSE(dec->decode(damaged, 0, out));
    ASSERT_TRUE(out.empty());
    g_testsPassed++;
}

int main() { return runAllTests(); }
