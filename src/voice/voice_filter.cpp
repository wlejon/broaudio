#include "voice_filter.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numbers>

namespace broaudio::voice {

namespace {

constexpr float kNoiseFloor = 0.1f;             // noise is taken down 20 dB
constexpr float kWindFloor = 0.05f;             // wind 26
constexpr float kEchoFloor = 0.002f;            // echo 54 dB
constexpr float kEchoOver = 4.0f;               // the coupling is the least seen: allow for the usual
constexpr float kCouplingRise = 1.0037f;        // per block: 3 dB a second
constexpr float kNoiseRise = 1.0074f;           // per block, under what seems speech: 6 dB a second
constexpr int kNoiseFirst = 24;                // blocks whose mean is the first guess: 128 ms

constexpr int binOf(double hz) { return static_cast<int>(hz * kFft / 48000.0 + 0.5); }
constexpr int kVoiceLow = binOf(250.0), kVoiceHigh = binOf(4000.0);

// The exponential integral E1 (Abramowitz & Stegun 5.1.53, 5.1.56).
float expint(float x)
{
    if (x <= 1.0f) {
        const float p = -0.57721566f + x * (0.99999193f + x * (-0.24991055f + x * (0.05519968f + x * (-0.00976004f + x * 0.00107857f))));
        return p - std::log(x);
    }
    const float n = 0.250621f + x * (2.334733f + x);
    const float d = 1.681534f + x * (3.330657f + x);
    return std::exp(-x) / x * n / d;
}

} // namespace

VoiceFilter::VoiceFilter()
{
    for (int i = 0; i < kFft; ++i)
        window_[i] = static_cast<float>(std::sin(std::numbers::pi * (i + 0.5) / kFft));
    reset();
}

void VoiceFilter::reset()
{
    for (float* v : {inWas_, micWas_, tail_}) std::fill_n(v, kBlock, 0.0f);
    for (float* v : {errorSmooth_, micSmooth_, farSmooth_, echo_, noise_, present_, clean_, over_, absent_}) std::fill_n(v, kBins, 0.0f);
    clicks_.reset();
    howl_.reset();
    wind_.reset();
    room_.reset();
    // Nothing is known of the coupling: as loud here as it was played.
    for (float* v : {coupling_, couplingMic_, gain_}) std::fill_n(v, kBins, 1.0f);
    heard_ = speechHold_ = 0;
    noiseOut_ = echoShare_ = 0.0f;
    speech_ = false;
}

float VoiceFilter::random()
{
    seed_ = seed_ * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<int32_t>(seed_)) * (1.0f / 2147483648.0f);
}

// Gerkmann and Hendriks 2012: each bin's noise takes in as much of the block's
// power as the bin is likely to hold no speech.
void VoiceFilter::followNoise(const float* echoPower, bool roomKnown)
{
    if (heard_ < kNoiseFirst) {
        ++heard_;
        for (int k = 0; k < kBins; ++k) noise_[k] += (power_[k] - noise_[k]) / static_cast<float>(heard_);
        return;
    }
    constexpr float prior = 31.6f;              // speech is taken to be 15 dB over the noise
    for (int k = 0; k < kBins; ++k) {
        if (echoPower[k] > 0.3f * noise_[k]) continue;
        const float over = power_[k] / (noise_[k] + kTiny);
        const float there = 1.0f / (1.0f + (1.0f + prior) * std::exp(-std::min(over, 80.0f) * prior / (1.0f + prior)));
        present_[k] = 0.9f * present_[k] + 0.1f * there;
        const bool sure = present_[k] > 0.99f && there > 0.99f;
        if (sure || (roomKnown && power_[k] > noise_[k] && room_.power(k) > noise_[k])) {
            // A noise that got louder would be speech for ever: up, but at a
            // pace of its own and not by a share of the power, or a second of
            // speech without a pause would be most of the noise. What a room
            // still sounds with is speech too, however little it is.
            noise_[k] = std::min(std::max(noise_[k], kTiny) * kNoiseRise, power_[k]);
        } else {
            noise_[k] += 0.2f * (1.0f - there) * (power_[k] - noise_[k]);
        }
    }
}

// How likely each bin is without speech, by the last blocks: where the bin,
// the third of a kilohertz to each side and the whole voice are all near the
// noise, it is. (What is loud now says so for itself, in noiseGain.)
void VoiceFilter::findAbsent()
{
    constexpr int kWide = 8;
    // From -10 dB, no speech, to -5 dB, speech.
    const auto likely = [](float over) { return std::clamp(2.0f * std::log10(10.0f * over + 1e-6f), 0.0f, 1.0f); };
    float sums[kBins + 1];
    sums[0] = 0.0f;
    for (int k = 0; k < kBins; ++k) sums[k + 1] = sums[k] + over_[k];
    const auto mean = [&](int k, int side) {
        const int from = std::max(k - side, 0), to = std::min(k + side + 1, kBins);
        return (sums[to] - sums[from]) / static_cast<float>(to - from);
    };
    const float voice = likely((sums[kVoiceHigh] - sums[kVoiceLow]) / (kVoiceHigh - kVoiceLow));
    for (int k = 0; k < kBins; ++k)
        absent_[k] = std::min(1.0f - voice * likely(mean(k, 1)) * likely(mean(k, kWide)), 0.95f);
}

// Ephraim and Malah's log-spectral amplitude gain, its prior ratio carried
// over from the last block so that single bins do not twitter. `weigh`: towards
// the floor by how likely the bin holds no speech.
float VoiceFilter::noiseGain(int k, float unwanted, float floor, bool weigh)
{
    const float u = unwanted + kTiny;
    const float over = std::min(power_[k] / u, 1000.0f);
    const float prior = std::max(0.96f * clean_[k] / u + 0.04f * std::max(over - 1.0f, 0.0f), 0.003f);
    const float wiener = prior / (1.0f + prior);
    const float v = std::max(wiener * over, 1e-4f);
    const float g = std::min(wiener * std::exp(0.5f * expint(v)), 1.0f);
    clean_[k] = g * g * power_[k];
    if (!weigh) return std::max(g, floor);
    over_[k] = 0.7f * over_[k] + 0.3f * prior;
    const float speech = 1.0f / (1.0f + absent_[k] / (1.0f - absent_[k]) * (1.0f + prior) * std::exp(-std::min(v, 80.0f)));
    if (speech > 0.999f) return std::max(g, floor);
    return std::max(std::exp(speech * std::log(std::max(g, 1e-4f)) + (1.0f - speech) * std::log(floor)), floor);
}

void VoiceFilter::process(const float* in, const float* mic, const Echo& echo, bool takeEcho, bool takeNoise, float* out)
{
    const bool far = takeEcho && echo.echoable;
    if (far) {
        for (int i = 0; i < kBlock; ++i) {
            time_[i] = window_[i] * micWas_[i];
            time_[kBlock + i] = window_[kBlock + i] * mic[i];
        }
        fft_.forward(time_, micRe_, micIm_);
    }
    for (int i = 0; i < kBlock; ++i) {
        time_[i] = window_[i] * inWas_[i];
        time_[kBlock + i] = window_[kBlock + i] * in[i];
    }
    std::copy_n(mic, kBlock, micWas_);
    std::copy_n(in, kBlock, inWas_);
    fft_.forward(time_, re_, im_);
    for (int k = 0; k < kBins; ++k) power_[k] = re_[k] * re_[k] + im_[k] * im_[k];

    // The echo that is left.
    if (far) {
        for (int k = 0; k < kBins; ++k) {
            const float m = micRe_[k] * micRe_[k] + micIm_[k] * micIm_[k];
            errorSmooth_[k] += 0.4f * (power_[k] - errorSmooth_[k]);
            micSmooth_[k] += 0.4f * (m - micSmooth_[k]);
            farSmooth_[k] += 0.4f * (echo.echoable[k] - farSmooth_[k]);
            const float played = farSmooth_[k];
            if (echo.changed) coupling_[k] = couplingMic_[k];
            if (played > 100.0f * kTiny) {
                // Sound too quiet to be heard over the noise says how much
                // the coupling is at most, and that is what is taken from it.
                const auto follow = [&](float& c, float now) {
                    if (now < c) c += 0.3f * (now - c);
                    else c = std::min(c * kCouplingRise, now);
                };
                follow(couplingMic_[k], micSmooth_[k] / played);
                follow(coupling_[k], errorSmooth_[k] / played);
                coupling_[k] = std::min(coupling_[k], couplingMic_[k]);
            }
            echo_[k] = kEchoOver * coupling_[k] * std::max(played, echo.echoable[k]);
        }
    } else {
        std::fill_n(echo_, kBins, 0.0f);
        // (What the smoothers hold is forgotten, the coupling is not.)
        for (int k = 0; k < kBins; ++k) farSmooth_[k] *= 0.6f;
    }

    bool click = false;
    if (takeNoise) {
        click = clicks_.update(in, power_, noise_, speechHold_ > 0);
        howl_.update(power_);
        wind_.update(in, power_);
        room_.update(power_);
        findAbsent();
    }

    float voice = 0.0f, voiceNoise = 0.0f, voiceEcho = 0.0f;
    for (int k = kVoiceLow; k < kVoiceHigh; ++k) {
        const float howl = takeNoise ? howl_.gain(k) : 1.0f;
        voice += howl * howl * power_[k];
        // (A room's late sound is under the voice all the time, and speech all the same.)
        voiceNoise += noise_[k] + (takeNoise ? wind_.power(k) + 0.25f * room_.power(k) : 0.0f);
        voiceEcho += std::min(echo_[k], power_[k]);
    }
    echoShare_ = voiceEcho / (voice + kTiny);
    // Where nearly all of it is echo, the bins that seem not to be are what a
    // speaker adds of its own (its distortion): down with the others.
    const float whole = std::clamp(2.0f * (1.0f - echoShare_) + 0.1f, 0.0f, 1.0f);

    if (!click) followNoise(echo_, takeNoise);

    for (int k = 0; k < kBins; ++k) {
        const float noise = takeNoise ? noise_[k] : 0.0f;
        const float wind = takeNoise ? wind_.power(k) : 0.0f;
        // (Not the late sound: it is always under the voice, not only after it,
        // and this gain takes a share of the amplitude for a share of the power.
        // Its own follows below.)
        const float unwanted = noise + wind + echo_[k];
        float g = 1.0f;
        if (unwanted > kTiny) {
            float floor;
            if (echo_[k] > 0.0f) {
                const float mostlyEcho = echo_[k] / (unwanted + noise_[k] + kTiny);
                floor = std::max(kEchoFloor, (takeNoise ? kNoiseFloor : 1.0f) * (1.0f - mostlyEcho));
            } else {
                floor = std::sqrt((kNoiseFloor * kNoiseFloor * noise + kWindFloor * kWindFloor * wind) / unwanted);
            }
            g = noiseGain(k, unwanted, floor, takeNoise && echo_[k] <= noise_[k]);
            if (echo_[k] > noise_[k]) g *= whole;
        } else {
            clean_[k] = power_[k];
        }
        // Down at once, up over two or three blocks.
        gain_[k] = g < gain_[k] ? g : gain_[k] + 0.6f * (g - gain_[k]);
    }

    // Taken down more in one bin than in its neighbours it rings: a little of
    // each side.
    float before = gain_[0];
    // (The first bin too: a low voice's fundamental is in it.)
    for (int k = 0; k < kBins; ++k) {
        const float here = gain_[k];
        float g = 0.25f * before + 0.5f * here + 0.25f * gain_[std::min(k + 1, kBins - 1)];
        before = here;
        if (takeNoise) g *= howl_.gain(k) * room_.gain(k);
        // (A click is noise as well where its bin says so: not twice.)
        if (click) g = std::min(g, clicks_.gain(k));
        re_[k] *= g;
        im_[k] *= g;
    }

    const float keep = takeNoise ? kNoiseFloor : 1.0f;
    float noiseLeft = 0.0f;
    for (int k = 1; k < kBins - 1; ++k) {
        const float room = keep * keep * noise_[k];
        noiseLeft += room;
        if (echo_[k] <= noise_[k]) continue;
        const float missing = room - gain_[k] * gain_[k] * power_[k];
        if (missing <= 0.0f) continue;
        const float level = std::sqrt(1.5f * missing);      // uniform in both parts: a third each
        re_[k] += level * random();
        im_[k] += level * random();
    }

    fft_.inverse(re_, im_, time_);
    for (int i = 0; i < kBlock; ++i) {
        out[i] = tail_[i] + window_[i] * time_[i];
        tail_[i] = window_[kBlock + i] * time_[kBlock + i];
    }

    // Mean square of a windowed block, from its bins: both halves of the
    // spectrum, over N^2 and the window's half.
    constexpr float toMeanSquare = 2.0f / (0.5f * kFft * kFft);
    noiseOut_ = noiseLeft * toMeanSquare;

    const bool speaking = !click && heard_ >= kNoiseFirst && voice > 6.0f * voiceNoise && echoShare_ < 0.4f &&
                          voice * toMeanSquare > 1e-7f;
    if (speaking) speechHold_ = std::min(speechHold_ + 2, 24);
    else if (speechHold_ > 0) --speechHold_;
    speech_ = speaking && speechHold_ >= 6;
}

} // namespace broaudio::voice
