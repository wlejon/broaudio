#include "voice_gain.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace broaudio::voice {

namespace {

constexpr float kBlockSeconds = kBlock / 48000.0f;
constexpr float kTargetDb = -18.0f;             // of the loud parts, which level_ follows: some 3 dB over speech as a whole
constexpr float kMostDb = 30.0f, kLeastDb = -24.0f;
constexpr float kNoiseMostDb = -52.0f;          // the noise is not lifted over this
constexpr float kUpDb = 6.0f * kBlockSeconds;   // a second's worth of 6 dB
constexpr float kDownDb = 24.0f * kBlockSeconds;
constexpr float kPeak = 0.89f;                  // -1 dBFS

float dbOfPower(float p) { return 10.0f * std::log10(p + 1e-12f); }

} // namespace

void VoiceGain::reset()
{
    gainDb_ = level_ = 0.0f;
    applied_ = limit_ = 1.0f;
    std::fill(std::begin(held_), std::end(held_), 0.0f);
}

void VoiceGain::process(float* x, bool on, bool speech, float noise)
{
    if (on && speech) {
        float power = 0.0f;
        for (int i = 0; i < kBlock; ++i) power += x[i] * x[i];
        power /= kBlock;
        // The loud parts say how loud a voice is: up fast, down slowly.
        const float a = power > level_ ? 0.05f : 0.006f;
        level_ = level_ == 0.0f ? power : level_ + a * (power - level_);
        const float most = std::clamp(kNoiseMostDb - dbOfPower(noise), 0.0f, kMostDb);
        const float want = std::clamp(kTargetDb - dbOfPower(level_), kLeastDb, most);
        // (Within a decibel is right.)
        if (want > gainDb_ + 1.0f) gainDb_ += kUpDb;
        else if (want < gainDb_ - 1.0f) gainDb_ -= kDownDb;
    } else if (!on) {
        gainDb_ += std::clamp(-gainDb_, -kDownDb, kDownDb);
        level_ = 0.0f;
    }

    const float gain = std::pow(10.0f, gainDb_ / 20.0f);
    float peak = 0.0f;
    for (int i = 0; i < kBlock; ++i) {
        const float g = applied_ + (gain - applied_) * static_cast<float>(i + 1) / kBlock;
        x[i] *= g;
        peak = std::max(peak, std::fabs(x[i]));
    }
    applied_ = gain;

    // By the end of the block that goes out now the limiter is where the next
    // one needs it.
    float waiting = 0.0f;
    for (float v : held_) waiting = std::max(waiting, std::fabs(v));
    const float needNext = peak > kPeak ? kPeak / peak : 1.0f;
    const float needNow = waiting > kPeak ? kPeak / waiting : 1.0f;
    const float back = std::min(1.0f, limit_ * 1.03f);          // 50 dB a second
    const float to = std::min({needNext, needNow, back});
    for (int i = 0; i < kBlock; ++i) {
        const float g = limit_ + (to - limit_) * static_cast<float>(i + 1) / kBlock;
        const float y = held_[i] * g;
        held_[i] = x[i];
        x[i] = std::clamp(y, -1.0f, 1.0f);
    }
    limit_ = to;
}

} // namespace broaudio::voice
