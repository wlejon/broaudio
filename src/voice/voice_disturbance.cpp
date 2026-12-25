#include "voice_disturbance.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace broaudio::voice {

// ---------------------------------------------------------------------------
// Clicks
// ---------------------------------------------------------------------------

bool Clicks::update(const float* in, const float* power, const float* noise, bool speech)
{
    constexpr int kLow = 21, kHigh = 128;       // 2 to 12 kHz
    constexpr float kQuiet = 32 * 1e-8f;        // a part's energy at -80 dBFS

    // How much the loudest part is over the quieter half of those before.
    // The differences of samples: no hum or bass in it.
    float sorted[kBefore];
    std::copy_n(before_, kBefore, sorted);
    std::nth_element(sorted, sorted + kBefore / 2, sorted + kBefore);
    const float usualPart = sorted[kBefore / 2];
    float loudest = 0.0f;
    for (int p = 0; p < kParts; ++p) {
        float sum = 0.0f;
        for (int i = p * kBlock / kParts; i < (p + 1) * kBlock / kParts; ++i) {
            const float d = in[i] - was_;
            was_ = in[i];
            sum += d * d;
        }
        loudest = std::max(loudest, sum);
        before_[at_] = sum;
        at_ = (at_ + 1) % kBefore;
    }

    if (left_ == 0 && loudest > 30.0f * usualPart + kQuiet) {
        float sum = 0.0f, logs = 0.0f, usual = 0.0f;
        for (int k = kLow; k < kHigh; ++k) {
            sum += power[k];
            logs += std::log(power[k] + kTiny);
            usual += usual_[k];
        }
        const float mean = sum / (kHigh - kLow);
        const float flat = std::exp(logs / (kHigh - kLow)) / (mean + kTiny);
        if (flat > 0.25f && sum > 10.0f * usual) left_ = kLasts;
    }
    if (left_ == 0) {
        for (int k = 0; k < kBins; ++k) usual_[k] += (power[k] > usual_[k] ? 0.1f : 0.3f) * (power[k] - usual_[k]);
        return false;
    }

    --left_;
    const float least = speech ? 0.35f : 0.06f;
    const int from = speech ? 16 : 0;
    for (int k = 0; k < kBins; ++k) {
        const float allowed = 2.0f * usual_[k] + noise[k];
        gain_[k] = k < from ? 1.0f : std::clamp(std::sqrt(allowed / (power[k] + kTiny)), least, 1.0f);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Howl
// ---------------------------------------------------------------------------

void Howl::reset()
{
    std::fill(std::begin(gain_), std::end(gain_), 1.0f);
    for (int16_t* v : {seen_, next_, hold_}) std::fill_n(v, kBins, int16_t{0});
    found_ = false;
}

void Howl::update(const float* power)
{
    constexpr int kFirst = 8, kLast = 200;      // 750 Hz to 19 kHz; lower, half of it cannot be told from it
    constexpr float kLevel = 0.25f;             // a bin's power, of a tone at -50 dBFS
    constexpr int kSure = 94, kMost = 140;      // two for each block it is there
    constexpr int kHold = 375;                  // blocks: 2 s
    constexpr float kDown = 0.03f;

    float all = 0.0f;
    for (int k = kFirst; k <= kLast; ++k) all += power[k];
    const auto around = [&](int k) { return k < 1 || k + 1 >= kBins ? 0.0f : power[k - 1] + power[k] + power[k + 1]; };

    std::fill(std::begin(next_), std::end(next_), int16_t{0});
    for (int k = kFirst; k <= kLast; ++k) {
        const int16_t was = std::max({seen_[k - 1], seen_[k], seen_[k + 1]});
        next_[k] = static_cast<int16_t>(std::max(seen_[k] - 1, 0));
        if (power[k] < kLevel || power[k] < power[k - 1] || power[k] < power[k + 1]) continue;
        const float peak = around(k);
        const float others = std::max(all - peak, 0.0f) / static_cast<float>(kLast - kFirst - 2);
        if (peak < 300.0f * others || power[k - 4] + power[k + 4] > 0.02f * peak) continue;
        if (around(2 * k) + around(3 * k) + around(k / 2) + around(k / 3) > 0.03f * peak) continue;
        next_[k] = static_cast<int16_t>(std::min(was + 2, kMost));
    }
    std::copy_n(next_, kBins, seen_);

    found_ = false;
    for (int k = kFirst; k <= kLast; ++k)
        if (seen_[k] >= kSure)
            for (int n = k - 2; n <= k + 2; ++n) hold_[n] = kHold;
    for (int k = 0; k < kBins; ++k) {
        if (hold_[k] > 0) {
            --hold_[k];
            found_ = true;
            gain_[k] = std::max(gain_[k] * 0.7f, kDown);
        } else {
            gain_[k] = std::min(gain_[k] * 1.01f, 1.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Wind
// ---------------------------------------------------------------------------

// How like itself the last 50 ms are at the best of a voice's periods, 4 to
// 17 ms: near 1 for a voice, a third or so for wind.
float Wind::voiced(const float* in)
{
    constexpr int kNew = kBlock / kDecimate;
    std::copy(sound_ + kNew, sound_ + kSound, sound_);
    for (int i = 0; i < kNew; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < kDecimate; ++j) sum += in[i * kDecimate + j];
        sound_[kSound - kNew + i] = sum / kDecimate;
    }
    const float* const now = sound_ + kMostLag;
    float own = 1e-12f, best = 0.0f;
    for (int i = 0; i < kCompared; ++i) own += now[i] * now[i];
    for (int lag = kLeastLag; lag <= kMostLag; ++lag) {
        float cross = 0.0f, other = 1e-12f;
        for (int i = 0; i < kCompared; ++i) {
            cross += now[i] * now[i - lag];
            other += now[i - lag] * now[i - lag];
        }
        best = std::max(best, cross / std::sqrt(own * other));
    }
    return best;
}

void Wind::update(const float* in, const float* power)
{
    // All over half a second or so.
    float middle = 0.0f;
    for (int k = 4; k < 37; ++k) middle += power[k];
    const float low = power[1] + power[2];
    low_ += 0.01f * (low - low_);
    middle_ += 0.01f * (middle - middle_);
    voiced_ += 0.01f * (low * voiced(in) - voiced_);

    const float ratio = low_ / (middle_ + kTiny);
    float want = 0.0f;
    if (low_ > 1000.0f * kTiny)
        want = std::clamp((std::log10(ratio + 1e-6f) - 0.8f) * 2.5f, 0.0f, 1.0f) *      // 8 dB: none; 12: all
               std::clamp((0.8f - voiced_ / low_) * 5.0f, 0.0f, 1.0f);
    strength_ += (want > strength_ ? 0.05f : 0.02f) * (want - strength_);

    for (int k = 0; k < kReach; ++k) {
        const float share = k < 3 ? power[k] : power[2] * 8.0f / static_cast<float>(k * k * k);
        wind_[k] = strength_ > 0.01f ? strength_ * share : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// LateSound
// ---------------------------------------------------------------------------

void LateSound::update(const float* power)
{
    static constexpr int kEdge[kBands + 1] = {3, 6, 10, 16, 24, 36, 54, 80, 120, 180, kBins};
    constexpr float kLeastGain = 0.25f;         // 12 dB: a room is not taken away altogether

    float* const old = past_[at_];              // kLate blocks ago
    for (int k = 0; k < kBins; ++k) smooth_[k] += 0.4f * (power[k] - smooth_[k]);

    if (blocks_ == 0) {
        std::fill(std::begin(least_), std::end(least_), 1.0f);
        std::fill(std::begin(lowest_), std::end(lowest_), 1e30f);
    }
    std::fill_n(gain_, kEdge[0], 1.0f);
    for (int b = 0; b < kBands; ++b) {
        float now = 0.0f, was = 0.0f;
        for (int k = kEdge[b]; k < kEdge[b + 1]; ++k) {
            now += smooth_[k];
            was += old[k];
        }
        lowest_[b] = std::min(lowest_[b], now);
        const float still = kTiny + (first_ ? lowest_[b] : std::min(lowest_[b], lowestWas_[b]));
        if (was > 20.0f * still) {
            least_[b] = std::min(least_[b], std::max(now - 1.5f * still, 0.0f) / was);
            ++heard_[b];
        }
        // Not known before one whole window of it was heard. The least of many
        // is under what is usual: twice as much. (More takes from the voice.)
        float share = 0.0f;
        if (heardWas_[b] > 60) share = std::min(2.0f * std::min(leastWas_[b], least_[b]), 0.3f);
        const float left = 1.0f - share * was / (now + kTiny);
        const float gain = std::sqrt(std::max(left, kLeastGain * kLeastGain));
        for (int k = kEdge[b]; k < kEdge[b + 1]; ++k) {
            late_[k] = share * old[k];
            gain_[k] = gain;
        }
    }
    if (++blocks_ == kWindow) {
        blocks_ = 0;
        first_ = false;
        std::copy_n(lowest_, kBands, lowestWas_);
        std::copy_n(least_, kBands, leastWas_);
        std::copy_n(heard_, kBands, heardWas_);
        std::fill(std::begin(heard_), std::end(heard_), 0);
    }

    std::copy_n(smooth_, kBins, old);
    at_ = (at_ + 1) % kLate;
}

} // namespace broaudio::voice
