#include "broaudio/dsp/limiter.h"
#include <cmath>
#include <algorithm>

namespace broaudio {

Limiter::Limiter(int sampleRate, int channels)
    : sampleRate_(sampleRate), channels_(channels)
{
    rebuildLookahead();
}

void Limiter::setLookAhead(float lookAheadMs)
{
    lookAheadMs_ = std::max(0.1f, lookAheadMs);
    rebuildLookahead();
}

void Limiter::rebuildLookahead()
{
    size_t frames = static_cast<size_t>(
        std::max(1.0f, lookAheadMs_ * 0.001f * static_cast<float>(sampleRate_)));

    delayLen_ = frames * channels_;
    delayBuf_.assign(delayLen_, 0.0f);
    delayPos_ = 0;

    // The windows are one frame longer than the delay: a frame leaving the
    // delay line was the oldest in both, so every gain averaged for it held
    // its own requirement.
    winLen_ = frames + 1;
    gainBuf_.assign(winLen_, 1.0f);
    holdBuf_.assign(winLen_, 1.0f);
    holdSum_ = static_cast<double>(winLen_);
    winPos_ = 0;

    releaseCoeff_ = std::exp(-1.0f / (releaseMs_ * 0.001f * static_cast<float>(sampleRate_)));
    envelope_ = 1.0f;
}

void Limiter::reset()
{
    std::fill(delayBuf_.begin(), delayBuf_.end(), 0.0f);
    std::fill(gainBuf_.begin(), gainBuf_.end(), 1.0f);
    std::fill(holdBuf_.begin(), holdBuf_.end(), 1.0f);
    holdSum_ = static_cast<double>(winLen_);
    delayPos_ = 0;
    winPos_ = 0;
    envelope_ = 1.0f;
}

// The gain each input frame needs (threshold over its peak, at most 1) is held
// at its minimum over the window, and that held gain is averaged over the
// window. The average ramps down across the lookahead and reaches a frame's
// requirement as that frame leaves the delay line: every term of the average
// is a minimum over a window that contains the frame, so the output never
// exceeds the threshold, and the gain has no step in it. (Taking the window's
// minimum at once, the gain stepped down the frame a peak entered the window:
// under heavy, dense overload a train of steps, heard as distortion.) The
// release follows the average up, never above it.
void Limiter::process(float* buffer, size_t frames)
{
    if (!enabled_) return;

    const float threshold = thresholdLin_;
    const float relCoeff = std::exp(-1.0f / (releaseMs_ * 0.001f * static_cast<float>(sampleRate_)));
    const double invWin = 1.0 / static_cast<double>(winLen_);
    uint64_t blockActive = 0;
    float blockMinGain = 1.0f;

    for (size_t f = 0; f < frames; f++) {
        float framePeak = 0.0f;
        for (int ch = 0; ch < channels_; ch++) {
            float a = std::fabs(buffer[f * channels_ + ch]);
            if (a > framePeak) framePeak = a;
        }
        gainBuf_[winPos_] = framePeak > threshold ? threshold / framePeak : 1.0f;

        float hold = 1.0f;
        for (size_t i = 0; i < winLen_; i++) hold = std::min(hold, gainBuf_[i]);
        holdSum_ += static_cast<double>(hold) - static_cast<double>(holdBuf_[winPos_]);
        holdBuf_[winPos_] = hold;
        winPos_ = (winPos_ + 1) % winLen_;
        // (Summed afresh once a window, so the running sum does not drift.)
        if (winPos_ == 0) {
            double s = 0.0;
            for (float h : holdBuf_) s += h;
            holdSum_ = s;
        }
        const float smooth = std::min(1.0f, static_cast<float>(holdSum_ * invWin));

        if (smooth < envelope_) envelope_ = smooth;
        else envelope_ = smooth + (envelope_ - smooth) * relCoeff;

        if (envelope_ < 0.999f) ++blockActive;
        if (envelope_ < blockMinGain) blockMinGain = envelope_;

        for (int ch = 0; ch < channels_; ch++) {
            size_t idx = f * channels_ + ch;
            size_t dIdx = delayPos_ + ch;
            float delayed = delayBuf_[dIdx];
            delayBuf_[dIdx] = buffer[idx];
            buffer[idx] = delayed * envelope_;
        }
        delayPos_ = (delayPos_ + channels_) % delayLen_;
    }

    totalFrames_.fetch_add(static_cast<uint64_t>(frames), std::memory_order_relaxed);
    if (blockActive > 0) activeFrames_.fetch_add(blockActive, std::memory_order_relaxed);
    lastGain_.store(envelope_, std::memory_order_relaxed);
    float prevMin = minGain_.load(std::memory_order_relaxed);
    while (blockMinGain < prevMin &&
           !minGain_.compare_exchange_weak(prevMin, blockMinGain, std::memory_order_relaxed)) {}
}

} // namespace broaudio
