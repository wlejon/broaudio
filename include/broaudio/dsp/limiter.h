#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace broaudio {

// Soft limiter — tanh-based, transparent below threshold
inline float softLimit(float x) {
    constexpr float thresh = 0.8f;
    if (x > thresh) {
        float over = x - thresh;
        return thresh + (1.0f - thresh) * (1.0f - std::exp(-over / (1.0f - thresh)));
    }
    if (x < -thresh) {
        float over = -x - thresh;
        return -(thresh + (1.0f - thresh) * (1.0f - std::exp(-over / (1.0f - thresh))));
    }
    return x;
}

// Brickwall lookahead peak limiter.
//
// Delays the signal by `lookAhead` ms and ramps the gain down across that
// lookahead so it reaches each peak's requirement as the peak comes out:
// the delayed output never exceeds the threshold, however hot the input,
// and the gain moves without steps (limiter.cpp). Release is configurable.
class Limiter {
public:
    Limiter(int sampleRate = 44100, int channels = 2);

    void setThreshold(float thresholdDb) { thresholdLin_ = std::pow(10.0f, thresholdDb / 20.0f); }
    void setRelease(float releaseMs) { releaseMs_ = releaseMs; }
    void setLookAhead(float lookAheadMs);
    void setEnabled(bool enabled) { enabled_ = enabled; }

    float getThreshold() const { return 20.0f * std::log10(std::max(thresholdLin_, 1e-12f)); }
    bool isEnabled() const { return enabled_; }
    int lookAheadFrames() const {
        return (enabled_ && channels_ > 0) ? static_cast<int>(delayLen_ / static_cast<size_t>(channels_)) : 0;
    }
    double lookAheadSeconds() const {
        return (enabled_ && sampleRate_ > 0 && channels_ > 0)
            ? static_cast<double>(delayLen_ / static_cast<size_t>(channels_)) / static_cast<double>(sampleRate_)
            : 0.0;
    }

    uint64_t totalFrames() const { return totalFrames_.load(std::memory_order_relaxed); }
    uint64_t activeFrames() const { return activeFrames_.load(std::memory_order_relaxed); }
    float minGainObserved() const { return minGain_.load(std::memory_order_relaxed); }
    float lastGainObserved() const { return lastGain_.load(std::memory_order_relaxed); }
    void resetStats() {
        totalFrames_.store(0, std::memory_order_relaxed);
        activeFrames_.store(0, std::memory_order_relaxed);
        minGain_.store(1.0f, std::memory_order_relaxed);
        lastGain_.store(1.0f, std::memory_order_relaxed);
    }

    void process(float* buffer, size_t frames);
    void reset();

private:
    void rebuildLookahead();

    float thresholdLin_ = 0.5012f;  // -6 dBFS
    float releaseMs_ = 50.0f;
    float lookAheadMs_ = 5.0f;
    bool enabled_ = true;

    // Gain envelope (linear, 0-1). Tracks the minimum required gain.
    float envelope_ = 1.0f;
    float releaseCoeff_ = 0.0f;

    // Delay line for the audio signal (interleaved, length = lookahead frames * channels)
    std::vector<float> delayBuf_;
    size_t delayLen_ = 0;   // in samples (frames * channels)
    size_t delayPos_ = 0;

    // The window (lookahead frames + 1): each frame's required gain, and that
    // held at its window minimum, with the held gains' running sum.
    std::vector<float> gainBuf_;
    std::vector<float> holdBuf_;
    double holdSum_ = 0.0;
    size_t winLen_ = 0;     // in frames
    size_t winPos_ = 0;

    int sampleRate_;
    int channels_;

    std::atomic<uint64_t> totalFrames_{0};
    std::atomic<uint64_t> activeFrames_{0};
    std::atomic<float> minGain_{1.0f};
    std::atomic<float> lastGain_{1.0f};
};

} // namespace broaudio
