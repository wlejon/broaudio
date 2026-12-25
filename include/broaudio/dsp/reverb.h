#pragma once

#include <array>
#include <vector>

namespace broaudio {

// True-stereo modulated 8x8 Hadamard Feedback Delay Network (FDN) reverb with
// 2-stage unity-gain stereo input diffusion, rate-normalized per-line decay,
// quadrature LFO delay modulation, and per-sample parameter smoothing.
struct Reverb {
    bool enabled = false;
    float roomSize = 0.85f;   // 0-1, overall reverberation decay scale
    float damping = 0.5f;     // 0-1, high-frequency absorption in FDN loop
    float mix = 0.3f;         // wet/dry mix

    void init(int sampleRate);
    void processStereo(float* buf, int numFrames);
    void clear();

private:
    static constexpr int NUM_LINES = 8;
    static constexpr int NUM_DIFFUSERS = 2;

    struct Diffuser {
        std::vector<float> buffer;
        int pos = 0;
    };

    struct DelayLine {
        std::vector<float> buffer; // power-of-2 capacity for fast masked fractional read
        int mask = 0;
        int writePos = 0;
        float baseDelay = 0.0f;
        float lenRatio = 1.0f;     // baseDelay / refDelay so all 8 lines share identical dB/s decay
        float lpState = 0.0f;      // 1-pole HF damping filter state
        float dcX1 = 0.0f;         // 1-pole DC blocker previous input
        float dcY1 = 0.0f;         // 1-pole DC blocker previous output
        float lfoCos = 1.0f;       // quadrature LFO state (deterministic, zero-trig per sample)
        float lfoSin = 0.0f;
        float lfoStepCos = 1.0f;
        float lfoStepSin = 0.0f;
        float modDepth = 0.0f;
    };

    int sampleRate_ = 48000;
    bool paramsPrimed_ = false;
    float smoothRoom_ = 0.85f;
    float smoothDamp_ = 0.5f;
    float smoothMix_ = 0.3f;
    float paramSmoothCoeff_ = 0.002f;
    float dcPole_ = 0.9965f;

    std::array<Diffuser, NUM_DIFFUSERS> diffL_{};
    std::array<Diffuser, NUM_DIFFUSERS> diffR_{};
    std::array<DelayLine, NUM_LINES> lines_{};

    static float processDiffuser(Diffuser& d, float x, float g) noexcept;
    void resetLfoPhases() noexcept;
};

} // namespace broaudio
