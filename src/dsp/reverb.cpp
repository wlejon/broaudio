#include "broaudio/dsp/reverb.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace broaudio {

namespace {

constexpr float kTwoPi = 6.2831853071795864769f;
// Mutually prime FDN delay lengths in samples at 48 kHz (~19.6 ms .. ~57.9 ms, mean ~38.4 ms).
constexpr int kBaseLengths48k[8] = {941, 1153, 1399, 1667, 1949, 2237, 2503, 2777};
// Reference delay length (~31 ms at 48 kHz) matching Freeverb's macro RT60 mapping vs roomSize.
constexpr float kRefLength48k = 1488.0f;
// Distinct stereo input allpass diffuser lengths at 48 kHz (~2.9 ms .. ~7.2 ms).
constexpr int kDiffLengthsL48k[2] = {139, 313};
constexpr int kDiffLengthsR48k[2] = {157, 347};
constexpr float kDiffGain1 = 0.618f;
constexpr float kDiffGain2 = 0.545f;
// Slow incommensurate LFO frequencies (Hz) and peak excursions (samples at 48 kHz)
// to break up stationary modal eigenfrequencies without audible pitch wobble.
constexpr float kLfoRatesHz[8] = {0.37f, 0.49f, 0.61f, 0.73f, 0.89f, 1.03f, 1.19f, 1.37f};
constexpr float kLfoDepths48k[8] = {3.2f, 3.8f, 4.3f, 4.9f, 5.4f, 5.9f, 6.4f, 7.0f};
// Input & output gains calibrated so diffuse tail energy matches unity wet/dry expectation
// without overloading downstream bus limiters under dense multi-voice signals.
constexpr float kInputGain = 0.048f;
constexpr float kWetGain = 1.65f;
// 1 / sqrt(8) normalization for the 8x8 orthogonal Hadamard mixing matrix.
constexpr float kHadamardNorm = 0.35355339059327379f;

int nextPow2(int v) noexcept {
    int p = 64;
    while (p < v) p <<= 1;
    return p;
}

bool isPrime(int n) noexcept {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

int nearestPrime(int target) noexcept {
    int n = std::max(17, target | 1);
    for (int off = 0; off < 64; off += 2) {
        if (isPrime(n + off)) return n + off;
        if (n - off >= 17 && isPrime(n - off)) return n - off;
    }
    return n;
}

} // namespace

void Reverb::resetLfoPhases() noexcept {
    for (int k = 0; k < NUM_LINES; ++k) {
        const float phase = kTwoPi * (static_cast<float>(k) / static_cast<float>(NUM_LINES));
        lines_[k].lfoCos = std::cos(phase);
        lines_[k].lfoSin = std::sin(phase);
    }
}

void Reverb::init(int sampleRate) {
    sampleRate_ = std::max(8000, sampleRate);
    const float sr = static_cast<float>(sampleRate_);
    const float scale = sr / 48000.0f;
    const float refDelay = std::max(64.0f, kRefLength48k * scale);

    // ~12 ms one-pole smoothing for parameter updates, ~22 Hz DC blocker in feedback loop.
    paramSmoothCoeff_ = 1.0f - std::exp(-1.0f / (0.012f * sr));
    dcPole_ = std::clamp(std::exp(-kTwoPi * 22.0f / sr), 0.985f, 0.9995f);
    paramsPrimed_ = false;

    for (int d = 0; d < NUM_DIFFUSERS; ++d) {
        const int lenL = nearestPrime(static_cast<int>(std::lround(kDiffLengthsL48k[d] * scale)));
        const int lenR = nearestPrime(static_cast<int>(std::lround(kDiffLengthsR48k[d] * scale)));
        diffL_[d].buffer.assign(static_cast<size_t>(lenL), 0.0f);
        diffL_[d].pos = 0;
        diffR_[d].buffer.assign(static_cast<size_t>(lenR), 0.0f);
        diffR_[d].pos = 0;
    }

    for (int k = 0; k < NUM_LINES; ++k) {
        DelayLine& L = lines_[k];
        const int primeLen = nearestPrime(static_cast<int>(std::lround(kBaseLengths48k[k] * scale)));
        L.baseDelay = static_cast<float>(primeLen);
        L.lenRatio = L.baseDelay / refDelay;
        L.modDepth = kLfoDepths48k[k] * scale;
        const int cap = nextPow2(primeLen + static_cast<int>(std::ceil(L.modDepth)) + 16);
        L.buffer.assign(static_cast<size_t>(cap), 0.0f);
        L.mask = cap - 1;
        L.writePos = 0;
        L.lpState = 0.0f;
        L.dcX1 = 0.0f;
        L.dcY1 = 0.0f;
        const float w = kTwoPi * kLfoRatesHz[k] / sr;
        L.lfoStepCos = std::cos(w);
        L.lfoStepSin = std::sin(w);
    }
    resetLfoPhases();
}

void Reverb::clear() {
    for (int d = 0; d < NUM_DIFFUSERS; ++d) {
        if (!diffL_[d].buffer.empty()) {
            std::memset(diffL_[d].buffer.data(), 0, diffL_[d].buffer.size() * sizeof(float));
        }
        diffL_[d].pos = 0;
        if (!diffR_[d].buffer.empty()) {
            std::memset(diffR_[d].buffer.data(), 0, diffR_[d].buffer.size() * sizeof(float));
        }
        diffR_[d].pos = 0;
    }
    for (int k = 0; k < NUM_LINES; ++k) {
        DelayLine& L = lines_[k];
        if (!L.buffer.empty()) {
            std::memset(L.buffer.data(), 0, L.buffer.size() * sizeof(float));
        }
        L.writePos = 0;
        L.lpState = 0.0f;
        L.dcX1 = 0.0f;
        L.dcY1 = 0.0f;
    }
    paramsPrimed_ = false;
    resetLfoPhases();
}

float Reverb::processDiffuser(Diffuser& d, float x, float g) noexcept {
    if (d.buffer.empty()) return x;
    const float delayed = d.buffer[static_cast<size_t>(d.pos)];
    const float v = x + g * delayed;
    const float y = delayed - g * v;
    d.buffer[static_cast<size_t>(d.pos)] = v;
    if (++d.pos >= static_cast<int>(d.buffer.size())) d.pos = 0;
    return y;
}

void Reverb::processStereo(float* buf, int numFrames) {
    if (!buf || numFrames <= 0 || lines_[0].buffer.empty()) return;

    const float targetRoom = std::clamp(roomSize, 0.02f, 0.985f);
    const float targetDamp = std::clamp(damping, 0.0f, 0.97f);
    const float targetMix = std::clamp(mix, 0.0f, 1.0f);

    if (!paramsPrimed_) {
        smoothRoom_ = targetRoom;
        smoothDamp_ = targetDamp;
        smoothMix_ = targetMix;
        paramsPrimed_ = true;
    }

    const float sm = paramSmoothCoeff_;
    const float dcR = dcPole_;
    float curRoom = smoothRoom_;
    float curDamp = smoothDamp_;
    float curMix = smoothMix_;

    // Recompute per-line feedback powers once every 16 frames (imperceptible, avoids 8 powf/sample).
    float fb[NUM_LINES];
    auto updateFeedback = [&](float r) {
        const float base = std::clamp(r, 0.02f, 0.985f);
        const float lnBase = std::log(base);
        for (int k = 0; k < NUM_LINES; ++k) {
            fb[k] = std::exp(lnBase * lines_[k].lenRatio);
        }
    };
    updateFeedback(curRoom);

    for (int i = 0; i < numFrames; ++i) {
        curRoom += sm * (targetRoom - curRoom);
        curDamp += sm * (targetDamp - curDamp);
        curMix += sm * (targetMix - curMix);
        if ((i & 15) == 15) updateFeedback(curRoom);

        const float inL = buf[i * 2];
        const float inR = buf[i * 2 + 1];

        // 2-stage unity-gain stereo allpass input diffusion (preserves L/R separation).
        float dL = processDiffuser(diffL_[0], inL * kInputGain, kDiffGain1);
        dL = processDiffuser(diffL_[1], dL, kDiffGain2);
        float dR = processDiffuser(diffR_[0], inR * kInputGain, kDiffGain1);
        dR = processDiffuser(diffR_[1], dR, kDiffGain2);

        // Read modulated fractional taps from all 8 FDN lines, apply HF damping + DC block.
        float r[NUM_LINES];
        const float oneMinusDamp = 1.0f - curDamp;
        for (int k = 0; k < NUM_LINES; ++k) {
            DelayLine& L = lines_[k];
            // Advance quadrature LFO phasor.
            const float nc = L.lfoCos * L.lfoStepCos - L.lfoSin * L.lfoStepSin;
            const float ns = L.lfoSin * L.lfoStepCos + L.lfoCos * L.lfoStepSin;
            L.lfoCos = nc;
            L.lfoSin = ns;

            const float delay = L.baseDelay + L.modDepth * ns;
            const float rp = static_cast<float>(L.writePos) - delay;
            const float fl = std::floor(rp);
            const float frac = rp - fl;
            const int i0 = static_cast<int>(fl);
            const float s0 = L.buffer[static_cast<size_t>(i0 & L.mask)];
            const float s1 = L.buffer[static_cast<size_t>((i0 + 1) & L.mask)];
            const float raw = s0 + frac * (s1 - s0);

            // 1-pole HF absorption filter + 1-pole DC blocker.
            L.lpState = raw * oneMinusDamp + L.lpState * curDamp;
            const float dcOut = L.lpState - L.dcX1 + dcR * L.dcY1;
            L.dcX1 = L.lpState;
            L.dcY1 = dcOut;
            r[k] = dcOut * fb[k];
        }

        // Fast 8x8 Walsh-Hadamard transform (orthogonal energy-preserving scattering).
        const float a0 = r[0] + r[1], a1 = r[0] - r[1];
        const float a2 = r[2] + r[3], a3 = r[2] - r[3];
        const float a4 = r[4] + r[5], a5 = r[4] - r[5];
        const float a6 = r[6] + r[7], a7 = r[6] - r[7];

        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

        const float h[NUM_LINES] = {
            (b0 + b4) * kHadamardNorm,
            (b1 + b5) * kHadamardNorm,
            (b2 + b6) * kHadamardNorm,
            (b3 + b7) * kHadamardNorm,
            (b0 - b4) * kHadamardNorm,
            (b1 - b5) * kHadamardNorm,
            (b2 - b6) * kHadamardNorm,
            (b3 - b7) * kHadamardNorm,
        };

        // True stereo injection: Left into even lines, Right into odd lines (+ small cross-feed).
        const float xL = dL + 0.18f * dR;
        const float xR = dR + 0.18f * dL;
        const float inj[NUM_LINES] = {xL, xR, xL, -xR, -xL, xR, xL, xR};

        for (int k = 0; k < NUM_LINES; ++k) {
            DelayLine& L = lines_[k];
            L.buffer[static_cast<size_t>(L.writePos)] = h[k] + inj[k];
            L.writePos = (L.writePos + 1) & L.mask;
        }

        // Orthogonal stereo output taps keeping Left-dominant even lines on L and Right-dominant odd lines on R.
        const float wetL = (r[0] + r[2] - r[4] + r[6] + 0.25f * (r[1] - r[5])) * kWetGain;
        const float wetR = (r[1] - r[3] + r[5] + r[7] + 0.25f * (r[0] + r[4])) * kWetGain;

        const float dry = 1.0f - curMix;
        buf[i * 2]     = inL * dry + wetL * curMix;
        buf[i * 2 + 1] = inR * dry + wetR * curMix;
    }

    // Periodic phasor renormalization against long-run float drift.
    for (int k = 0; k < NUM_LINES; ++k) {
        DelayLine& L = lines_[k];
        const float mag2 = L.lfoCos * L.lfoCos + L.lfoSin * L.lfoSin;
        if (mag2 > 1e-6f) {
            const float invMag = 1.5f - 0.5f * mag2; // 1 Newton-Raphson step for 1/sqrt(mag2)
            L.lfoCos *= invMag;
            L.lfoSin *= invMag;
        }
    }

    smoothRoom_ = curRoom;
    smoothDamp_ = curDamp;
    smoothMix_ = curMix;
}

} // namespace broaudio
