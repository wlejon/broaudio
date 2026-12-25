#pragma once

// The 512-point transform of real sound the voice code runs dozens of times a
// block: half the work of dsp/fft.h's complex one, its twiddles made once.

#include <cmath>
#include <numbers>

namespace broaudio::voice {

inline constexpr int kBlock = 256;              // frames per step, at 48 kHz: 5.3 ms
inline constexpr int kFft = 2 * kBlock;
inline constexpr int kBins = kBlock + 1;

// One thread at a time: it keeps its scratch.
class RealFft {
public:
    RealFft()
    {
        constexpr double pi = std::numbers::pi;
        for (int half = 1; half < kBlock; half *= 2)
            for (int j = 0; j < half; ++j) {
                twRe_[half + j] = static_cast<float>(std::cos(pi * j / half));
                twIm_[half + j] = static_cast<float>(-std::sin(pi * j / half));
            }
        for (int k = 0; k <= kBlock; ++k) {
            splitRe_[k] = static_cast<float>(std::cos(2.0 * pi * k / kFft));
            splitIm_[k] = static_cast<float>(-std::sin(2.0 * pi * k / kFft));
        }
        for (int i = 0; i < kBlock; ++i) {
            int r = 0;
            for (int bit = 1, v = i; bit < kBlock; bit *= 2, v >>= 1) r = r * 2 + (v & 1);
            reversed_[i] = r;
        }
    }

    // kFft samples to kBins bins.
    void forward(const float* x, float* re, float* im)
    {
        for (int i = 0; i < kBlock; ++i) {
            const int j = reversed_[i];
            zRe_[i] = x[2 * j];
            zIm_[i] = x[2 * j + 1];
        }
        transform(zRe_, zIm_);
        for (int k = 0; k <= kBlock; ++k) {
            const int a = k % kBlock, b = (kBlock - k) % kBlock;
            const float evenRe = 0.5f * (zRe_[a] + zRe_[b]), evenIm = 0.5f * (zIm_[a] - zIm_[b]);
            const float oddRe = 0.5f * (zIm_[a] + zIm_[b]), oddIm = -0.5f * (zRe_[a] - zRe_[b]);
            re[k] = evenRe + splitRe_[k] * oddRe - splitIm_[k] * oddIm;
            im[k] = evenIm + splitRe_[k] * oddIm + splitIm_[k] * oddRe;
        }
    }

    // And back: inverse(forward(x)) is x.
    void inverse(const float* re, const float* im, float* x)
    {
        constexpr float scale = 1.0f / kBlock;
        for (int i = 0; i < kBlock; ++i) {
            const int k = reversed_[i], b = kBlock - k;
            const float evenRe = 0.5f * (re[k] + re[b]), evenIm = 0.5f * (im[k] - im[b]);
            const float dRe = 0.5f * (re[k] - re[b]), dIm = 0.5f * (im[k] + im[b]);
            const float oddRe = dRe * splitRe_[k] + dIm * splitIm_[k];
            const float oddIm = dIm * splitRe_[k] - dRe * splitIm_[k];
            // (Its parts exchanged, the forward transform is the inverse.)
            zIm_[i] = evenRe - oddIm;
            zRe_[i] = evenIm + oddRe;
        }
        transform(zRe_, zIm_);
        for (int i = 0; i < kBlock; ++i) {
            x[2 * i] = scale * zIm_[i];
            x[2 * i + 1] = scale * zRe_[i];
        }
    }

private:
    void transform(float* re, float* im) const
    {
        for (int half = 1; half < kBlock; half *= 2) {
            const float* wr = twRe_ + half;
            const float* wi = twIm_ + half;
            for (int at = 0; at < kBlock; at += 2 * half) {
                float* ar = re + at;
                float* ai = im + at;
                float* br = ar + half;
                float* bi = ai + half;
                for (int j = 0; j < half; ++j) {
                    const float tr = wr[j] * br[j] - wi[j] * bi[j];
                    const float ti = wr[j] * bi[j] + wi[j] * br[j];
                    br[j] = ar[j] - tr;
                    bi[j] = ai[j] - ti;
                    ar[j] += tr;
                    ai[j] += ti;
                }
            }
        }
    }

    float twRe_[kBlock] = {}, twIm_[kBlock] = {};
    float splitRe_[kBins] = {}, splitIm_[kBins] = {};
    float zRe_[kBlock] = {}, zIm_[kBlock] = {};
    int reversed_[kBlock] = {};
};

} // namespace broaudio::voice
