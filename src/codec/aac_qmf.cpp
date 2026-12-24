#include "aac_qmf.h"

#include "aac_tables.h"

#include <cmath>
#include <cstring>
#include <numbers>

namespace broaudio::aac {

namespace {

struct Tables {
    float window[640];
    float inCos[64][32], inSin[64][32];      // [sample][band]
    float outCos[64][64], outSin[64][64];    // [sample][band], of the first half of the 128

    Tables()
    {
        for (int i = 0; i < 640; ++i) window[i] = kQmfHalf[i <= 320 ? i : 640 - i];
        window[384] = -window[384];
        window[512] = -window[512];
        constexpr double pi = std::numbers::pi;
        for (int n = 0; n < 64; ++n) {
            for (int k = 0; k < 32; ++k) {
                const double a = pi / 64 * (k + 0.5) * (2 * n - 0.5);
                inCos[n][k] = static_cast<float>(2 * std::cos(a));
                inSin[n][k] = static_cast<float>(2 * std::sin(a));
            }
            for (int k = 0; k < 64; ++k) {
                const double a = pi / 128 * (k + 0.5) * (2 * n - 255);
                outCos[n][k] = static_cast<float>(std::cos(a) / 64);
                outSin[n][k] = static_cast<float>(std::sin(a) / 64);
            }
        }
    }
};

const Tables& tables()
{
    static const Tables t;
    return t;
}

} // namespace

void QmfAnalysis::slot(const float* samples, Complex* bands)
{
    const Tables& t = tables();
    std::memmove(past_ + 32, past_, 288 * sizeof(float));
    for (int i = 0; i < 32; ++i) past_[31 - i] = samples[i];
    float re[32] = {}, im[32] = {};
    for (int n = 0; n < 64; ++n) {
        float u = 0;
        for (int j = 0; j < 5; ++j) u += past_[n + 64 * j] * t.window[2 * (n + 64 * j)];
        for (int k = 0; k < 32; ++k) {
            re[k] += u * t.inCos[n][k];
            im[k] += u * t.inSin[n][k];
        }
    }
    for (int k = 0; k < 32; ++k) bands[k] = {re[k], im[k]};
}

void QmfSynthesis::slot(const Complex* bands, float* samples)
{
    const Tables& t = tables();
    at_ = (at_ + 1280 - 128) % 1280;
    float re[64], im[64];
    for (int k = 0; k < 64; ++k) {
        re[k] = bands[k].re;
        im[k] = bands[k].im;
    }
    float* v = past_ + at_;
    // The angles of sample 127 - n are those of n, negated and half a turn on.
    for (int n = 0; n < 64; ++n) {
        float even = 0, odd = 0;
        for (int k = 0; k < 64; ++k) {
            even += re[k] * t.outCos[n][k];
            odd += im[k] * t.outSin[n][k];
        }
        v[n] = even - odd;
        v[127 - n] = -even - odd;
    }
    for (int j = 0; j < 64; ++j) samples[j] = 0;
    for (int i = 0; i < 5; ++i) {
        const float* a = past_ + (at_ + 256 * i) % 1280;
        const float* b = past_ + (at_ + 256 * i + 192 - 64) % 1280 + 64;
        for (int j = 0; j < 64; ++j) samples[j] += a[j] * t.window[128 * i + j] + b[j] * t.window[128 * i + 64 + j];
    }
}

} // namespace broaudio::aac
