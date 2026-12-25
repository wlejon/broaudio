#include "aac_filterbank.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>

namespace broaudio::aac {

namespace {

using Complex = std::complex<float>;

/// The transform of `n` numbers into the 2n samples they stand for, by way of
/// a cosine transform of the fourth kind and that by an n/2 point FFT.
class Transform {
public:
    explicit Transform(size_t n) : n_(n), twist_(n / 2), roots_(n / 4), swap_(n / 2)
    {
        const size_t half = n / 2;
        for (size_t i = 0; i < half; ++i) {
            const double a = -std::numbers::pi * (static_cast<double>(i) + 0.125) / static_cast<double>(n);
            twist_[i] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
        }
        for (size_t i = 0; i < half / 2; ++i) {
            const double a = -2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(half);
            roots_[i] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
        }
        for (size_t i = 0, j = 0; i < half; ++i) {
            swap_[i] = j;
            size_t bit = half >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j |= bit;
        }
    }

    /// The cosine transform of the fourth kind, over n.
    void cosine(const float* in, float* u) const
    {
        Complex t[512];
        const size_t half = n_ / 2;
        for (size_t i = 0; i < half; ++i) t[swap_[i]] = times({in[2 * i], in[n_ - 1 - 2 * i]}, twist_[i]);
        for (size_t size = 2; size <= half; size *= 2) {
            const size_t step = half / size, h = size / 2;
            for (size_t at = 0; at < half; at += size)
                for (size_t k = 0; k < h; ++k) {
                    const Complex a = t[at + k], b = times(t[at + k + h], roots_[k * step]);
                    t[at + k] = a + b;
                    t[at + k + h] = a - b;
                }
        }
        const float scale = 1.0f / static_cast<float>(n_);
        for (size_t i = 0; i < half; ++i) {
            const Complex y = times(t[i], twist_[i]) * scale;
            u[2 * i] = y.real();
            u[n_ - 1 - 2 * i] = -y.imag();
        }
    }

    void inverse(const float* in, float* out) const
    {
        const size_t half = n_ / 2;
        float u[1024];
        cosine(in, u);
        // The first half of what it stands for is odd about its middle, the
        // second even: u says both.
        for (size_t i = 0; i < half; ++i) {
            out[i] = u[half + i];
            out[n_ - 1 - i] = -u[half + i];
            out[n_ + i] = -u[half - 1 - i];
            out[2 * n_ - 1 - i] = -u[half - 1 - i];
        }
    }

    /// 2n windowed samples to the n numbers whose inverses, windowed and
    /// overlapped, are the samples again.
    void forward(const float* in, float* out) const
    {
        const size_t half = n_ / 2;
        float v[1024];
        for (size_t i = 0; i < half; ++i) {
            v[half + i] = in[i] - in[n_ - 1 - i];
            v[half - 1 - i] = -in[n_ + i] - in[2 * n_ - 1 - i];
        }
        cosine(v, out);
        const float scale = 2.0f * static_cast<float>(n_);
        for (size_t i = 0; i < n_; ++i) out[i] *= scale;
    }

private:
    static Complex times(Complex a, Complex b)
    {
        return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
    }
    size_t n_;
    std::vector<Complex> twist_, roots_;
    std::vector<size_t> swap_;
};

double bessel0(double x)
{
    double sum = 1, term = 1;
    for (int k = 1; k < 60; ++k) {
        term *= x / 2 / k * (x / 2 / k);
        sum += term;
    }
    return sum;
}

struct Tables {
    Transform whole{1024}, eighth{128};
    std::vector<float> rise[2][2];   // [shape][short]: a window's rising half

    Tables()
    {
        for (int isShort = 0; isShort < 2; ++isShort) {
            const size_t n = isShort ? 128 : 1024;
            const double alpha = isShort ? 6 : 4;
            for (size_t i = 0; i < n; ++i)
                rise[0][isShort].push_back(static_cast<float>(
                    std::sin(std::numbers::pi / 2 * (static_cast<double>(i) + 0.5) / static_cast<double>(n))));
            std::vector<double> sums;
            double sum = 0;
            for (size_t i = 0; i <= n; ++i) {
                const double x = 2.0 * static_cast<double>(i) / static_cast<double>(n) - 1;
                sum += bessel0(std::numbers::pi * alpha * std::sqrt(std::max(0.0, 1 - x * x)));
                sums.push_back(sum);
            }
            for (size_t i = 0; i < n; ++i) rise[1][isShort].push_back(static_cast<float>(std::sqrt(sums[i] / sum)));
        }
    }
};

const Tables& tables()
{
    static const Tables t;
    return t;
}

} // namespace

Filterbank::Filterbank() : overlap_(1024, 0.0f) {}

void Filterbank::reset()
{
    std::fill(overlap_.begin(), overlap_.end(), 0.0f);
    shape_ = 0;
}

void Filterbank::synthesize(const float* spectrum, WindowSequence sequence, int shape, float* out)
{
    const Tables& t = tables();
    float time[2048];
    if (sequence == kEightShort) {
        std::fill(time, time + 2048, 0.0f);
        for (int w = 0; w < 8; ++w) {
            float part[256];
            t.eighth.inverse(spectrum + 128 * w, part);
            const std::vector<float>&up = t.rise[w ? shape : shape_][1], &down = t.rise[shape][1];
            float* to = time + 448 + 128 * w;
            for (size_t i = 0; i < 128; ++i) {
                to[i] += part[i] * up[i];
                to[128 + i] += part[128 + i] * down[127 - i];
            }
        }
    } else {
        t.whole.inverse(spectrum, time);
        if (sequence == kLongStop) {
            const std::vector<float>& up = t.rise[shape_][1];
            std::fill(time, time + 448, 0.0f);
            for (size_t i = 0; i < 128; ++i) time[448 + i] *= up[i];
        } else {
            const std::vector<float>& up = t.rise[shape_][0];
            for (size_t i = 0; i < 1024; ++i) time[i] *= up[i];
        }
        if (sequence == kLongStart) {
            const std::vector<float>& down = t.rise[shape][1];
            for (size_t i = 0; i < 128; ++i) time[1024 + 448 + i] *= down[127 - i];
            std::fill(time + 1024 + 576, time + 2048, 0.0f);
        } else {
            const std::vector<float>& down = t.rise[shape][0];
            for (size_t i = 0; i < 1024; ++i) time[1024 + i] *= down[1023 - i];
        }
    }
    for (size_t i = 0; i < 1024; ++i) out[i] = overlap_[i] + time[i];
    std::copy(time + 1024, time + 2048, overlap_.begin());
    shape_ = shape;
}

void analyze(const float* samples, WindowSequence sequence, float* spectrum)
{
    const Tables& t = tables();
    const std::vector<float>&whole = t.rise[0][0], &eighth = t.rise[0][1];
    float part[2048];
    if (sequence == kEightShort) {
        for (int w = 0; w < 8; ++w) {
            const float* from = samples + 448 + 128 * w;
            for (size_t i = 0; i < 128; ++i) {
                part[i] = from[i] * eighth[i];
                part[128 + i] = from[128 + i] * eighth[127 - i];
            }
            t.eighth.forward(part, spectrum + 128 * w);
        }
        return;
    }
    // Beside short ones a long one rises or falls as they do.
    const auto edge = [&](size_t i, bool isShort) {
        return !isShort ? whole[i] : i < 448 ? 0.0f : i < 576 ? eighth[i - 448] : 1.0f;
    };
    for (size_t i = 0; i < 1024; ++i) {
        part[i] = samples[i] * edge(i, sequence == kLongStop);
        part[2047 - i] = samples[2047 - i] * edge(i, sequence == kLongStart);
    }
    t.whole.forward(part, spectrum);
}

} // namespace broaudio::aac
