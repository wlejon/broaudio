#include "broaudio/dsp/stream_resampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace broaudio {

namespace {

// Rows are interpolated between, which puts the phase error near -95 dB.
constexpr int    kPhases = 256;
// Equal rates (a trim only): half the reach, since nothing needs cutting off
// and what it adds is delay in a live path.
constexpr int    kHalfUnity = 16;
constexpr int    kHalfConvert = 32;
constexpr double kBeta = 8.0;        // ~80 dB stopband
constexpr double kRolloff = 0.95;    // of the lower Nyquist

double besselI0(double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 40; ++k) {
        term *= (0.5 * x / k) * (0.5 * x / k);
        sum += term;
        if (term < 1e-17 * sum) break;
    }
    return sum;
}

// Four running sums: the compiler may not reorder float additions to
// vectorize a plain loop. n is a multiple of 4.
inline float dot(const float* a, const float* b, int n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s2) + (s1 + s3);
}

} // namespace

std::unique_ptr<StreamResampler> StreamResampler::create(int channels, int srcRate, int dstRate,
                                                         int capacityFrames)
{
    if (channels < 1 || srcRate <= 0 || dstRate <= 0 || capacityFrames < 1) return nullptr;
    std::unique_ptr<StreamResampler> r(new StreamResampler());
    r->channels_ = channels;
    r->nominalStep_ = r->step_ = static_cast<double>(srcRate) / dstRate;

    double cutoff = 1.0;
    r->half_ = kHalfUnity;
    if (srcRate != dstRate) {
        // Going down, the filter reaches further in the input by the same
        // factor its cutoff drops, so the slope at the output's Nyquist stays.
        const double down = std::min(1.0, static_cast<double>(dstRate) / srcRate);
        cutoff = down * kRolloff;
        r->half_ = (static_cast<int>(std::ceil(kHalfConvert / down)) + 1) & ~1;
    }
    const int half = r->half_, width = 2 * half;

    // Row p holds the taps for a position p / kPhases past an input frame;
    // tap t is the input frame (t - half + 1) from it.
    r->table_.resize(static_cast<size_t>(kPhases + 1) * width);
    const double windowScale = 1.0 / besselI0(kBeta);
    for (int p = 0; p <= kPhases; ++p) {
        float* row = r->table_.data() + static_cast<size_t>(p) * width;
        const double frac = static_cast<double>(p) / kPhases;
        double sum = 0.0;
        for (int t = 0; t < width; ++t) {
            const double x = t - half + 1 - frac;
            const double w = x / half;
            const double angle = std::numbers::pi * cutoff * x;
            double sinc = std::fabs(x) < 1e-12 ? cutoff : std::sin(angle) / (std::numbers::pi * x);
            // sin(k pi) is not exactly 0: at cutoff 1 make the rows on an
            // input frame that frame alone.
            if (cutoff == 1.0 && (p == 0 || p == kPhases)) sinc = std::fabs(x) < 0.5 ? 1.0 : 0.0;
            const double v = sinc * besselI0(kBeta * std::sqrt(std::max(0.0, 1.0 - w * w))) * windowScale;
            row[t] = static_cast<float>(v);
            sum += v;
        }
        for (int t = 0; t < width; ++t) row[t] = static_cast<float>(row[t] / sum);
    }
    r->taps_.resize(static_cast<size_t>(width));

    // Twice the capacity, so moving the live part down is rare.
    r->stride_ = 2 * (capacityFrames + width);
    r->buf_.resize(static_cast<size_t>(r->stride_) * channels);
    r->clear();
    return r;
}

void StreamResampler::clear()
{
    // Silence before the first frame.
    count_ = half_ - 1;
    pos_ = count_;
    for (int c = 0; c < channels_; ++c)
        std::fill_n(buf_.data() + static_cast<size_t>(c) * stride_, count_, 0.0f);
}

void StreamResampler::compact()
{
    const int drop = static_cast<int>(pos_) - (half_ - 1);
    if (drop <= 0) return;
    const int keep = count_ - drop;
    for (int c = 0; c < channels_; ++c) {
        float* b = buf_.data() + static_cast<size_t>(c) * stride_;
        std::memmove(b, b + drop, static_cast<size_t>(keep) * sizeof(float));
    }
    count_ = keep;
    pos_ -= drop;
}

bool StreamResampler::put(const float* frames, int numFrames)
{
    if (numFrames <= 0) return true;
    if (count_ + numFrames > stride_) {
        compact();
        if (count_ + numFrames > stride_) {
            const int stride = 2 * (count_ + numFrames);
            std::vector<float> grown(static_cast<size_t>(stride) * channels_);
            for (int c = 0; c < channels_; ++c)
                std::copy_n(buf_.data() + static_cast<size_t>(c) * stride_, count_,
                            grown.data() + static_cast<size_t>(c) * stride);
            buf_.swap(grown);
            stride_ = stride;
        }
    }
    for (int c = 0; c < channels_; ++c) {
        float* b = buf_.data() + static_cast<size_t>(c) * stride_ + count_;
        if (frames)
            for (int i = 0; i < numFrames; ++i) b[i] = frames[static_cast<size_t>(i) * channels_ + c];
        else
            std::fill_n(b, numFrames, 0.0f);
    }
    count_ += numFrames;
    return true;
}

int StreamResampler::available() const
{
    // Positions before this one have all their taps.
    // (A hair short: a position meant to land on the limit may round to under it.)
    const double limit = count_ - half_ - 1e-6;
    if (pos_ >= limit) return 0;
    int n = static_cast<int>(std::ceil((limit - pos_) / step_));
    while (n > 0 && pos_ + (n - 1) * step_ >= limit) --n;
    return n;
}

int StreamResampler::get(float* out, int maxFrames)
{
    const int n = std::min(maxFrames, available());
    if (n <= 0) return 0;
    const int width = 2 * half_;
    for (int i = 0; i < n; ++i) {
        const double at = pos_ + i * step_;
        const int whole = static_cast<int>(at);
        const double phase = (at - whole) * kPhases;
        const int p = static_cast<int>(phase);
        const float mu = static_cast<float>(phase - p);
        const float* taps = table_.data() + static_cast<size_t>(p) * width;
        if (mu != 0.0f) {
            const float* next = taps + width;
            for (int t = 0; t < width; ++t) taps_[t] = taps[t] + mu * (next[t] - taps[t]);
            taps = taps_.data();
        }
        const int first = whole - half_ + 1;
        for (int c = 0; c < channels_; ++c)
            out[static_cast<size_t>(i) * channels_ + c] =
                dot(buf_.data() + static_cast<size_t>(c) * stride_ + first, taps, width);
    }
    pos_ += n * step_;
    return n;
}

void StreamResampler::skip(double frames)
{
    pos_ = std::min(pos_ + std::max(0.0, frames), static_cast<double>(count_));
}

void StreamResampler::flush() { put(nullptr, half_); }

} // namespace broaudio
