// The output stage's equalizer: band design (RBJ cookbook biquads, Butterworth
// cascades for the steep cuts), the curve's per-block glide, and its response.

#include "output_eq.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>

namespace broaudio {

namespace {

constexpr const char* kTypeNames[] = {"bell", "lowshelf", "highshelf", "lowcut", "highcut", "notch", "bandpass"};
constexpr const char* kChannelNames[] = {"both", "left", "right", "mid", "side"};

} // namespace

const char* eqBandTypeName(EqBandType t) { return kTypeNames[static_cast<int>(t)]; }
const char* eqChannelName(EqChannel c) { return kChannelNames[static_cast<int>(c)]; }

bool parseEqBandType(std::string_view name, EqBandType& out)
{
    for (int i = 0; i < 7; ++i)
        if (name == kTypeNames[i]) { out = static_cast<EqBandType>(i); return true; }
    return false;
}

bool parseEqChannel(std::string_view name, EqChannel& out)
{
    for (int i = 0; i < 5; ++i)
        if (name == kChannelNames[i]) { out = static_cast<EqChannel>(i); return true; }
    return false;
}

bool EqCurve::shapes() const
{
    if (!on) return false;
    if (preampDb != 0.0f) return true;
    for (int i = 0; i < count; ++i) {
        const EqBand& b = bands[static_cast<size_t>(i)];
        if (!b.on) continue;
        const bool gainType = b.type == EqBandType::Bell || b.type == EqBandType::LowShelf ||
                              b.type == EqBandType::HighShelf;
        if (!gainType || b.gainDb != 0.0f) return true;
    }
    return false;
}

namespace out {

namespace {

Coeffs norm(double b0, double b1, double b2, double a0, double a1, double a2)
{
    const double inv = 1.0 / a0;
    return {static_cast<float>(b0 * inv), static_cast<float>(b1 * inv), static_cast<float>(b2 * inv),
            static_cast<float>(a1 * inv), static_cast<float>(a2 * inv)};
}

// Second-order high or low pass with quality q.
Coeffs pass2(bool high, double cw, double sw, double q)
{
    const double alpha = sw / (2.0 * q);
    if (high) return norm((1 + cw) / 2, -(1 + cw), (1 + cw) / 2, 1 + alpha, -2 * cw, 1 - alpha);
    return norm((1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + alpha, -2 * cw, 1 - alpha);
}

// First-order high or low pass (bilinear, prewarped).
Coeffs pass1(bool high, double w0)
{
    const double k = std::tan(w0 / 2.0);
    const double a1 = (k - 1.0) / (k + 1.0);
    Coeffs c;
    if (high) { c.b0 = static_cast<float>(1.0 / (1.0 + k)); c.b1 = -c.b0; }
    else { c.b0 = static_cast<float>(k / (1.0 + k)); c.b1 = c.b0; }
    c.a1 = static_cast<float>(a1);
    return c;
}

} // namespace

void designBand(const EqBand& b, int sampleRate, Coeffs (&out)[kSections])
{
    for (auto& c : out) c = Coeffs{};
    if (!b.on) return;
    const double fs = static_cast<double>(sampleRate);
    const double f = std::clamp(static_cast<double>(b.freq), 10.0, 0.45 * fs);
    const double q = std::clamp(static_cast<double>(b.q), 0.1, 40.0);
    const double g = std::clamp(static_cast<double>(b.gainDb), -30.0, 30.0);
    const double w0 = 2.0 * std::numbers::pi * f / fs;
    const double cw = std::cos(w0), sw = std::sin(w0);
    const double A = std::pow(10.0, g / 40.0);

    switch (b.type) {
    case EqBandType::Bell: {
        if (g == 0.0) return;
        const double alpha = sw / (2.0 * q);
        out[0] = norm(1 + alpha * A, -2 * cw, 1 - alpha * A, 1 + alpha / A, -2 * cw, 1 - alpha / A);
        return;
    }
    case EqBandType::LowShelf:
    case EqBandType::HighShelf: {
        if (g == 0.0) return;
        const double alpha = sw / (2.0 * q);
        const double sq = 2.0 * std::sqrt(A) * alpha;
        if (b.type == EqBandType::LowShelf) {
            out[0] = norm(A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw),
                          A * ((A + 1) - (A - 1) * cw - sq), (A + 1) + (A - 1) * cw + sq,
                          -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq);
        } else {
            out[0] = norm(A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw),
                          A * ((A + 1) + (A - 1) * cw - sq), (A + 1) - (A - 1) * cw + sq,
                          2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq);
        }
        return;
    }
    case EqBandType::Notch: {
        const double alpha = sw / (2.0 * q);
        out[0] = norm(1, -2 * cw, 1, 1 + alpha, -2 * cw, 1 - alpha);
        return;
    }
    case EqBandType::BandPass: {
        const double alpha = sw / (2.0 * q);
        out[0] = norm(alpha, 0, -alpha, 1 + alpha, -2 * cw, 1 - alpha);
        return;
    }
    case EqBandType::LowCut:
    case EqBandType::HighCut: {
        const bool high = b.type == EqBandType::LowCut;
        const int order = std::clamp((b.slope + 3) / 6, 1, 2 * kSections);
        int k = 0;
        if (order % 2 == 1) out[k++] = pass1(high, w0);
        // Butterworth pole pairs; a lone pair takes the band's own q.
        for (int i = 1; i <= order / 2 && k < kSections; ++i) {
            const double theta = (order % 2 == 0)
                ? (2.0 * i - 1.0) * std::numbers::pi / (2.0 * order)
                : i * std::numbers::pi / order;
            const double qi = order == 2 ? q : 1.0 / (2.0 * std::cos(theta));
            out[k++] = pass2(high, cw, sw, qi);
        }
        return;
    }
    }
}

float sectionDb(const Coeffs& c, int sampleRate, float f)
{
    const double w = 2.0 * std::numbers::pi * static_cast<double>(f) / static_cast<double>(sampleRate);
    const std::complex<double> z1 = std::polar(1.0, -w), z2 = z1 * z1;
    const std::complex<double> num = static_cast<double>(c.b0) + static_cast<double>(c.b1) * z1 + static_cast<double>(c.b2) * z2;
    const std::complex<double> den = 1.0 + static_cast<double>(c.a1) * z1 + static_cast<double>(c.a2) * z2;
    const double mag = std::abs(num) / std::max(std::abs(den), 1e-12);
    return static_cast<float>(20.0 * std::log10(std::max(mag, 1e-9)));
}

void Eq::set(const EqCurve& curve, int sampleRate, int numFrames)
{
    const bool on = curve.on;
    const int bands = on ? curve.count : 0;
    const int need = bands * kSections;
    const int span = std::max(need, used_);
    for (int i = 0; i < span; ++i) {
        Section& s = s_[i];
        Coeffs c;
        EqChannel ch = s.ch;
        if (i < need) {
            const EqBand& band = curve.bands[static_cast<size_t>(i / kSections)];
            Coeffs sec[kSections];
            designBand(band, sampleRate, sec);
            c = sec[i % kSections];
            ch = band.channel;
        }
        if (!s.live && c.identity()) { s.ch = ch; continue; }
        // A section changing sides starts afresh (its state was the other
        // side's); otherwise it glides from where it is.
        if (ch != s.ch || !s.live) {
            s.f.reset();
            s.f.primed = false;
            if (!s.live) { s.f.b0 = 1; s.f.b1 = s.f.b2 = s.f.a1 = s.f.a2 = 0; s.f.primed = true; }
        }
        s.ch = ch;
        s.f.b0t = c.b0; s.f.b1t = c.b1; s.f.b2t = c.b2; s.f.a1t = c.a1; s.f.a2t = c.a2;
        s.f.prepareSmoothing(numFrames);
        s.live = true;
    }
    used_ = span;
    preampTarget_ = on ? dbToLin(std::clamp(curve.preampDb, -30.0f, 30.0f)) : 1.0f;
    gliding_ = true;
    idle_ = false;
}

void Eq::process(float* x, int n)
{
    if (idle_) return;
    for (int i = 0; i < used_; ++i) {
        Section& s = s_[i];
        if (!s.live) continue;
        BiquadFilter& f = s.f;
        switch (s.ch) {
        case EqChannel::Both:
            for (int j = 0; j < n; ++j) {
                x[2 * j] = f.process(x[2 * j], 0);
                x[2 * j + 1] = f.process(x[2 * j + 1], 1);
                f.stepSmoothing();
            }
            break;
        case EqChannel::Left:
        case EqChannel::Right: {
            const int o = s.ch == EqChannel::Left ? 0 : 1;
            for (int j = 0; j < n; ++j) {
                x[2 * j + o] = f.process(x[2 * j + o], 0);
                f.stepSmoothing();
            }
            break;
        }
        case EqChannel::Mid:
        case EqChannel::Side: {
            const bool mid = s.ch == EqChannel::Mid;
            for (int j = 0; j < n; ++j) {
                float m = 0.5f * (x[2 * j] + x[2 * j + 1]);
                float sd = 0.5f * (x[2 * j] - x[2 * j + 1]);
                if (mid) m = f.process(m, 0); else sd = f.process(sd, 0);
                x[2 * j] = m + sd;
                x[2 * j + 1] = m - sd;
                f.stepSmoothing();
            }
            break;
        }
        }
    }
    if (preamp_ != 1.0f || preampTarget_ != 1.0f) {
        const float step = (preampTarget_ - preamp_) / static_cast<float>(std::max(n, 1));
        float g = preamp_;
        for (int j = 0; j < n; ++j) {
            g += step;
            x[2 * j] *= g;
            x[2 * j + 1] *= g;
        }
    }
    preamp_ = preampTarget_;

    // The glide is one block: land each section exactly, and let go of the
    // ones gone flat.
    if (gliding_) {
        int last = 0;
        bool any = false;
        for (int i = 0; i < used_; ++i) {
            Section& s = s_[i];
            if (!s.live) continue;
            s.f.snapToTarget();
            const Coeffs c{s.f.b0, s.f.b1, s.f.b2, s.f.a1, s.f.a2};
            if (c.identity()) { s.live = false; s.f.reset(); continue; }
            any = true;
            last = i + 1;
        }
        used_ = last;
        gliding_ = false;
        idle_ = !any && preamp_ == 1.0f;
    }
}

void Eq::reset()
{
    for (auto& s : s_) { s.f.reset(); }
}

} // namespace out

void OutputStage::response(const EqCurve& curve, int sampleRate, const float* freqs, int n,
                           float* leftDb, float* rightDb)
{
    const float pre = curve.on ? curve.preampDb : 0.0f;
    for (int i = 0; i < n; ++i) { leftDb[i] = pre; rightDb[i] = pre; }
    if (!curve.on) return;
    for (int b = 0; b < curve.count; ++b) {
        const EqBand& band = curve.bands[static_cast<size_t>(b)];
        out::Coeffs sec[out::kSections];
        out::designBand(band, sampleRate, sec);
        const bool toL = band.channel != EqChannel::Right;
        const bool toR = band.channel != EqChannel::Left;
        for (const auto& c : sec) {
            if (c.identity()) continue;
            for (int i = 0; i < n; ++i) {
                const float db = out::sectionDb(c, sampleRate, freqs[i]);
                if (toL) leftDb[i] += db;
                if (toR) rightDb[i] += db;
            }
        }
    }
}

} // namespace broaudio
