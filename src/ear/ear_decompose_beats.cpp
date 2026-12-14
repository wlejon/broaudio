// decompose()'s beats (ear_decompose_internal.h): the clip's pitch pulses,
// found one by one, as the oscillator's cycles.

#include "ear_decompose_internal.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::ear::detail {

namespace {

constexpr double kExciteHz = 300;     // pulses are read above this
constexpr double kBend = 8.0;         // per squared log ratio of a period to the pitch's
constexpr double kUnpitchedStep = 0.01;

// `v` smoothed by a Hann window `len` samples long.
std::vector<double> hannSmooth(const std::vector<double>& v, int len) {
    const int R = std::max(1, len / 2);
    std::vector<double> w(2 * R + 1);
    double ws = 0;
    for (int j = -R; j <= R; ++j) ws += w[j + R] = 0.5 + 0.5 * std::cos(std::numbers::pi * j / (R + 1));
    const int n = static_cast<int>(v.size());
    std::vector<double> out(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int j = std::max(-R, -i); j <= R && i + j < n; ++j) s += w[j + R] * v[i + j];
        out[i] = s / ws;
    }
    return out;
}

} // namespace

std::vector<Beat> readBeats(const Clip& clip, const std::vector<double>& f0, int hop) {
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();
    const int F = static_cast<int>(f0.size());
    std::vector<Beat> beats;
    if (n == 0 || F == 0) return beats;
    // The pitch at every frame, held across unpitched ones.
    std::vector<double> held(f0);
    double last = NAN;
    for (double& v : held) { if (std::isnan(v)) v = last; else last = v; }
    last = NAN;
    for (int f = F; f-- > 0;) { if (std::isnan(held[f])) held[f] = last; else last = held[f]; }
    for (double& v : held) if (std::isnan(v) || v <= 0) v = 100.0;
    auto frameOf = [&](double sample) { return std::clamp(static_cast<int>(std::lround(sample / hop)), 0, F - 1); };
    auto period = [&](double sample) { return rate / held[frameOf(sample)]; };

    // The clip above kExciteHz, and its power smoothed over 1 ms.
    std::vector<double> hi(clip.samples.begin(), clip.samples.end());
    const std::vector<double> low = lowpass4(hi, kExciteHz, rate);
    std::vector<double> e(n);
    for (size_t i = 0; i < n; ++i) {
        hi[i] -= low[i];
        e[i] = hi[i] * hi[i];
    }
    e = hannSmooth(e, std::max(3, rate / 1000));

    auto plain = [&](size_t from, size_t to) {
        // Unpitched stretches: the held pitch, a segment every 10 ms.
        const size_t step = std::max<size_t>(1, static_cast<size_t>(kUnpitchedStep * rate));
        for (size_t a = from; a < to; a += step) beats.push_back({a, held[frameOf(static_cast<double>(a))]});
    };
    size_t done = 0;
    for (int f = 0; f < F;) {
        if (std::isnan(f0[f])) { ++f; continue; }
        int g = f;
        while (g < F && !std::isnan(f0[g])) ++g;
        const size_t a = std::min(n, static_cast<size_t>(std::max(0, f * hop - hop / 2)));
        const size_t b = std::min(n, static_cast<size_t>(g * hop - hop / 2));
        f = g;
        if (b <= a + 2) continue;
        // The run's strongest excitation peak is one pulse; from it, a period
        // at a time each way, the next is where its cycle best matches the
        // last one's (the clip above kExciteHz, a period around each), within
        // 0.8..1.25 of the pitch's period, less kBend per squared log ratio
        // to it. A smoothed excitation's peaks sit tenths of a millisecond
        // off the same point of each cycle (a whole cycle at a few kHz), and
        // a rough voice has peaks mid-cycle.
        size_t anchor = a;
        for (size_t i = a; i < b; ++i) if (e[i] > e[anchor]) anchor = i;
        auto match = [&](long long p, long long q, int H) {
            double c = 0, e0 = 0, e1 = 0;
            for (int j = -H; j < H; ++j) {
                const double u = hi[p + j], v = hi[q + j];
                c += u * v; e0 += u * u; e1 += v * v;
            }
            return c / std::sqrt(e0 * e1 + 1e-300);
        };
        std::vector<size_t> chain{anchor};
        for (int dir : {1, -1}) {
            long long prev = static_cast<long long>(anchor);
            for (;;) {
                const double T = period(static_cast<double>(prev));
                const int H = std::max(2, static_cast<int>(0.5 * T));
                const long long near = prev + dir * static_cast<long long>(std::ceil(0.8 * T));
                const long long far = prev + dir * static_cast<long long>(std::floor(1.25 * T));
                const long long lo = std::min(near, far), top = std::max(near, far);
                const long long N = static_cast<long long>(n);
                if (lo < static_cast<long long>(a) || top >= static_cast<long long>(b) || lo - H < 0 || top + H >= N ||
                    prev - H < 0 || prev + H >= N)
                    break;
                double best = -1e30;
                long long at = lo;
                for (long long q = lo; q <= top; ++q) {
                    const double l = std::log(std::abs(static_cast<double>(q - prev)) / T);
                    const double v = match(prev, q, H) - kBend * l * l;
                    if (v > best) { best = v; at = q; }
                }
                chain.push_back(static_cast<size_t>(at));
                prev = at;
            }
        }
        std::sort(chain.begin(), chain.end());
        if (chain.size() < 2) continue;
        plain(done, chain.front());
        for (size_t k = 0; k + 1 < chain.size(); ++k)
            beats.push_back({chain[k], static_cast<double>(rate) / static_cast<double>(chain[k + 1] - chain[k])});
        done = chain.back();
    }
    plain(done, n);
    return beats;
}


std::vector<double> beatCycles(const std::vector<Beat>& beats, size_t n, int rate) {
    std::vector<double> c(n + 1, 0.0);
    size_t k = 0;
    double hz = beats.empty() ? 100.0 : beats.front().hz;
    for (size_t i = 0; i < n; ++i) {
        while (k < beats.size() && beats[k].at <= i) hz = beats[k++].hz;
        c[i + 1] = c[i] + hz / rate;
    }
    return c;
}

} // namespace broaudio::ear::detail
