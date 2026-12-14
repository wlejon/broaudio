// decompose()'s beats (ear_decompose_internal.h): the clip's pitch pulses,
// found one by one, as the oscillator's cycles.

#include "ear_decompose_internal.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::ear::detail {

namespace {

constexpr double kExciteHz = 300;     // pulses are read above this
constexpr double kBonus = 1.0;        // per pulse, so a chain covers its region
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

    // The excitation: the clip above kExciteHz, its power smoothed over 1 ms,
    // against the same over 20 ms.
    std::vector<double> x(clip.samples.begin(), clip.samples.end());
    const std::vector<double> low = lowpass4(x, kExciteHz, rate);
    std::vector<double> e(n);
    for (size_t i = 0; i < n; ++i) e[i] = (x[i] - low[i]) * (x[i] - low[i]);
    e = hannSmooth(e, std::max(3, rate / 1000));
    const std::vector<double> m = hannSmooth(e, std::max(3, rate / 50));
    double top = 0;
    for (double v : m) top = std::max(top, v);

    auto plain = [&](size_t from, size_t to) {
        // Unpitched stretches: the held pitch, a segment every 10 ms.
        const size_t step = std::max<size_t>(1, static_cast<size_t>(kUnpitchedStep * rate));
        for (size_t a = from; a < to; a += step) beats.push_back({a, held[frameOf(static_cast<double>(a))], false});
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
        // Candidates: the excitation's peaks, each the highest within 15% of a period.
        std::vector<size_t> cand;
        for (size_t i = a + 1; i + 1 < b; ++i) {
            if (e[i] < e[i - 1] || e[i] < e[i + 1]) continue;
            const size_t r = static_cast<size_t>(0.15 * period(static_cast<double>(i)));
            bool best = true;
            for (size_t j = i > r ? i - r : 0; j <= std::min(n - 1, i + r) && best; ++j) best = e[j] <= e[i] || j == i;
            if (best) cand.push_back(i);
        }
        if (cand.size() < 2) continue;
        // The chain of candidates, each a period on from the last, scoring
        // each pulse's height and its period's distance from the pitch's.
        const size_t C = cand.size();
        std::vector<double> score(C), best(C);
        std::vector<int> from(C, -1);
        for (size_t i = 0; i < C; ++i) {
            const double floor = 1e-9 * top;
            score[i] = std::clamp(std::log((e[cand[i]] + floor) / (m[cand[i]] + floor)), -2.0, 3.0) + kBonus;
            best[i] = score[i];
            const double T = period(static_cast<double>(cand[i]));
            for (size_t j = i; j-- > 0;) {
                const double d = static_cast<double>(cand[i] - cand[j]);
                if (d > 1.6 * T) break;
                if (d < 0.6 * T) continue;
                const double l = std::log(d / T);
                const double v = best[j] + score[i] - kBend * l * l;
                if (v > best[i]) { best[i] = v; from[i] = static_cast<int>(j); }
            }
        }
        int end = 0;
        for (size_t i = 1; i < C; ++i) if (best[i] > best[end]) end = static_cast<int>(i);
        std::vector<size_t> chain;
        for (int i = end; i >= 0; i = from[i]) chain.push_back(cand[i]);
        std::reverse(chain.begin(), chain.end());
        if (chain.size() < 2) continue;
        // Each pulse moved to where its cycle best matches the one before
        // (the clip above kExciteHz, a period around each, within 15% of a
        // period of the chain's spacing): a peak of the smoothed excitation
        // sits a few tenths of a millisecond off the same point of each
        // cycle, a whole cycle at a few kHz.
        for (size_t k = 1; k < chain.size(); ++k) {
            const double T = static_cast<double>(chain[k] - chain[k - 1]);
            const long long prev = static_cast<long long>(chain[k - 1]);
            const long long guess = prev + static_cast<long long>(T);
            const int R = std::max(1, static_cast<int>(0.15 * T)), H = std::max(2, static_cast<int>(0.5 * T));
            if (prev - H < 0 || guess + R + H >= static_cast<long long>(n)) continue;
            double bestC = -2;
            long long bestAt = static_cast<long long>(chain[k]);
            for (long long at = guess - R; at <= guess + R; ++at) {
                if (at <= prev) continue;
                double c = 0, e0 = 0, e1 = 0;
                for (int j = -H; j < H; ++j) {
                    const double u = x[prev + j] - low[prev + j], v = x[at + j] - low[at + j];
                    c += u * v; e0 += u * u; e1 += v * v;
                }
                const double r = c / std::sqrt(e0 * e1 + 1e-300);
                if (r > bestC) { bestC = r; bestAt = at; }
            }
            chain[k] = static_cast<size_t>(bestAt);
        }
        plain(done, chain.front());
        for (size_t k = 0; k + 1 < chain.size(); ++k)
            beats.push_back({chain[k], static_cast<double>(rate) / static_cast<double>(chain[k + 1] - chain[k])});
        done = chain.back();
    }
    plain(done, n);
    return beats;
}

std::vector<float> pulseLocked(const std::vector<float>& x, const std::vector<Beat>& beats) {
    constexpr int kSide = 3;
    const size_t n = x.size(), K = beats.size();
    std::vector<float> y(n, 0.0f);
    // A pulse's cycle runs to the next beat; a run is pulses back to back.
    auto real = [&](size_t k) { return k + 1 < K && beats[k].pulse && beats[k + 1].at > beats[k].at; };
    for (size_t k = 0; k < K; ++k) {
        if (!real(k)) continue;
        const size_t len = beats[k + 1].at - beats[k].at, pre = len / 10;
        std::vector<size_t> from;
        for (size_t j = k; j-- > 0 && k - j <= kSide && real(j);) from.push_back(beats[j].at);
        for (size_t j = k + 1; j < K && j - k <= kSide && real(j); ++j) from.push_back(beats[j].at);
        if (from.size() < 2) continue;
        for (size_t i = 0; i < len; ++i) {
            const size_t at = beats[k].at - std::min(pre, beats[k].at) + i;
            if (at >= n) break;
            double s = 0;
            int c = 0;
            for (size_t b : from) {
                const size_t q = b - std::min(pre, b) + i;
                if (q < n) { s += x[q]; ++c; }
            }
            if (c) y[at] = static_cast<float>(s / c);
        }
    }
    return y;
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
