// The ear's pitch tracker (ear_pitch.h).

#include "ear_pitch.h"

#include <algorithm>

namespace broaudio::ear::detail {

std::vector<PitchFrame> trackPitch(const std::vector<double>& x, int rate, const PitchOptions& o) {
    const int W = std::max(16, static_cast<int>(0.03 * rate));
    const int hop = std::max(1, static_cast<int>(0.01 * rate));
    const int tMin = std::max(2, static_cast<int>(rate / o.maxF0));
    const int tMax = std::max(tMin + 2, static_cast<int>(rate / o.minF0));
    const long long n = static_cast<long long>(x.size());
    std::vector<double> sq(x.size() + 1, 0.0);
    for (size_t i = 0; i < x.size(); ++i) sq[i + 1] = sq[i] + x[i] * x[i];
    auto energy = [&](long long a, long long len) {
        const long long b = std::min(n, a + len);
        a = std::max(0LL, a);
        return b > a ? sq[b] - sq[a] : 0.0;
    };
    std::vector<PitchFrame> out;
    std::vector<double> r(static_cast<size_t>(tMax) + 2);
    for (long long start = 0; start + W <= n; start += hop) {
        PitchFrame pf;
        pf.time = (start + W * 0.5) / rate;
        pf.energy = energy(start, W) / W;
        out.push_back(pf);
    }
    double loud = 0;
    for (const auto& f : out) loud = std::max(loud, f.energy);
    const double floor = loud * std::pow(10.0, -o.activeDb / 10);
    for (size_t fi = 0; fi < out.size(); ++fi) {
        PitchFrame& pf = out[fi];
        if (!(pf.energy > floor) || pf.energy <= 0) continue;
        pf.active = true;
        const long long start = static_cast<long long>(fi) * hop;
        const double e0 = energy(start, W);
        double best = 0;
        for (int t = tMin; t <= tMax + 1; ++t) {
            if (start + t + W > n) { r[t] = 0; continue; }
            double s = 0;
            const double* a = x.data() + start;
            const double* b = a + t;
            for (int i = 0; i < W; ++i) s += a[i] * b[i];
            const double et = energy(start + t, W);
            r[t] = (e0 > 0 && et > 0) ? s / std::sqrt(e0 * et) : 0;
            if (t <= tMax) best = std::max(best, r[t]);
        }
        int pick = -1;
        for (int t = tMin + 1; t < tMax; ++t) {
            if (r[t] >= r[t - 1] && r[t] >= r[t + 1] && r[t] >= 0.85 * best) { pick = t; break; }
        }
        // The best correlation, at the top of the parabola through its lag
        // and the two beside it: a period between whole samples otherwise
        // reads less periodic than it is (by 0.01 on a bright 110 Hz voice
        // at 48 kHz).
        int bt = tMin;
        for (int t = tMin; t <= tMax; ++t) if (r[t] > r[bt]) bt = t;
        double peak = best;
        if (bt > tMin && bt < tMax) {
            const double a = r[bt - 1], b = r[bt], c = r[bt + 1];
            const double den = a - 2 * b + c;
            if (den < -1e-12) peak = b - 0.125 * (a - c) * (a - c) / den;
        }
        pf.corr = std::clamp(peak, 0.0, 0.999);
        if (pick > 0 && best >= o.voiced) {
            const double a = r[pick - 1], b = r[pick], c = r[pick + 1];
            const double den = a - 2 * b + c;
            const double off = std::abs(den) > 1e-12 ? std::clamp(0.5 * (a - c) / den, -0.5, 0.5) : 0.0;
            pf.f0 = rate / (pick + off);
        }
    }
    return out;
}

double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

double f0At(const std::vector<PitchFrame>& track, double time) {
    if (track.empty()) return NAN;
    const double step = track.size() > 1 ? track[1].time - track[0].time : 1;
    const long long i = std::llround((time - track[0].time) / step);
    if (i < 0 || i >= static_cast<long long>(track.size())) return NAN;
    return track[static_cast<size_t>(i)].f0;
}

double refinePitch(const Stft& s, const float* p, double f0) {
    for (int pass = 0; pass < 2; ++pass) {
        const int last = pass == 0 ? 8 : static_cast<int>(std::min(12000.0, s.binHz * (s.bins - 2)) / f0);
        double num = 0, den = 0;
        for (int h = 1; h <= last; ++h) {
            const int c = static_cast<int>(std::lround(h * f0 / s.binHz));
            const int w = std::max(1, static_cast<int>(std::lround(0.25 * f0 / s.binHz)));
            int k = -1;
            for (int j = std::max(1, c - w); j <= std::min(s.bins - 2, c + w); ++j) {
                if (k < 0 || p[j] > p[k]) k = j;
            }
            if (k <= 0 || k >= s.bins - 1 || !(p[k] > p[k - 1] && p[k] >= p[k + 1])) continue;
            const double a = std::log(p[k - 1] + 1e-30), b = std::log(p[k] + 1e-30), cc = std::log(p[k + 1] + 1e-30);
            const double dd = a - 2 * b + cc;
            const double off = std::abs(dd) > 1e-12 ? std::clamp(0.5 * (a - cc) / dd, -0.5, 0.5) : 0.0;
            const double hz = (k + off) * s.binHz;
            num += p[k] * h * hz;
            den += p[k] * static_cast<double>(h) * h;
        }
        if (den > 0) f0 = num / den;
    }
    return f0;
}

} // namespace broaudio::ear::detail
