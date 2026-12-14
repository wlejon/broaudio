// decompose()'s fast level movement per octave group
// (ear_decompose_internal.h's Motion): what the 10 ms tables cannot follow,
// read from the clip, divided out of it before it is split, and copied back
// into the tables at 2 ms.

#include "ear_decompose_internal.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::ear::detail {

namespace {

constexpr double kEdges[] = {300, 600, 1200, 2400, 4800};   // the groups' boundaries

} // namespace

std::vector<double> lowpass4(const std::vector<double>& in, double hz, int rate) {
    std::vector<double> x(in);
    for (double q : {0.5411961, 1.3065630}) {
        const double w0 = 2 * std::numbers::pi * hz / rate, cw = std::cos(w0), al = std::sin(w0) / (2 * q);
        const double a0 = 1 + al, b0 = (1 - cw) / 2 / a0, b1 = (1 - cw) / a0, a1 = -2 * cw / a0, a2 = (1 - al) / a0;
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (double& v : x) {
            const double y = b0 * v + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = v; y2 = y1; y1 = y;
            v = y;
        }
    }
    return x;
}

namespace {

// A fourth-order Butterworth highpass (two RBJ sections) in double.
std::vector<double> highpass4(const std::vector<double>& in, double hz, int rate) {
    std::vector<double> x(in);
    for (double q : {0.5411961, 1.3065630}) {
        const double w0 = 2 * std::numbers::pi * hz / rate, cw = std::cos(w0), al = std::sin(w0) / (2 * q);
        const double a0 = 1 + al, b0 = (1 + cw) / 2 / a0, b1 = -(1 + cw) / a0, a1 = -2 * cw / a0, a2 = (1 - al) / a0;
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (double& v : x) {
            const double y = b0 * v + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = v; y2 = y1; y1 = y;
            v = y;
        }
    }
    return x;
}

// The clip in octave groups that sum back to it exactly: each group the
// lowpass at its top edge of what the groups below left.
std::vector<std::vector<double>> groups(const std::vector<float>& samples, int rate) {
    std::vector<double> rest(samples.begin(), samples.end());
    std::vector<std::vector<double>> out;
    for (double e : kEdges) {
        if (e >= 0.45 * rate) break;
        std::vector<double> g = lowpass4(rest, e, rate);
        for (size_t i = 0; i < rest.size(); ++i) rest[i] -= g[i];
        out.push_back(std::move(g));
    }
    out.push_back(std::move(rest));
    return out;
}

} // namespace

int Motion::group(double hz) const {
    int g = 0;
    while (g + 1 < static_cast<int>(m.size()) && hz >= edges[g + 1]) ++g;
    return g;
}

double Motion::at(double hz, double t, bool inPeriod) const {
    if (m.empty()) return 1.0;
    const int g = group(hz);
    const std::vector<double>& v = inPeriod ? fine[g] : m[g];
    const double pos = std::clamp(t / hopSec, 0.0, static_cast<double>(v.size() - 1));
    const size_t i = static_cast<size_t>(pos);
    const size_t j = std::min(v.size() - 1, i + 1);
    return v[i] + (v[j] - v[i]) * (pos - static_cast<double>(i));
}

Motion readMotion(const Clip& clip, const std::vector<double>& f0, int frameHop) {
    Motion mo;
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();
    const int hop = std::max(1, rate / 500);
    mo.hopSec = static_cast<double>(hop) / rate;
    const std::vector<std::vector<double>> gs = groups(clip.samples, rate);
    mo.edges.push_back(0);
    for (size_t g = 0; g + 1 < gs.size(); ++g) mo.edges.push_back(kEdges[g]);
    mo.edges.push_back(1e9);
    const int K = static_cast<int>(n / hop) + 1;
    // Each step's window: one pitch period at the pitch.
    std::vector<size_t> len(K);
    for (int k = 0; k < K; ++k) {
        const double c = static_cast<double>(k) * hop;
        const int f = std::min(static_cast<int>(f0.size()) - 1, static_cast<int>(std::lround(c / frameHop)));
        const double hz = f >= 0 ? f0[f] : NAN;
        len[k] = std::max<size_t>(1, static_cast<size_t>(std::lround(!std::isnan(hz) && hz > 0 ? rate / hz : 0.008 * rate)));
    }
    const int R = std::max(1, static_cast<int>(std::lround(0.03 * rate / hop)));
    std::vector<double> win(2 * R + 1);
    for (int j = -R; j <= R; ++j) win[j + R] = 0.5 + 0.5 * std::cos(std::numbers::pi * j / (R + 1));
    for (size_t g = 0; g < gs.size(); ++g) {
        const std::vector<double>& x = gs[g];
        // Within a period: two cycles of the group's lowest frequency, at
        // least 2 ms (under a cycle a window reads where in it it falls);
        // the lowest group has no period-free reading and keeps the period.
        const size_t cycles = static_cast<size_t>(std::lround(2.0 * rate / std::max(1.0, mo.edges[g])));
        const std::vector<size_t> shortLen = g == 0 ? len : std::vector<size_t>(K, std::max(static_cast<size_t>(hop), cycles));
        std::vector<double> sq(n + 1, 0.0);
        for (size_t i = 0; i < n; ++i) sq[i + 1] = sq[i] + x[i] * x[i];
        auto ratios = [&](const std::vector<size_t>& lens) {
            std::vector<double> fast(K);
            double top = 0;
            for (int k = 0; k < K; ++k) {
                const size_t c = static_cast<size_t>(k) * hop, L = lens[k];
                const size_t a = c >= L / 2 ? c - L / 2 : 0, b = std::min(n, a + L);
                fast[k] = b > a ? (sq[b] - sq[a]) / static_cast<double>(b - a) : 0.0;
                top = std::max(top, fast[k]);
            }
            std::vector<double> ratio(K, 1.0);
            for (int k = 0; k < K; ++k) {
                double s = 0, w = 0;
                for (int j = -R; j <= R; ++j) {
                    if (k + j < 0 || k + j >= K) continue;
                    s += win[j + R] * fast[k + j];
                    w += win[j + R];
                }
                const double slow = s / w;
                if (slow > 1e-6 * top) ratio[k] = std::clamp(std::sqrt(fast[k] / slow), 0.0, 4.0);
            }
            return ratio;
        };
        mo.m.push_back(ratios(len));
        mo.fine.push_back(ratios(shortLen));
    }
    return mo;
}

std::vector<double> groupFlicker(const Clip& x, const Clip& ref) {
    const int rate = ref.sampleRate, w = std::max(1, static_cast<int>(0.004 * rate)), R = 7;
    // Each group's octave cleanly (a highpass and a lowpass, each fourth
    // order at an edge): the groups that sum to the clip each hold much of
    // their neighbours.
    auto bands = [&](const std::vector<float>& s) {
        const std::vector<double> in(s.begin(), s.end());
        std::vector<std::vector<double>> out;
        double lo = 0;
        for (double e : kEdges) {
            if (e >= 0.45 * rate) break;
            std::vector<double> b = lowpass4(in, e, rate);
            out.push_back(lo > 0 ? highpass4(b, lo, rate) : std::move(b));
            lo = e;
        }
        out.push_back(highpass4(in, lo, rate));
        return out;
    };
    const auto gx = bands(x.samples), gr = bands(ref.samples);
    auto levels = [&](const std::vector<double>& s) {
        std::vector<double> d;
        for (size_t a = 0; a + w <= s.size(); a += w) {
            double e = 0;
            for (size_t i = a; i < a + w; ++i) e += s[i] * s[i];
            d.push_back(10 * std::log10(e / w + 1e-20));
        }
        return d;
    };
    std::vector<double> out;
    for (size_t g = 0; g < gx.size() && g < gr.size(); ++g) {
        const std::vector<double> dx = levels(gx[g]), dr = levels(gr[g]);
        const int K = static_cast<int>(std::min(dx.size(), dr.size()));
        double top = -1e30;
        for (int k = 0; k < K; ++k) top = std::max(top, dr[k]);
        double s = 0;
        int cnt = 0;
        for (int k = 0; k < K; ++k) {
            if (dr[k] < top - 30) continue;
            double mean = 0;
            int c = 0;
            for (int j = std::max(0, k - R); j <= std::min(K - 1, k + R); ++j, ++c) mean += dx[j];
            const double h = dx[k] - mean / c;
            s += h * h;
            ++cnt;
        }
        out.push_back(cnt ? s / cnt : 0.0);
    }
    return out;
}

Clip steady(const Clip& clip, const Motion& mo) {
    Clip out;
    out.sampleRate = clip.sampleRate;
    if (mo.m.empty()) { out.samples = clip.samples; return out; }
    out.samples.assign(clip.samples.size(), 0.0f);
    const std::vector<std::vector<double>> gs = groups(clip.samples, clip.sampleRate);
    const double dt = 1.0 / clip.sampleRate;
    for (size_t g = 0; g < gs.size() && g < mo.m.size(); ++g) {
        const double hz = 0.5 * (mo.edges[g] + std::min(mo.edges[g + 1], 0.5 * clip.sampleRate));
        for (size_t i = 0; i < gs[g].size(); ++i)
            out.samples[i] += static_cast<float>(gs[g][i] / std::max(0.2, mo.at(hz, static_cast<double>(i) * dt)));
    }
    return out;
}

} // namespace broaudio::ear::detail
