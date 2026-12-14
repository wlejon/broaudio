// ear::decompose (include/broaudio/ear/decompose.h): the parts' readings
// from the split (ear_decompose_split.cpp), and the SynthGraph that plays
// them (ear_decompose_graph.cpp).

#include "ear_decompose_internal.h"
#include "ear_decompose_graph.h"
#include "ear_pitch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace broaudio::ear {

using namespace detail;

namespace {

constexpr double kFloorDbRel = -60;   // envelopes and contours floor here, under the part's peak
constexpr int kMaxPoints = 48;        // an env node holds 64 segments; the graph adds a hold

std::string fmt(const char* f, double v) {
    char b[96];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

// Ramer-Douglas-Peucker on (x, y): the fewest points (at most `maxPoints`)
// that stay within a tolerance of the curve, the tolerance growing from
// `tol` until they fit.
std::vector<DecompPoint> simplify(const std::vector<DecompPoint>& pts, double tol, int maxPoints) {
    if (pts.size() <= 2) return pts;
    for (;; tol *= 1.4) {
        std::vector<char> keep(pts.size(), 0);
        keep.front() = keep.back() = 1;
        std::vector<std::pair<size_t, size_t>> stack{{0, pts.size() - 1}};
        while (!stack.empty()) {
            auto [a, b] = stack.back();
            stack.pop_back();
            double worst = 0;
            size_t at = a;
            for (size_t i = a + 1; i < b; ++i) {
                const double t = (pts[i].time - pts[a].time) / std::max(1e-12, pts[b].time - pts[a].time);
                const double y = pts[a].value + (pts[b].value - pts[a].value) * t;
                const double d = std::abs(pts[i].value - y);
                if (d > worst) { worst = d; at = i; }
            }
            if (worst > tol) {
                keep[at] = 1;
                stack.push_back({a, at});
                stack.push_back({at, b});
            }
        }
        std::vector<DecompPoint> out;
        for (size_t i = 0; i < pts.size(); ++i) if (keep[i]) out.push_back(pts[i]);
        if (static_cast<int>(out.size()) <= maxPoints) return out;
    }
}

// A part's envelope from its per-frame energy: 15 ms smoothing, dB of the
// peak floored at -60, simplified to 1 dB.
void readEnvelope(const std::vector<double>& e, double hopSec, DecompPart& part) {
    const size_t F = e.size();
    std::vector<double> sm(F, 0.0);
    for (size_t f = 0; f < F; ++f) {
        double s = 0;
        int c = 0;
        for (size_t g = f > 0 ? f - 1 : 0; g <= std::min(F - 1, f + 1); ++g) { s += e[g]; ++c; }
        sm[f] = s / c;
    }
    size_t pk = 0;
    for (size_t f = 0; f < F; ++f) if (sm[f] > sm[pk]) pk = f;
    const double peak = sm[pk];
    std::vector<DecompPoint> pts;
    size_t first = F, last = 0;
    for (size_t f = 0; f < F; ++f) {
        const double db = peak > 0 && sm[f] > 0 ? std::max(kFloorDbRel, 10 * std::log10(sm[f] / peak)) : kFloorDbRel;
        pts.push_back({f * hopSec, db});
        if (db > -30) { first = std::min(first, f); last = f; }
    }
    part.peakTime = pk * hopSec;
    part.onset = first < F ? first * hopSec : 0;
    part.end = last * hopSec;
    part.envelope = simplify(pts, 1.0, kMaxPoints);
}

// Tilt and resonances of a long-term shape (linear power per band), over the
// bands from `fromHz` within 50 dB of its strongest.
void readShape(const std::vector<double>& shape, const BandGrid& g, double fromHz, DecompPart& part) {
    const int B = g.size();
    double mx = 0;
    for (int b = 0; b < B; ++b) if (g.centre[b] >= fromHz) mx = std::max(mx, shape[b]);
    part.spectrumDb.assign(B, -120.0);
    if (!(mx > 0)) return;
    std::vector<int> use;
    for (int b = 0; b < B; ++b) {
        const double db = shape[b] > 0 ? 10 * std::log10(shape[b] / mx) : -120.0;
        part.spectrumDb[b] = std::max(-120.0, db);
        if (g.centre[b] >= fromHz && db > -50) use.push_back(b);
    }
    if (use.size() < 3) return;
    // Tilt: least squares of dB over octaves.
    std::vector<double> xs, ys;
    for (int b : use) { xs.push_back(std::log2(g.centre[b])); ys.push_back(part.spectrumDb[b]); }
    const double k = slope(xs, ys);
    const double mxs = std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size();
    const double mys = std::accumulate(ys.begin(), ys.end(), 0.0) / ys.size();
    part.tiltDbPerOctave = k;
    auto line = [&](double hz) { return mys + k * (std::log2(hz) - mxs); };
    // Peaks of the residual over the line, at least 3 dB prominent.
    const int u0 = use.front(), u1 = use.back();
    std::vector<double> r(B, -1e9);
    for (int b = u0; b <= u1; ++b) r[b] = part.spectrumDb[b] - line(g.centre[b]);
    std::vector<std::pair<double, DecompResonance>> found;
    for (int b = u0 + 1; b < u1; ++b) {
        if (!(r[b] > r[b - 1] && r[b] >= r[b + 1])) continue;
        double lmin = r[b], rmin = r[b];
        int i = b - 1;
        for (; i >= u0 && r[i] <= r[b]; --i) lmin = std::min(lmin, r[i]);
        const bool lHigher = i >= u0;
        int j = b + 1;
        for (; j <= u1 && r[j] <= r[b]; ++j) rmin = std::min(rmin, r[j]);
        const bool rHigher = j <= u1;
        const double prom = r[b] - std::max(lHigher ? lmin : std::min(lmin, rmin), rHigher ? rmin : std::min(lmin, rmin));
        if (prom < 3) continue;
        // The peak between band centres (parabola in log frequency) and its
        // -3 dB width (straight lines between bands).
        const double a = r[b - 1], c = r[b + 1];
        const double den = a - 2 * r[b] + c;
        const double off = std::abs(den) > 1e-9 ? std::clamp(0.5 * (a - c) / den, -0.5, 0.5) : 0.0;
        const double top = r[b] - 0.25 * (a - c) * off;
        DecompResonance res;
        res.hz = g.centre[b] * std::pow(2.0, off / 6.0);
        res.gainDb = top;
        auto edge = [&](int dir) {
            for (int q = b; q + dir >= u0 && q + dir <= u1; q += dir) {
                if (r[q + dir] <= top - 3) {
                    const double t = (r[q] - (top - 3)) / std::max(1e-9, r[q] - r[q + dir]);
                    return std::log2(g.centre[q]) + dir * t / 6.0;
                }
            }
            return std::log2(g.centre[dir > 0 ? u1 : u0]);
        };
        res.bandwidthHz = std::pow(2.0, edge(1)) - std::pow(2.0, edge(-1));
        found.push_back({prom, res});
    }
    std::sort(found.begin(), found.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    for (size_t i = 0; i < found.size() && i < 6; ++i) part.resonances.push_back(found[i].second);
}

} // namespace

namespace detail {

void readFlutter(const Clip& clip, const Split& sp, const std::vector<double>& share, double upperHz, DecompPart& part) {
    const int rate = clip.sampleRate;
    const Stft st = computeStft(clip, nextPow2(static_cast<int>(0.008 * rate)), std::max(1, rate / 1000));
    std::vector<double> w(st.bins, 0.0);
    for (int k = 1; k < st.bins; ++k) {
        const double hz = k * st.binHz;
        for (int b = 0; b < sp.bands(); ++b) if (hz >= sp.grid.lo[b] && hz < sp.grid.hi[b]) { w[k] = share[b]; break; }
    }
    const int T = st.frames;
    std::vector<double> e(T, 0.0);
    for (int t = 0; t < T; ++t) {
        const float* p = st.frame(t);
        for (int k = 1; k < st.bins; ++k) e[t] += p[k] * w[k];
    }
    auto ma = [&](const std::vector<double>& v, int win) {
        std::vector<double> o(v.size(), 0.0), c(v.size() + 1, 0.0);
        for (size_t i = 0; i < v.size(); ++i) c[i + 1] = c[i] + v[i];
        for (size_t i = 0; i < v.size(); ++i) {
            const size_t a = i >= static_cast<size_t>(win / 2) ? i - win / 2 : 0, b = std::min(v.size(), i + win / 2 + 1);
            o[i] = (c[b] - c[a]) / static_cast<double>(b - a);
        }
        return o;
    };
    const std::vector<double> slowE = ma(e, 50);
    double peak = 0;
    for (double v : slowE) peak = std::max(peak, v);
    if (!(peak > 0)) return;
    std::vector<double> db(T);
    for (int t = 0; t < T; ++t) db[t] = 10 * std::log10(std::max(e[t], peak * 1e-6));
    const int fastWin = std::max(1, static_cast<int>(std::lround(1000.0 / (4 * upperHz))));
    const std::vector<double> fast = ma(db, fastWin), slow = ma(db, 50);
    std::vector<double> d(T, 0.0);
    std::vector<char> act(T, 0);
    double sum2 = 0;
    int cnt = 0, crossings = 0;
    for (int t = 0; t < T; ++t) {
        act[t] = slowE[t] > peak * 1e-3;
        d[t] = fast[t] - slow[t];
        if (!act[t]) continue;
        sum2 += d[t] * d[t];
        ++cnt;
        if (t > 0 && act[t - 1] && (d[t] > 0) != (d[t - 1] > 0)) ++crossings;
    }
    if (cnt < 40) return;
    part.flutterDepthDb = std::sqrt(sum2 / cnt);
    const double hz = 0.5 * crossings / (cnt * 0.001);
    if (!(hz >= 4)) return;
    part.flutterHz = std::min(hz, upperHz);
    // Regularity: the best correlation one period on (+-20%).
    const int L0 = static_cast<int>(std::lround(1000.0 / part.flutterHz));
    double best = 0;
    for (int L = std::max(1, L0 * 8 / 10); L <= L0 * 12 / 10 + 1; ++L) {
        double s = 0, a = 0, b = 0;
        for (int t = 0; t + L < T; ++t) {
            if (!act[t] || !act[t + L]) continue;
            s += d[t] * d[t + L];
            a += d[t] * d[t];
            b += d[t + L] * d[t + L];
        }
        if (a > 0 && b > 0) best = std::max(best, s / std::sqrt(a * b));
    }
    part.flutterRegularity = std::clamp(best, 0.0, 1.0);
}

} // namespace detail

namespace {

std::string describe(const Decomposition& d) {
    std::string t;
    for (const DecompPart& p : d.parts) {
        if (!t.empty()) t += "; ";
        t += p.kind + fmt(" %.0f%%", 100 * p.energyShare);
        if (p.kind == "harmonic" && !p.f0Contour.empty()) {
            t += fmt(": pitch %.0f", p.f0MinHz) + fmt("..%.0f Hz", p.f0MaxHz);
            if (p.subharmonicDb > -20) t += fmt(", subharmonic %.0f dB", p.subharmonicDb);
        }
        t += p.kind == "harmonic" && !p.f0Contour.empty() ? ", " : ": ";
        t += fmt("tilt %.1f dB/oct", p.tiltDbPerOctave);
        if (!p.resonances.empty()) {
            std::vector<double> hz;
            for (const auto& r : p.resonances) hz.push_back(r.hz);
            std::sort(hz.begin(), hz.end());
            t += ", resonances";
            for (double h : hz) t += fmt(" %.0f", h);
            t += " Hz";
        }
        t += fmt(", %.2f", p.onset) + fmt("..%.2f s", p.end);
        if (!std::isnan(p.flutterHz) && p.flutterDepthDb >= 3) {
            t += fmt(", flutter %.0f Hz", p.flutterHz) + fmt(" %.1f dB", p.flutterDepthDb);
            t += p.flutterRegularity > 0.5 ? " (regular)" : " (irregular)";
        }
    }
    if (!std::isnan(d.explained)) t += fmt("; the graph explains %.0f%%", 100 * d.explained);
    return t.empty() ? "silent" : t;
}

} // namespace

Decomposition decompose(const Clip& clip, const DecomposeOptions& o) {
    Decomposition d;
    d.sampleRate = clip.sampleRate;
    d.duration = clip.duration();
    if (clip.sampleRate <= 0 || clip.samples.size() < 64) { d.text = "silent"; return d; }
    // Split with the clip's fast motion divided out (a pulsed tone's
    // harmonics would spread into noise), at the pitch the clip itself reads.
    const Split first = splitClip(clip);
    const Motion motion = readMotion(clip, first.f0, first.s.hop);
    const Split sp = splitClip(steady(clip, motion), first.f0, first.beats);
    d.bandHz = sp.grid.centre;
    const int F = sp.s.frames, B = sp.bands();
    double hTot = 0, nTot = 0;
    for (int f = 0; f < F; ++f) { hTot += sp.harmE[f]; nTot += sp.noiseE[f]; }
    const double tot = hTot + nTot;
    if (!(tot > 0)) { d.text = "silent"; return d; }

    // Each part's share of each band, for its flutter.
    std::vector<double> hBand(B, 0.0), nBand(B, 0.0);
    for (int f = 0; f < F; ++f) {
        for (int b = 0; b < B; ++b) { hBand[b] += sp.band(sp.harm, f, b); nBand[b] += sp.band(sp.noise, f, b); }
    }
    std::vector<double> hShare(B), nShare(B);
    for (int b = 0; b < B; ++b) {
        const double s = hBand[b] + nBand[b];
        hShare[b] = s > 0 ? hBand[b] / s : 0;
        nShare[b] = s > 0 ? nBand[b] / s : 0;
    }
    std::vector<double> f0s;
    // A frame's pitch counts where the harmonics carry a quarter of it: a
    // stray pitch on noise carries almost none.
    auto pitched = [&](int f) { return !std::isnan(sp.f0[f]) && sp.harmE[f] > 0 && sp.harmE[f] >= 0.25 * (sp.harmE[f] + sp.noiseE[f]); };
    for (int f = 0; f < F; ++f) if (pitched(f)) f0s.push_back(sp.f0[f]);
    const double f0med = median(f0s);
    const double upper = std::isnan(f0med) ? 120.0 : std::clamp(0.6 * f0med, 8.0, 120.0);

    if (hTot / tot >= o.minShare && !f0s.empty()) {
        DecompPart p;
        p.kind = "harmonic";
        p.energyShare = hTot / tot;
        readEnvelope(sp.harmE, sp.s.hopSec, p);
        std::sort(f0s.begin(), f0s.end());
        p.f0Hz = f0med;
        p.f0MinHz = f0s[f0s.size() / 20];
        p.f0MaxHz = f0s[f0s.size() - 1 - f0s.size() / 20];
        std::vector<DecompPoint> c;
        for (int f = 0; f < F; ++f) {
            if (pitched(f)) c.push_back({sp.s.time(f), std::log2(sp.f0[f])});
        }
        for (DecompPoint& q : simplify(c, 0.01, kMaxPoints)) p.f0Contour.push_back({q.time, std::pow(2.0, q.value)});
        p.subharmonicDb = sp.harmEnergy > 0 ? std::max(-60.0, 10 * std::log10(std::max(sp.subEnergy, 1e-30) / sp.harmEnergy)) : NAN;
        readShape(sp.harmShape, sp.grid, 0.9 * p.f0MinHz, p);
        readFlutter(clip, sp, hShare, upper, p);
        d.parts.push_back(std::move(p));
    }
    if (nTot / tot >= o.minShare) {
        DecompPart p;
        p.kind = "noise";
        p.energyShare = nTot / tot;
        readEnvelope(sp.noiseE, sp.s.hopSec, p);
        readShape(sp.noiseShape, sp.grid, 0, p);
        readFlutter(clip, sp, nShare, upper, p);
        d.parts.push_back(std::move(p));
    }
    std::sort(d.parts.begin(), d.parts.end(), [](const auto& a, const auto& b) { return a.energyShare > b.energyShare; });

    if (o.resynthesize && !d.parts.empty()) {
        GraphResult g = buildGraph(clip, sp, motion, d.parts);
        d.graphJson = std::move(g.json);
        d.resynthesis = std::move(g.samples);
        d.explained = g.explained;
    }
    d.text = describe(d);
    return d;
}

} // namespace broaudio::ear
