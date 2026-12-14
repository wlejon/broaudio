// decompose()'s SynthGraph (ear_decompose_graph.h): a partials layer playing
// the harmonics' measured levels, a bank layer shaping white noise to the
// noise's measured bands, the flutter the render lacks, the levels.

#include "ear_decompose_graph.h"

#include "broaudio/ear/hearing.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>

namespace broaudio::ear::detail {

namespace {

constexpr int kFrameStep = 2;          // table frames every 2 split hops (10 ms)
constexpr double kBankLowHz = 40;      // the noise bank's third-octave bands (from the grid's bottom)
constexpr double kBankQ = 4.32;        // a third of an octave
constexpr double kSilentDb = -200;

struct Flutter {
    double hz = NAN, depthDb = 0, regularity = 0;
};

std::string num(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

double toDb(double amp) { return amp > 1e-6 ? 20 * std::log10(amp) : kSilentDb; }

// An env node through `pts`, its first point placed at 0, held to
// `duration` after its last.
std::string envJson(const std::vector<DecompPoint>& pts, double duration) {
    std::string s = "{\"type\":\"env\",\"start\":" + num(pts.front().value) + ",\"segments\":[";
    double t = 0;
    for (size_t i = 1; i < pts.size(); ++i) {
        const double dt = std::max(1e-4, pts[i].time - t);
        s += (i > 1 ? "," : "") + std::string("{\"time\":") + num(dt) + ",\"level\":" + num(pts[i].value) + "}";
        t += dt;
    }
    const double hold = std::max(1e-3, duration - t);
    s += (pts.size() > 1 ? "," : "") + std::string("{\"time\":") + num(hold) + ",\"level\":" + num(pts.back().value) + "}]}";
    return s;
}

// A table's frames: rows of amplitudes at `times`.
std::string framesJson(const std::vector<double>& times, const std::vector<std::vector<double>>& rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        s += (i ? "," : "") + std::string("{\"time\":") + num(times[i]) + ",\"db\":[";
        for (size_t c = 0; c < rows[i].size(); ++c) s += (c ? "," : "") + num(toDb(rows[i][c]));
        s += "]}";
    }
    return s + "]";
}

// One part's layer, ids prefixed with `L`: the source (partials on the pitch
// contour, or white noise through the bank), its gain, its flutter gate.
struct Source {
    std::vector<double> times;
    std::vector<std::vector<double>> rows;   // harmonic or band amplitudes per frame
    std::vector<double> bandHz;              // bank: the bands
    std::vector<std::vector<double>> response;   // bank: each band's power on the grid
};

std::string layerJson(char L, const DecompPart& p, const Source& src, double gain, const Flutter& fl, double duration) {
    const std::string id(1, L);
    auto node = [&](const std::string& n) { return "\"" + id + "_" + n + "\""; };
    std::string s = "{\"gain\":" + num(gain) + ",\"nodes\":{";
    if (p.kind == "harmonic") {
        s += node("p") + ":" + envJson(p.f0Contour, duration) + ",";
        s += node("o") + ":{\"type\":\"partials\",\"freq\":" + node("p") + ",\"frames\":" + framesJson(src.times, src.rows) + "}";
    } else {
        s += node("s") + ":{\"type\":\"noise\",\"color\":\"white\"},";
        s += node("o") + ":{\"type\":\"bank\",\"input\":" + node("s") + ",\"q\":" + num(kBankQ) + ",\"bands\":[";
        for (size_t b = 0; b < src.bandHz.size(); ++b) s += (b ? "," : "") + num(src.bandHz[b]);
        s += "],\"frames\":" + framesJson(src.times, src.rows) + "}";
    }
    std::string out = node("o");
    if (!std::isnan(fl.hz) && fl.depthDb >= 1.0) {
        // The wobble as a gate between 1 - d and 1 whose dB swing is about
        // 2.8x the rms depth; events as irregular as the wobble was.
        const double d = std::min(0.95, 1 - std::pow(10.0, -2.8 * fl.depthDb / 20));
        const double irr = std::clamp(1 - fl.regularity, 0.0, 1.0);
        s += "," + node("g") + ":{\"type\":\"impulses\",\"shape\":\"hann\",\"rate\":" + num(fl.hz) +
             ",\"jitter\":" + num(irr) + ",\"length\":" + num(0.9 / fl.hz) + ",\"ampJitter\":" + num(0.7 * irr) + "}";
        s += "," + node("a") + ":{\"type\":\"mix\",\"inputs\":[" + num(1 - d) + ",{\"node\":" + node("g") + ",\"weight\":" + num(d) + "}]}";
        s += "," + node("f") + ":{\"type\":\"mul\",\"a\":" + node("o") + ",\"b\":" + node("a") + "}";
        out = node("f");
    }
    s += "},\"output\":" + out + "}";
    return s;
}

std::string graphJson(const std::vector<std::string>& layers, const std::vector<char>& ids) {
    std::string s = "{\"layers\":{";
    for (size_t i = 0; i < layers.size(); ++i) s += (i ? "," : "") + std::string("\"") + ids[i] + "\":" + layers[i];
    return s + "}}";
}

std::vector<float> render(const std::string& json, int rate, size_t n) {
    const auto g = SynthGraph::fromJson(json);
    SynthRenderOptions ro;
    ro.sampleRate = rate;
    ro.maxSeconds = static_cast<double>(n) / rate + 0.05;
    ro.compiled = false;
    std::vector<float> v = renderSynth(g, ro);
    v.resize(n, 0.0f);
    return v;
}

// Non-negative least squares by coordinate descent from `w`: w >= 0
// minimising sum_b omega_b (sum_i w_i S_ib - T_b)^2.
void nnls(const std::vector<std::vector<double>>& S, const std::vector<double>& T, const std::vector<double>& omega,
          std::vector<double>& w) {
    const size_t I = S.size(), B = T.size();
    std::vector<double> fit(B, 0.0);
    for (size_t i = 0; i < I; ++i)
        for (size_t b = 0; b < B; ++b) fit[b] += w[i] * S[i][b];
    for (int sweep = 0; sweep < 300; ++sweep) {
        double moved = 0;
        for (size_t i = 0; i < I; ++i) {
            double num = 0, den = 0;
            for (size_t b = 0; b < B; ++b) {
                if (S[i][b] == 0) continue;
                const double rest = fit[b] - w[i] * S[i][b];
                num += omega[b] * S[i][b] * (T[b] - rest);
                den += omega[b] * S[i][b] * S[i][b];
            }
            const double nw = den > 0 ? std::max(0.0, num / den) : 0.0;
            if (nw != w[i]) {
                for (size_t b = 0; b < B; ++b) fit[b] += (nw - w[i]) * S[i][b];
                moved = std::max(moved, std::abs(nw - w[i]) / std::max(1e-30, nw + w[i]));
                w[i] = nw;
            }
        }
        if (moved < 1e-5) break;
    }
}

// The harmonic part's table: the split's harmonic amplitudes every
// kFrameStep frames (each the rms over +-2 frames, so a harmonic missing
// from one frame dips rather than drops out), as many columns as any frame
// uses.
Source harmonicSource(const Split& sp) {
    Source src;
    const int F = sp.s.frames, H = Split::kHarmCols;
    int cols = 1;
    for (int f = 0; f < F; ++f)
        for (int h = H; h > cols; --h)
            if (sp.harmAmp[static_cast<size_t>(f) * H + h - 1] > 0) { cols = h; break; }
    for (int f = 0; f < F; f += kFrameStep) {
        src.times.push_back(sp.s.time(f));
        std::vector<double> row(cols);
        for (int h = 0; h < cols; ++h) {
            double e = 0;
            for (int q = f - 2; q <= f + 2; ++q) {
                if (q < 0 || q >= F) continue;
                const double a = sp.harmAmp[static_cast<size_t>(q) * H + h];
                e += a * a;
            }
            row[h] = std::sqrt(e / 5);
        }
        src.rows.push_back(std::move(row));
    }
    return src;
}

// The noise part's table: per frame, the third-octave bands' gains whose
// summed responses (white noise through each band, as the split's STFT reads
// it) best match the frame's noise bands, in relative error. The target is
// the frame's noise level over all bands (+-2 frames) times each band's share
// of it averaged over the time the band's width needs to read a steady level
// (a window of two over its bandwidth: +-2 frames at 2 kHz, +-17 at 100 Hz,
// at most +-20), so the table carries the noise's level and colour, not one
// recording's chance fluctuations of a narrow band (the bank's noise brings
// its own). The noise source's absolute level is left to the levels.
Source noiseSource(const Split& sp, int rate) {
    Source src;
    for (int k = 0;; ++k) {
        const double hz = kBankLowHz * std::pow(2.0, k / 3.0);
        if (hz > std::min(16000.0, 0.45 * rate) || static_cast<int>(src.bandHz.size()) == 32) break;
        src.bandHz.push_back(hz);
    }
    const int F = sp.s.frames, B = sp.bands(), N = static_cast<int>(src.bandHz.size());
    // Band n's power response on the grid: per bin, its two state-variable
    // bandpasses' |H|^4 (unity at its centre) seen through the STFT's Hann
    // window (its kernel's power over +-4 bins, normalised so white noise
    // reads 1), summed over the grid band's bins. At the bottom of the grid
    // bands are a bin or two apart and the window is most of what a bin reads.
    constexpr int kSub = 8, kReach = 4;
    std::vector<double> kernel(2 * kReach * kSub + 1);
    double kernelSum = 0;
    for (size_t j = 0; j < kernel.size(); ++j) {
        const double d = static_cast<double>(j) / kSub - kReach;
        auto sinc = [](double x) { return std::abs(x) < 1e-9 ? 1.0 : std::sin(std::numbers::pi * x) / (std::numbers::pi * x); };
        const double w = 0.5 * sinc(d) + 0.25 * sinc(d - 1) + 0.25 * sinc(d + 1);
        kernel[j] = w * w;
        kernelSum += w * w;
    }
    for (double& v : kernel) v /= kernelSum;
    std::vector<std::vector<double>> R(N, std::vector<double>(B, 0.0));
    const double k = 1 / (kBankQ * 0.64359425290558262);   // each of a band's two bandpasses
    for (int n = 0; n < N; ++n) {
        const double tc = std::tan(std::numbers::pi * std::min(0.49, src.bandHz[n] / rate));
        auto H2 = [&](double hz) {
            const double w = std::tan(std::numbers::pi * std::clamp(hz / rate, 0.0, 0.499)) / tc;
            const double kw = k * w;
            const double one = kw * kw / ((1 - w * w) * (1 - w * w) + kw * kw);
            return one * one;
        };
        for (int bin = 1; bin < sp.s.bins; ++bin) {
            const int b = sp.binBand[bin];
            if (b < 0) continue;
            double p = 0;
            for (size_t j = 0; j < kernel.size(); ++j) {
                const double d = static_cast<double>(j) / kSub - kReach;
                p += kernel[j] * H2(std::abs((bin + d) * sp.s.binHz));
            }
            R[n][b] += p;
        }
    }
    double top = 0;
    for (double v : sp.noise) top = std::max(top, v);
    std::vector<int> reach(B);
    for (int b = 0; b < B; ++b) {
        const double width = std::max(sp.grid.hi[b] - sp.grid.lo[b], sp.s.binHz);
        reach[b] = std::clamp(static_cast<int>(std::lround(2 / width / sp.s.hopSec / 2)), 2, 20);
    }
    // The level over all bands follows the frame (+-2 frames); each band's
    // share of it is what is averaged over the band's window.
    std::vector<double> level(F, 0.0);
    for (int f = 0; f < F; ++f) {
        int cnt = 0;
        for (int q = std::max(0, f - 2); q <= std::min(F - 1, f + 2); ++q, ++cnt) level[f] += sp.noiseE[q];
        level[f] /= cnt;
    }
    std::vector<double> g(N, 0.0), T(B), omega(B);
    for (int f = 0; f < F; ++f) {
        double mx = 0;
        for (int b = 0; b < B; ++b) {
            double sum = 0, lv = 0;
            for (int q = std::max(0, f - reach[b]); q <= std::min(F - 1, f + reach[b]); ++q) {
                sum += sp.band(sp.noise, q, b);
                lv += sp.noiseE[q];
            }
            T[b] = lv > 0 ? level[f] * sum / lv : 0.0;
            mx = std::max(mx, T[b]);
        }
        for (int b = 0; b < B; ++b) {
            const double e = T[b] + 1e-3 * mx + 1e-7 * top;
            omega[b] = e > 0 ? 1 / (e * e) : 0;
        }
        nnls(R, T, omega, g);
        if (f % kFrameStep) continue;
        src.times.push_back(sp.s.time(f));
        std::vector<double> row(N);
        for (int n = 0; n < N; ++n) row[n] = std::sqrt(g[n]);
        src.rows.push_back(std::move(row));
    }
    src.response = std::move(R);
    return src;
}

// The noise table corrected by its render (`s`, the noise layer alone): the
// bands of one noise sum coherently where they overlap, which the responses
// leave out. Each band's column moves by the mean log ratio of target to
// render over the grid bands, weighted by its share of the render there
// (damped, as amplitude: half the power ratio's log).
void correctNoise(Source& src, const Split& target, const Split& s) {
    const int B = target.bands(), N = static_cast<int>(src.bandHz.size()), F = target.s.frames;
    std::vector<double> T(B, 0.0), Rr(B, 0.0), mean(N, 0.0);
    for (int f = 0; f < F; ++f)
        for (int b = 0; b < B; ++b) {
            T[b] += target.band(target.noise, f, b);
            Rr[b] += s.band(s.noise, f, b) + s.band(s.harm, f, b);
        }
    for (const auto& row : src.rows)
        for (int n = 0; n < N; ++n) mean[n] += row[n] * row[n];
    double top = 0;
    for (double v : T) top = std::max(top, v);
    for (int n = 0; n < N; ++n) {
        double num = 0, den = 0;
        for (int b = 0; b < B; ++b) {
            if (!(T[b] > 1e-6 * top) || !(Rr[b] > 0)) continue;
            double all = 0;
            for (int q = 0; q < N; ++q) all += mean[q] * src.response[q][b];
            if (!(all > 0)) continue;
            const double w = mean[n] * src.response[n][b] / all;
            num += w * std::log(T[b] / Rr[b]);
            den += w;
        }
        if (!(den > 0)) continue;
        const double k = std::exp(std::clamp(0.35 * num / den, -3.0, 3.0));
        for (auto& row : src.rows) row[n] *= k;
    }
}


// A-weighting's power gain at `hz` (IEC 61672), 1 at 1 kHz: the part's
// energy as the ear weighs it, so rumble under hearing does not set levels.
double aWeight(double hz) {
    const double f2 = hz * hz;
    const double ra = 12194.0 * 12194.0 * f2 * f2 /
                      ((f2 + 20.6 * 20.6) * std::sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9)) * (f2 + 12194.0 * 12194.0));
    return ra * ra * 1.5848931924611136;   // +2.0 dB puts 1 kHz at 1
}

// A frame-by-band power, A-weighted, summed.
double weighted(const Split& s, const std::vector<double>& v) {
    double t = 0;
    for (int b = 0; b < s.bands(); ++b) {
        const double w = aWeight(s.grid.centre[b]);
        for (int f = 0; f < s.s.frames; ++f) t += w * s.band(v, f, b);
    }
    return t;
}

}  // namespace

double heardShare(const Clip& a, const Clip& b) {
    LoudnessOptions lo;
    lo.events = false;
    const LoudnessReport x = loudness(a, lo), y = loudness(b, lo);
    // Each cell the mean of the 5 frames (10 ms) around it: the ear's
    // temporal window (about 8 ms equivalent rectangular duration), so where
    // in its period a voice's pulse falls does not count, its flutter does.
    const int Z = kBarkBins, F = std::max(x.frames, y.frames);
    auto cell = [&](const LoudnessReport& r, int f, int z) {
        double t = 0;
        for (int q = f - 2; q <= f + 2; ++q)
            if (q >= 0 && q < r.frames) t += r.specificTime[static_cast<size_t>(q) * Z + z];
        return t / 5;
    };
    double mn = 0, mx = 0;
    for (int f = 0; f < F; ++f)
        for (int z = 0; z < Z; ++z) {
            const double p = cell(x, f, z), q = cell(y, f, z);
            mn += std::min(p, q);
            mx += std::max(p, q);
        }
    return mx > 0 ? mn / mx : NAN;
}

namespace {

} // namespace

GraphResult buildGraph(const Clip& clip, const Split& target, const std::vector<DecompPart>& parts,
                       const std::vector<std::vector<double>>& shares, double upperHz) {
    GraphResult out;
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();
    const double dur = clip.duration();
    const int F = target.s.frames;

    // The pitch the renders are split at, per frame: the harmonic part's contour.
    std::vector<double> contour(F, NAN);
    for (const DecompPart& p : parts) {
        if (p.kind != "harmonic" || p.f0Contour.empty()) continue;
        const auto& c = p.f0Contour;
        for (int f = 0; f < F; ++f) {
            const double t = target.s.time(f);
            size_t i = 0;
            while (i + 1 < c.size() && c[i + 1].time < t) ++i;
            if (i + 1 >= c.size() || t <= c.front().time) { contour[f] = t <= c.front().time ? c.front().value : c.back().value; continue; }
            const double u = (t - c[i].time) / std::max(1e-9, c[i + 1].time - c[i].time);
            contour[f] = c[i].value + (c[i + 1].value - c[i].value) * u;
        }
    }
    auto measure = [&](const std::string& json) {
        Clip r;
        r.sampleRate = rate;
        r.samples = render(json, rate, n);
        return std::make_pair(std::move(r), splitClip(r, contour));
    };

    const size_t P = parts.size();
    std::vector<char> ids;
    std::vector<Source> sources;
    for (const DecompPart& p : parts) {
        const bool harmonic = p.kind == "harmonic";
        ids.push_back(harmonic ? 'h' : 'n');
        sources.push_back(harmonic ? harmonicSource(target) : noiseSource(target, rate));
    }

    // Each layer alone (so no part of one reads as the other): its level,
    // then the flutter it lacks, then its level again.
    std::vector<double> gains(P, 1.0);
    std::vector<Flutter> flutter(P);
    auto layer = [&](size_t i) { return layerJson(ids[i], parts[i], sources[i], gains[i], flutter[i], dur); };
    auto level = [&](size_t i, const Split& s) {
        const double got = weighted(s, s.harm) + weighted(s, s.noise);
        const double want = weighted(target, parts[i].kind == "harmonic" ? target.harm : target.noise);
        if (want > 0 && got > 0) gains[i] *= std::sqrt(want / got);
    };
    for (size_t i = 0; i < P; ++i) {
        auto [r0, s0] = measure(graphJson({layer(i)}, {ids[i]}));
        level(i, s0);
        if (parts[i].kind != "harmonic") {
            for (int round = 0; round < 2; ++round) {
                auto [r, s] = measure(graphJson({layer(i)}, {ids[i]}));
                correctNoise(sources[i], target, s);
            }
        }
        {
            auto [r, s] = measure(graphJson({layer(i)}, {ids[i]}));
            level(i, s);
            DecompPart had;
            readFlutter(r, s, shares[i], upperHz, had);
            const DecompPart& p = parts[i];
            const double lack = p.flutterDepthDb * p.flutterDepthDb - had.flutterDepthDb * had.flutterDepthDb;
            if (!std::isnan(p.flutterHz) && lack > 1.0) flutter[i] = {p.flutterHz, std::sqrt(lack), p.flutterRegularity};
        }
        if (!std::isnan(flutter[i].hz)) {
            auto [r, s] = measure(graphJson({layer(i)}, {ids[i]}));
            level(i, s);
        }
    }
    std::vector<std::string> layers;
    for (size_t i = 0; i < P; ++i) layers.push_back(layer(i));
    out.json = graphJson(layers, ids);
    auto [r, s] = measure(out.json);
    out.explained = heardShare(clip, r);
    out.samples = std::move(r.samples);
    return out;
}

} // namespace broaudio::ear::detail
