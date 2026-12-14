// decompose()'s SynthGraph (ear_decompose_graph.h): a partials layer playing
// the harmonics' measured levels, a bank layer ringing on each pulse to the
// noise's pulse-locked bands, a bank layer shaping white noise to the rest,
// the levels.

#include "ear_decompose_graph.h"

#include "broaudio/ear/hearing.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <numeric>
#include <string>

namespace broaudio::ear::detail {

namespace {

constexpr int kFrameStep = 2;          // table frames every 2 split hops (10 ms)
constexpr double kBankLowHz = 40;      // the noise bank's third-octave bands (from the grid's bottom)
constexpr double kBankQ = 4.32;        // a third of an octave
constexpr double kSilentDb = -200;

std::string num(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

// A time, to the microsecond.
std::string sec(double t) {
    char b[48];
    std::snprintf(b, sizeof b, "%.6f", t);
    return b;
}

double toDb(double amp) { return amp > 1e-6 ? 20 * std::log10(amp) : kSilentDb; }

// A table's frames: rows of amplitudes at `times`, and their phases when
// `phases` has rows.
std::string framesJson(const std::vector<double>& times, const std::vector<std::vector<double>>& rows,
                       const std::vector<std::vector<double>>& phases) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        s += (i ? "," : "") + std::string("{\"time\":") + sec(times[i]) + ",\"db\":[";
        for (size_t c = 0; c < rows[i].size(); ++c) s += (c ? "," : "") + num(toDb(rows[i][c]));
        s += "]";
        if (i < phases.size()) {
            s += ",\"phase\":[";
            for (size_t c = 0; c < phases[i].size(); ++c) {
                char b[16];
                std::snprintf(b, sizeof b, "%.3f", phases[i][c]);
                s += (c ? "," : "") + std::string(b);
            }
            s += "]";
        }
        s += "}";
    }
    return s + "]";
}

// One layer's tables. Its kind is its id: 'h' partials on the pulses, 'p' an
// impulse on each pulse through the bank, 'n' white noise through a flat bank.
struct Source {
    char kind = 'n';
    std::vector<double> times;
    std::vector<std::vector<double>> rows;   // harmonic or band amplitudes per frame
    std::vector<std::vector<double>> phases; // partials: each harmonic's phase per frame
    std::vector<double> bandHz;              // bank: the bands
    std::vector<std::vector<double>> response;   // bank: each band's power on the grid
};

// A signal through values at times (a track node).
struct Curve {
    std::vector<double> times, values;
};

// A track's values to 9 digits: a rate a part in 10^4 off moves the
// oscillator a cycle in 10^4, which over a few hundred cycles turns a high
// harmonic's phase.
std::string trackJson(const Curve& t) {
    std::string s = "{\"type\":\"track\",\"frames\":[";
    for (size_t i = 0; i < t.times.size(); ++i) {
        char b[32];
        std::snprintf(b, sizeof b, "%.9g", t.values[i]);
        s += (i ? "," : "") + std::string("{\"time\":") + sec(t.times[i]) + ",\"value\":" + b + "}";
    }
    return s + "]}";
}

std::string layerJson(const Source& src, double gain, const Curve& pitch) {
    const std::string id(1, src.kind);
    auto node = [&](const std::string& n) { return "\"" + id + "_" + n + "\""; };
    std::string s = "{\"gain\":" + num(gain) + ",\"nodes\":{";
    if (src.kind == 'h') {
        s += node("p") + ":" + trackJson(pitch) + ",";
        s += node("o") + ":{\"type\":\"partials\",\"freq\":" + node("p") + ",\"frames\":" + framesJson(src.times, src.rows, src.phases) + "}";
    } else {
        if (src.kind == 'p') {
            // One impulse a cycle: the event phase reaches 1 as each beat's
            // cycle ends, at the next beat.
            s += node("p") + ":" + trackJson(pitch) + ",";
            s += node("s") + ":{\"type\":\"impulses\",\"shape\":\"impulse\",\"rate\":" + node("p") + "},";
        } else {
            s += node("s") + ":{\"type\":\"noise\",\"color\":\"white\"},";
        }
        s += node("o") + ":{\"type\":\"bank\",\"input\":" + node("s") + ",\"q\":" + num(kBankQ) +
             (src.kind == 'n' ? ",\"envelope\":\"flat\"" : "") + ",\"bands\":[";
        for (size_t b = 0; b < src.bandHz.size(); ++b) s += (b ? "," : "") + num(src.bandHz[b]);
        s += "],\"frames\":" + framesJson(src.times, src.rows, {}) + "}";
    }
    s += "},\"output\":" + node("o") + "}";
    return s;
}

double valueAt(const Curve& c, double t) {
    if (c.times.empty()) return NAN;
    if (t <= c.times.front()) return c.values.front();
    if (t >= c.times.back()) return c.values.back();
    const size_t j = static_cast<size_t>(std::upper_bound(c.times.begin(), c.times.end(), t) - c.times.begin());
    const double u = (t - c.times[j - 1]) / (c.times[j] - c.times[j - 1]);
    return c.values[j - 1] + (c.values[j] - c.values[j - 1]) * u;
}

// A 10 ms table at the motion's 2 ms steps: each column straight between
// its frames (a harmonic's as its complex coefficient, so its phase blends
// rather than jumps), times the motion where the column sounds (band b's
// centre, or harmonic h at h times the pitch): over a period for the pulsed
// layers, whose pulses are their motion within one; within it for the noise.
void expand(Source& src, const Motion& mo, const Curve& pitch) {
    const bool partials = !src.phases.empty();
    const size_t F = src.times.size(), C = src.rows.empty() ? 0 : src.rows[0].size();
    if (F == 0) return;
    Source out;
    out.kind = src.kind;
    out.bandHz = src.bandHz;
    out.response = src.response;
    for (int k = 0; k < mo.steps(); ++k) {
        const double t = k * mo.hopSec;
        size_t j = static_cast<size_t>(std::upper_bound(src.times.begin(), src.times.end(), t) - src.times.begin());
        const size_t i0 = j == 0 ? 0 : j - 1, i1 = std::min(F - 1, j);
        const double u = i1 == i0 ? 0.0 : std::clamp((t - src.times[i0]) / (src.times[i1] - src.times[i0]), 0.0, 1.0);
        const double f0 = partials ? valueAt(pitch, t) : 0.0;
        std::vector<double> row(C), ph(partials ? C : 0);
        for (size_t c = 0; c < C; ++c) {
            const double hz = partials ? f0 * static_cast<double>(c + 1) : src.bandHz[c];
            const double m = mo.at(hz, t, src.kind == 'n');
            if (partials) {
                const double a0 = src.rows[i0][c], a1 = src.rows[i1][c];
                const double re = (1 - u) * a0 * std::cos(src.phases[i0][c]) + u * a1 * std::cos(src.phases[i1][c]);
                const double im = (1 - u) * a0 * std::sin(src.phases[i0][c]) + u * a1 * std::sin(src.phases[i1][c]);
                row[c] = m * std::hypot(re, im);
                ph[c] = std::atan2(im, re);
            } else {
                row[c] = m * ((1 - u) * src.rows[i0][c] + u * src.rows[i1][c]);
            }
        }
        out.times.push_back(t);
        out.rows.push_back(std::move(row));
        if (partials) out.phases.push_back(std::move(ph));
    }
    src = std::move(out);
}

// The pitch the partials play: the split's beats, each rate held from its
// sample to the one before the next beat's, so the oscillator runs the
// split's cycles sample for sample.
Curve pitchTrack(const Split& sp, int rate) {
    Curve t;
    const std::vector<Beat>& b = sp.beats;
    for (size_t k = 0; k < b.size(); ++k) {
        t.times.push_back(static_cast<double>(b[k].at) / rate);
        t.values.push_back(b[k].hz);
        if (k + 1 < b.size() && b[k + 1].at > b[k].at + 1) {
            t.times.push_back(static_cast<double>(b[k + 1].at - 1) / rate);
            t.values.push_back(b[k].hz);
        }
    }
    if (t.times.empty()) { t.times.push_back(0); t.values.push_back(100); }
    return t;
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
    src.kind = 'h';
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
        // The phases against the oscillator's own cycles (the split's, which
        // the pitch track plays): harmonic h at c cycles is cos(2 pi h (c -
        // c_centre) + P), and the node's harmonics are sines (sin(x + pi/2)
        // is that cosine).
        const float* P = &sp.harmPhase[static_cast<size_t>(f) * H];
        const double centre = sp.cycles[std::min(sp.cycles.size() - 1, static_cast<size_t>(f) * sp.s.hop)];
        const double turn = centre - std::floor(centre);
        std::vector<double> ph(cols, 0.0);
        for (int h = 0; h < cols; ++h) {
            const double p = P[h] - 2 * std::numbers::pi * (h + 1) * turn + std::numbers::pi / 2;
            ph[h] = std::remainder(p, 2 * std::numbers::pi);
        }
        src.phases.push_back(std::move(ph));
        src.rows.push_back(std::move(row));
    }
    return src;
}

// Per grid band, the frames either side over which its level reads
// steadily: a window of two over its bandwidth, +-2 frames at least, +-20 at
// most.
std::vector<int> bandReach(const Split& sp) {
    std::vector<int> reach(sp.bands());
    for (int b = 0; b < sp.bands(); ++b) {
        const double width = std::max(sp.grid.hi[b] - sp.grid.lo[b], sp.s.binHz);
        reach[b] = std::clamp(static_cast<int>(std::lround(2 / width / sp.s.hopSec / 2)), 2, 20);
    }
    return reach;
}

// Per cell, `part`'s share of `whole` over the band's steady window (sums
// over it, so a cell's chance estimate counts as little as its power).
std::vector<double> smoothShare(const Split& sp, const std::vector<double>& part, const std::vector<double>& whole) {
    const int F = sp.s.frames, B = sp.bands();
    const std::vector<int> reach = bandReach(sp);
    std::vector<double> share(part.size(), 0.0);
    for (int b = 0; b < B; ++b) {
        for (int f = 0; f < F; ++f) {
            double p = 0, w = 0;
            for (int q = std::max(0, f - reach[b]); q <= std::min(F - 1, f + reach[b]); ++q) {
                p += sp.band(part, q, b);
                w += sp.band(whole, q, b);
            }
            share[static_cast<size_t>(f) * B + b] = w > 0 ? std::clamp(p / w, 0.0, 1.0) : 0.0;
        }
    }
    return share;
}

// The noise part's table: per frame, the third-octave bands' gains whose
// summed responses (white noise through each band, as the split's STFT reads
// it) best match the frame's noise bands, in relative error. The target is
// the frame's noise level over all bands (+-2 frames) times each band's share
// of it averaged over the time the band's width needs to read a steady level
// (a window of two over its bandwidth: +-2 frames at 2 kHz, +-17 at 100 Hz,
// at most +-20), so the table carries the noise's level and colour, not one
// recording's chance fluctuations of a narrow band (the bank's noise brings
// its own). The noise source's absolute level is left to the levels. `cells`
// is the target, frame by band on `sp`'s grid.
Source bankSource(const Split& sp, const std::vector<double>& cells, char kind, int rate) {
    Source src;
    src.kind = kind;
    for (int k = 0;; ++k) {
        const double hz = kBankLowHz * std::pow(2.0, k / 3.0);
        if (hz > std::min(16000.0, 0.45 * rate) || static_cast<int>(src.bandHz.size()) == 32) break;
        src.bandHz.push_back(hz);
    }
    const int F = sp.s.frames, B = sp.bands(), N = static_cast<int>(src.bandHz.size());
    // Band n's power response on the grid: per bin, its three state-variable
    // bandpasses' |H|^6 (unity at its centre) seen through the STFT's Hann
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
    const double k = 1 / (kBankQ * 0.50982551714380052);   // each of a band's three bandpasses
    for (int n = 0; n < N; ++n) {
        const double tc = std::tan(std::numbers::pi * std::min(0.49, src.bandHz[n] / rate));
        auto H2 = [&](double hz) {
            const double w = std::tan(std::numbers::pi * std::clamp(hz / rate, 0.0, 0.499)) / tc;
            const double kw = k * w;
            const double one = kw * kw / ((1 - w * w) * (1 - w * w) + kw * kw);
            return one * one * one;
        };
        // A flat bank holds each band at unit power whatever its width, so
        // its response is the band's share of its power over all bins; the
        // pulses' bank passes its input, so a wider band passes more.
        double total = 0;
        for (int bin = 1; bin < sp.s.bins; ++bin) {
            double p = 0;
            for (size_t j = 0; j < kernel.size(); ++j) {
                const double d = static_cast<double>(j) / kSub - kReach;
                p += kernel[j] * H2(std::abs((bin + d) * sp.s.binHz));
            }
            total += p;
            if (sp.binBand[bin] >= 0) R[n][sp.binBand[bin]] += p;
        }
        if (total > 0 && kind == 'n') for (double& v : R[n]) v /= total;
    }
    double top = 0;
    for (double v : cells) top = std::max(top, v);
    std::vector<double> frameE(F, 0.0);
    for (int f = 0; f < F; ++f)
        for (int b = 0; b < B; ++b) frameE[f] += sp.band(cells, f, b);
    const std::vector<int> reach = bandReach(sp);
    // The level over all bands follows the frame (+-2 frames); each band's
    // share of it is what is averaged over the band's window.
    std::vector<double> level(F, 0.0);
    for (int f = 0; f < F; ++f) {
        int cnt = 0;
        for (int q = std::max(0, f - 2); q <= std::min(F - 1, f + 2); ++q, ++cnt) level[f] += frameE[q];
        level[f] /= cnt;
    }
    std::vector<double> g(N, 0.0), T(B), omega(B);
    for (int f = 0; f < F; ++f) {
        double mx = 0;
        for (int b = 0; b < B; ++b) {
            double sum = 0, lv = 0;
            for (int q = std::max(0, f - reach[b]); q <= std::min(F - 1, f + reach[b]); ++q) {
                sum += sp.band(cells, q, b);
                lv += frameE[q];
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
// leave out. Each band's column moves by the mean log ratio of target (`T`,
// per grid band over the clip) to render over the grid bands in its own
// passband (its response there at least a quarter of its peak: a band's far
// skirt must not answer for a notch its neighbours cannot cut), weighted by
// its share of the render there; as amplitude, half the power ratio's log.
void correctNoise(Source& src, const std::vector<double>& T, const Split& s) {
    const int B = s.bands(), N = static_cast<int>(src.bandHz.size()), F = s.s.frames;
    std::vector<double> Rr(B, 0.0), mean(N, 0.0);
    for (int f = 0; f < F; ++f)
        for (int b = 0; b < B; ++b) Rr[b] += s.band(s.noise, f, b) + s.band(s.harm, f, b);
    for (const auto& row : src.rows)
        for (int n = 0; n < N; ++n) mean[n] += row[n] * row[n];
    double top = 0;
    for (double v : T) top = std::max(top, v);
    for (int n = 0; n < N; ++n) {
        const double peak = *std::max_element(src.response[n].begin(), src.response[n].end());
        double num = 0, den = 0;
        for (int b = 0; b < B; ++b) {
            if (!(T[b] > 1e-6 * top) || !(Rr[b] > 0) || !(src.response[n][b] >= 0.25 * peak)) continue;
            double all = 0;
            for (int q = 0; q < N; ++q) all += mean[q] * src.response[q][b];
            if (!(all > 0)) continue;
            const double w = mean[n] * src.response[n][b] / all;
            num += w * std::log(T[b] / Rr[b]);
            den += w;
        }
        if (!(den > 0)) continue;
        const double k = std::exp(std::clamp(0.5 * num / den, -3.0, 3.0));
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

GraphResult buildGraph(const Clip& clip, const Split& target, const Motion& motion, const std::vector<DecompPart>& parts) {
    GraphResult out;
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();

    // A render as the clip is heard: split plainly, at the clip's pulses.
    auto measure = [&](const std::string& json) {
        Clip r;
        r.sampleRate = rate;
        r.samples = render(json, rate, n);
        Split s = splitClip(r, target.f0, target.beats);
        return std::make_pair(std::move(r), std::move(s));
    };
    const Split plain = splitClip(clip, target.f0, target.beats);
    const size_t cells = plain.harm.size();
    const Curve pitch = pitchTrack(target, rate);
    bool hasH = false, hasN = false;
    for (const DecompPart& p : parts) (p.kind == "harmonic" ? hasH : hasN) = true;

    // The layers in turn, each alone. The harmonic layer's level makes its
    // render's A-weighted energy the target's harmonic part's (the split with
    // the motion divided out, where a pulsed voice's harmonics read as
    // harmonics; the layer carries that motion back). The noise part is two
    // layers: what of it is locked to the pulses (the clip's pulse-locked
    // part beyond the harmonic layer's render), as a pulse each cycle through
    // the bank, then what the clip holds beyond both (at least a tenth of
    // it) as noise. Each is fitted to its target band by band and frame by
    // frame: its level, its bands corrected by its render, its level again.
    std::vector<Source> sources;
    std::vector<double> gains;
    std::vector<char> ids;
    auto layer = [&](size_t i) { return layerJson(sources[i], gains[i], pitch); };
    auto alone = [&](size_t i) { return graphJson({layer(i)}, {ids[i]}); };
    auto add = [&](Source s) {
        expand(s, motion, pitch);
        ids.push_back(s.kind);
        sources.push_back(std::move(s));
        gains.push_back(1.0);
        return sources.size() - 1;
    };
    auto scale = [&](size_t i, double got, double want) {
        if (want > 0 && got > 0) gains[i] *= std::sqrt(want / got);
    };
    std::vector<double> total(cells), rest(cells);
    for (size_t c = 0; c < cells; ++c) rest[c] = total[c] = plain.harm[c] + plain.noise[c];
    auto subtract = [&](size_t i) {
        const Split s = measure(alone(i)).second;
        for (size_t c = 0; c < cells; ++c) rest[c] -= s.harm[c] + s.noise[c];
    };
    auto level = [&](size_t i, const std::vector<double>& want) {
        const Split s = measure(alone(i)).second;
        scale(i, weighted(s, s.harm) + weighted(s, s.noise), weighted(plain, want));
    };
    auto fit = [&](size_t i, const std::vector<double>& want) {
        std::vector<double> T(plain.bands(), 0.0);
        for (int f = 0; f < plain.s.frames; ++f)
            for (int b = 0; b < plain.bands(); ++b) T[b] += plain.band(want, f, b);
        level(i, want);
        for (int round = 0; round < 4; ++round) correctNoise(sources[i], T, measure(alone(i)).second);
        level(i, want);
    };
    // The noise's motion is read from the clip's own noise, so it carries
    // that noise's chance flicker, which the layer's carriers then add again.
    // Per octave group, the motion's depth (the ratio to a power) whose
    // render's fast level movement is the clip's: movements' variances add,
    // so from renders at depth 1 and 0, depth^2 = (V_clip - V_0) / (V_1 - V_0).
    auto fitDepth = [&](size_t i) {
        auto flicker = [&] {
            std::vector<std::string> ls;
            for (size_t j = 0; j < sources.size(); ++j) ls.push_back(layer(j));
            Clip r;
            r.sampleRate = rate;
            r.samples = render(graphJson(ls, ids), rate, n);
            return groupFlicker(r, clip);
        };
        const std::vector<double> vc = groupFlicker(clip, clip), v1 = flicker();
        Source& s = sources[i];
        std::vector<std::vector<double>> mm(s.rows.size());
        for (size_t f = 0; f < s.rows.size(); ++f)
            for (size_t c = 0; c < s.bandHz.size(); ++c) {
                mm[f].push_back(std::max(0.05, motion.at(s.bandHz[c], s.times[f], true)));
                s.rows[f][c] /= mm[f][c];
            }
        const std::vector<double> v0 = flicker();
        std::vector<double> depth(vc.size(), 1.0);
        for (size_t g = 0; g < depth.size() && g < v0.size() && g < v1.size(); ++g)
            if (v1[g] - v0[g] > 1e-3) depth[g] = std::sqrt(std::clamp((vc[g] - v0[g]) / (v1[g] - v0[g]), 0.0, 2.25));
        for (size_t f = 0; f < s.rows.size(); ++f)
            for (size_t c = 0; c < s.bandHz.size(); ++c) {
                const size_t g = std::min(depth.size() - 1, static_cast<size_t>(motion.group(s.bandHz[c])));
                s.rows[f][c] *= std::pow(mm[f][c], depth[g]);
            }
    };

    if (hasH) {
        const size_t i = add(harmonicSource(target));
        Clip r;
        r.sampleRate = rate;
        r.samples = render(alone(i), rate, n);
        const Split s = splitClip(steady(r, motion), target.f0, target.beats);
        scale(i, weighted(s, s.harm) + weighted(s, s.noise), weighted(target, target.harm));
        subtract(i);
    }
    if (hasN) {
        // The pulse-locked part, steady (for the table, which the motion
        // multiplies) and plain (the target), beyond the harmonic part.
        auto locked = [&](const Clip& c) {
            Clip l;
            l.sampleRate = rate;
            l.samples = pulseLocked(c.samples, target.beats);
            return splitClip(l, target.f0, target.beats);
        };
        // The mean of k neighbours holds the locked part C and a k-th of the
        // rest's power N, so C = (k locked - all) / (k - 1).
        const Split ls = locked(steady(clip, motion)), lp = locked(clip);
        constexpr double k = 6;
        auto coherent = [&](double lockedE, double all) { return (k * lockedE - all) / (k - 1); };
        std::vector<double> pulseSteady(cells), noiseSteady(cells), pulseWant(cells);
        double pulseE = 0;
        for (size_t c = 0; c < cells; ++c) {
            const double cs = coherent(ls.harm[c] + ls.noise[c], target.harm[c] + target.noise[c]);
            pulseSteady[c] = std::clamp(cs - target.harm[c], 0.0, target.noise[c]);
            const double cp = coherent(lp.harm[c] + lp.noise[c], total[c]);
            pulseWant[c] = std::clamp(cp - (total[c] - rest[c]), 0.0, std::max(0.0, rest[c]));
        }
        // A cell's locked power is a few cycles' estimate: its share of the
        // noise is read over the time the band's width needs (as the noise
        // table's colour is), so neither layer's table flickers with it.
        std::vector<double> restPos(cells);
        for (size_t c = 0; c < cells; ++c) restPos[c] = std::max(0.0, rest[c]);
        const std::vector<double> shareSteady = smoothShare(target, pulseSteady, target.noise);
        const std::vector<double> shareWant = smoothShare(plain, pulseWant, restPos);
        for (size_t c = 0; c < cells; ++c) {
            pulseSteady[c] = shareSteady[c] * target.noise[c];
            noiseSteady[c] = target.noise[c] - pulseSteady[c];
            pulseWant[c] = shareWant[c] * restPos[c];
            pulseE += pulseWant[c];
        }
        if (pulseE > 0.05 * std::accumulate(rest.begin(), rest.end(), 0.0)) {
            Source p = bankSource(target, pulseSteady, 'p', rate);
            // An impulse train's power goes with its rate: rows as for unit
            // white noise.
            for (size_t f = 0; f < p.times.size(); ++f) {
                const double k = std::sqrt(rate / std::max(20.0, valueAt(pitch, p.times[f])));
                for (double& v : p.rows[f]) v *= k;
            }
            const size_t i = add(std::move(p));
            fit(i, pulseWant);
            subtract(i);
        }
        const size_t i = add(bankSource(target, noiseSteady, 'n', rate));
        std::vector<double> want(cells);
        for (size_t c = 0; c < cells; ++c) want[c] = std::max(rest[c], 0.1 * total[c]);
        fit(i, want);
        fitDepth(i);
        level(i, want);
    }
    std::vector<std::string> layers;
    for (size_t i = 0; i < sources.size(); ++i) layers.push_back(layer(i));
    out.json = graphJson(layers, ids);
    auto [r, s] = measure(out.json);
    out.explained = heardShare(clip, r);
    out.samples = std::move(r.samples);
    return out;
}

} // namespace broaudio::ear::detail
