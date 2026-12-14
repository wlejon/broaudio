// decompose()'s SynthGraph (ear_decompose_graph.h): the layers, the branch
// gains solved against renders, the flutter the render lacks, the levels.

#include "ear_decompose_graph.h"

#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace broaudio::ear::detail {

namespace {

struct Branch {
    const char* mode = nullptr;   // nullptr: the source itself
    double hz = 0, q = 0.707;
};

struct Flutter {
    double hz = NAN, depthDb = 0, regularity = 0;
};

std::string num(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}

// An env node through `pts` (value already in the node's units), its first
// point placed at 0, held to `duration` after its last.
std::string envJson(const std::vector<DecompPoint>& pts, double duration, const char* curve, bool asAmp) {
    auto val = [&](double v) { return asAmp ? std::max(1e-3, std::pow(10.0, v / 20)) : v; };
    std::string s = "{\"type\":\"env\",\"start\":" + num(val(pts.front().value)) + ",\"segments\":[";
    double t = 0;
    for (size_t i = 1; i < pts.size(); ++i) {
        const double dt = std::max(1e-4, pts[i].time - t);
        s += (i > 1 ? "," : "") + std::string("{\"time\":") + num(dt) + ",\"level\":" + num(val(pts[i].value)) +
             ",\"curve\":\"" + curve + "\"}";
        t += dt;
    }
    const double hold = std::max(1e-3, duration - t);
    s += (pts.size() > 1 ? "," : "") + std::string("{\"time\":") + num(hold) + ",\"level\":" + num(val(pts.back().value)) +
         ",\"curve\":\"linear\"}]}";
    return s;
}

// One part's layer, ids prefixed with `L`.
struct Band {
    double highpassHz = 0, lowpassHz = 0;   // 0: none
};

std::string layerJson(char L, const DecompPart& p, const std::vector<Branch>& br, const std::vector<double>& w, const Band& band,
                      double gain, const Flutter& fl, double duration) {
    const std::string id(1, L);
    auto node = [&](const std::string& n) { return "\"" + id + "_" + n + "\""; };
    std::string s = "{\"gain\":" + num(gain) + ",\"nodes\":{";
    const bool harmonic = p.kind == "harmonic";
    if (harmonic) {
        s += node("p") + ":" + envJson(p.f0Contour, duration, "linear", false) + ",";
        s += node("s") + ":{\"type\":\"osc\",\"wave\":\"saw\",\"freq\":" + node("p") + "},";
    } else {
        s += node("s") + ":{\"type\":\"noise\",\"color\":\"white\"}" + ",";
    }
    // The weighted branches, 16 to a mix node, and a mix of those.
    std::vector<std::string> inputs;
    for (size_t i = 0; i < br.size(); ++i) {
        if (!(w[i] > 0)) continue;
        std::string in = node("s");
        if (br[i].mode) {
            in = node("b" + std::to_string(i));
            s += in + ":{\"type\":\"filter\",\"mode\":\"" + br[i].mode + "\",\"input\":" + node("s") +
                 ",\"cutoff\":" + num(br[i].hz) + ",\"q\":" + num(br[i].q) + "},";
        }
        inputs.push_back("{\"node\":" + in + ",\"weight\":" + num(w[i]) + "}");
    }
    if (inputs.empty()) inputs.push_back("{\"node\":" + node("s") + ",\"weight\":0}");
    std::string top = node("m") + ":{\"type\":\"mix\",\"inputs\":[";
    if (inputs.size() <= 16) {
        for (size_t i = 0; i < inputs.size(); ++i) top += (i ? "," : "") + inputs[i];
    } else {
        for (size_t c = 0; c * 16 < inputs.size(); ++c) {
            const std::string sub = node("m" + std::to_string(c));
            s += sub + ":{\"type\":\"mix\",\"inputs\":[";
            for (size_t i = c * 16; i < std::min(inputs.size(), c * 16 + 16); ++i) s += (i > c * 16 ? "," : "") + inputs[i];
            s += "]},";
            top += (c ? "," : "") + sub;
        }
    }
    s += top + "]},";
    // The band the part spans: a bandpass's skirts fall only 6 dB an octave,
    // so the bank leaks past the part's edges without these.
    std::string shaped = node("m");
    if (band.highpassHz > 0) {
        s += node("hp") + ":{\"type\":\"filter\",\"mode\":\"highpass\",\"input\":" + shaped + ",\"cutoff\":" + num(band.highpassHz) + ",\"q\":0.707},";
        shaped = node("hp");
    }
    if (band.lowpassHz > 0) {
        s += node("lp") + ":{\"type\":\"filter\",\"mode\":\"lowpass\",\"input\":" + shaped + ",\"cutoff\":" + num(band.lowpassHz) + ",\"q\":0.707},";
        shaped = node("lp");
    }
    s += node("e") + ":" + envJson(p.envelope, duration, "exp", true) + ",";
    s += node("o") + ":{\"type\":\"mul\",\"a\":" + shaped + ",\"b\":" + node("e") + "}";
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

// Non-negative least squares by coordinate descent: w >= 0 minimising
// sum_b omega_b (sum_i w_i S_ib - T_b)^2.
std::vector<double> nnls(const std::vector<std::vector<double>>& S, const std::vector<double>& T,
                         const std::vector<double>& omega) {
    const size_t I = S.size(), B = T.size();
    std::vector<double> w(I, 0.0), fit(B, 0.0);
    for (int sweep = 0; sweep < 400; ++sweep) {
        double moved = 0;
        for (size_t i = 0; i < I; ++i) {
            double num = 0, den = 0;
            for (size_t b = 0; b < B; ++b) {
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
        if (moved < 1e-6) break;
    }
    return w;
}

double partEnergy(const Split& s, const DecompPart& p) {
    const std::vector<double>& e = p.kind == "harmonic" ? s.harmE : s.noiseE;
    double t = 0;
    for (double v : e) t += v;
    return t;
}

// The band spectrogram smoothed over 45 ms and half an octave: what two
// renders of one noise share (cell by cell they differ as much as two
// unrelated noises).
std::vector<double> smoothedCells(const Split& s) {
    const int F = s.s.frames, B = s.bands();
    std::vector<double> out(static_cast<size_t>(F) * B, 0.0);
    for (int f = 0; f < F; ++f) {
        for (int b = 0; b < B; ++b) {
            double sum = 0;
            for (int g = std::max(0, f - 4); g <= std::min(F - 1, f + 4); ++g) {
                for (int c = std::max(0, b - 1); c <= std::min(B - 1, b + 1); ++c) sum += s.band(s.harm, g, c) + s.band(s.noise, g, c);
            }
            out[static_cast<size_t>(f) * B + b] = sum;
        }
    }
    return out;
}

double explainedShare(const Split& a, const Split& b) {
    const std::vector<double> x = smoothedCells(a), y = smoothedCells(b);
    const size_t n = std::min(x.size(), y.size());
    double mx = 0;
    for (size_t i = 0; i < n; ++i) mx = std::max({mx, x[i], y[i]});
    double lo = 0, hi = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::max(x[i], y[i]) < mx * 1e-6) continue;
        lo += std::min(x[i], y[i]);
        hi += std::max(x[i], y[i]);
    }
    return hi > 0 ? lo / hi : NAN;
}

} // namespace

GraphResult buildGraph(const Clip& clip, const Split& target, const std::vector<DecompPart>& parts,
                       const std::vector<std::vector<double>>& shares, double upperHz) {
    GraphResult out;
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();
    const double dur = clip.duration();
    const int F = target.s.frames;

    // The pitch the renders play, per frame: the harmonic part's contour.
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
    std::vector<std::vector<Branch>> branches(P);
    std::vector<std::vector<double>> weights(P);
    std::vector<Band> bands(P);
    for (size_t i = 0; i < P; ++i) {
        const DecompPart& p = parts[i];
        const bool harmonic = p.kind == "harmonic";
        ids.push_back(harmonic ? 'h' : 'n');
        auto& br = branches[i];
        // A half-octave bank from 60 Hz (any shape at that resolution) and
        // the part's resonances (sharper).
        br.push_back({});
        for (int k = 0; k < 16; ++k) {
            const double hz = 60 * std::pow(2.0, k / 2.0);
            if (hz < 0.45 * rate) br.push_back({"bandpass", hz, 2.87});
        }
        for (const DecompResonance& r : p.resonances) {
            if (r.hz >= 0.45 * rate) continue;
            br.push_back({"bandpass", r.hz, std::clamp(r.hz / std::max(1.0, r.bandwidthHz), 0.7, 30.0)});
        }
        const std::vector<double>& T = harmonic ? target.harmShape : target.noiseShape;
        const int B = target.bands();
        const double from = harmonic ? 0.9 * p.f0MinHz : 0.0;
        double mxT = 0;
        for (int b = 0; b < B; ++b) mxT = std::max(mxT, T[b]);
        std::vector<double> omega(B, 0.0);
        for (int b = 0; b < B; ++b) {
            if (target.grid.centre[b] < from) continue;
            const double e = T[b] + 1e-3 * mxT;
            omega[b] = e > 0 ? 1.0 / (e * e) : 0.0;
        }
        // The part's span: from half the lowest band within 25 dB of its
        // peak to one and a half times the highest.
        Band& span = bands[i];
        for (int b = 0; b < B; ++b) {
            if (!(omega[b] > 0) || !(T[b] >= mxT * std::pow(10.0, -2.5))) continue;
            if (span.highpassHz == 0) span.highpassHz = 0.5 * target.grid.centre[b];
            span.lowpassHz = 1.5 * target.grid.centre[b];
        }
        if (span.highpassHz < 40) span.highpassHz = 0;
        if (span.lowpassHz > 0.4 * rate) span.lowpassHz = 0;
        std::vector<std::vector<double>> S;
        for (size_t j = 0; j < br.size(); ++j) {
            std::vector<double> one(br.size(), 0.0);
            one[j] = 1;
            const auto [r, s] = measure(graphJson({layerJson(ids[i], p, br, one, span, 1.0, {}, dur)}, {ids[i]}));
            S.push_back(harmonic ? s.harmShape : s.noiseShape);
        }
        weights[i] = nnls(S, T, omega);
        // The branches share a source, so their sum is not the sum of their
        // powers: render the layer, and move each branch's gain by the mean
        // log ratio of target to render over the bands where it carries the
        // predicted energy (three rounds, damped).
        auto& w = weights[i];
        for (int round = 0; round < 3; ++round) {
            const auto [r, s] = measure(graphJson({layerJson(ids[i], p, br, w, span, 1.0, {}, dur)}, {ids[i]}));
            const std::vector<double>& R = harmonic ? s.harmShape : s.noiseShape;
            std::vector<double> step(br.size(), 0.0);
            for (size_t j = 0; j < br.size(); ++j) {
                if (!(w[j] > 0)) continue;
                double num = 0, den = 0;
                for (int b = 0; b < B; ++b) {
                    if (!(omega[b] > 0) || !(T[b] > 1e-5 * mxT) || !(R[b] > 0)) continue;
                    double pred = 0;
                    for (size_t q = 0; q < br.size(); ++q) pred += w[q] * S[q][b];
                    if (!(pred > 0)) continue;
                    const double own = w[j] * S[j][b] / pred;
                    num += own * std::log(T[b] / R[b]);
                    den += own;
                }
                if (den > 0) step[j] = 0.7 * num / den;
            }
            for (size_t j = 0; j < br.size(); ++j) w[j] *= std::exp(std::clamp(step[j], -3.0, 3.0));
        }
    }

    // The levels, then the flutter the render lacks, then the levels again.
    std::vector<double> gains(P, 1.0);
    std::vector<Flutter> flutter(P);
    auto build = [&]() {
        std::vector<std::string> layers;
        for (size_t i = 0; i < P; ++i) layers.push_back(layerJson(ids[i], parts[i], branches[i], weights[i], bands[i], gains[i], flutter[i], dur));
        return graphJson(layers, ids);
    };
    auto level = [&](const Split& s) {
        for (size_t i = 0; i < P; ++i) {
            const double want = partEnergy(target, parts[i]), got = partEnergy(s, parts[i]);
            if (want > 0 && got > 0) gains[i] *= std::sqrt(want / got);
        }
    };
    {
        auto [r, s] = measure(build());
        level(s);
        for (size_t i = 0; i < P; ++i) {
            DecompPart had;
            readFlutter(r, s, shares[i], upperHz, had);
            const DecompPart& p = parts[i];
            const double lack = p.flutterDepthDb * p.flutterDepthDb - had.flutterDepthDb * had.flutterDepthDb;
            if (!std::isnan(p.flutterHz) && lack > 1.0) flutter[i] = {p.flutterHz, std::sqrt(lack), p.flutterRegularity};
        }
    }
    {
        auto [r, s] = measure(build());
        level(s);
    }
    out.json = build();
    auto [r, s] = measure(out.json);
    out.explained = explainedShare(target, s);
    out.samples = std::move(r.samples);
    return out;
}

} // namespace broaudio::ear::detail
