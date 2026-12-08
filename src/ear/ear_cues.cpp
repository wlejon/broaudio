// cues() of include/broaudio/ear/cues.h.

#include "broaudio/ear/cues.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>

namespace broaudio::ear {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGravity = 9.81;

void fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2 * kPi / static_cast<double>(len);
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1);
            for (size_t k = 0; k < len / 2; ++k) {
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// Mono samples of a clip (the first channel's).
std::vector<double> mono(const Clip& c) {
    const int ch = std::max(1, c.channels);
    std::vector<double> m(c.samples.size() / static_cast<size_t>(ch));
    for (size_t i = 0; i < m.size(); ++i) m[i] = c.samples[i * static_cast<size_t>(ch)];
    return m;
}

// Power spectrum of x[a, b), zero-padded to n. Hann, or for a decaying
// stretch flat with a cosine taper over its last fifth (a Hann window would
// hide what dies early).
std::vector<double> power(const std::vector<double>& x, size_t a, size_t b, size_t n, bool decaying = false) {
    std::vector<std::complex<double>> buf(n, 0.0);
    const size_t len = std::min(b, x.size()) > a ? std::min(b, x.size()) - a : 0;
    for (size_t i = 0; i < len && i < n; ++i) {
        const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(len);
        double w;
        if (!decaying) w = 0.5 - 0.5 * std::cos(2 * kPi * u);
        else w = u < 0.8 ? 1.0 : 0.5 + 0.5 * std::cos(kPi * (u - 0.8) / 0.2);
        buf[i] = x[a + i] * w;
    }
    fft(buf);
    std::vector<double> p(n / 2);
    for (size_t k = 0; k < n / 2; ++k) p[k] = std::norm(buf[k]);
    return p;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

} // namespace

Cues cues(const Clip& clip) {
    Cues out;
    if (clip.sampleRate <= 0 || clip.samples.empty()) {
        out.text = "no sound\n";
        return out;
    }
    const Transcript tr = transcribe(clip);
    if (tr.events.empty()) {
        out.text = "no event\n";
        return out;
    }
    const int rate = clip.sampleRate;
    const std::vector<double> x = mono(clip);
    size_t loud = 0;
    for (size_t i = 1; i < tr.events.size(); ++i) {
        if (tr.events[i].energyDb > tr.events[loud].energyDb) loud = i;
    }
    const Event& ev = tr.events[loud];

    // Material: the loss factor of each ringing partial of the loudest event.
    double strongest = -1e9;
    for (const Partial& p : ev.partials) strongest = std::max(strongest, p.peakDb);
    std::vector<double> etas, weights;
    for (const Partial& p : ev.partials) {
        if (!(std::isfinite(p.t60) && p.t60 > 0.02 && p.freqHz > 30) || p.peakDb < strongest - 40) continue;
        PartialLoss pl;
        pl.freqHz = p.freqHz;
        pl.t60 = p.t60;
        pl.lossFactor = 2.2 / (p.freqHz * p.t60);
        pl.levelDb = p.peakDb - strongest;
        out.partials.push_back(pl);
    }
    if (!out.partials.empty()) {
        // Level-weighted median: each partial counted in proportion to its amplitude.
        std::vector<std::pair<double, double>> v;
        double total = 0;
        for (const PartialLoss& pl : out.partials) {
            const double w = std::pow(10.0, pl.levelDb / 20.0);
            v.push_back({pl.lossFactor, w});
            total += w;
        }
        std::sort(v.begin(), v.end());
        double acc = 0;
        for (const auto& [eta, w] : v) {
            acc += w;
            if (acc >= 0.5 * total) {
                out.lossFactor = eta;
                break;
            }
        }
        const double e = out.lossFactor;
        out.material = e < 0.002 ? "metal or glass" : e < 0.01 ? "stone or ceramic" : e < 0.03 ? "wood" : "plastic or rubber";
    }

    // Resonances: the body's spectrum against its own third-octave median.
    {
        const size_t a = static_cast<size_t>((ev.onsetTime + 0.005) * rate);
        const size_t b = static_cast<size_t>((ev.onsetTime + 0.150) * rate);
        size_t n = 8192;
        while (n < b - a) n <<= 1;
        const std::vector<double> p = power(x, a, b, n, true);
        const double binHz = static_cast<double>(rate) / static_cast<double>(n);
        std::vector<double> db(p.size()), smooth(p.size(), -300);
        for (size_t k = 0; k < p.size(); ++k) db[k] = 10 * std::log10(p[k] + 1e-300);
        for (size_t k = 1; k < p.size(); ++k) {
            const double hz = static_cast<double>(k) * binHz;
            const size_t lo = std::max<size_t>(1, static_cast<size_t>(hz * std::pow(2.0, -1.0 / 6) / binHz));
            const size_t hi = std::min(p.size() - 1, static_cast<size_t>(hz * std::pow(2.0, 1.0 / 6) / binHz) + 1);
            if (hi - lo < 4) continue;  // too few bins to tell a peak from its neighbourhood
            std::vector<double> w(db.begin() + static_cast<std::ptrdiff_t>(lo), db.begin() + static_cast<std::ptrdiff_t>(hi));
            smooth[k] = median(w);
        }
        double total = 0, peaked = 0, top = -300;
        for (size_t k = 1; k < p.size(); ++k) {
            const double hz = static_cast<double>(k) * binHz;
            if (hz < 40 || hz > 16000) continue;
            total += p[k];
            top = std::max(top, db[k]);
            if (smooth[k] > -300 && db[k] >= smooth[k] + 10) peaked += p[k];
        }
        out.resonantShare = total > 0 ? peaked / total : 0;
        // Separate peaks: local maxima 15 dB over the median (noise reaches that by chance about once in
        // 10^9 bins) and within 30 dB of the top, a sixth of an octave apart.
        std::vector<std::pair<double, double>> peaks;  // (dB, Hz)
        for (size_t k = 2; k + 2 < p.size(); ++k) {
            const double hz = static_cast<double>(k) * binHz;
            if (hz < 40 || hz > 16000 || smooth[k] <= -300) continue;
            if (db[k] >= db[k - 1] && db[k] >= db[k + 1] && db[k] >= smooth[k] + 15 && db[k] >= top - 30) {
                peaks.push_back({db[k], hz});
            }
        }
        std::sort(peaks.rbegin(), peaks.rend());
        for (const auto& [d, hz] : peaks) {
            bool apart = true;
            for (double h : out.resonanceHz) {
                if (std::fabs(std::log2(hz / h)) < 1.0 / 6) apart = false;
            }
            if (apart) out.resonanceHz.push_back(hz);
        }
        out.resonanceBands = static_cast<int>(out.resonanceHz.size());

        // Formants: the third-octave envelope against its two-octave trend, on a 1/24-octave grid.
        auto bandMean = [&](double hz, double halfOct) {
            const size_t lo = std::max<size_t>(1, static_cast<size_t>(hz * std::exp2(-halfOct) / binHz));
            const size_t hi = std::min(p.size() - 1, static_cast<size_t>(hz * std::exp2(halfOct) / binHz) + 1);
            double s = 0;
            for (size_t k = lo; k <= hi; ++k) s += p[k];
            return 10 * std::log10(s / static_cast<double>(hi - lo + 1) + 1e-300);
        };
        std::vector<double> hzs, env, rise;
        for (double hz = 50; hz <= 12000; hz *= std::exp2(1.0 / 24)) {
            const double e1 = bandMean(hz, 1.0 / 6), e2 = bandMean(hz, 1.0);
            hzs.push_back(hz);
            env.push_back(e1);
            rise.push_back(e1 - e2);
        }
        const double envTop = env.empty() ? 0 : *std::max_element(env.begin(), env.end());
        std::vector<std::pair<double, double>> fpk;  // (prominence, Hz)
        for (size_t i = 1; i + 1 < rise.size(); ++i) {
            if (rise[i] >= rise[i - 1] && rise[i] >= rise[i + 1] && rise[i] >= 4.0 && env[i] >= envTop - 30) {
                fpk.push_back({rise[i], hzs[i]});
            }
        }
        std::sort(fpk.rbegin(), fpk.rend());
        for (const auto& [prom, hz] : fpk) {
            bool apart = true;
            for (const Formant& f : out.formants) {
                if (std::fabs(std::log2(hz / f.freqHz)) < 1.0 / 3) apart = false;
            }
            if (apart) out.formants.push_back({hz, prom});
        }
    }

    // Glide: the strongest bin of 10 ms frames every 5 ms over the first 80 ms, while within 20 dB of the loudest frame.
    {
        std::vector<std::pair<double, double>> track;  // (t, log2 Hz)
        std::vector<double> levels;
        const size_t win = static_cast<size_t>(0.010 * rate), hop = static_cast<size_t>(0.005 * rate);
        const size_t n = 8192;
        const double binHz = static_cast<double>(rate) / n;
        std::vector<std::pair<double, double>> frames;  // (t, peak Hz) with level
        for (size_t a = static_cast<size_t>(ev.onsetTime * rate); a + win < x.size(); a += hop) {
            const double t = static_cast<double>(a) / rate - ev.onsetTime;
            if (t > 0.080) break;
            const std::vector<double> p = power(x, a, a + win, n);
            const size_t first = static_cast<size_t>(std::ceil(30.0 / binHz));
            size_t best = first;
            double e = 0;
            for (size_t k = 1; k < p.size(); ++k) {
                e += p[k];
                if (k >= first && p[k] > p[best]) best = k;
            }
            frames.push_back({t, static_cast<double>(best) * binHz});
            levels.push_back(10 * std::log10(e + 1e-300));
        }
        const double topLevel = levels.empty() ? 0 : *std::max_element(levels.begin(), levels.end());
        for (size_t i = 0; i < frames.size(); ++i) {
            if (levels[i] >= topLevel - 20) track.push_back({frames[i].first, std::log2(frames[i].second)});
        }
        if (track.size() >= 3) {
            // Median of the first and last thirds, so one frame's wrong bin does not decide it.
            const size_t third = std::max<size_t>(1, track.size() / 3);
            std::vector<double> first, last;
            for (size_t i = 0; i < third; ++i) first.push_back(track[i].second);
            for (size_t i = track.size() - third; i < track.size(); ++i) last.push_back(track[i].second);
            out.glideStartHz = std::exp2(median(first));
            out.glideEndHz = std::exp2(median(last));
            out.glideOctaves = median(last) - median(first);
        }
    }

    // Bounces.
    {
        std::vector<double> gaps;
        for (size_t i = 0; i < tr.events.size(); ++i) {
            Bounce b;
            b.time = tr.events[i].onsetTime;
            b.peakDb = tr.events[i].peakDb;
            if (i > 0) {
                b.gapBefore = b.time - tr.events[i - 1].onsetTime;
                b.impliedSpeed = kGravity * b.gapBefore / 2;
                b.impliedHeight = b.impliedSpeed * b.impliedSpeed / (2 * kGravity);
                b.levelChangeDb = b.peakDb - tr.events[i - 1].peakDb;
                gaps.push_back(b.gapBefore);
            }
            out.bounces.push_back(b);
        }
        std::vector<double> ratios;
        for (size_t i = 1; i < gaps.size(); ++i) ratios.push_back(gaps[i] / gaps[i - 1]);
        out.impliedRestitution = median(ratios);
        double s = 0;
        int n = 0;
        for (size_t i = 2; i < out.bounces.size(); ++i) {
            Bounce& b = out.bounces[i];
            const double prev = out.bounces[i - 1].impliedSpeed;
            if (prev > 0 && b.impliedSpeed > 0) {
                b.expectedChangeDb = 20 * std::log10(b.impliedSpeed / prev);
                s += std::pow(b.levelChangeDb - b.expectedChangeDb, 2);
                ++n;
            }
        }
        out.bounceMismatchDb = n > 0 ? std::sqrt(s / n) : 0;
    }

    // In words.
    std::string& t = out.text;
    if (out.material.empty()) {
        t += "material: nothing rings long enough to read a loss factor\n";
    } else {
        t += fmt("material: loss factor %.2g over %.0f ringing partials, ", out.lossFactor,
                 static_cast<double>(out.partials.size())) + "like " + out.material + "\n";
    }
    t += fmt("resonances: %.0f%% of the body in narrow peaks, %.0f separate bands", out.resonantShare * 100,
             static_cast<double>(out.resonanceBands));
    for (size_t i = 0; i < out.resonanceHz.size() && i < 5; ++i) t += (i ? ", " : " (") + fmt("%.0f Hz", out.resonanceHz[i]);
    if (!out.resonanceHz.empty()) t += ")";
    t += out.resonantShare > 0.5 ? ": ringing modes\n" : out.resonantShare < 0.2 ? ": no narrow modes\n" : "\n";
    t += fmt("formants: %.0f broad resonances standing 4 dB or more over the spectrum's trend",
             static_cast<double>(out.formants.size()));
    for (size_t i = 0; i < out.formants.size() && i < 5; ++i) {
        t += (i ? ", " : " (") + fmt("%.0f Hz +%.0f dB", out.formants[i].freqHz, out.formants[i].prominenceDb);
    }
    if (!out.formants.empty()) t += ")";
    t += out.formants.size() >= 2 ? ": a hollow, vowel-like colour\n" : out.formants.empty() ? ": a smooth spectrum\n" : "\n";
    if (out.glideStartHz > 0) {
        t += fmt("glide: %.0f Hz to %.0f Hz over the first 80 ms (%+.2f octaves)", out.glideStartHz, out.glideEndHz,
                 out.glideOctaves);
        t += std::fabs(out.glideOctaves) > 0.25 ? ", a sliding pitch\n" : ", steady\n";
    }
    if (out.bounces.size() > 1) {
        t += fmt("bounces: %.0f hits; the first flight means a %.2f m/s rebound (%.2f m high)",
                 static_cast<double>(out.bounces.size()), out.bounces[1].impliedSpeed, out.bounces[1].impliedHeight);
        if (out.bounces.size() > 2) {
            t += fmt(", restitution %.2f from the gaps; levels stray %.1f dB rms from what the speeds imply",
                     out.impliedRestitution, out.bounceMismatchDb);
        }
        t += "\n";
    }
    return out;
}

} // namespace broaudio::ear
