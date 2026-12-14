// decompose()'s split of a clip into harmonic and noise energy
// (ear_decompose_internal.h): a pitch track, its pulses, a spectrum per
// pitched frame synchronous with them, and the regular STFT's power divided
// by it.

#include "broaudio/dsp/fft.h"
#include "ear_decompose_internal.h"
#include "ear_pitch.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::ear::detail {

namespace {

constexpr double kGridLowHz = 40;
constexpr int kPeriods = 8;          // fewest periods per pitch-synchronous frame
constexpr double kMinWindowSec = 0.04;
constexpr double kTopHz = 16000;

// The pitch per STFT frame: the autocorrelation track at the frame's time,
// refined from the frame's harmonics, then a 3-frame median (a single frame
// an octave off does not survive).
std::vector<double> trackFramePitch(const Clip& clip, const Stft& s) {
    std::vector<double> x(clip.samples.begin(), clip.samples.end());
    PitchOptions po;
    po.voiced = 0.45;
    const std::vector<PitchFrame> track = trackPitch(x, clip.sampleRate, po);
    std::vector<double> f0(s.frames, NAN);
    for (int f = 0; f < s.frames; ++f) {
        const double rough = f0At(track, s.time(f));
        if (std::isnan(rough)) continue;
        f0[f] = refinePitch(s, s.frame(f), rough);
    }
    std::vector<double> out(f0);
    for (int f = 1; f + 1 < s.frames; ++f) {
        const double a = f0[f - 1], b = f0[f], c = f0[f + 1];
        if (std::isnan(a) || std::isnan(b) || std::isnan(c)) continue;
        out[f] = std::max(std::min(a, b), std::min(std::max(a, b), c));
    }
    return out;
}

// The pitch at every sample (frames' values joined by straight lines, held
// past the first and last pitched frame and across unpitched gaps) and its
// running phase in periods.
std::vector<double> samplePhase(const std::vector<double>& f0, int hop, size_t n, int rate) {
    std::vector<double> held(f0);
    double last = NAN;
    for (double& v : held) { if (std::isnan(v)) v = last; else last = v; }
    last = NAN;
    for (size_t i = held.size(); i-- > 0;) { if (std::isnan(held[i])) held[i] = last; else last = held[i]; }
    std::vector<double> phase(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double pos = static_cast<double>(i) / hop;
        const size_t f = std::min(held.size() - 1, static_cast<size_t>(pos));
        const size_t g = std::min(held.size() - 1, f + 1);
        const double t = pos - static_cast<double>(f);
        const double hz = held[f] + (held[g] - held[f]) * std::clamp(t, 0.0, 1.0);
        phase[i + 1] = phase[i] + (std::isnan(hz) ? 0.0 : hz / rate);
    }
    return phase;
}

} // namespace

int splitFftSize(int rate) { return nextPow2(static_cast<int>(0.04 * rate)); }
int splitHop(int rate) { return std::max(1, rate / 200); }

BandGrid sixthOctaveGrid(double topHz) {
    BandGrid g;
    for (int i = 0;; ++i) {
        const double c = kGridLowHz * std::pow(2.0, i / 6.0);
        if (c * std::pow(2.0, 1.0 / 12) > topHz) break;
        g.centre.push_back(c);
        g.lo.push_back(c * std::pow(2.0, -1.0 / 12));
        g.hi.push_back(c * std::pow(2.0, 1.0 / 12));
    }
    return g;
}

Split splitClip(const Clip& clip, std::vector<double> f0, std::vector<Beat> beats) {
    Split sp;
    const int rate = clip.sampleRate;
    sp.s = computeStft(clip, splitFftSize(rate), splitHop(rate));
    const Stft& s = sp.s;
    const double top = std::min(kTopHz, 0.95 * rate * 0.5);
    sp.grid = sixthOctaveGrid(top);
    const int B = sp.bands();
    sp.binBand.assign(s.bins, -1);
    sp.bandBins.assign(B, 0.0);
    for (int k = 1; k < s.bins; ++k) {
        const double hz = k * s.binHz;
        for (int b = 0; b < B; ++b) {
            if (hz >= sp.grid.lo[b] && hz < sp.grid.hi[b]) { sp.binBand[k] = b; sp.bandBins[b] += 1; break; }
        }
    }
    for (double& c : sp.bandBins) c = std::max(1.0, c);

    const bool tracked = f0.empty();
    sp.f0 = tracked ? trackFramePitch(clip, s) : std::move(f0);
    sp.f0.resize(s.frames, NAN);
    sp.harm.assign(static_cast<size_t>(s.frames) * B, 0.0);
    sp.noise.assign(static_cast<size_t>(s.frames) * B, 0.0);
    sp.harmE.assign(s.frames, 0.0);
    sp.noiseE.assign(s.frames, 0.0);
    sp.harmShape.assign(B, 0.0);
    sp.noiseShape.assign(B, 0.0);
    sp.harmAmp.assign(static_cast<size_t>(s.frames) * Split::kHarmCols, 0.0f);
    sp.harmPhase.assign(static_cast<size_t>(s.frames) * Split::kHarmCols, 0.0f);

    const size_t n = clip.samples.size();
    std::vector<float> re, im, win;
    int K = 0, M = 0, N = 0;
    // The pitch-synchronous frame: K periods around the frame's centre (at
    // least 8 and at least 40 ms, a power of two), M samples each (M f0 >=
    // the sample rate, so nothing folds), Hann-windowed; harmonic h lands on
    // bin K h. 40 ms is what tells a steady tone from a noise band ringing
    // at its pitch.
    auto warp = [&](int f, double hz0, const std::vector<double>& phase) {
        M = nextPow2(static_cast<int>(std::ceil(rate / hz0)));
        K = nextPow2(std::max(kPeriods, static_cast<int>(std::ceil(kMinWindowSec * hz0))));
        N = K * M;
        {
            re.assign(N, 0.0f);
            im.assign(N, 0.0f);
            if (static_cast<int>(win.size()) != N) {
                win.resize(N);
                for (int i = 0; i < N; ++i) win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / N));
            }
            const size_t c = std::min(n, static_cast<size_t>(f) * s.hop);
            const double phc = phase[c];
            size_t at = 0;
            for (int j = 0; j < N; ++j) {
                const double target = phc - K * 0.5 + static_cast<double>(j) / M;
                if (target < phase[0] || target >= phase[n]) continue;
                if (phase[at] > target) at = 0;
                // Walk (or jump) to the sample whose phase brackets target.
                if (phase[at + 1] <= target) {
                    at = static_cast<size_t>(std::upper_bound(phase.begin() + at, phase.end(), target) - phase.begin()) - 1;
                }
                const double span = phase[at + 1] - phase[at];
                const double t = span > 0 ? (target - phase[at]) / span : 0;
                const double a = clip.samples[at];
                const double b = at + 1 < n ? clip.samples[at + 1] : 0.0;
                re[j] = static_cast<float>((a + (b - a) * t) * win[j]);
            }
            fft(re.data(), im.data(), N);
        }
    };
    auto P = [&](int k) {
        const double scale = 4.0 / (0.25 * N * N);   // sum(w) = N/2
        return k >= 0 && k <= N / 2 ? (static_cast<double>(re[k]) * re[k] + static_cast<double>(im[k]) * im[k]) * scale : 0.0;
    };
    if (tracked) {
        // The autocorrelation pitch lags a fast glide: twice, move each
        // frame's pitch by where its first 12 harmonics' peaks sit off K h
        // (least squares, weighted by their power).
        for (int pass = 0; pass < 2; ++pass) {
            const std::vector<double> phase = samplePhase(sp.f0, s.hop, n, rate);
            std::vector<double> next(sp.f0);
            for (int f = 0; f < s.frames; ++f) {
                const double hz0 = sp.f0[f];
                if (std::isnan(hz0) || hz0 <= 0) continue;
                warp(f, hz0, phase);
                double num = 0, den = 0;
                const int H = std::min({12, M / 2 - 1, static_cast<int>(top / hz0)});
                for (int h = 1; h <= H; ++h) {
                    int kp = K * h;
                    const int reach = std::max(1, K / 4);
                    for (int k = K * h - reach; k <= K * h + reach; ++k) if (P(k) > P(kp)) kp = k;
                    const double a = std::log(P(kp - 1) + 1e-30), b = std::log(P(kp) + 1e-30), c = std::log(P(kp + 1) + 1e-30);
                    const double dd = a - 2 * b + c;
                    const double off = kp + (std::abs(dd) > 1e-12 ? std::clamp(0.5 * (a - c) / dd, -0.5, 0.5) : 0.0) - K * h;
                    const double w = P(kp);
                    num += w * off * K * h;
                    den += w * static_cast<double>(K * h) * (K * h);
                }
                if (den > 0) next[f] = hz0 * (1 + std::clamp(num / den, -0.2, 0.2));
            }
            sp.f0 = std::move(next);
        }
    }
    sp.beats = beats.empty() ? readBeats(clip, sp.f0, s.hop) : std::move(beats);
    sp.cycles = beatCycles(sp.beats, n, rate);
    const std::vector<double>& phase = sp.cycles;
    std::vector<double> frac, eh, noiseBin(s.bins, 0.0);
    for (int f = 0; f < s.frames; ++f) {
        const float* p = s.frame(f);
        const double hz0 = sp.f0[f];
        frac.clear();
        eh.clear();
        if (!std::isnan(hz0) && hz0 > 0) {
            warp(f, hz0, phase);
            const int H = std::min(M / 2 - 1, static_cast<int>(top / hz0));
            frac.assign(H + 2, 0.0);
            eh.assign(H + 2, 0.0);
            std::vector<double> gap(H + 2, 0.0);   // mean of the bins between h and h+1, clear of both lobes
            for (int h = 0; h <= H; ++h) {
                double g = 0;
                for (int k = K * h + 3; k <= K * (h + 1) - 3; ++k) g += P(k);
                gap[h] = g / (K - 5);
            }
            double frameH = 0, frameSub = 0;
            for (int h = 1; h <= H; ++h) {
                const double floorP = 0.5 * (gap[h - 1] + gap[h]);
                // The lobe around its top within a bin of K h (the pitch a
                // little off moves a high harmonic's lobe).
                int kp = K * h;
                for (int k = K * h - 1; k <= K * h + 1; ++k) if (P(k) > P(kp)) kp = k;
                double lobe = 0, region = 0;
                for (int k = kp - 2; k <= kp + 2; ++k) lobe += P(k);
                for (int k = K * h - K / 2; k < K * h + K / 2; ++k) region += P(k);
                const double centre = P(kp - 1) + P(kp) + P(kp + 1) - 3 * floorP;
                const double e = lobe - 5 * floorP;
                // A harmonic counts when its lobe holds as much again as
                // the floor under it would, and holds it as a steady
                // sinusoid's lobe does: nine tenths in its middle three bins
                // (a resonance ringing on noise spreads wider).
                if (e > 5 * floorP && region > 0 && centre >= 0.9 * e) {
                    eh[h] = e;
                    frac[h] = std::clamp(e / region, 0.0, 1.0);
                    frameH += e;
                    // A sinusoid of amplitude A puts 1.5 A^2 in its five
                    // Hann-lobe bins.
                    if (h <= Split::kHarmCols) {
                        const size_t at = static_cast<size_t>(f) * Split::kHarmCols + h - 1;
                        sp.harmAmp[at] = static_cast<float>(std::sqrt(e / 1.5));
                        // The window starts a whole number of periods before
                        // the centre and is symmetric, so bin K h's angle is
                        // the harmonic's phase there.
                        sp.harmPhase[at] = static_cast<float>(std::atan2(im[K * h], re[K * h]));
                    }
                }
                const double side = 0.5 * (P(K * h + K / 2 - 1) + P(K * h + K / 2 + 1));
                const double mid = P(K * h + K / 2);
                if (mid > 2 * side) frameSub += 1.5 * (mid - side);
            }
            sp.harmEnergy += frameH;
            sp.subEnergy += frameSub;
            // The harmonic shape: each band centre between harmonics h and
            // h+1 reads their energies joined in log power.
            for (int b = 0; b < B; ++b) {
                const double x = sp.grid.centre[b] / hz0;
                const int h = static_cast<int>(std::floor(x));
                if (h < 1 || h + 1 > H) continue;
                const double a = eh[h], bb = eh[h + 1];
                if (a <= 0 && bb <= 0) continue;
                const double t = x - h;
                const double la = std::log(std::max(a, 1e-20)), lb = std::log(std::max(bb, 1e-20));
                sp.harmShape[b] += std::exp(la + (lb - la) * t);
            }
        }
        double* hb = sp.harm.data() + static_cast<size_t>(f) * B;
        double* nb = sp.noise.data() + static_cast<size_t>(f) * B;
        for (int k = 1; k < s.bins; ++k) {
            const int b = sp.binBand[k];
            if (b < 0) continue;
            double fr = 0;
            if (!frac.empty()) {
                const long long h = std::llround(k * s.binHz / hz0);
                if (h >= 1 && h < static_cast<long long>(frac.size())) fr = frac[static_cast<size_t>(h)];
            }
            hb[b] += p[k] * fr;
            nb[b] += p[k] * (1 - fr);
        }
        for (int k = 1; k < s.bins; ++k) {
            double fr = 0;
            if (!frac.empty()) {
                const long long h = std::llround(k * s.binHz / hz0);
                if (h >= 1 && h < static_cast<long long>(frac.size())) fr = frac[static_cast<size_t>(h)];
            }
            noiseBin[k] += p[k] * (1 - fr);
        }
        for (int b = 0; b < B; ++b) {
            sp.harmE[f] += hb[b];
            sp.noiseE[f] += nb[b];
        }
    }
    // The noise shape: power per bin, over each band widened to at least the
    // three bins around its centre (a low sixth-octave band is narrower than
    // a bin).
    for (int b = 0; b < B; ++b) {
        const int c = static_cast<int>(std::lround(sp.grid.centre[b] / s.binHz));
        const int lo = std::max(1, std::min(static_cast<int>(std::floor(sp.grid.lo[b] / s.binHz)), c - 1));
        const int hi = std::min(s.bins - 1, std::max(static_cast<int>(std::ceil(sp.grid.hi[b] / s.binHz)), c + 1));
        double sum = 0;
        for (int k = lo; k <= hi; ++k) sum += noiseBin[k];
        sp.noiseShape[b] = sum / std::max(1, hi - lo + 1);
    }
    return sp;
}

} // namespace broaudio::ear::detail
