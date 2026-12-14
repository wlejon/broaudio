// What is wrong with a sound, from the signal alone (include/broaudio/ear/quality.h).

#include "broaudio/ear/quality.h"
#include "ear_internal.h"
#include "ear_pitch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace broaudio::ear {

using detail::computeStft;
using detail::f0At;
using detail::median;
using detail::nextPow2;
using detail::PitchFrame;
using detail::refinePitch;
using detail::Stft;
using detail::trackPitch;

namespace {

constexpr double kActiveDb = 40;        // frames within this of the loudest are judged
constexpr double kVoiced = 0.5;         // correlation at which a frame counts as pitched
constexpr double kSteady = 1.005;       // a long frame's pitch holds within this ratio
constexpr double kAliasFrom = 1000;     // Hz: aliasing is looked for above this

// Thresholds of the verdicts.
constexpr double kAliasedDb = -45;      // fold-back energy, dB of the sound's
constexpr double kAliasContrastDb = 6;  // and standing this far over the control grid
constexpr double kAliasSpread = 0.3;    // at this share of the grid's points (not one partial's coincidence)
constexpr double kNoisyPercent = 35;

std::string fmt(const char* f, double v) {
    char b[96];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

} // namespace

Quality quality(const Clip& clip) {
    Quality q;
    q.sampleRate = clip.sampleRate;
    q.duration = clip.duration();
    const int rate = clip.sampleRate;
    const size_t n = clip.samples.size();
    if (rate <= 0 || n < 16) { q.text = "silent"; return q; }
    std::vector<double> x(clip.samples.begin(), clip.samples.end());

    // Faults: full scale, flat tops, DC, clicks.
    size_t full = 0;
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += x[i];
        if (std::abs(x[i]) >= 0.999) ++full;
        if (i >= 2 && std::abs(x[i]) > 0.5 && x[i] == x[i - 1] && x[i] == x[i - 2] &&
            !(i >= 3 && x[i - 3] == x[i])) ++q.flatTopRuns;
    }
    q.clippedPercent = 100.0 * full / n;
    q.dcOffset = sum / n;
    {
        // A click: a jump many times the RMS of the jumps around it (10 ms)
        // and three times any other jump within 25 ms (more than one 40 Hz
        // period each side), so the steps a low saw or a pulse train repeats
        // every period are not clicks.
        const int half = std::max(2, rate / 200);
        const long long reach = std::max(4, rate / 40), skip = std::max(2, rate / 2000);
        std::vector<double> d(n, 0.0), dsq(n + 1, 0.0);
        for (size_t i = 1; i < n; ++i) d[i] = x[i] - x[i - 1];
        for (size_t i = 0; i < n; ++i) dsq[i + 1] = dsq[i] + d[i] * d[i];
        double last = -1;
        for (size_t i = 1; i < n && q.clickTimes.size() < 32; ++i) {
            const size_t a = i > static_cast<size_t>(half) ? i - half : 0, b = std::min(n, i + half);
            const double around = (dsq[b] - dsq[a] - d[i] * d[i]) / std::max<size_t>(1, b - a - 1);
            if (!(std::abs(d[i]) > 0.05 && d[i] * d[i] > 64 * around)) continue;
            double other = 0;
            const long long ii = static_cast<long long>(i);
            for (long long j = std::max(1LL, ii - reach); j < std::min<long long>(n, ii + reach); ++j) {
                if (j < ii - skip || j > ii + skip) other = std::max(other, std::abs(d[j]));
            }
            if (!(std::abs(d[i]) > 3 * other)) continue;
            const double t = static_cast<double>(i) / rate;
            if (t - last > 0.005) q.clickTimes.push_back(t);
            last = t;
        }
    }

    // Periodicity.
    const std::vector<PitchFrame> track = trackPitch(x, rate);
    std::vector<double> corrs, hnrs, f0s;
    double activeE = 0, aperiodicE = 0;
    int active = 0, voiced = 0;
    for (const auto& f : track) {
        if (!f.active) continue;
        ++active;
        corrs.push_back(f.corr);
        activeE += f.energy;
        aperiodicE += f.energy * (1 - std::max(0.0, f.corr));
        if (f.corr >= kVoiced && !std::isnan(f.f0)) {
            ++voiced;
            hnrs.push_back(10 * std::log10(f.corr / (1 - f.corr)));
            f0s.push_back(f.f0);
        }
    }
    q.voicedPercent = active ? 100.0 * voiced / active : 0;
    q.periodicity = corrs.empty() ? 0 : median(corrs);
    q.hnrDb = median(hnrs);
    q.f0Hz = median(f0s);
    q.noisePercent = activeE > 0 ? 100.0 * aperiodicE / activeE : 0;

    // Aliasing and balance, over long frames (~340 ms: 2.9 Hz bins at 48
    // kHz) under a Blackman-Harris window, whose sidelobes (under -92 dB)
    // keep a loud harmonic's leakage off a fold-back point beside it; the
    // points are read only 5 bins or more from any harmonic (its main lobe
    // is 4).
    const int nfft = nextPow2(static_cast<int>(0.34 * rate));
    const Stft s = computeStft(clip, nfft, std::max(1, nfft / 4), detail::StftWindow::BlackmanHarris);
    std::vector<double> frameE(s.frames, 0.0);
    double loud = 0;
    for (int f = 0; f < s.frames; ++f) {
        const float* p = s.frame(f);
        for (int k = 1; k < s.bins; ++k) frameE[f] += p[k];
        loud = std::max(loud, frameE[f]);
    }
    const double floorE = loud * std::pow(10.0, -kActiveDb / 10);
    std::vector<double> ltas(s.bins, 0.0);
    double aliasE = 0, controlE = 0, steadyE = 0;
    long long points = 0, elevated = 0;
    const double nyq = rate * 0.5;
    const double span = s.nfft * 0.5 / rate;   // half the frame, seconds
    for (int f = 0; f < s.frames; ++f) {
        if (!(frameE[f] > floorE)) continue;
        const float* p = s.frame(f);
        for (int k = 0; k < s.bins; ++k) ltas[k] += p[k];
        const double t = s.time(f);
        const double a = f0At(track, t - span * 0.6), b = f0At(track, t), c = f0At(track, t + span * 0.6);
        if (std::isnan(a) || std::isnan(b) || std::isnan(c)) continue;
        if (std::max({a, b, c}) / std::min({a, b, c}) > kSteady) continue;
        // The folded harmonics' places need the pitch to a few hundredths of
        // a hertz: refine it from the frame's own harmonics.
        const double f0 = refinePitch(s, p, b);
        // Fold-back (fs - k f0) sits at offset delta of the way between
        // harmonics, a fold from m fs at +-m delta; the control grid at the
        // middle of the widest gap among the harmonics and folds 1..3.
        const double delta = std::fmod(static_cast<double>(rate), f0) / f0;
        const double tol = 5 * s.binHz / f0;   // clear of a harmonic's main lobe
        if (std::min(delta, 1 - delta) < tol) continue;
        std::vector<double> marks = {0.0, 1.0};
        for (int m = 1; m <= 3; ++m) {
            const double o = std::fmod(m * delta, 1.0);
            marks.push_back(o);
            marks.push_back(1.0 - o);
        }
        std::sort(marks.begin(), marks.end());
        double ctrl = 0, gap = 0;
        for (size_t i = 1; i < marks.size(); ++i) {
            if (marks[i] - marks[i - 1] > gap) { gap = marks[i] - marks[i - 1]; ctrl = 0.5 * (marks[i] + marks[i - 1]); }
        }
        if (gap * 0.5 < tol) continue;
        const double from = std::max(kAliasFrom, 4 * f0), to = std::min(nyq * 0.95, 16000.0);
        if (to <= from + 4 * f0) continue;
        ++q.steadyFrames;
        steadyE += frameE[f];
        auto near3 = [&](double hz) {
            const int k = static_cast<int>(std::lround(hz / s.binHz));
            return k >= 1 && k + 1 < s.bins ? static_cast<double>(p[k - 1]) + p[k] + p[k + 1] : 0.0;
        };
        // Each harmonic past Nyquist (below fs - from) folds to fs - k f0.
        for (int k = static_cast<int>(std::ceil(nyq / f0)); k * f0 < rate - from; ++k) {
            const double hz = rate - k * f0;
            if (hz > to) continue;
            const double at = near3(hz);
            // Its control: the control offset on from the harmonic below.
            const double off = near3(std::floor(hz / f0) * f0 + ctrl * f0);
            aliasE += at;
            controlE += off;
            ++points;
            if (at > 4 * off && at > 1e-7 * frameE[f]) ++elevated;
        }
    }
    if (q.steadyFrames > 0) {
        const double excess = aliasE - controlE;
        q.aliasDb = excess > 0 && steadyE > 0 ? std::max(-120.0, 10 * std::log10(excess / steadyE)) : -120;
        q.aliasContrastDb = 10 * std::log10((aliasE + 1e-30) / (controlE + 1e-30));
        q.aliasSpread = points > 0 ? static_cast<double>(elevated) / points : 0;
    }
    {
        double tot = 0, lo = 0, mid = 0, pre = 0, air = 0;
        for (int k = 1; k < s.bins; ++k) {
            const double hz = k * s.binHz;
            tot += ltas[k];
            (hz < 250 ? lo : hz < 2000 ? mid : hz < 6000 ? pre : air) += ltas[k];
        }
        auto db = [&](double e) { return tot > 0 && e > 0 ? 10 * std::log10(e / tot) : -120.0; };
        q.bands = {db(lo), db(mid), db(pre), db(air)};
    }

    // Roughness: the envelope (1 ms RMS blocks) less its 50 ms mean, smoothed
    // over 7 ms: what flutters at 20..150 Hz, against the envelope's level.
    {
        const int blk = std::max(1, rate / 1000);
        std::vector<double> env;
        for (size_t i = 0; i + blk <= n; i += blk) {
            double e = 0;
            for (int j = 0; j < blk; ++j) e += x[i + j] * x[i + j];
            env.push_back(std::sqrt(e / blk));
        }
        auto ma = [&](int w) {
            std::vector<double> o(env.size(), 0.0), c(env.size() + 1, 0.0);
            for (size_t i = 0; i < env.size(); ++i) c[i + 1] = c[i] + env[i];
            for (size_t i = 0; i < env.size(); ++i) {
                const size_t a = i >= static_cast<size_t>(w / 2) ? i - w / 2 : 0, b = std::min(env.size(), i + w / 2 + 1);
                o[i] = (c[b] - c[a]) / (b - a);
            }
            return o;
        };
        const std::vector<double> fast = ma(7), slow = ma(50);
        double peak = 0;
        for (double e : slow) peak = std::max(peak, e);
        double num = 0, den = 0;
        int cnt = 0;
        for (size_t i = 0; i < env.size(); ++i) {
            if (!(slow[i] > peak * 0.1)) continue;
            const double m = fast[i] - slow[i];
            num += m * m;
            den += slow[i];
            ++cnt;
        }
        q.roughness = cnt && den > 0 ? std::sqrt(num / cnt) / (den / cnt) : 0;
    }

    // Verdicts.
    auto& v = q.verdicts;
    if (q.clippedPercent > 0.01) v.push_back(fmt("clipped (%.2f%% of samples at full scale)", q.clippedPercent));
    if (q.flatTopRuns > 0) v.push_back(fmt("flat-topped (%.0f runs)", q.flatTopRuns));
    if (!q.clickTimes.empty()) v.push_back(fmt("clicks (%.0f, first at ", static_cast<double>(q.clickTimes.size())) + fmt("%.3f s)", q.clickTimes[0]));
    if (std::abs(q.dcOffset) > 0.01) v.push_back(fmt("DC offset %.3f", q.dcOffset));
    if (!std::isnan(q.aliasDb) && q.aliasDb > kAliasedDb && q.aliasContrastDb > kAliasContrastDb && q.aliasSpread >= kAliasSpread)
        v.push_back(fmt("aliased (fold-back at %.1f dB", q.aliasDb) + fmt(", over %.0f%% of its grid)", 100 * q.aliasSpread));
    if (q.noisePercent > kNoisyPercent) v.push_back(fmt("noisy (%.0f%% aperiodic)", q.noisePercent));
    if (q.bands.airDb < -40 && q.bands.presenceDb < -25) v.push_back(fmt("dull (presence %.0f dB", q.bands.presenceDb) + fmt(", air %.0f dB)", q.bands.airDb));
    if (q.bands.presenceDb > -6) v.push_back(fmt("harsh (presence %.1f dB)", q.bands.presenceDb));
    if (q.bands.airDb > -10) v.push_back(fmt("fizzy (air %.1f dB)", q.bands.airDb));
    for (size_t i = 0; i < v.size(); ++i) q.text += (i ? "; " : "") + v[i];
    if (q.text.empty()) q.text = "clean";
    return q;
}

} // namespace broaudio::ear
