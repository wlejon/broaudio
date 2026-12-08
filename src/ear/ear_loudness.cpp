// loudness(), sharpness and the Bark axis (include/broaudio/ear/hearing.h):
// the ISO 532-1 model (ear_iso532.cpp) run on a clip at its declared level,
// with the statistics the Annex A.4 program reports (Nmax and N5 on the
// 500 Hz series), each transcribe() event's peak, and DIN 45692 sharpness.

#include "ear_iso532.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace broaudio::ear {

namespace {

// Bark axis knots: 0 Bark at the 25 Hz band's lower edge, then each core
// band's upper limit (ZUP) at the upper edge of its highest third-octave
// band (core bands 0-2 gather bands 0-5, 6-8 and 9-10; band c >= 3 is
// third-octave band c + 8), and 24 Bark at 15.5 kHz, the classic upper
// edge of the 24th critical band (the model has no third-octave band
// there; its last core band only carries slopes).
struct Knot {
    double bark, hz;
};
const std::vector<Knot>& barkKnots() {
    static const std::vector<Knot> knots = [] {
        auto edge = [](int band, double side) { return 1000.0 * std::pow(10.0, (band - 16) / 10.0 + side / 20.0); };
        static constexpr float zup[20] = {0.9f, 1.8f, 2.8f, 3.5f, 4.4f, 5.4f, 6.6f, 7.9f, 9.2f, 10.6f,
                                          12.3f, 13.8f, 15.2f, 16.7f, 18.1f, 19.3f, 20.6f, 21.8f, 22.7f, 23.6f};
        std::vector<Knot> k;
        k.push_back({0.0, edge(0, -1)});
        for (int c = 0; c < 20; ++c) {
            const int top = c == 0 ? 5 : c == 1 ? 8 : c == 2 ? 10 : c + 8;
            k.push_back({static_cast<double>(zup[c]), edge(top, 1)});
        }
        k.push_back({24.0, 15500.0});
        return k;
    }();
    return knots;
}

double phonOf(double sone) { return std::isnan(sone) ? NAN : soneToPhon(sone); }

// The time of (fractional) frame `k`.
double frameTime(double k) { return k * kLoudnessStep; }

// The first time after frame `from` (inclusive) at which env crosses
// `level` going in direction `up` (linear between frames), up to `to`
// (exclusive); NaN when it does not.
double crossing(const std::vector<float>& env, size_t from, size_t to, double level, bool up) {
    for (size_t k = from; k < to; ++k) {
        const double v = env[k];
        if (up ? v >= level : v <= level) {
            if (k == from) return frameTime(static_cast<double>(k));
            const double p = env[k - 1];
            const double f = (level - p) / (v - p);
            return frameTime(static_cast<double>(k - 1) + std::clamp(f, 0.0, 1.0));
        }
    }
    return NAN;
}

std::string fmt(const char* f, double v) {
    if (std::isnan(v)) return "-";
    char buf[48];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

std::string msOrS(double sec) {
    if (std::isnan(sec)) return "-";
    return sec < 0.1 ? fmt("%.0fms", sec * 1000.0) : fmt("%.2fs", sec);
}

void writeText(LoudnessReport& r) {
    std::string s = std::string("loudness ") + (r.field == SoundField::Free ? "free" : "diffuse") +
                    " field, 1.0 = " + fmt("%g", r.fullScaleDbSpl) + " dB SPL: N " + fmt("%.2f", r.n) + " sone (" +
                    fmt("%.1f", r.ln) + " phon), S " + fmt("%.2f", r.sharpness) + " acum";
    if (!r.envelope.empty()) {
        s += "; Nmax " + fmt("%.2f", r.nMax) + " sone (" + fmt("%.1f", r.lnMax) + " phon) at " +
             fmt("%.3fs", r.nMaxTime) + ", N5 " + fmt("%.2f", r.n5) + " sone, S(Nmax) " +
             fmt("%.2f", r.sharpnessAtMax) + " acum";
    }
    s += "\n";
    for (const LoudnessEvent& e : r.events) {
        s += "event t=" + fmt("%.3fs", e.onsetTime) + " Nmax " + fmt("%.2f", e.nMax) + " sone (" +
             fmt("%.1f", e.lnMax) + " phon) at " + fmt("%.3fs", e.peakTime) + " rise " + msOrS(e.riseTime) +
             " fall " + msOrS(e.fallTime) + " decay " + msOrS(e.decayTime) + " S " + fmt("%.2f", e.sharpness) +
             " acum\n";
    }
    r.text = std::move(s);
}

void stationaryFromLevels(LoudnessReport& r, const iso532::Levels& lv) {
    r.thirdOctaveDb = lv;
    std::vector<double> total;
    iso532::loudnessFromLevels({lv}, r.field, false, total, &r.specific, 1);
    r.n = total.empty() ? NAN : total[0];
    r.ln = phonOf(r.n);
    r.sharpness = r.specific.size() == kBarkBins ? sharpnessDin45692(r.specific.data()) : NAN;
}

} // namespace

double soneToPhon(double sone) {
    if (sone < 1.f) return std::max(3.0, 40. * std::pow(sone + .0005, .35));
    return 10. * std::log(sone) / std::log(2.) + 40.;
}

double sharpnessDin45692(const float* specific) {
    if (!specific) return NAN;
    double num = 0, den = 0;
    for (int i = 0; i < kBarkBins; ++i) {
        const double z = (i + 1) * kBarkStep;
        const double g = z <= 15.8 ? 1.0 : 0.15 * std::exp(0.42 * (z - 15.8)) + 0.85;
        num += specific[i] * g * z * kBarkStep;
        den += specific[i] * kBarkStep;
    }
    if (!(den >= 0.1)) return NAN;
    return 0.11 * num / den;
}

double barkToHz(double bark) {
    const auto& k = barkKnots();
    if (bark <= k.front().bark) return k.front().hz;
    if (bark >= k.back().bark) return k.back().hz;
    size_t i = 1;
    while (i + 1 < k.size() && k[i].bark < bark) ++i;
    const double f = (bark - k[i - 1].bark) / (k[i].bark - k[i - 1].bark);
    return k[i - 1].hz * std::pow(k[i].hz / k[i - 1].hz, f);
}

double hzToBark(double hz) {
    const auto& k = barkKnots();
    if (!(hz > k.front().hz)) return k.front().bark;
    if (hz >= k.back().hz) return k.back().bark;
    size_t i = 1;
    while (i + 1 < k.size() && k[i].hz < hz) ++i;
    const double f = std::log(hz / k[i - 1].hz) / std::log(k[i].hz / k[i - 1].hz);
    return k[i - 1].bark + f * (k[i].bark - k[i - 1].bark);
}

LoudnessReport loudnessFromThirdOctaveLevels(const std::array<double, kThirdOctaveBands>& levelsDb,
                                             SoundField field) {
    LoudnessReport r;
    r.field = field;
    r.fullScaleDbSpl = NAN;
    stationaryFromLevels(r, levelsDb);
    writeText(r);
    return r;
}

LoudnessReport loudness(const Clip& clip, const LoudnessOptions& opts) {
    LoudnessReport r;
    r.fullScaleDbSpl = opts.fullScaleDbSpl;
    r.field = opts.field;
    r.duration = clip.duration();
    if (clip.sampleRate <= 0 || clip.samples.empty()) {
        writeText(r);
        return r;
    }

    // Pascals at 48 kHz.
    const Clip at48 = resampled(clip, iso532::kRate);
    const double pa = std::pow(10.0, (opts.fullScaleDbSpl - 94.0) / 20.0);
    std::vector<double> p(at48.samples.size());
    for (size_t i = 0; i < p.size(); ++i) p[i] = at48.samples[i] * pa;

    // Stationary.
    const size_t skip = static_cast<size_t>(std::floor(std::max(0.0, opts.timeSkip) * iso532::kRate));
    // (Annex A.4 rejects a time skip that leaves nothing; so do the stationary fields: NaN.)
    if (skip < p.size()) stationaryFromLevels(r, iso532::stationaryLevels(p, skip));

    // Time-varying: N(t) at 2 kHz, then every 4th value (500 Hz) as the
    // Annex A.4 program reports it; N'(z, t) on the same frames.
    std::vector<double> total;
    iso532::loudnessFromLevels(iso532::timeVaryingLevels(p), opts.field, true, total, &r.specificTime,
                               iso532::kOutputDecimation);
    const size_t frames = total.size() / iso532::kOutputDecimation;
    r.frames = static_cast<int>(frames);
    r.specificTime.resize(frames * kBarkBins);
    r.envelope.resize(frames);
    for (size_t k = 0; k < frames; ++k) r.envelope[k] = static_cast<float>(total[k * iso532::kOutputDecimation]);

    if (frames > 0) {
        // Nmax as the program finds it (the first largest, from 0).
        double mx = 0;
        size_t at = 0;
        for (size_t k = 0; k < frames; ++k) {
            if (r.envelope[k] > mx) {
                mx = r.envelope[k];
                at = k;
            }
        }
        r.nMax = mx;
        r.nMaxTime = frameTime(static_cast<double>(at));
        r.lnMax = phonOf(r.nMax);
        const float* row = r.specificTime.data() + at * kBarkBins;
        r.specificAtMax.assign(row, row + kBarkBins);
        r.sharpnessAtMax = sharpnessDin45692(row);

        // N5: Annex A.4's percentile (the mean of the sorted values at
        // ranks Np - 1 and Np, Np = 0.95 * frames).
        std::vector<float> sorted = r.envelope;
        std::sort(sorted.begin(), sorted.end());
        const int np = static_cast<int>((1 - 5 / 100.) * static_cast<double>(frames));
        if (np >= 1 && np < static_cast<int>(frames)) r.n5 = (static_cast<double>(sorted[np - 1]) + sorted[np]) / 2;
        else r.n5 = sorted.back();
        r.ln5 = phonOf(r.n5);
    }

    if (opts.events && frames > 0) {
        const Transcript t = transcribe(clip);
        for (size_t i = 0; i < t.events.size(); ++i) {
            LoudnessEvent e;
            e.onsetTime = t.events[i].onsetTime;
            e.endTime = i + 1 < t.events.size() ? t.events[i + 1].onsetTime : r.duration;
            const size_t a = std::min(frames - 1, static_cast<size_t>(std::max(0.0, std::floor(e.onsetTime / kLoudnessStep))));
            const size_t b = std::clamp(static_cast<size_t>(std::ceil(e.endTime / kLoudnessStep)), a + 1, frames);
            size_t pk = a;
            for (size_t k = a; k < b; ++k) {
                if (r.envelope[k] > r.envelope[pk]) pk = k;
            }
            e.peakTime = frameTime(static_cast<double>(pk));
            e.nMax = r.envelope[pk];
            e.lnMax = phonOf(e.nMax);
            e.sharpness = sharpnessDin45692(r.specificTime.data() + pk * kBarkBins);
            if (e.nMax > 0) {
                const double t10 = crossing(r.envelope, a, pk + 1, 0.1 * e.nMax, true);
                const double t50 = crossing(r.envelope, a, pk + 1, 0.5 * e.nMax, true);
                if (!std::isnan(t10) && !std::isnan(t50)) e.riseTime = t50 - t10;
                e.fallTime = crossing(r.envelope, pk, b, 0.5 * e.nMax, false) - e.peakTime;
                e.decayTime = crossing(r.envelope, pk, b, 0.1 * e.nMax, false) - e.peakTime;
            }
            r.events.push_back(e);
        }
    }
    writeText(r);
    return r;
}

} // namespace broaudio::ear
