// check() of include/broaudio/ear/check.h: two transcripts, one event of
// each, compared feature by feature against rough audibility thresholds.
//
// Thresholds (what one unit of severity means): a factor of 2 in the rise
// time; a fifth of an octave in an attack or body centroid; 3 dB in the
// share of energy above 2 kHz in the attack or below 200 Hz overall; 4 dB in
// an octave band's share; 30% in a band's decay time (0.38 in log2); a
// factor of 1.4 in the event's length; 0.15 in the tonal share. A band's
// level is compared when either event's is within 40 dB of its total, and
// its decay only when both are within 30 dB. They are
// coarse on purpose: a finding past one is something a listener would
// notice, not a just-noticeable difference measured in a lab.

#include "broaudio/ear/check.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace broaudio::ear {

namespace {

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

std::string hz(double v) {
    return v >= 1000 ? fmt("%.2g kHz", v / 1000) : fmt("%.0f Hz", v);
}

std::string ms(double s) {
    return s < 0.01 ? fmt("%.2f ms", s * 1e3) : fmt("%.0f ms", s * 1e3);
}

std::string bandName(double centre) {
    return centre >= 1000 ? fmt("%.0fk", centre / 1000) : fmt("%.0f", centre);
}

int pick(const Transcript& t, int wanted) {
    if (t.events.empty()) return -1;
    if (wanted >= 0) return std::min(wanted, static_cast<int>(t.events.size()) - 1);
    int best = 0;
    for (size_t i = 1; i < t.events.size(); ++i) {
        if (t.events[i].energyDb > t.events[best].energyDb) best = static_cast<int>(i);
    }
    return best;
}

double octaves(double a, double b) {
    return (a > 0 && b > 0) ? std::log2(a / b) : 0.0;
}

} // namespace

CheckReport check(const Clip& clip, const Clip& reference, const CheckOptions& opts) {
    CheckReport rep;
    rep.clip = transcribe(clip, opts.transcript);
    rep.reference = transcribe(reference, opts.transcript);
    auto add = [&](std::string feature, double c, double r, double diff, double threshold, std::string message) {
        Finding f;
        f.feature = std::move(feature);
        f.clip = c;
        f.reference = r;
        f.difference = diff;
        f.severity = diff / threshold;
        f.message = std::move(message);
        rep.findings.push_back(std::move(f));
    };

    const int nc = static_cast<int>(rep.clip.events.size()), nr = static_cast<int>(rep.reference.events.size());
    if (nc != nr) {
        add("events", nc, nr, nc - nr, 1.0,
            fmt("%.0f events vs %.0f in the reference", nc, nr));
    }
    const int ic = pick(rep.clip, opts.clipEvent), ir = pick(rep.reference, opts.referenceEvent);
    if (ic >= 0 && ir >= 0) {
        const Event& c = rep.clip.events[static_cast<size_t>(ic)];
        const Event& r = rep.reference.events[static_cast<size_t>(ir)];

        if (c.riseTime > 0 && r.riseTime > 0) {
            const double d = std::log2(c.riseTime / r.riseTime);
            add("rise", c.riseTime, r.riseTime, d, 1.0,
                "leading edge " + ms(c.riseTime) + " vs " + ms(r.riseTime) +
                    fmt(": %.2gx ", std::exp2(std::fabs(d))) + (d > 0 ? "slower (softer)" : "faster (sharper)"));
        }
        {
            const double d = octaves(c.attackCentroidHz, r.attackCentroidHz);
            add("attackCentroid", c.attackCentroidHz, r.attackCentroidHz, d, 0.2,
                "attack centred at " + hz(c.attackCentroidHz) + " vs " + hz(r.attackCentroidHz) +
                    fmt(": %.2g octaves ", std::fabs(d)) + (d < 0 ? "darker" : "brighter"));
        }
        {
            const double d = octaves(c.bodyCentroidHz, r.bodyCentroidHz);
            add("bodyCentroid", c.bodyCentroidHz, r.bodyCentroidHz, d, 0.2,
                "body centred at " + hz(c.bodyCentroidHz) + " vs " + hz(r.bodyCentroidHz) +
                    fmt(": %.2g octaves ", std::fabs(d)) + (d < 0 ? "darker" : "brighter"));
        }
        {
            const double d = c.attackHighDb - r.attackHighDb;
            add("attackHigh", c.attackHighDb, r.attackHighDb, d, 3.0,
                fmt("energy above 2 kHz in the attack %.0f dB vs %.0f dB of the event: %.0f dB ", c.attackHighDb,
                    r.attackHighDb, std::fabs(d)) + (d < 0 ? "short (no click)" : "too much (too clicky)"));
        }
        {
            const double d = c.lowShareDb - r.lowShareDb;
            add("lowShare", c.lowShareDb, r.lowShareDb, d, 3.0,
                fmt("below 200 Hz holds %.0f dB vs %.0f dB of the event: %.0f dB ", c.lowShareDb, r.lowShareDb,
                    std::fabs(d)) + (d > 0 ? "too much low end" : "too little low end"));
        }
        const size_t nb = std::min(c.bands.size(), r.bands.size());
        for (size_t b = 0; b < nb; ++b) {
            const BandDecay& cb = c.bands[b];
            const BandDecay& rb = r.bands[b];
            const std::string name = bandName(rb.centerHz);
            if (cb.levelDb > -40 || rb.levelDb > -40) {
                const double d = std::max(cb.levelDb, -60.0) - std::max(rb.levelDb, -60.0);
                add("band" + name, cb.levelDb, rb.levelDb, d, 4.0,
                    name + fmt(" Hz octave %.0f dB vs %.0f dB of the event: %.0f dB ", cb.levelDb, rb.levelDb,
                               std::fabs(d)) + (d > 0 ? "too strong" : "too weak"));
            }
            // A band's decay is only heard when the band is: both within 30 dB of their event.
            if (std::isfinite(cb.t60) && std::isfinite(rb.t60) && cb.t60 > 0 && rb.t60 > 0 &&
                cb.levelDb >= -30 && rb.levelDb >= -30) {
                const double d = std::log2(cb.t60 / rb.t60);
                add("t60_" + name, cb.t60, rb.t60, d, 0.38,
                    name + " Hz octave rings " + ms(cb.t60) + " vs " + ms(rb.t60) +
                        fmt(": %.2gx ", std::exp2(std::fabs(d))) + (d > 0 ? "longer" : "shorter"));
            }
        }
        if (c.duration > 0 && r.duration > 0) {
            const double d = std::log2(c.duration / r.duration);
            add("duration", c.duration, r.duration, d, 0.5,
                "event lasts " + ms(c.duration) + " vs " + ms(r.duration));
        }
        {
            const double d = c.tonality - r.tonality;
            add("tonality", c.tonality, r.tonality, d, 0.15,
                fmt("tonal share %.2f vs %.2f: ", c.tonality, r.tonality) + (d > 0 ? "more ringing tones" : "fewer ringing tones"));
        }
    } else if (ic < 0 || ir < 0) {
        rep.text = ic < 0 && ir < 0 ? "neither clip has an event\n" : (ic < 0 ? "the clip has no event\n" : "the reference has no event\n");
    }
    std::stable_sort(rep.findings.begin(), rep.findings.end(),
                     [](const Finding& a, const Finding& b) { return std::fabs(a.severity) > std::fabs(b.severity); });
    for (const Finding& f : rep.findings) {
        if (std::fabs(f.severity) >= 1.0) {
            ++rep.audible;
            rep.text += fmt("[%4.1f] ", std::fabs(f.severity)) + f.message + "\n";
        }
    }
    if (rep.audible == 0 && rep.text.empty()) rep.text = "no audible difference found\n";
    return rep;
}

} // namespace broaudio::ear
