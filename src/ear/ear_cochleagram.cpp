// cochleagram(): each clip's time-varying specific loudness N'(z, t)
// (ISO 532-1, ear_loudness.cpp) drawn on the model's Bark axis, labelled in
// Hz on the left and in Bark on the right, colour linear in sone/Bark
// (magma, shared by all panels), with the loudness envelope N(t) as a strip
// under each panel and a colour bar. See include/broaudio/ear/hearing.h.
//
// Each column covers [t0, t1) of the shared time axis and shows, per Bark
// bin, the maximum over the 2 ms frames inside it (the nearest frame when
// none is); each row shows the maximum over the 0.1 Bark bins its span
// covers (the nearest bin when it covers none). The N(t) strip is drawn the
// same way from the envelope. A shorter clip is hatched past its end.

#include "ear_draw.h"

#include "broaudio/ear/hearing.h"

namespace broaudio::ear {

using namespace draw;

namespace {

constexpr Rgb kEnvelopeFill{120, 170, 220};
constexpr Rgb kEnvelopeBack{26, 26, 32};
constexpr Rgb kN5Line{250, 200, 90};

struct TimeAxis {
    TimeScale scale;
    double start, end;  // start is logStart on a Log axis, 0 on a Linear one
    double at(double u) const {
        return scale == TimeScale::Log ? start * std::pow(end / start, u) : start + u * (end - start);
    }
    double u(double t) const {
        return scale == TimeScale::Log ? std::log(t / start) / std::log(end / start) : (t - start) / (end - start);
    }
};

// Frames [f0, f1) whose times fall in [t0, t1), or the nearest one.
void columnFrames(double t0, double t1, int frames, int& f0, int& f1) {
    f0 = std::max(0, static_cast<int>(std::ceil(t0 / kLoudnessStep - 1e-9)));
    f1 = f0;
    while (f1 < frames && f1 * kLoudnessStep < t1) ++f1;
    if (f1 == f0) {
        f0 = std::clamp(static_cast<int>(std::lround(0.5 * (t0 + t1) / kLoudnessStep)), 0, frames - 1);
        f1 = f0 + 1;
    }
}

void drawPanel(Canvas& cv, const LoudnessReport& r, const CochleagramPanel& p, const TimeAxis& ta,
               double maxSpec, double maxN) {
    std::vector<float> col(kBarkBins);
    const int frames = r.frames;
    for (int x = 0; x < p.width; ++x) {
        const double t0 = ta.at(static_cast<double>(x) / p.width), t1 = ta.at(static_cast<double>(x + 1) / p.width);
        const bool past = t0 >= r.duration || frames == 0;
        if (past) {
            for (int y = 0; y < p.height; ++y) cv.set(p.x + x, p.y + y, ((p.x + x + p.y + y) % 8) < 2 ? kHatch : kPastEnd);
            for (int y = 0; y < p.envelopeHeight; ++y) {
                const int yy = p.envelopeY + y;
                cv.set(p.x + x, yy, ((p.x + x + yy) % 8) < 2 ? kHatch : kPastEnd);
            }
            continue;
        }
        int f0, f1;
        columnFrames(t0, t1, frames, f0, f1);
        std::fill(col.begin(), col.end(), 0.0f);
        double n = 0;
        for (int f = f0; f < f1; ++f) {
            const float* row = r.specificTime.data() + static_cast<size_t>(f) * kBarkBins;
            for (int k = 0; k < kBarkBins; ++k) col[k] = std::max(col[k], row[k]);
            n = std::max(n, static_cast<double>(r.envelope[f]));
        }
        // Bark rows, 24 Bark at the top; bin k sits at z = (k + 1) * 0.1.
        for (int y = 0; y < p.height; ++y) {
            const double zHi = 24.0 * (p.height - y) / p.height, zLo = 24.0 * (p.height - 1 - y) / p.height;
            const int a = std::clamp(static_cast<int>(std::ceil(zLo / kBarkStep - 1e-9)) - 1, 0, kBarkBins - 1);
            const int b = std::clamp(static_cast<int>(std::floor(zHi / kBarkStep + 1e-9)) - 1, 0, kBarkBins - 1);
            double v = 0;
            if (b >= a) {
                for (int k = a; k <= b; ++k) v = std::max(v, static_cast<double>(col[k]));
            } else {
                v = col[std::clamp(static_cast<int>(std::lround(0.5 * (zLo + zHi) / kBarkStep)) - 1, 0, kBarkBins - 1)];
            }
            cv.set(p.x + x, p.y + y, magma(v / maxSpec));
        }
        // N(t) strip.
        if (p.envelopeHeight > 0) {
            const int filled = static_cast<int>(std::lround(std::clamp(n / maxN, 0.0, 1.0) * p.envelopeHeight));
            for (int y = 0; y < p.envelopeHeight; ++y) {
                cv.set(p.x + x, p.envelopeY + y, p.envelopeHeight - y <= filled ? kEnvelopeFill : kEnvelopeBack);
            }
        }
    }
    // N5 as a dashed line across the strip.
    if (p.envelopeHeight > 0 && std::isfinite(r.n5) && r.n5 > 0) {
        const int y = p.envelopeY + p.envelopeHeight - 1 -
                      static_cast<int>(std::lround(std::clamp(r.n5 / maxN, 0.0, 1.0) * (p.envelopeHeight - 1)));
        for (int x = 0; x < p.width; ++x) {
            if ((x / 4) % 2 == 0) cv.set(p.x + x, y, kN5Line);
        }
    }
}

void drawAxes(Canvas& cv, const CochleagramPanel& p, const TimeAxis& ta, double maxN, int fs) {
    const int charH = 7 * fs;
    cv.frame(p.x, p.y, p.width, p.height, kBorder);
    // Hz on the left, at their Bark positions on the model's own axis.
    int lastY = 1 << 30;
    for (double f : {50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0}) {
        const double z = hzToBark(f);
        const int y = p.y + p.height - 1 - static_cast<int>(std::lround(z / 24.0 * (p.height - 1)));
        for (int x = p.x - 6; x < p.x - 1; ++x) cv.set(x, y, kTick);
        if (lastY - y < charH + 2) continue;
        const std::string label = formatHz(f);
        cv.text(p.x - 8 - Canvas::textWidth(label, fs), y - charH / 2, label, fs, kText);
        lastY = y;
    }
    cv.text(p.x - 8 - Canvas::textWidth("Hz", fs), p.y - charH - 5, "Hz", fs, kText);
    // Bark on the right.
    for (int z = 0; z <= 24; z += 4) {
        const int y = p.y + p.height - 1 - static_cast<int>(std::lround(z / 24.0 * (p.height - 1)));
        for (int x = p.x + p.width + 1; x < p.x + p.width + 6; ++x) cv.set(x, y, kTick);
        cv.text(p.x + p.width + 8, std::clamp(y - charH / 2, p.y - charH / 2, p.y + p.height - charH / 2),
                std::to_string(z), fs, kText);
    }
    cv.text(p.x + p.width + 8, p.y - charH - 5, "Bark", fs, kText);

    // N(t) strip: border, sone ticks.
    int timeY = p.y + p.height;
    if (p.envelopeHeight > 0) {
        cv.frame(p.x, p.envelopeY, p.width, p.envelopeHeight, kBorder);
        const double step = niceStep(maxN, std::max(1, p.envelopeHeight / (charH * 2)));
        for (double v = 0; v <= maxN + 1e-9; v += step) {
            const int y = p.envelopeY + p.envelopeHeight - 1 -
                          static_cast<int>(std::lround(v / maxN * (p.envelopeHeight - 1)));
            for (int x = p.x - 6; x < p.x - 1; ++x) cv.set(x, y, kTick);
            const std::string label = formatNumber(v, 2);
            cv.text(p.x - 8 - Canvas::textWidth(label, fs),
                    std::clamp(y - charH / 2, p.envelopeY - charH / 2, p.envelopeY + p.envelopeHeight - charH / 2),
                    label, fs, kText);
        }
        cv.text(p.x + p.width + 8, p.envelopeY, "sone", fs, kText);
        cv.text(p.x + p.width + 8, p.envelopeY + charH + 4, "N(t)", fs, kText);
        timeY = p.envelopeY + p.envelopeHeight;
    }

    // Time ticks under the lowest strip.
    std::vector<double> ticks;
    if (ta.scale == TimeScale::Log) {
        for (double dec = std::pow(10.0, std::floor(std::log10(ta.start))); dec <= ta.end * 1.0001; dec *= 10) {
            for (double m : {1.0, 2.0, 5.0}) {
                const double t = m * dec;
                if (t >= ta.start * 0.9999 && t <= ta.end * 1.0001) ticks.push_back(t);
            }
        }
    } else {
        const double step = niceStep(ta.end, std::max(2, p.width / (5 * 6 * fs + 12)));
        for (int i = 0;; ++i) {
            const double t = i * step;
            if (t > ta.end + 1e-9) break;
            ticks.push_back(t);
        }
    }
    int lastRight = -(1 << 30);
    for (double t : ticks) {
        const int x = p.x + std::min(p.width - 1, static_cast<int>(std::lround(ta.u(t) * p.width)));
        for (int y = timeY + 1; y < timeY + 6; ++y) cv.set(x, y, kTick);
        const std::string label = formatNumber(t, 3);
        const int w = Canvas::textWidth(label, fs);
        const int lx = std::clamp(x - w / 2, p.x - 4, p.x + p.width - w + 4);
        if (lx < lastRight + 6 * fs) continue;
        cv.text(lx, timeY + 8, label, fs, kText);
        lastRight = lx + w;
    }
    cv.text(p.x + p.width + 8, timeY + 8, "s", fs, kText);
}

void drawColorbar(Canvas& cv, int x, int yTop, int yBottom, double maxSpec, int fs) {
    const int charH = 7 * fs;
    const int barW = 14;
    const int h = std::max(1, yBottom - yTop);
    for (int y = 0; y < h; ++y) {
        const Rgb c = magma(1.0 - static_cast<double>(y) / std::max(1, h - 1));
        for (int i = 0; i < barW; ++i) cv.set(x + i, yTop + y, c);
    }
    const double step = niceStep(maxSpec, std::max(2, h / (charH * 3)));
    for (double v = 0; v <= maxSpec + 1e-9; v += step) {
        const int y = yTop + static_cast<int>(std::lround((maxSpec - v) / maxSpec * (h - 1)));
        for (int i = barW; i < barW + 4; ++i) cv.set(x + i, y, kTick);
        cv.text(x + barW + 6, std::clamp(y - charH / 2, yTop - charH / 2, yBottom - charH / 2), formatNumber(v, 2),
                fs, kText);
    }
    cv.text(x, yTop - 2 * charH - 9, "N'", fs, kText);
    cv.text(x, yTop - charH - 5, "sone/Bark", fs, kText);
}

std::string fixed(double v, int decimals) {
    if (!std::isfinite(v)) return "-";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return buf;
}

} // namespace

CochleagramImage cochleagram(const std::vector<const Clip*>& clips, const std::vector<std::string>& labels,
                             const CochleagramOptions& opts) {
    CochleagramImage img;
    std::vector<const Clip*> list;
    for (const Clip* c : clips) {
        if (c && c->sampleRate > 0) list.push_back(c);
    }
    if (list.empty()) return img;

    // Cut each clip to start just before its first event, when asked.
    std::vector<Clip> cut;
    if (std::isfinite(opts.fromOnset)) {
        cut.reserve(list.size());
        for (const Clip* c : list) {
            const Transcript t = transcribe(*c);
            Clip k;
            k.sampleRate = c->sampleRate;
            k.channels = c->channels;
            const int ch = std::max(1, c->channels);
            size_t from = 0;
            if (!t.events.empty()) {
                const double start = std::max(0.0, t.events.front().onsetTime - std::max(0.0, opts.fromOnset));
                from = std::min(c->samples.size() / ch, static_cast<size_t>(start * c->sampleRate)) * ch;
            }
            k.samples.assign(c->samples.begin() + static_cast<std::ptrdiff_t>(from), c->samples.end());
            cut.push_back(std::move(k));
        }
        for (size_t i = 0; i < list.size(); ++i) list[i] = &cut[i];
    }

    const int pw = std::clamp(opts.width, 32, 8192);
    const int ph = std::clamp(opts.height, 24, 4096);
    const int eh = std::clamp(opts.envelopeHeight, 0, 2048);
    const int fs = std::clamp(opts.fontScale, 1, 4);

    LoudnessOptions lo = opts.loudness;
    lo.events = false;
    std::vector<LoudnessReport> reports;
    double totalDur = 0, maxSpec = 0, maxN = 0;
    for (const Clip* c : list) {
        reports.push_back(loudness(*c, lo));
        const LoudnessReport& r = reports.back();
        totalDur = std::max(totalDur, c->duration());
        for (float v : r.specificTime) maxSpec = std::max(maxSpec, static_cast<double>(v));
        if (std::isfinite(r.nMax)) maxN = std::max(maxN, r.nMax);
    }
    if (!(totalDur > 0)) totalDur = 1e-3;
    if (std::isfinite(opts.maxSpecific) && opts.maxSpecific > 0) maxSpec = opts.maxSpecific;
    if (!(maxSpec > 0)) maxSpec = 1.0;
    if (std::isfinite(opts.maxLoudness) && opts.maxLoudness > 0) maxN = opts.maxLoudness;
    if (!(maxN > 0)) maxN = 1.0;

    TimeAxis ta;
    ta.scale = opts.timeScale;
    ta.end = totalDur;
    ta.start = 0.0;
    if (ta.scale == TimeScale::Log) {
        // A clip too short for a log axis (under 2 ms) is drawn on a linear one.
        if (totalDur / 2 > kLoudnessStep / 2) {
            ta.start = std::clamp(opts.logStart > 0 ? opts.logStart : 0.005, kLoudnessStep / 2, totalDur / 2);
        } else {
            ta.scale = TimeScale::Linear;
        }
    }

    // Layout.
    const int charW = 6 * fs, charH = 7 * fs;
    const int left = charW * 5 + 14;
    const int barkMargin = 8 + charW * 4 + 8;
    const int top = 4 * (charH + 5) + 2;  // title, two lines of numbers, axis heads
    const int gap = eh > 0 ? 6 : 0;
    const int bottom = charH + 14;
    const int cellH = top + ph + gap + eh + bottom;
    const int right = 8 + 14 + 6 + std::max(charW * 5, Canvas::textWidth("sone/Bark", fs) - 20) + 8;
    const int n = static_cast<int>(list.size());
    const int colTop = 4;
    if (opts.stacked) {
        img.width = left + pw + barkMargin + right;
        img.height = colTop + n * cellH;
    } else {
        img.width = n * (left + pw + barkMargin) + right;
        img.height = colTop + cellH;
    }
    img.rgba.assign(static_cast<size_t>(img.width) * img.height * 4, 0);
    Canvas cv{img.width, img.height, img.rgba};
    cv.fill(0, 0, img.width, img.height, kBackground);

    for (int i = 0; i < n; ++i) {
        const LoudnessReport& r = reports[i];
        CochleagramPanel p;
        p.label = i < static_cast<int>(labels.size()) && !labels[i].empty() ? labels[i] : "clip " + std::to_string(i + 1);
        p.width = pw;
        p.height = ph;
        p.x = opts.stacked ? left : i * (left + pw + barkMargin) + left;
        p.y = colTop + (opts.stacked ? i * cellH : 0) + top;
        p.envelopeY = p.y + ph + gap;
        p.envelopeHeight = eh;
        p.duration = list[i]->duration();
        p.nMax = r.nMax;
        p.nMaxTime = r.nMaxTime;
        p.n5 = r.n5;
        p.lnMax = r.lnMax;
        p.sharpnessAtMax = r.sharpnessAtMax;
        drawPanel(cv, r, p, ta, maxSpec, maxN);
        drawAxes(cv, p, ta, maxN, fs);
        // Two title lines over the axis heads, cut to the panel's cell.
        const int textX = p.x - left + 4;
        const size_t fit = static_cast<size_t>(std::max(4, (left + pw + barkMargin - 8) / charW));
        auto cut = [fit](std::string s) {
            if (s.size() > fit) s = s.substr(0, fit - 1) + "*";
            return s;
        };
        cv.text(textX, p.y - 4 * (charH + 5), cut(p.label + "  " + fixed(p.duration, 2) + " s"), fs, kText);
        cv.text(textX, p.y - 3 * (charH + 5),
                cut("Nmax " + fixed(r.nMax, 2) + " sone (" + fixed(r.lnMax, 1) + " phon) at " + fixed(r.nMaxTime, 3) +
                    " s"),
                fs, kText);
        cv.text(textX, p.y - 2 * (charH + 5),
                cut("N5 " + fixed(r.n5, 2) + " sone  S " + fixed(r.sharpnessAtMax, 2) + " acum at Nmax"), fs, kText);
        img.panels.push_back(std::move(p));
    }
    const CochleagramPanel& first = img.panels.front();
    const CochleagramPanel& last = img.panels.back();
    drawColorbar(cv, img.width - right + 8, first.y, last.y + last.height, maxSpec, fs);

    img.duration = totalDur;
    img.maxSpecific = maxSpec;
    img.maxLoudness = maxN;
    return img;
}

} // namespace broaudio::ear
