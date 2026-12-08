// transcribe(): the clip event by event. See ear.h for every field's
// definition; this file holds the event detector, the octave partition and
// the per-event descriptors.

#include "ear_internal.h"

#include "broaudio/dsp/fft.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

namespace broaudio::ear {

using namespace detail;

namespace {

constexpr double kBinSec = 0.0005;     // the fine envelope's resolution
constexpr double kHoldSec = 0.02;      // detection envelope hold
constexpr double kJumpDb = 10.0;       // rise over the valley that starts an event
constexpr double kAttackPre = 0.0005;  // attack window: onset - 0.5 ms ..
constexpr double kAttackPost = 0.005;  //                onset + 5 ms
constexpr double kBodyEnd = 0.1;       // body window: onset + 5 ms .. onset + 100 ms
constexpr double kTaperSec = 0.002;    // half-cosine taper outside a spectrum window
constexpr double kMaxSpanSec = 20.0;   // longest stretch of one event analysed
constexpr double kCrossoverOct = 1.0;  // centre to centre
constexpr int kMaxEventPartials = 6;
constexpr double kTextT60MinDb = -30.0;  // the text lists t60 of bands at least this loud

double dbOfRatio(double num, double den) {
    return den > 0.0 && num > 0.0 ? std::max(kFloorDb, 10.0 * std::log10(num / den)) : kFloorDb;
}

// The largest |sample| of each kBinSec bin.
std::vector<float> fineEnvelope(const Clip& clip, int binLen) {
    const size_t n = clip.samples.size();
    std::vector<float> m((n + static_cast<size_t>(binLen) - 1) / static_cast<size_t>(binLen), 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float& v = m[i / static_cast<size_t>(binLen)];
        v = std::max(v, std::fabs(clip.samples[i]));
    }
    return m;
}

// Running maximum of `m` over the last `hold` bins (inclusive).
std::vector<float> heldEnvelope(const std::vector<float>& m, int hold) {
    std::vector<float> h(m.size(), 0.0f);
    for (size_t k = 0; k < m.size(); ++k) {
        const size_t a = k + 1 >= static_cast<size_t>(hold) ? k + 1 - static_cast<size_t>(hold) : 0;
        float v = 0.0f;
        for (size_t j = a; j <= k; ++j) v = std::max(v, m[j]);
        h[k] = v;
    }
    return h;
}

struct Detected {
    size_t startBin = 0;  // where the onset search begins
    double valley = 0;    // the held level the previous event had decayed to (0 for the first)
};

std::vector<Detected> detectEvents(const std::vector<float>& h, double gate, size_t minGapBins, int maxEvents) {
    std::vector<Detected> out;
    const double jump = std::pow(10.0, kJumpDb / 20.0);
    double valley = 0.0, runMax = 0.0;
    size_t valleyK = 0, lastTrigger = 0;
    for (size_t k = 0; k < h.size(); ++k) {
        const double v = h[k];
        if (v >= gate && v >= valley * jump) {
            if (out.empty() || k - lastTrigger >= minGapBins) {
                if (static_cast<int>(out.size()) >= maxEvents) break;
                Detected d;
                if (out.empty()) {
                    size_t s = k;
                    while (s > 0 && h[s - 1] >= gate) --s;
                    d.startBin = s;
                } else {
                    d.startBin = valleyK;
                    d.valley = valley;
                }
                out.push_back(d);
                lastTrigger = k;
            }
            runMax = valley = v;
            valleyK = k;
            continue;
        }
        if (out.empty()) continue;  // before the first event the valley is the silence before the clip
        if (v > runMax) {
            runMax = valley = v;
            valleyK = k;
        } else if (v < valley) {
            valley = v;
            valleyK = k;
        }
    }
    return out;
}

// The one-sided power spectrum of samples [a, b) of `x` weighted by `w`
// (same length), zero-padded to `nfft`; bins 0 .. nfft/2 with the
// one-sided factor (x2 except DC and Nyquist), so the bins sum to
// nfft * sum (w x)^2.
std::vector<double> powerSpectrum(const std::vector<float>& seg, int nfft) {
    std::vector<float> re(static_cast<size_t>(nfft), 0.0f), im(static_cast<size_t>(nfft), 0.0f);
    std::copy(seg.begin(), seg.begin() + std::min<long>(static_cast<long>(seg.size()), nfft), re.begin());
    fft(re.data(), im.data(), nfft);
    const int bins = nfft / 2 + 1;
    std::vector<double> p(static_cast<size_t>(bins));
    for (int k = 0; k < bins; ++k) {
        const double c = (k == 0 || k == nfft / 2) ? 1.0 : 2.0;
        p[k] = c * (static_cast<double>(re[k]) * re[k] + static_cast<double>(im[k]) * im[k]);
    }
    return p;
}

// A window [t0, t1) of the clip (seconds) with kTaperSec half-cosine
// tapers outside it: its spectrum and the energy of the tapered samples.
struct WindowSpectrum {
    std::vector<double> power;
    double binHz = 0;
    double energy = 0;  // sum of (w x)^2
};
WindowSpectrum windowSpectrum(const Clip& clip, double t0, double t1) {
    WindowSpectrum ws;
    const double sr = clip.sampleRate;
    const long long n = static_cast<long long>(clip.samples.size());
    const long long taper = std::max(1LL, std::llround(kTaperSec * sr));
    const long long a = std::llround(t0 * sr), b = std::llround(t1 * sr);
    if (b <= a) return ws;
    std::vector<float> seg(static_cast<size_t>(b - a + 2 * taper), 0.0f);
    for (long long i = a - taper; i < b + taper; ++i) {
        if (i < 0 || i >= n) continue;
        double w = 1.0;
        if (i < a) w = 0.5 - 0.5 * std::cos(std::numbers::pi * static_cast<double>(i - (a - taper)) / taper);
        else if (i >= b) w = 0.5 + 0.5 * std::cos(std::numbers::pi * static_cast<double>(i - b + 1) / taper);
        const double v = w * clip.samples[static_cast<size_t>(i)];
        seg[static_cast<size_t>(i - (a - taper))] = static_cast<float>(v);
        ws.energy += v * v;
    }
    const int nfft = std::max(1024, nextPow2(static_cast<int>(seg.size()) * 4));
    ws.power = powerSpectrum(seg, nfft);
    ws.binHz = sr / nfft;
    return ws;
}

// Amplitude weight of band `band` at frequency f: power-complementary
// raised-cosine crossovers centred on the geometric midpoints between
// centres, kCrossoverOct wide;
// `top` is the highest band the clip's Nyquist reaches (it takes all above).
double bandWeight(int band, double f, int top) {
    if (band > top) return 0.0;
    double lowW = 1.0, highW = 1.0;
    auto split = [](double freq, double edge) {  // share of the band above `edge`
        const double u = std::clamp((std::log2(std::max(freq, 1e-9) / edge) + kCrossoverOct / 2) / kCrossoverOct,
                                    0.0, 1.0);
        return std::sin(0.5 * std::numbers::pi * u);
    };
    if (band > 0) {
        const double e = std::sqrt(kTranscriptBandsHz[band - 1] * kTranscriptBandsHz[band]);
        lowW = split(f, e);
    }
    if (band < top) {
        const double e = std::sqrt(kTranscriptBandsHz[band] * kTranscriptBandsHz[band + 1]);
        highW = std::sqrt(std::max(0.0, 1.0 - std::pow(split(f, e), 2)));
    }
    return lowW * highW;
}

struct Span {
    size_t onset = 0, peak = 0, rise90 = 0;
    size_t a = 0, b = 0;  // analysed samples
    double peakAmp = 0;
};

// Octave levels, attack shares and decays from the event's spectrum.
void describeBands(const Clip& clip, const Span& sp, int top, double& lowShare, Event& ev) {
    const double sr = clip.sampleRate;
    const size_t len = sp.b - sp.a;
    const int nfft = nextPow2(static_cast<int>(len + static_cast<size_t>(sr / 4)));
    std::vector<float> re(static_cast<size_t>(nfft), 0.0f), im(static_cast<size_t>(nfft), 0.0f);
    for (size_t i = 0; i < len; ++i) re[i] = clip.samples[sp.a + i];
    fft(re.data(), im.data(), nfft);
    const int half = nfft / 2;
    const double binHz = sr / nfft;

    std::vector<double> bandE(kTranscriptBands, 0.0);
    double total = 0.0, low = 0.0;
    for (int k = 0; k <= half; ++k) {
        const double c = (k == 0 || k == half) ? 1.0 : 2.0;
        const double p = c * (static_cast<double>(re[k]) * re[k] + static_cast<double>(im[k]) * im[k]);
        const double f = k * binHz;
        total += p;
        if (f < 200.0) low += p;
        for (int bnd = 0; bnd <= top; ++bnd) {
            const double w = bandWeight(bnd, f, top);
            bandE[bnd] += w * w * p;
        }
    }
    lowShare = dbOfRatio(low, total);

    const int binLen = std::max(1, static_cast<int>(std::lround(sr * kBinSec)));
    const size_t nbins = (len + static_cast<size_t>(binLen) - 1) / static_cast<size_t>(binLen);
    const int win = std::max(1, static_cast<int>(std::lround(0.01 / kBinSec)));  // 10 ms
    const long long atk0 = static_cast<long long>(sp.onset) - std::llround(kAttackPre * sr) - static_cast<long long>(sp.a);
    const long long atk1 = static_cast<long long>(sp.onset) + std::llround(kAttackPost * sr) - static_cast<long long>(sp.a);

    std::vector<std::vector<double>> binE(kTranscriptBands);
    std::vector<double> attackE(kTranscriptBands, 0.0);
    std::vector<float> yr(static_cast<size_t>(nfft)), yi(static_cast<size_t>(nfft));
    for (int bnd = 0; bnd <= top; ++bnd) {
        // The band's signal: the weighted spectrum, inverse-transformed as
        // conj(fft(conj(Y))) / nfft.
        for (int k = 0; k <= half; ++k) {
            const float w = static_cast<float>(bandWeight(bnd, k * binHz, top));
            yr[k] = re[k] * w;
            yi[k] = -im[k] * w;
            if (k > 0 && k < half) {
                yr[nfft - k] = re[k] * w;
                yi[nfft - k] = im[k] * w;
            }
        }
        fft(yr.data(), yi.data(), nfft);
        const double inv = 1.0 / nfft;
        std::vector<double>& be = binE[bnd];
        be.assign(nbins, 0.0);
        for (size_t i = 0; i < len; ++i) {
            const double y = yr[i] * inv;
            be[i / static_cast<size_t>(binLen)] += y * y;
            const long long ii = static_cast<long long>(i);
            if (ii >= atk0 && ii < atk1) attackE[bnd] += y * y;
        }
    }
    double bandSum = 0.0, attackSum = 0.0;
    for (int bnd = 0; bnd < kTranscriptBands; ++bnd) {
        bandSum += bandE[bnd];
        attackSum += attackE[bnd];
    }

    // 10 ms mean-square envelopes (window starting at each bin), dB.
    std::vector<std::vector<double>> env(kTranscriptBands);
    std::vector<double> peakDb(kTranscriptBands, kFloorDb);
    std::vector<size_t> peakK(kTranscriptBands, 0);
    double loudestDb = kFloorDb;
    for (int bnd = 0; bnd <= top; ++bnd) {
        const std::vector<double>& be = binE[bnd];
        const size_t frames = nbins > static_cast<size_t>(win) ? nbins - static_cast<size_t>(win) + 1 : 1;
        std::vector<double>& e = env[bnd];
        e.assign(frames, kFloorDb);
        double acc = 0.0;
        for (size_t k = 0; k < std::min(nbins, static_cast<size_t>(win)); ++k) acc += be[k];
        for (size_t k = 0; k < frames; ++k) {
            if (k > 0) {
                acc += (k + win - 1 < nbins ? be[k + win - 1] : 0.0) - be[k - 1];
            }
            e[k] = powerDb(std::max(0.0, acc) / (static_cast<double>(win) * binLen));
            if (e[k] > peakDb[bnd]) {
                peakDb[bnd] = e[k];
                peakK[bnd] = k;
            }
        }
        loudestDb = std::max(loudestDb, peakDb[bnd]);
    }

    ev.bands.assign(kTranscriptBands, BandDecay{});
    for (int bnd = 0; bnd < kTranscriptBands; ++bnd) {
        BandDecay& bd = ev.bands[bnd];
        bd.centerHz = kTranscriptBandsHz[bnd];
        if (bnd > top) continue;
        bd.levelDb = dbOfRatio(bandE[bnd], bandSum);
        bd.attackDb = dbOfRatio(attackE[bnd], attackSum);
        const std::vector<double>& e = env[bnd];
        const size_t pk = peakK[bnd];
        double floorDb = e[pk];
        for (size_t k = pk; k < e.size(); ++k) floorDb = std::min(floorDb, e[k]);
        floorDb = std::max(floorDb, loudestDb - 80.0);
        const double range = peakDb[bnd] - floorDb;
        if (range < 20.0) continue;
        size_t end = e.size();
        for (size_t k = pk; k < e.size(); ++k) {
            if (e[k] <= floorDb + 1.0) { end = k + static_cast<size_t>(win); break; }
        }
        end = std::min(end, nbins);
        if (end <= pk + 2) continue;
        std::vector<double> edc(end - pk + 1, 0.0);
        for (size_t k = end; k-- > pk;) edc[k - pk] = edc[k - pk + 1] + binE[bnd][k];
        if (!(edc[0] > 0.0)) continue;
        const double bottom = std::min(25.0, range - 5.0);
        std::vector<double> xs, ys;
        for (size_t k = 0; k + 1 < edc.size(); ++k) {
            const double d = 10.0 * std::log10(std::max(edc[k], 1e-300) / edc[0]);
            if (d < -bottom) break;
            if (d <= -5.0) {
                xs.push_back(static_cast<double>(k) * binLen / sr);
                ys.push_back(d);
            }
        }
        if (xs.size() < 3) continue;
        bd.decayRate = std::max(0.0, -slope(xs, ys));
        if (bd.decayRate > 0.5) bd.t60 = 60.0 / bd.decayRate;
    }
}

const char* bandLabel(int bnd) {
    static const char* const labels[kTranscriptBands] = {"63", "125", "250", "500", "1k",
                                                         "2k", "4k",  "8k",  "16k"};
    return labels[bnd];
}

std::string hzText(double hz) {
    char buf[32];
    if (hz >= 1000.0) std::snprintf(buf, sizeof buf, "%.1fkHz", hz / 1000.0);
    else std::snprintf(buf, sizeof buf, "%.0fHz", hz);
    return buf;
}

std::string secText(double s) {
    char buf[32];
    std::snprintf(buf, sizeof buf, s < 0.1 ? "%.3f" : "%.2f", s);
    return buf;
}

std::string eventText(const Event& ev, int top) {
    char buf[256];
    std::string s;
    const double riseMs = ev.riseTime * 1000.0;
    std::snprintf(buf, sizeof buf, "t=%.3fs peak %.1fdBFS rise %.*fms dur %ss attack %s body %s", ev.onsetTime,
                  ev.peakDb, riseMs < 1.0 ? 2 : 1, riseMs, secText(ev.duration).c_str(),
                  hzText(ev.attackCentroidHz).c_str(), hzText(ev.bodyCentroidHz).c_str());
    s += buf;
    std::snprintf(buf, sizeof buf, " hi(>2k) %.0fdB lo(<200) %.0fdB tonal %.2f |", ev.attackHighDb, ev.lowShareDb,
                  ev.tonality);
    s += buf;
    s += " bands";
    for (int bnd = 0; bnd <= top && bnd < static_cast<int>(ev.bands.size()); ++bnd) {
        std::snprintf(buf, sizeof buf, " %s:%.0f", bandLabel(bnd), ev.bands[bnd].levelDb);
        s += buf;
    }
    s += " | t60";
    bool any = false;
    for (int bnd = 0; bnd < static_cast<int>(ev.bands.size()); ++bnd) {
        if (std::isnan(ev.bands[bnd].t60) || ev.bands[bnd].levelDb < kTextT60MinDb) continue;
        s += " ";
        s += bandLabel(bnd);
        s += ":" + secText(ev.bands[bnd].t60);
        any = true;
    }
    if (!any) s += " none";
    s += " | partials";
    if (ev.partials.empty()) s += " none";
    for (const Partial& p : ev.partials) {
        s += " " + hzText(p.freqHz) + "(t60 " + (std::isnan(p.t60) ? std::string("-") : secText(p.t60) + "s") + ")";
    }
    return s;
}

} // namespace

Transcript transcribe(const Clip& clip, const TranscriptOptions& opts) {
    Transcript tr;
    tr.sampleRate = clip.sampleRate;
    tr.duration = clip.duration();
    char head[128];
    auto finish = [&]() {
        std::snprintf(head, sizeof head, "transcript %d Hz %.3f s %d event%s", tr.sampleRate, tr.duration,
                      static_cast<int>(tr.events.size()), tr.events.size() == 1 ? "" : "s");
        tr.text = head;
        for (const Event& ev : tr.events) tr.text += "\n" + ev.text;
        return tr;
    };
    if (clip.samples.empty() || clip.sampleRate <= 0) return finish();

    const double sr = clip.sampleRate;
    const size_t n = clip.samples.size();
    const int binLen = std::max(1, static_cast<int>(std::lround(sr * kBinSec)));
    const std::vector<float> fine = fineEnvelope(clip, binLen);
    const std::vector<float> held = heldEnvelope(fine, std::max(1, static_cast<int>(std::lround(kHoldSec / kBinSec))));
    double clipPeak = 0.0;
    for (float v : fine) clipPeak = std::max(clipPeak, static_cast<double>(v));
    if (!(clipPeak > 1e-6)) return finish();
    const double gate = std::max(1e-6, clipPeak * std::pow(10.0, std::min(0.0, opts.thresholdDb) / 20.0));
    const size_t minGapBins = static_cast<size_t>(std::max(0L, std::lround(opts.minGapSec / kBinSec)));
    const std::vector<Detected> det = detectEvents(held, gate, minGapBins, std::max(0, opts.maxEvents));

    // Onsets, peaks and rise points, resolved to the sample.
    std::vector<Span> spans(det.size());
    for (size_t e = 0; e < det.size(); ++e) {
        Span& sp = spans[e];
        const size_t s0 = std::min(n, det[e].startBin * static_cast<size_t>(binLen));
        const size_t s1 = e + 1 < det.size() ? std::min(n, det[e + 1].startBin * static_cast<size_t>(binLen)) : n;
        sp.peak = s0;
        for (size_t i = s0; i < s1; ++i) {
            const double a = std::fabs(clip.samples[i]);
            if (a > sp.peakAmp) {
                sp.peakAmp = a;
                sp.peak = i;
            }
        }
        const double t10 = std::max(0.1 * sp.peakAmp, 2.0 * det[e].valley);
        sp.onset = sp.peak;
        for (size_t i = s0; i <= sp.peak && i < n; ++i) {
            if (std::fabs(clip.samples[i]) >= t10) { sp.onset = i; break; }
        }
        sp.rise90 = sp.peak;
        for (size_t i = sp.onset; i <= sp.peak && i < n; ++i) {
            if (std::fabs(clip.samples[i]) >= 0.9 * sp.peakAmp) { sp.rise90 = i; break; }
        }
    }
    const size_t pre = static_cast<size_t>(std::llround(kAttackPre * sr));
    for (size_t e = 0; e < spans.size(); ++e) {
        Span& sp = spans[e];
        sp.a = sp.onset > pre ? sp.onset - pre : 0;
        sp.b = e + 1 < spans.size() ? (spans[e + 1].onset > pre ? spans[e + 1].onset - pre : 0) : n;
        sp.b = std::clamp(sp.b, sp.peak + 1, n);
        sp.b = std::min(sp.b, sp.a + static_cast<size_t>(kMaxSpanSec * sr));
    }

    const double nyquist = sr / 2.0;
    int top = 0;
    for (int bnd = 1; bnd < kTranscriptBands; ++bnd) {
        if (std::sqrt(kTranscriptBandsHz[bnd - 1] * kTranscriptBandsHz[bnd]) < nyquist) top = bnd;
    }

    for (const Span& sp : spans) {
        Event ev;
        ev.onsetTime = sp.onset / sr;
        ev.peakTime = sp.peak / sr;
        ev.riseTime = (static_cast<double>(sp.rise90) - static_cast<double>(sp.onset)) / sr;
        ev.peakDb = ampDb(sp.peakAmp);
        double energy = 0.0;
        for (size_t i = sp.a; i < sp.b; ++i) energy += static_cast<double>(clip.samples[i]) * clip.samples[i];
        ev.energyDb = powerDb(energy / sr);
        size_t last = sp.onset;
        for (size_t i = sp.b; i-- > sp.onset;) {
            if (std::fabs(clip.samples[i]) >= sp.peakAmp * 1e-3) { last = i; break; }
        }
        ev.duration = (static_cast<double>(last) + 1.0 - static_cast<double>(sp.onset)) / sr;

        const WindowSpectrum atk = windowSpectrum(clip, ev.onsetTime - kAttackPre, ev.onsetTime + kAttackPost);
        if (!atk.power.empty()) {
            ev.attackCentroidHz = spectralCentroid(atk.power.data(), static_cast<int>(atk.power.size()), atk.binHz);
            double hi = 0.0, all = 0.0;
            for (size_t k = 0; k < atk.power.size(); ++k) {
                all += atk.power[k];
                if (k * atk.binHz > 2000.0) hi += atk.power[k];
            }
            ev.attackHighDb = all > 0.0 ? dbOfRatio(hi / all * atk.energy, energy) : kFloorDb;
        }
        const double bodyEnd = std::min(ev.onsetTime + kBodyEnd, sp.b / sr);
        if (bodyEnd > ev.onsetTime + kAttackPost) {
            const WindowSpectrum body = windowSpectrum(clip, ev.onsetTime + kAttackPost, bodyEnd);
            if (!body.power.empty()) {
                ev.bodyCentroidHz =
                    spectralCentroid(body.power.data(), static_cast<int>(body.power.size()), body.binHz);
            }
        }

        describeBands(clip, sp, top, ev.lowShareDb, ev);

        Clip sub;
        sub.sampleRate = clip.sampleRate;
        sub.samples.assign(clip.samples.begin() + static_cast<long>(sp.a), clip.samples.begin() + static_cast<long>(sp.b));
        const TonalAnalysis ta = analyzeTonal(sub);
        ev.tonality = ta.totalEnergy > 0.0 ? std::clamp(ta.tonalEnergy / ta.totalEnergy, 0.0, 1.0) : 0.0;
        const double offset = sp.a / sr;
        for (size_t t = 0; t < ta.tracks.size() && t < static_cast<size_t>(kMaxEventPartials); ++t) {
            Partial p = describeTrack(ta.tracks[t], ta.hopSec, ta.totalEnergy);
            p.startTime += offset;
            p.peakTime += offset;
            p.endTime += offset;
            ev.partials.push_back(p);
        }
        ev.text = eventText(ev, top);
        tr.events.push_back(std::move(ev));
    }
    return finish();
}

} // namespace broaudio::ear
