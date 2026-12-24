// The listening chain of include/broaudio/reference/chain.h.

#include "broaudio/reference/chain.h"

#include "broaudio/dsp/biquad.h"
#include "broaudio/dsp/limiter.h"
#include "broaudio/dsp/reverb.h"
#include "broaudio/ear/ear.h"
#include "broaudio/spatial/air_absorption.h"
#include "broaudio/spatial/listener.h"
#include "broaudio/spatial/spatial_chain.h"
#include "ref_internal.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>

namespace broaudio::reference {

namespace {

using detail::cplx;
using detail::kPi;

double logUniform(std::mt19937_64& g, double lo, double hi) {
    return std::exp(std::uniform_real_distribution<double>(std::log(lo), std::log(hi))(g));
}

// The spatializer's air table for a rate, fitted once per process.
std::shared_ptr<const AirFilterTable> airTable(int rate) {
    static std::mutex mu;
    static std::shared_ptr<const AirFilterTable> t48, t44, other;
    std::lock_guard<std::mutex> lock(mu);
    std::shared_ptr<const AirFilterTable>& slot = rate == 48000 ? t48 : rate == 44100 ? t44 : other;
    if (!slot || slot->sampleRate != rate) slot = buildAirFilterTable(rate, 20.0f, 50.0f);
    return slot;
}

// The air filter of air_absorption.h over `metres`, in place.
void applyAir(std::vector<float>& x, int rate, double metres) {
    const auto table = airTable(rate);
    float pole[kAirSections], mix[kAirSections];
    table->lookup(static_cast<float>(metres), pole, mix);
    double z[kAirSections] = {}, xp[kAirSections] = {};
    for (float& s : x) {
        double v = s;
        for (int k = 0; k < kAirSections; ++k) {
            const double b = (1.0 - pole[k]) * 0.5;
            z[k] = b * (v + xp[k]) + pole[k] * z[k];
            xp[k] = v;
            v = v + mix[k] * (z[k] - v);
        }
        s = static_cast<float>(v);
    }
}

// Linear convolution of x with h (FFT), the first `outLen` samples.
std::vector<float> convolve(const std::vector<float>& x, const std::vector<float>& h, size_t outLen) {
    size_t n = 1;
    while (n < x.size() + h.size()) n <<= 1;
    std::vector<cplx> a(n, cplx(0, 0)), b(n, cplx(0, 0));
    for (size_t i = 0; i < x.size(); ++i) a[i] = x[i];
    for (size_t i = 0; i < h.size(); ++i) b[i] = h[i];
    detail::fft(a, false);
    detail::fft(b, false);
    for (size_t i = 0; i < n; ++i) a[i] *= b[i];
    detail::fft(a, true);
    std::vector<float> out(outLen, 0.0f);
    for (size_t i = 0; i < outLen && i < n; ++i) out[i] = static_cast<float>(a[i].real());
    return out;
}

double energy(const std::vector<float>& x) {
    double e = 0;
    for (float s : x) e += static_cast<double>(s) * s;
    return e;
}

float peakOf(const std::vector<float>& x) {
    float p = 0;
    for (float s : x) p = std::max(p, std::fabs(s));
    return p;
}

// An exponentially decaying noise tail: below ~1.5 kHz falling 60 dB in rt60,
// above it in rt60 x highRatio; starting preDelay after time 0.
std::vector<float> noiseTail(const HeardChain& c, int rate) {
    const double rtHigh = c.rt60 * c.rt60HighRatio;
    const size_t pre = static_cast<size_t>(c.preDelayMs * 1e-3 * rate);
    const size_t len = pre + static_cast<size_t>(std::min(1.2 * c.rt60, 1.5) * rate);
    std::vector<float> h(len, 0.0f);
    std::mt19937_64 g(c.noiseSeed * 0x9E3779B97F4A7C15ull + 17);
    std::normal_distribution<double> nrm(0.0, 1.0);
    const double lp = std::exp(-2 * kPi * 1500.0 / rate);
    double low = 0;
    for (size_t i = pre; i < len; ++i) {
        const double t = static_cast<double>(i - pre) / rate;
        const double w = nrm(g);
        low = (1 - lp) * w + lp * low;
        const double high = w - low;
        h[i] = static_cast<float>(low * std::exp(-6.9078 * t / c.rt60) + high * std::exp(-6.9078 * t / rtHigh));
    }
    return h;
}

// An impact that is not the drop: damped modes and a click, peak 1.
std::vector<float> otherImpact(const ChainOther& o, int rate, uint64_t seed) {
    double longest = 0;
    for (double d : o.decayMs) longest = std::max(longest, d);
    const size_t len = static_cast<size_t>((longest * 1e-3 + 0.002) * rate);
    std::vector<float> s(len, 0.0f);
    std::mt19937_64 g(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> ph(0.0, 2 * kPi);
    for (int m = 0; m < kChainOtherModes; ++m) {
        if (!(o.modeHz[m] > 0) || o.modeHz[m] > 0.45 * rate) continue;
        const double phase = ph(g), amp = 0.3 + std::fabs(nrm(g));
        for (size_t i = 0; i < len; ++i) {
            const double t = static_cast<double>(i) / rate;
            s[i] += static_cast<float>(amp * std::sin(2 * kPi * o.modeHz[m] * t + phase) *
                                       std::exp(-6.9078 * t / (o.decayMs[m] * 1e-3)));
        }
    }
    float p = peakOf(s);
    if (p > 0) for (float& v : s) v /= p;
    const size_t click = std::min(len, static_cast<size_t>(0.001 * rate));
    for (size_t i = 0; i < click; ++i) {
        s[i] = static_cast<float>((1 - o.clickShare) * s[i] + o.clickShare * nrm(g) * std::exp(-static_cast<double>(i) / (0.0002 * rate)));
    }
    p = peakOf(s);
    if (p > 0) for (float& v : s) v /= p;
    return s;
}

// A noise bed of unit RMS.
std::vector<float> noiseBed(int kind, size_t len, uint64_t seed) {
    std::vector<float> n(len, 0.0f);
    std::mt19937_64 g(seed);
    std::normal_distribution<double> nrm(0.0, 1.0);
    double b0 = 0, b1 = 0, b2 = 0, br = 0;
    for (size_t i = 0; i < len; ++i) {
        const double w = nrm(g);
        double v = w;
        if (kind == HeardChain::kPink) {  // Paul Kellet's economy pink filter
            b0 = 0.99765 * b0 + w * 0.0990460;
            b1 = 0.96300 * b1 + w * 0.2965164;
            b2 = 0.57000 * b2 + w * 1.0526913;
            v = b0 + b1 + b2 + w * 0.1848;
        } else if (kind == HeardChain::kBrown) {
            br = 0.995 * br + 0.1 * w;
            v = br;
        }
        n[i] = static_cast<float>(v);
    }
    const double rms = std::sqrt(energy(n) / std::max<size_t>(len, 1));
    if (rms > 0) for (float& v : n) v = static_cast<float>(v / rms);
    return n;
}

size_t onsetOf(const std::vector<float>& x) {
    const float p = peakOf(x);
    size_t i = 0;
    while (i < x.size() && std::fabs(x[i]) < 0.01f * p) ++i;
    return i < x.size() ? i : 0;
}

} // namespace

HeardChain drawChain(const ChainPrior& p, uint64_t seed, int i) {
    std::mt19937_64 g(seed ^ (0xC2B2AE3D27D4EB4Full * static_cast<uint64_t>(i + 1)));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    auto between = [&](double lo, double hi) { return lo + u(g) * (hi - lo); };
    HeardChain c;
    c.noiseSeed = g();
    c.distance = logUniform(g, p.distanceMin, p.distanceMax);
    c.air = u(g) < p.airChance;
    if (u(g) < p.reflectionsChance) {
        c.reflections = 1 + static_cast<int>(u(g) * kChainMaxReflections);
        for (int k = 0; k < c.reflections; ++k) {
            c.reflectionDelayMs[k] = between(1.5, 35.0);
            c.reflectionGain[k] = between(0.1, 0.75);
            c.reflectionLowpass[k] = between(0.0, 0.85);
        }
    }
    const double t = u(g);
    if (t < p.busReverbChance) {
        c.tail = HeardChain::kBusReverb;
        c.reverbSend = logUniform(g, p.sendMin, p.sendMax);
        c.roomSize = between(0.55, 0.9);
        c.damping = between(0.2, 0.7);
    } else if (t < p.busReverbChance + p.noiseTailChance) {
        c.tail = HeardChain::kNoiseTail;
        c.rt60 = logUniform(g, p.rt60Min, p.rt60Max);
        c.rt60HighRatio = between(0.3, 1.0);
        c.drrDb = between(p.drrMinDb, p.drrMaxDb);
    }
    c.preDelayMs = between(1.0, 25.0);
    c.head = static_cast<int>(u(g) * 4);
    c.azimuthDeg = between(-180, 180);
    c.elevationDeg = between(-40, 60);
    if (u(g) < p.eqChance) {
        c.tiltDbPerOctave = between(-p.tiltMaxDbPerOctave, p.tiltMaxDbPerOctave);
        if (u(g) < 0.5) {
            c.bellHz = logUniform(g, 150, 8000);
            c.bellDb = between(-p.bellMaxDb, p.bellMaxDb);
            c.bellQ = between(0.5, 3.0);
        }
        if (u(g) < 0.3) c.highpassHz = logUniform(g, 30, 200);
        if (u(g) < 0.3) c.lowpassHz = logUniform(g, 6000, 18000);
    }
    c.peakDbfs = between(-40, -3);
    if (u(g) < p.limitChance) {
        c.limit = 1 + static_cast<int>(u(g) * 3);
        c.driveDb = between(0.0, p.driveMaxDb);
    }
    // Limiting the drop's peak by the drive lifts everything else by as much:
    // what comes before the drop stays under the onset detector's 1% (-40 dB)
    // of the peak that is left.
    if (u(g) < p.othersChance) {
        c.others = 1 + static_cast<int>(u(g) * kChainMaxOthers);
        for (int k = 0; k < c.others; ++k) {
            ChainOther& o = c.other[k];
            o.delayMs = between(-250, 420);
            o.peakDb = o.delayMs < 0 ? between(-70, -46) - c.driveDb : between(p.otherMinDb, p.otherMaxDb);
            for (int m = 0; m < kChainOtherModes; ++m) {
                o.modeHz[m] = logUniform(g, 120, 9000);
                o.decayMs[m] = logUniform(g, 8, p.otherMaxDecayMs);
            }
            o.clickShare = between(0.0, 0.8);
        }
    }
    if (u(g) < p.noiseChance) {
        c.noise = 1 + static_cast<int>(u(g) * 3);
        c.noiseDb = between(p.noiseMinDb, p.noiseMaxDb) - c.driveDb;
    }
    c.leadMs = between(0.0, p.leadMaxMs);
    c.outputRate = u(g) < p.rate44Chance ? 44100 : 48000;
    c.sixteenBit = u(g) < p.sixteenBitChance;
    return c;
}

std::vector<float> hear(const HeardChain& c, const float* pressure, size_t count, int sampleRate) {
    // The engine runs at the device rate: the clip is resampled as it is played.
    ear::Clip in;
    in.sampleRate = sampleRate;
    in.samples.assign(pressure, pressure + count);
    const int rate = c.outputRate > 0 ? c.outputRate : sampleRate;
    std::vector<float> x = rate == sampleRate ? std::move(in.samples) : ear::resampled(in, rate).samples;
    const size_t n = x.size() + static_cast<size_t>(0.05 * rate);
    x.resize(n, 0.0f);

    // Distance.
    const float spread = static_cast<float>(1.0 / std::max(c.distance, 1e-3));
    for (float& s : x) s *= spread;
    if (c.air && c.distance > 1.0) applyAir(x, rate, c.distance);

    // Head: the direct sound to the two ears.
    SpatialResult sr;
    const double az = c.azimuthDeg * kPi / 180, el = c.elevationDeg * kPi / 180;
    sr.pan = static_cast<float>(std::sin(az) * std::cos(el));
    sr.frontBack = static_cast<float>(std::cos(az) * std::cos(el));
    sr.elevation = static_cast<float>(std::sin(el));
    std::vector<float> L(n), R(n);
    const double panAngle = (static_cast<double>(sr.pan) + 1) * kPi / 4;
    const bool centred = c.head == HeardChain::kMono || c.head == HeardChain::kHrtf;
    const float gl = centred ? 0.70710678f : static_cast<float>(std::cos(panAngle));
    const float gr = centred ? 0.70710678f : static_cast<float>(std::sin(panAngle));
    for (size_t i = 0; i < n; ++i) {
        L[i] = gl * x[i];
        R[i] = gr * x[i];
    }
    if (c.head == HeardChain::kShadow) {
        HeadModel hm;
        const HeadParams hp = computeHeadParams(sr, hm, rate);
        SpatialFilter f;
        for (size_t i = 0; i < n; ++i) f.process(L[i], R[i], hp);
    }
    if (c.head == HeardChain::kHrtf) {
        const HrtfParams hp = computeHrtfParams(sr, rate);
        HrtfState st;
        chainHrtf(hp, st, L.data(), R.data(), static_cast<int>(n));
    }
    std::vector<float> mix(n);
    for (size_t i = 0; i < n; ++i) mix[i] = 0.5f * (L[i] + R[i]);

    // Room: early reflections from the air-filtered source, then the tail.
    for (int k = 0; k < c.reflections && k < kChainMaxReflections; ++k) {
        const size_t d = static_cast<size_t>(c.reflectionDelayMs[k] * 1e-3 * rate);
        const double a = std::clamp(c.reflectionLowpass[k], 0.0, 0.95);
        double z = 0;
        for (size_t i = 0; i + d < n; ++i) {
            z = (1 - a) * x[i] + a * z;
            mix[i + d] += static_cast<float>(0.70710678 * c.reflectionGain[k] * z);
        }
    }
    if (c.tail == HeardChain::kBusReverb) {
        // bro's reverb bus: Reverb (mix 1) fed by a send of the voice, bus gain 0.65.
        Reverb rv;
        rv.init(rate);
        rv.enabled = true;
        rv.roomSize = static_cast<float>(c.roomSize);
        rv.damping = static_cast<float>(c.damping);
        rv.mix = 1.0f;
        std::vector<float> st(2 * n);
        for (size_t i = 0; i < n; ++i) {
            st[2 * i] = static_cast<float>(c.reverbSend) * L[i];
            st[2 * i + 1] = static_cast<float>(c.reverbSend) * R[i];
        }
        rv.processStereo(st.data(), static_cast<int>(n));
        for (size_t i = 0; i < n; ++i) mix[i] += 0.65f * 0.5f * (st[2 * i] + st[2 * i + 1]);
    } else if (c.tail == HeardChain::kNoiseTail) {
        std::vector<float> tail = convolve(mix, noiseTail(c, rate), n);
        const double e = energy(tail);
        if (e > 0) {
            const double g = std::sqrt(energy(mix) / e * std::pow(10.0, -c.drrDb / 10));
            for (size_t i = 0; i < n; ++i) mix[i] += static_cast<float>(g * tail[i]);
        }
    }

    // EQ.
    auto biquad = [&](BiquadFilter::Type type, double hz, double q, double db) {
        if (!(hz > 0) || hz >= 0.45 * rate) return;
        BiquadFilter f;
        f.type = type;
        f.frequency = static_cast<float>(hz);
        f.Q = static_cast<float>(q);
        f.gainDB = static_cast<float>(db);
        f.enabled = true;
        f.computeCoefficients(rate);
        f.snapToTarget();
        for (float& s : mix) s = f.process(s);
    };
    if (c.tiltDbPerOctave != 0) {
        biquad(BiquadFilter::Type::Lowshelf, 250, 0.7, -2 * c.tiltDbPerOctave);
        biquad(BiquadFilter::Type::Highshelf, 4000, 0.7, 2 * c.tiltDbPerOctave);
    }
    if (c.bellDb != 0) biquad(BiquadFilter::Type::Peaking, c.bellHz, c.bellQ, c.bellDb);
    if (c.highpassHz > 0) biquad(BiquadFilter::Type::Highpass, c.highpassHz, 0.707, 0);
    if (c.lowpassHz > 0) biquad(BiquadFilter::Type::Lowpass, c.lowpassHz, 0.707, 0);

    // Lead, other impacts and the noise bed, all relative to the drop's peak.
    const size_t lead = static_cast<size_t>(c.leadMs * 1e-3 * rate);
    std::vector<float> out(lead + n, 0.0f);
    std::copy(mix.begin(), mix.end(), out.begin() + static_cast<std::ptrdiff_t>(lead));
    const float dropPeak = peakOf(mix);
    if (!(dropPeak > 0)) return out;
    const size_t onset = lead + onsetOf(mix);
    for (int k = 0; k < c.others && k < kChainMaxOthers; ++k) {
        const ChainOther& o = c.other[k];
        const std::vector<float> s = otherImpact(o, rate, c.noiseSeed + 101 * static_cast<uint64_t>(k + 1));
        const double at = static_cast<double>(onset) + o.delayMs * 1e-3 * rate;
        const float g = dropPeak * static_cast<float>(std::pow(10.0, o.peakDb / 20));
        for (size_t i = 0; i < s.size(); ++i) {
            const double j = at + static_cast<double>(i);
            if (j >= 0 && j < static_cast<double>(out.size())) out[static_cast<size_t>(j)] += g * s[i];
        }
    }
    if (c.noise != HeardChain::kNoNoise) {
        const std::vector<float> bed = noiseBed(c.noise, out.size(), c.noiseSeed + 7);
        const float g = dropPeak * static_cast<float>(std::pow(10.0, c.noiseDb / 20));
        for (size_t i = 0; i < out.size(); ++i) out[i] += g * bed[i];
    }

    // Output: level, limiting, word length.
    const float p = peakOf(out);
    const double drive = std::pow(10.0, c.driveDb / 20);
    double target = std::pow(10.0, c.peakDbfs / 20);
    if (c.limit == HeardChain::kMasterLimiter) target = std::pow(10.0, -1.0 / 20) * drive;
    else if (c.limit == HeardChain::kSoftLimit) target = 0.8 * drive;
    else if (c.limit == HeardChain::kHardClip) target = drive;
    const float scale = static_cast<float>(target / p);
    for (float& s : out) s *= scale;
    if (c.limit == HeardChain::kMasterLimiter) {
        Limiter lim(rate, 1);
        lim.setThreshold(-1.0f);
        lim.process(out.data(), out.size());
    } else if (c.limit == HeardChain::kSoftLimit) {
        for (float& s : out) s = softLimit(s);
    } else if (c.limit == HeardChain::kHardClip) {
        for (float& s : out) s = std::clamp(s, -1.0f, 1.0f);
    }
    if (c.sixteenBit) {
        for (float& s : out) s = std::round(std::clamp(s, -1.0f, 1.0f) * 32767.0f) / 32767.0f;
    }
    return out;
}

} // namespace broaudio::reference
