// The output stage's hearing parts (output_stage.h): the compensation curve,
// its level-dependent share, and the test tone a hearing test plays.

#include "output_impl.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio {

using out::dbToLin;

EqCurve hearingCurve(const OutputConfig::Hearing& h)
{
    constexpr int N = OutputConfig::kHearingBands;
    const float* hz = OutputConfig::kHearingHz;
    const float strength = std::clamp(h.strength, 0.0f, 1.0f);
    EqCurve ears;
    ears.on = h.on;
    for (int i = 0; i < N; ++i) {
        // Each bell spans the mean of the gaps to its neighbours, in octaves
        // (an octave apart: Q 1.41; the half-octave 3 and 6 kHz: narrower).
        const float lo = i > 0 ? std::log2(hz[i] / hz[i - 1]) : std::log2(hz[i + 1] / hz[i]);
        const float hi = i + 1 < N ? std::log2(hz[i + 1] / hz[i]) : lo;
        const float bw = std::pow(2.0f, 0.5f * (lo + hi));
        EqBand b;
        b.type = EqBandType::Bell;
        b.freq = hz[i];
        b.q = std::sqrt(bw) / (bw - 1.0f);
        b.channel = EqChannel::Left;
        b.gainDb = strength * std::clamp(h.left[i], -12.0f, 24.0f);
        ears.add(b);
        b.channel = EqChannel::Right;
        b.gainDb = strength * std::clamp(h.right[i], -12.0f, 24.0f);
        ears.add(b);
    }
    return ears;
}

void OutputStage::Impl::processHearing(float* x, int n, const OutputConfig::Hearing& h)
{
    hearBlockMix = 1.0f;
    if (hearing.idle()) { hearMix = 1.0f; return; }
    const float compress = h.on ? std::clamp(h.compress, 0.0f, 1.0f) : 0.0f;
    if (compress <= 0.0f && hearMix >= 1.0f) {
        hearing.process(x, n);
        return;
    }
    // The lifted copy, blended in by the moment's level: all of it below
    // -50 dBFS, less as the level climbs, (1 - compress) of it at -10 dBFS.
    // The bells are minimum phase and an octave wide, so a blend reads as a
    // smaller lift rather than as a comb.
    float* wet = hearBuf.data();
    std::copy(x, x + 2 * n, wet);
    hearing.process(wet, n);
    const float fs = static_cast<float>(sr);
    const float att = std::exp(-1.0f / (0.005f * fs)), rel = std::exp(-1.0f / (0.150f * fs));
    float lowest = 1.0f;
    for (int i = 0; i < n; ++i) {
        const float l = x[2 * i], r = x[2 * i + 1];
        const float p = std::max(l * l, r * r);
        hearMs = p > hearMs ? att * hearMs + (1.0f - att) * p : rel * hearMs + (1.0f - rel) * p;
        const float lvl = 10.0f * std::log10(hearMs + 1e-14f);
        const float t = std::clamp((lvl + 50.0f) / 40.0f, 0.0f, 1.0f);
        const float target = 1.0f - compress * t;
        hearMix += glide * (target - hearMix);
        x[2 * i] = l + hearMix * (wet[2 * i] - l);
        x[2 * i + 1] = r + hearMix * (wet[2 * i + 1] - r);
        lowest = std::min(lowest, hearMix);
    }
    if (compress <= 0.0f && hearMix > 0.99999f) hearMix = 1.0f;
    hearBlockMix = lowest;
}

void OutputStage::setTestTone(const TestTone& t)
{
    Impl& m = *impl_;
    float corrL = 0.0f, corrR = 0.0f;
    const float f = std::clamp(t.freq, 20.0f, 0.45f * static_cast<float>(m.sr));
    {
        std::lock_guard<std::mutex> lock(m.mu);
        response(m.cfg.correction, m.sr, &f, 1, &corrL, &corrR);
    }
    const float base = std::clamp(t.levelDb, -120.0f, 0.0f);
    const float aL = t.ear <= 0 ? std::min(1.0f, dbToLin(base + corrL)) : 0.0f;
    const float aR = t.ear >= 0 ? std::min(1.0f, dbToLin(base + corrR)) : 0.0f;
    m.toneHz.store(f, std::memory_order_relaxed);
    m.toneAmpL.store(aL, std::memory_order_relaxed);
    m.toneAmpR.store(aR, std::memory_order_relaxed);
    m.tonePulsed.store(t.pulsed, std::memory_order_relaxed);
    m.toneOn.store(t.on, std::memory_order_release);
}

void OutputStage::Impl::processTestTone(float* x, int n)
{
    const bool on = toneOn.load(std::memory_order_acquire);
    if (!on && toneEnv == 0.0f && programGain == 1.0f) return;
    const float fs = static_cast<float>(sr);
    const float hz = toneHz.load(std::memory_order_relaxed);
    const float aL = toneAmpL.load(std::memory_order_relaxed), aR = toneAmpR.load(std::memory_order_relaxed);
    const bool pulsed = tonePulsed.load(std::memory_order_relaxed);
    const int period = std::max(2, static_cast<int>(0.4f * fs));
    const float ramp = 1.0f / (0.015f * fs);   // 15 ms in and out, so it never clicks
    const double inc = 2.0 * std::numbers::pi * static_cast<double>(hz) / static_cast<double>(sr);
    const float progTarget = on ? 0.0f : 1.0f;
    for (int i = 0; i < n; ++i) {
        programGain += glide * (progTarget - programGain);
        const bool gate = on && (!pulsed || toneClock < period / 2);
        toneEnv = gate ? std::min(1.0f, toneEnv + ramp) : std::max(0.0f, toneEnv - ramp);
        float s = 0.0f;
        if (toneEnv > 0.0f) {
            const float e = 0.5f - 0.5f * std::cos(std::numbers::pi_v<float> * toneEnv);
            s = e * static_cast<float>(std::sin(tonePhase));
            tonePhase += inc;
            if (tonePhase > 2.0 * std::numbers::pi) tonePhase -= 2.0 * std::numbers::pi;
        }
        x[2 * i] = x[2 * i] * programGain + s * aL;
        x[2 * i + 1] = x[2 * i + 1] * programGain + s * aR;
        toneClock = on ? (toneClock + 1) % period : 0;
    }
    if (!on && programGain > 0.99999f) programGain = 1.0f;
    if (!on && toneEnv == 0.0f) tonePhase = 0.0;
}

} // namespace broaudio
