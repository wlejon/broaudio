#pragma once

#include "broaudio/types.h"
#include <bromath/vec.h>
#include <algorithm>
#include <atomic>
#include <cmath>

namespace broaudio {

// Per-source spatial parameters. Voices and clips each own one of these.
// All fields are atomic for lock-free main -> audio thread access.
struct SpatialSource {
    std::atomic<bool> spatialEnabled{false};
    std::atomic<float> posX{0.0f}, posY{0.0f}, posZ{0.0f};
    // World-space velocity (units/sec) — feeds the Doppler model. Zero (the
    // default) means no source-motion Doppler.
    std::atomic<float> velX{0.0f}, velY{0.0f}, velZ{0.0f};
    std::atomic<float> refDistance{1.0f};    // distance at which gain = 1.0
    std::atomic<float> maxDistance{100.0f};
    std::atomic<float> rolloff{1.0f};
    std::atomic<int> distanceModel{static_cast<int>(DistanceModel::Inverse)};
    std::atomic<float> occlusion{0.0f};

    // Last Doppler pitch ratio the mixer applied to this source (1.0 until
    // the source has been mixed spatialized with a non-zero doppler factor).
    // Audio-thread writer, any-thread reader; diagnostic/introspection only.
    std::atomic<float> lastDopplerRatio{1.0f};

    bromath::Vec3 position() const {
        return {posX.load(std::memory_order_relaxed),
                posY.load(std::memory_order_relaxed),
                posZ.load(std::memory_order_relaxed)};
    }
    bromath::Vec3 velocity() const {
        return {velX.load(std::memory_order_relaxed),
                velY.load(std::memory_order_relaxed),
                velZ.load(std::memory_order_relaxed)};
    }
};

// Listener position and orientation in 3D space.
// Used by the spatial mixer to compute per-source panning and attenuation.
// All fields are atomic for lock-free main→audio thread access.
struct Listener {
    std::atomic<float> posX{0.0f}, posY{0.0f}, posZ{0.0f};
    std::atomic<float> fwdX{0.0f}, fwdY{0.0f}, fwdZ{-1.0f};
    std::atomic<float> upX{0.0f},  upY{1.0f},  upZ{0.0f};
    // World-space velocity (units/sec) — listener half of the Doppler model.
    std::atomic<float> velX{0.0f}, velY{0.0f}, velZ{0.0f};

    bromath::Vec3 velocity() const {
        return {velX.load(std::memory_order_relaxed),
                velY.load(std::memory_order_relaxed),
                velZ.load(std::memory_order_relaxed)};
    }

    bromath::Vec3 position() const {
        return {posX.load(std::memory_order_relaxed),
                posY.load(std::memory_order_relaxed),
                posZ.load(std::memory_order_relaxed)};
    }
    bromath::Vec3 forward() const {
        return {fwdX.load(std::memory_order_relaxed),
                fwdY.load(std::memory_order_relaxed),
                fwdZ.load(std::memory_order_relaxed)};
    }
    bromath::Vec3 up() const {
        return {upX.load(std::memory_order_relaxed),
                upY.load(std::memory_order_relaxed),
                upZ.load(std::memory_order_relaxed)};
    }
};

// Result of spatial computation: gain, pan, and directional cues.
struct SpatialResult {
    float gain = 1.0f;          // distance attenuation (0-1)
    float pan = 0.0f;           // stereo pan (-1 left, +1 right)
    float frontBack = 1.0f;     // +1 directly in front, -1 directly behind
    float elevation = 0.0f;     // +1 directly above, -1 directly below
};

// Per-ear spatial filter parameters computed from SpatialResult.
struct HeadParams {
    float coeffL = 0.0f;   // one-pole LP coefficient for left ear
    float coeffR = 0.0f;   // one-pole LP coefficient for right ear
    float gainL  = 1.0f;   // ILD gain for left ear
    float gainR  = 1.0f;   // ILD gain for right ear
};

// Head-shadow filter: independent one-pole lowpass per ear.
// Audio-thread only state — lives alongside each SpatialSource.
struct SpatialFilter {
    float zL = 0.0f;  // left ear filter state
    float zR = 0.0f;  // right ear filter state

    // Process a stereo sample pair in-place with per-ear coefficients and ILD gains.
    void process(float& L, float& R, const HeadParams& hp) {
        // ILD (interaural level difference)
        L *= hp.gainL;
        R *= hp.gainR;
        // ITF (interaural transfer function) — one-pole lowpass per ear
        float aL = 1.0f - hp.coeffL;
        float aR = 1.0f - hp.coeffR;
        zL = zL * hp.coeffL + L * aL;
        zR = zR * hp.coeffR + R * aR;
        L = zL;
        R = zR;
    }
};

// Compute gain, pan, front/back, and elevation from a spatial source relative to a listener.
inline SpatialResult computeSpatial(const Listener& listener, const SpatialSource& src)
{
    SpatialResult result;

    bromath::Vec3 lPos = listener.position();
    bromath::Vec3 sPos = src.position();
    bromath::Vec3 dir = sPos - lPos;
    float dist = bromath::vlen(dir);

    // Distance attenuation
    float refDist = src.refDistance.load(std::memory_order_relaxed);
    float maxDist = src.maxDistance.load(std::memory_order_relaxed);
    float rolloff = src.rolloff.load(std::memory_order_relaxed);
    auto model = static_cast<DistanceModel>(src.distanceModel.load(std::memory_order_relaxed));

    float d = std::max(dist, refDist);
    d = std::min(d, maxDist);

    switch (model) {
        case DistanceModel::Linear:
            if (maxDist > refDist)
                result.gain = 1.0f - rolloff * (d - refDist) / (maxDist - refDist);
            break;
        case DistanceModel::Inverse:
            result.gain = refDist / (refDist + rolloff * (d - refDist));
            break;
        case DistanceModel::Exponential:
            if (refDist > 0.0f)
                result.gain = std::pow(d / refDist, -rolloff);
            break;
    }
    result.gain = std::max(0.0f, std::min(1.0f, result.gain));

    if (dist > 0.0001f) {
        bromath::Vec3 fwd = listener.forward();
        bromath::Vec3 up = listener.up();
        bromath::Vec3 right = bromath::vcross(fwd, up);
        float rightLen = bromath::vlen(right);
        bromath::Vec3 normDir = {dir.x / dist, dir.y / dist, dir.z / dist};

        if (rightLen > 0.0001f) {
            right.x /= rightLen; right.y /= rightLen; right.z /= rightLen;
            result.pan = std::clamp(bromath::vdot(normDir, right), -1.0f, 1.0f);
        }

        // Front/back: dot with forward vector (relative to gaze direction)
        float fwdLen = bromath::vlen(fwd);
        if (fwdLen > 0.0001f) {
            result.frontBack = std::clamp(bromath::vdot(normDir, bromath::Vec3{fwd.x / fwdLen, fwd.y / fwdLen, fwd.z / fwdLen}), -1.0f, 1.0f);
        }

        // Elevation: dot with listener's up vector (relative to gaze, not world Y).
        // Looking down at something below = it's in front, not "below" your ears.
        float upLen = bromath::vlen(up);
        if (upLen > 0.0001f) {
            result.elevation = std::clamp(bromath::vdot(normDir, bromath::Vec3{up.x / upLen, up.y / upLen, up.z / upLen}), -1.0f, 1.0f);
        }
    }

    return result;
}

// Doppler pitch ratio for a spatial source relative to the listener, using
// the standard moving-source/moving-listener model with d̂ pointing from the
// source to the listener:
//
//   ratio = (c − v_l·d̂) / (c − v_s·d̂),   c = 343 units/sec
//
// so mutual approach raises pitch (>1) and recession lowers it (<1). `factor`
// scales both projected velocities before the quotient (0 disables — returns
// exactly 1; 1 is physical). Projections are clamped to ±0.9c so the quotient
// stays finite, and the result is clamped to [0.5, 2.0] (±1 octave) — beyond
// that real games want a whoosh, not aliasing or subsonic mush. Units are
// whatever the app uses for positions; velocities just have to match.
// `speedOfSound` is in those units per second (the engine passes its
// setSpatialSpeedOfSound / setSpatialMetresPerUnit quotient; 343 by default).
inline float computeDopplerRatio(const Listener& listener, const SpatialSource& src,
                                 float factor, float speedOfSound = 343.0f)
{
    if (factor <= 0.0f) return 1.0f;
    const float kSpeedOfSound = speedOfSound > 0.0f ? speedOfSound : 343.0f;

    bromath::Vec3 d = listener.position() - src.position();
    float dist = bromath::vlen(d);
    if (dist < 1e-4f) return 1.0f;  // co-located — direction undefined
    bromath::Vec3 dn{d.x / dist, d.y / dist, d.z / dist};

    float vl = bromath::vdot(listener.velocity(), dn) * factor;
    float vs = bromath::vdot(src.velocity(), dn) * factor;
    const float kMaxV = 0.9f * kSpeedOfSound;
    vl = std::clamp(vl, -kMaxV, kMaxV);
    vs = std::clamp(vs, -kMaxV, kMaxV);

    float ratio = (kSpeedOfSound - vl) / (kSpeedOfSound - vs);
    return std::clamp(ratio, 0.5f, 2.0f);
}

// Configurable head shadow model parameters.
// All fields are atomic for lock-free main→audio thread access.
// Set from main thread, read from audio thread during spatial processing.
struct HeadModel {
    // ILD: far-ear gain reduction at 90 degrees (0 = silent, 1 = no reduction)
    std::atomic<float> ildStrength{0.85f};      // far ear gain = 1 - |pan| * ildStrength

    // Behind attenuation: both-ear gain reduction when source is directly behind
    std::atomic<float> behindAttenuation{0.45f}; // gain = 1 - behindAttenuation when directly behind

    // Near ear cutoff range (Hz): modulated by front/back
    std::atomic<float> nearCutoffFront{18000.0f};  // cutoff when source is directly in front
    std::atomic<float> nearCutoffBehind{2000.0f};   // cutoff when source is directly behind

    // Far ear shadow: how much the far-ear cutoff drops relative to near ear at 90 degrees
    std::atomic<float> farCutoffRatio{0.95f};     // far cutoff = near * (1 - |pan| * ratio)

    // Elevation influence on cutoff (Hz shift)
    std::atomic<float> elevationNear{5000.0f};    // near ear cutoff += elevation * this
    std::atomic<float> elevationFar{2000.0f};     // far ear cutoff += elevation * this

    // Cutoff clamps (Hz)
    std::atomic<float> minCutoff{200.0f};
    std::atomic<float> maxCutoff{20000.0f};

    // Master enable — when false, no head filtering is applied (but distance/pan still work)
    std::atomic<bool> enabled{true};
};

// Compute one-pole coefficient from cutoff frequency.
inline float onePoleCoeff(float cutoffHz, int sampleRate) {
    float w = 6.2831853f * cutoffHz / static_cast<float>(sampleRate);
    return std::exp(-w);
}

// What stands between: a lowpass and a loss, the same at both ears.
inline void applyOcclusion(HeadParams& hp, float occlusion, int sampleRate) {
    if (occlusion <= 0.0f) return;
    const float occ = std::clamp(occlusion, 0.0f, 1.0f);
    // The cutoff sweeps down to 400 Hz at full occlusion.
    const float occCoeff = onePoleCoeff(20000.0f * (1.0f - occ) + 400.0f * occ, sampleRate);
    hp.coeffL = std::max(hp.coeffL, occCoeff);
    hp.coeffR = std::max(hp.coeffR, occCoeff);
    // Transmission loss, up to ~9 dB.
    const float occGain = 1.0f - occ * 0.65f;
    hp.gainL *= occGain;
    hp.gainR *= occGain;
}

// Compute per-ear head shadow parameters from a spatial result and head model config.
inline HeadParams computeHeadParams(const SpatialResult& sr, const HeadModel& hm, int sampleRate, float occlusion = 0.0f) {
    HeadParams hp;

    if (hm.enabled.load(std::memory_order_relaxed)) {
        float absPan = std::abs(sr.pan);
        float ildStr = hm.ildStrength.load(std::memory_order_relaxed);
        float behindAtt = hm.behindAttenuation.load(std::memory_order_relaxed);
        float nearFront = hm.nearCutoffFront.load(std::memory_order_relaxed);
        float nearBehind = hm.nearCutoffBehind.load(std::memory_order_relaxed);
        float farRatio = hm.farCutoffRatio.load(std::memory_order_relaxed);
        float elevNear = hm.elevationNear.load(std::memory_order_relaxed);
        float elevFar = hm.elevationFar.load(std::memory_order_relaxed);
        float minCut = hm.minCutoff.load(std::memory_order_relaxed);
        float maxCut = hm.maxCutoff.load(std::memory_order_relaxed);

        // ── ILD: interaural level difference ──
        float shadow = 1.0f - absPan * ildStr;
        if (sr.pan > 0.0f) {
            hp.gainL = shadow;
            hp.gainR = 1.0f;
        } else {
            hp.gainL = 1.0f;
            hp.gainR = shadow;
        }

        // Behind penalty
        if (sr.frontBack < 0.0f) {
            float behindGain = 1.0f + sr.frontBack * behindAtt;
            hp.gainL *= behindGain;
            hp.gainR *= behindGain;
        }

        // ── ITF: head shadow lowpass ──
        float nearRange = (nearFront - nearBehind) * 0.5f;
        float nearMid = (nearFront + nearBehind) * 0.5f;
        float nearCutoff = nearMid + sr.frontBack * nearRange;
        float farCutoff = nearCutoff * (1.0f - absPan * farRatio);

        nearCutoff += sr.elevation * elevNear;
        farCutoff  += sr.elevation * elevFar;

        nearCutoff = std::max(minCut, std::min(maxCut, nearCutoff));
        farCutoff  = std::max(minCut, std::min(maxCut, farCutoff));

        float nearCoeff = onePoleCoeff(nearCutoff, sampleRate);
        float farCoeff  = onePoleCoeff(farCutoff, sampleRate);

        if (sr.pan > 0.0f) {
            hp.coeffL = farCoeff;
            hp.coeffR = nearCoeff;
        } else {
            hp.coeffL = nearCoeff;
            hp.coeffR = farCoeff;
        }
    } else {
        // No head: the plain equal-power pan, against the centre the engine
        // has already placed the source in.
        const float angle = (std::clamp(sr.pan, -1.0f, 1.0f) + 1.0f) * 0.78539816f;
        hp.gainL = 1.41421356f * std::cos(angle);
        hp.gainR = 1.41421356f * std::sin(angle);
    }

    applyOcclusion(hp, occlusion, sampleRate);
    return hp;
}

// Parametric binaural HRTF parameters: a spherical head (Woodworth's ITD and
// the shadow of Brown and Duda's structural model, 1998), the notch of the
// pinna that moves with elevation, and the concha's front/back presence.
//
// The shadow is a shelf per ear, 1 at low frequency and `alpha` at high, its
// pole at 2 c / a (1.25 kHz): a head does not shade what is much longer than
// it, so a low sound is placed by its times alone and a high one also by its
// level (+6 dB at the ear it faces, -20 dB at the darkest). It takes the
// place of computeHeadParams, whose loss is the same at every frequency.
struct HrtfParams {
    bool enabled = false;
    // Sphere shelves: y = b0 x + b1 x1 - a1 y1.
    float sB0L = 1.0f, sB1L = 0.0f, sB0R = 1.0f, sB1R = 0.0f, sA1 = 0.0f;
    float itdLeftSamples = 0.0f;
    float itdRightSamples = 0.0f;
    // Pinna elevation notch biquad (DF-II transposed)
    float pB0 = 1.0f, pB1 = 0.0f, pB2 = 0.0f, pA1 = 0.0f, pA2 = 0.0f;
    // Concha front/back presence biquad (DF-II transposed)
    float cB0 = 1.0f, cB1 = 0.0f, cB2 = 0.0f, cA1 = 0.0f, cA2 = 0.0f;
};

namespace detail {
inline void designPeakingBiquad(float freqHz, float gainDb, float Q, int sampleRate,
                                float& b0, float& b1, float& b2, float& a1, float& a2) {
    const float sr = static_cast<float>(std::max(sampleRate, 8000));
    const float fc = std::clamp(freqHz, 80.0f, sr * 0.46f);
    const float q = std::max(Q, 0.25f);
    const float A = std::pow(10.0f, gainDb / 40.0f);
    const float w0 = 6.28318530718f * fc / sr;
    const float cosw = std::cos(w0);
    const float alpha = std::sin(w0) / (2.0f * q);
    const float invA0 = 1.0f / (1.0f + alpha / A);
    b0 = (1.0f + alpha * A) * invA0;
    b1 = (-2.0f * cosw) * invA0;
    b2 = (1.0f - alpha * A) * invA0;
    a1 = (-2.0f * cosw) * invA0;
    a2 = (1.0f - alpha / A) * invA0;
}
} // namespace detail

// `shadow` false leaves the head out and keeps the times and the pinna.
inline HrtfParams computeHrtfParams(const SpatialResult& sr, int sampleRate, bool shadow = true) {
    HrtfParams out;
    out.enabled = true;
    const float fs = static_cast<float>(std::max(sampleRate, 8000));

    // Woodworth spherical-head ITD (a = 8.75 cm, c = 343 m/s)
    const float pan = std::clamp(sr.pan, -1.0f, 1.0f);
    const float theta = std::asin(pan);
    const float itd = std::clamp(
        (0.0875f / 343.0f) * (std::fabs(theta) + std::fabs(pan)) * fs,
        0.0f, 96.0f);
    if (pan > 0.0f) {
        out.itdLeftSamples = itd;
        out.itdRightSamples = 0.0f;
    } else {
        out.itdLeftSamples = 0.0f;
        out.itdRightSamples = itd;
    }

    if (shadow) {
        // The angle from each ear's own axis, darkest at 150 degrees: past
        // that, what comes round the head on all sides meets and adds.
        const float k = 2.0f * fs, beta = 2.0f * 343.0f / 0.0875f, inv = 1.0f / (k + beta);
        const auto alpha = [](float cosine) {
            return 1.05f + 0.95f * std::cos(std::acos(cosine) * (180.0f / 150.0f));
        };
        const float aL = alpha(-pan), aR = alpha(pan);
        out.sB0L = (beta + aL * k) * inv;
        out.sB1L = (beta - aL * k) * inv;
        out.sB0R = (beta + aR * k) * inv;
        out.sB1R = (beta - aR * k) * inv;
        out.sA1 = (beta - k) * inv;
    }

    // Anthropometric pinna elevation notch: ~6.2 kHz below -> ~8.4 kHz horizon -> ~12 kHz overhead
    const float fNotch = std::clamp(
        6200.0f + 2200.0f * (sr.elevation + 1.0f) + (sr.elevation > 0.0f ? 1400.0f * sr.elevation : 0.0f),
        4000.0f, fs * 0.45f);
    detail::designPeakingBiquad(fNotch, -7.5f, 3.2f, sampleRate,
                                out.pB0, out.pB1, out.pB2, out.pA1, out.pA2);

    // Concha front/back presence at 4.2 kHz: +2.5 dB in front, and -7 dB
    // behind, where the ear's own flap is in the way.
    const float fb = std::clamp(sr.frontBack, -1.0f, 1.0f);
    detail::designPeakingBiquad(4200.0f, fb > 0.0f ? 2.5f * fb : 7.0f * fb, fb > 0.0f ? 1.4f : 0.7f, sampleRate,
                                out.cB0, out.cB1, out.cB2, out.cA1, out.cA2);

    return out;
}

} // namespace broaudio
