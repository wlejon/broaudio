#include "broaudio/spatial/spatial_chain.h"
#include "broaudio/synth/oscillator.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace broaudio {

bool chainSource(const VoiceChainParams& p, float* ch0, int n, bool compiled)
{
    const int from = std::clamp(p.sourceFrom, 0, n);
    const int to = std::clamp(p.sourceTo, from, n);
    if (from > 0) std::memset(ch0, 0, sizeof(float) * static_cast<size_t>(from));
    if (to < n) std::memset(ch0 + to, 0, sizeof(float) * static_cast<size_t>(n - to));
    if (!p.source || to == from) return true;
    return p.source->renderAt(ch0 + from, to - from, p.sourceBlockStart, compiled);
}

void chainAir(VoiceChainState& s, const float* poleTarget, const float* mixTarget,
              float* const* ch, int nch, int n)
{
    if (!s.airPrimed) {
        // First block: start settled at the target (a one-shot starts with
        // its distance's colour rather than sweeping into it).
        std::memcpy(s.airPole, poleTarget, sizeof(s.airPole));
        std::memcpy(s.airMix, mixTarget, sizeof(s.airMix));
        std::memset(s.airZ, 0, sizeof(s.airZ));
        std::memset(s.airX, 0, sizeof(s.airX));
        s.airPrimed = true;
    }
    float dp[kAirSections], dm[kAirSections];
    const float inv = n > 0 ? 1.0f / static_cast<float>(n) : 0.0f;
    for (int k = 0; k < kAirSections; ++k) {
        dp[k] = (poleTarget[k] - s.airPole[k]) * inv;
        dm[k] = (mixTarget[k] - s.airMix[k]) * inv;
    }

    for (int c = 0; c < nch; ++c) {
        float* x = ch[c];
        float z[kAirSections], xp[kAirSections], p[kAirSections], m[kAirSections];
        std::memcpy(z, s.airZ[c], sizeof(z));
        std::memcpy(xp, s.airX[c], sizeof(xp));
        std::memcpy(p, s.airPole, sizeof(p));
        std::memcpy(m, s.airMix, sizeof(m));
        for (int i = 0; i < n; ++i) {
            float v = x[i];
            for (int k = 0; k < kAirSections; ++k) {
                p[k] += dp[k];
                m[k] += dm[k];
                // Bilinear one-pole lowpass (zero at Nyquist), blended.
                z[k] = 0.5f * (1.0f - p[k]) * (v + xp[k]) + p[k] * z[k];
                xp[k] = v;
                v += m[k] * (z[k] - v);
            }
            x[i] = v;
        }
        std::memcpy(s.airZ[c], z, sizeof(z));
        std::memcpy(s.airX[c], xp, sizeof(xp));
    }
    std::memcpy(s.airPole, poleTarget, sizeof(s.airPole));
    std::memcpy(s.airMix, mixTarget, sizeof(s.airMix));
}

float chainDelay(VoiceChainState& s, PropagationDelayBuffer& buf, float target,
                 float maxDelay, float smooth, float* const* ch, int nch, int n)
{
    const int mask = buf.mask;
    const float lo = 2.0f;   // the 4-point interpolator reads one frame ahead
    const float hi = std::max(lo, std::min(maxDelay, static_cast<float>(buf.capacity - 4)));
    target = std::clamp(target, lo, hi);

    if (s.delayBufSeen != &buf) {
        s.delayBufSeen = &buf;
        s.writePos = 0;
        s.delayPrimed = false;
    }
    if (!s.delayPrimed) {
        // Snap: a one-shot's onset lands exactly at distance / c.
        s.delayS1 = s.delayS2 = s.delayOut = target;
        s.delayPrimed = true;
    }

    const int nc = std::min(nch, buf.channels);
    float* line[2] = {buf.channel(0), buf.channel(nc > 1 ? 1 : 0)};
    float s1 = s.delayS1, s2 = s.delayS2, d = s.delayOut;
    int w = s.writePos;
    for (int i = 0; i < n; ++i) {
        // Two cascaded one-poles: the delay (hence the read cursor's speed,
        // hence the Doppler pitch) moves continuously as the target steps at
        // the caller's frame rate. The per-sample change is clamped to
        // [-1, 0.5], i.e. a pitch ratio in [0.5, 2] like computeDopplerRatio.
        s1 += smooth * (target - s1);
        s2 += smooth * (s1 - s2);
        d += std::clamp(s2 - d, -1.0f, 0.5f);
        d = std::clamp(d, lo, hi);

        const float rp = static_cast<float>(w) - d;
        const float fl = std::floor(rp);
        const float t = rp - fl;
        const int i0 = static_cast<int>(fl);
        for (int c = 0; c < nc; ++c) {
            float* L = line[c];
            L[w] = ch[c][i];
            const float xm1 = L[(i0 - 1) & mask];
            const float x0 = L[i0 & mask];
            const float x1 = L[(i0 + 1) & mask];
            const float x2 = L[(i0 + 2) & mask];
            // 4-point, 3rd-order Hermite.
            const float c1 = 0.5f * (x1 - xm1);
            const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
            const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
            ch[c][i] = ((c3 * t + c2) * t + c1) * t + x0;
        }
        w = (w + 1) & mask;
    }
    s.delayS1 = s1;
    s.delayS2 = s2;
    s.delayOut = d;
    s.writePos = w;
    return d;
}

void chainGainPan(VoiceChainState& s, float distanceGain, float pan,
                  const float* const* ch, int nch, float* L, float* R, int n)
{
    s.distanceGain.follow(distanceGain);
    s.pan.follow(pan);
    for (int i = 0; i < n; ++i) {
        const float g = s.gain.next() * s.distanceGain.next();
        const float p = s.pan.next();
        if (!s.panValid || p != s.panCached) {
            panGains(p, s.panL, s.panR);
            s.panCached = p;
            s.panValid = true;
        }
        if (nch == 2) {
            // Pan acts as balance: panL/panR crossfade the stereo image.
            const float sl = ch[0][i] * g, sr = ch[1][i] * g;
            L[i] = sl * s.panL + sr * (1.0f - s.panR);
            R[i] = sr * s.panR + sl * (1.0f - s.panL);
        } else {
            const float v = ch[0][i] * g;
            L[i] = v * s.panL;
            R[i] = v * s.panR;
        }
    }
}

void chainHead(VoiceChainState& s, const HeadParams& hp, float* L, float* R, int n)
{
    for (int i = 0; i < n; ++i) s.head.process(L[i], R[i], hp);
}

void chainHrtf(const HrtfParams& hp, HrtfState& st, float* L, float* R, int n)
{
    if (!hp.enabled || n <= 0) return;
    if (!st.primed) {
        st.itdCurL = hp.itdLeftSamples;
        st.itdCurR = hp.itdRightSamples;
        std::memset(st.itdLineL, 0, sizeof(st.itdLineL));
        std::memset(st.itdLineR, 0, sizeof(st.itdLineR));
        st.pZ1L = st.pZ2L = st.pZ1R = st.pZ2R = 0.0f;
        st.cZ1L = st.cZ2L = st.cZ1R = st.cZ2R = 0.0f;
        st.sX1L = st.sY1L = st.sX1R = st.sY1R = 0.0f;
        st.itdWrite = 0;
        st.primed = true;
    }
    const float tgtL = std::clamp(hp.itdLeftSamples, 0.0f, 96.0f);
    const float tgtR = std::clamp(hp.itdRightSamples, 0.0f, 96.0f);
    float dL = st.itdCurL;
    float dR = st.itdCurR;
    int w = st.itdWrite;
    float pZ1L = st.pZ1L, pZ2L = st.pZ2L, pZ1R = st.pZ1R, pZ2R = st.pZ2R;
    float cZ1L = st.cZ1L, cZ2L = st.cZ2L, cZ1R = st.cZ1R, cZ2R = st.cZ2R;
    float sX1L = st.sX1L, sY1L = st.sY1L, sX1R = st.sX1R, sY1R = st.sY1R;
    constexpr float kSlew = 0.01f;
    constexpr int kMask = HrtfState::kItdMask;

    for (int i = 0; i < n; ++i) {
        dL += kSlew * (tgtL - dL);
        dR += kSlew * (tgtR - dR);

        st.itdLineL[w] = L[i];
        st.itdLineR[w] = R[i];

        const float rpL = static_cast<float>(w) - dL;
        const float flL = std::floor(rpL);
        const int i0L = static_cast<int>(flL);
        const float fL = rpL - flL;
        float xL = st.itdLineL[i0L & kMask];
        xL += fL * (st.itdLineL[(i0L + 1) & kMask] - xL);

        const float rpR = static_cast<float>(w) - dR;
        const float flR = std::floor(rpR);
        const int i0R = static_cast<int>(flR);
        const float fR = rpR - flR;
        float xR = st.itdLineR[i0R & kMask];
        xR += fR * (st.itdLineR[(i0R + 1) & kMask] - xR);

        // The head's shadow
        const float sL = hp.sB0L * xL + hp.sB1L * sX1L - hp.sA1 * sY1L;
        sX1L = xL;
        xL = sY1L = sL;
        const float sR = hp.sB0R * xR + hp.sB1R * sX1R - hp.sA1 * sY1R;
        sX1R = xR;
        xR = sY1R = sR;

        // Pinna elevation notch (DF-II transposed)
        const float yPL = hp.pB0 * xL + pZ1L;
        pZ1L = hp.pB1 * xL - hp.pA1 * yPL + pZ2L;
        pZ2L = hp.pB2 * xL - hp.pA2 * yPL;

        const float yPR = hp.pB0 * xR + pZ1R;
        pZ1R = hp.pB1 * xR - hp.pA1 * yPR + pZ2R;
        pZ2R = hp.pB2 * xR - hp.pA2 * yPR;

        // Concha front/back presence peak (DF-II transposed)
        const float yCL = hp.cB0 * yPL + cZ1L;
        cZ1L = hp.cB1 * yPL - hp.cA1 * yCL + cZ2L;
        cZ2L = hp.cB2 * yPL - hp.cA2 * yCL;

        const float yCR = hp.cB0 * yPR + cZ1R;
        cZ1R = hp.cB1 * yPR - hp.cA1 * yCR + cZ2R;
        cZ2R = hp.cB2 * yPR - hp.cA2 * yCR;

        L[i] = yCL;
        R[i] = yCR;
        w = (w + 1) & kMask;
    }

    st.itdCurL = dL;
    st.itdCurR = dR;
    st.itdWrite = w;
    st.sX1L = sX1L; st.sY1L = sY1L; st.sX1R = sX1R; st.sY1R = sY1R;
    st.pZ1L = pZ1L; st.pZ2L = pZ2L; st.pZ1R = pZ1R; st.pZ2R = pZ2R;
    st.cZ1L = cZ1L; st.cZ2L = cZ2L; st.cZ1R = cZ1R; st.cZ2R = cZ2R;
}

void chainTaps(VoiceChainState& s, const float* L, const float* R,
               float* bus, float* send, int n)
{
    for (int i = 0; i < n; ++i) {
        bus[2 * i] += L[i];
        bus[2 * i + 1] += R[i];
    }
    if (send) {
        for (int i = 0; i < n; ++i) {
            const float a = s.send.next();
            send[2 * i] += L[i] * a;
            send[2 * i + 1] += R[i] * a;
        }
    }
}

void chainReflections(const VoiceChainParams& p, VoiceChainState& s, int n)
{
    if (!p.delayBuf || !p.bus || n <= 0) return;
    const PropagationDelayBuffer& buf = *p.delayBuf;
    if (buf.capacity < 16) return;
    const float* L0 = buf.data.data();
    const int mask = buf.mask;
    const float maxD = std::max(2.0f, static_cast<float>(buf.capacity - 4));
    const float pg = s.gain.value;
    const int count = std::min(p.reflectionCount, kMaxEarlyReflections);
    const int baseW = s.writePos - n;
    const float invN = 1.0f / static_cast<float>(n);
    const float sr = p.sampleRate > 8000.0f ? p.sampleRate : 48000.0f;
    // Woodworth spherical-head maximum half-ITD (~0.33 ms per ear -> ~0.66 ms interaural).
    const float maxHalfItd = 0.00033f * sr;

    auto readHermite = [&](float rp) noexcept -> float {
        const float fl = std::floor(rp);
        const float t = rp - fl;
        const int i0 = static_cast<int>(fl);
        const float xm1 = L0[(i0 - 1) & mask];
        const float x0 = L0[i0 & mask];
        const float x1 = L0[(i0 + 1) & mask];
        const float x2 = L0[(i0 + 2) & mask];
        const float c1 = 0.5f * (x1 - xm1);
        const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
        const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
        return ((c3 * t + c2) * t + c1) * t + x0;
    };

    for (int t = 0; t < kMaxEarlyReflections; ++t) {
        const bool active = t < count;
        const float targetGL = active ? (p.reflections[t].gainL * pg) : 0.0f;
        const float targetGR = active ? (p.reflections[t].gainR * pg) : 0.0f;
        const float prevGL = s.reflectionGainL[t];
        const float prevGR = s.reflectionGainR[t];
        if (!active && std::fabs(prevGL) < 1e-6f && std::fabs(prevGR) < 1e-6f) {
            s.reflectionPrimed[t] = false;
            continue;
        }
        const float targetD = active ? std::clamp(p.reflections[t].delayFrames, 2.0f, maxD)
                                     : std::clamp(s.reflectionDelay[t], 2.0f, maxD);
        if (!s.reflectionPrimed[t] || (std::fabs(prevGL) < 1e-5f && std::fabs(prevGR) < 1e-5f)) {
            s.reflectionDelay[t] = targetD;
            s.reflectionPrimed[t] = true;
        }

        // Derive lateral incidence sin(az) in [-1, 1] from the tap's stereo power balance
        // (+1 = right wall -> right ear arrives earlier, left ear shadowed; 0 = median plane).
        const float eL = targetGL * targetGL, eR = targetGR * targetGR;
        const float lat = (eL + eR > 1e-12f) ? std::clamp((eR - eL) / (eL + eR), -1.0f, 1.0f) : 0.0f;
        const float absLat = std::fabs(lat);
        const float az = std::asin(absLat);
        // Woodworth factor (az + sin(az)) / (pi/2 + 1) normalized to [0, 1].
        const float woodworth = (az + absLat) * 0.3889845f;
        const float signedHalfItd = (lat >= 0.0f ? 1.0f : -1.0f) * maxHalfItd * woodworth;

        const float baseLp = active ? std::clamp(p.reflections[t].lpCoeff, 0.0f, 0.995f) : 0.5f;
        // Contralateral ear receives subtle head-shadow additional HF roll-off.
        const float lpL = lat > 0.0f ? std::clamp(baseLp + 0.28f * lat * (0.96f - baseLp), 0.0f, 0.995f) : baseLp;
        const float lpR = lat < 0.0f ? std::clamp(baseLp - 0.28f * lat * (0.96f - baseLp), 0.0f, 0.995f) : baseLp;
        const float oneMinusLpL = 1.0f - lpL;
        const float oneMinusLpR = 1.0f - lpR;

        const float stepGL = (targetGL - prevGL) * invN;
        const float stepGR = (targetGR - prevGR) * invN;
        float gL = prevGL;
        float gR = prevGR;
        float d = s.reflectionDelay[t];
        float zL = s.reflectionZ[t];
        float zR = s.reflectionZR[t];

        for (int i = 0; i < n; ++i) {
            gL += stepGL;
            gR += stepGR;
            const float dd = std::clamp((targetD - d) * 0.002f, -0.25f, 0.25f);
            d = std::clamp(d + dd, 2.0f, maxD);

            const float dEarL = std::clamp(d + signedHalfItd, 2.0f, maxD);
            const float dEarR = std::clamp(d - signedHalfItd, 2.0f, maxD);
            const float wNow = static_cast<float>(baseW + i);
            const float xL = readHermite(wNow - dEarL);
            const float xR = (std::fabs(dEarL - dEarR) > 1e-4f) ? readHermite(wNow - dEarR) : xL;

            zL = oneMinusLpL * xL + lpL * zL;
            zR = oneMinusLpR * xR + lpR * zR;
            p.bus[2 * i]     += zL * gL;
            p.bus[2 * i + 1] += zR * gR;
        }
        s.reflectionZ[t] = zL;
        s.reflectionZR[t] = zR;
        s.reflectionDelay[t] = d;
        s.reflectionGainL[t] = targetGL;
        s.reflectionGainR[t] = targetGR;
        if (!active) s.reflectionPrimed[t] = false;
    }
}

void runVoiceChain(const VoiceChainParams& p, VoiceChainState& s,
                   float* const* ch, float* L, float* R, int n)
{
    if (n <= 0) return;
    const int nch = p.channels == 2 ? 2 : 1;
    if (p.stages & kStageSource)
        chainSource(p, ch[0], n, false);
    if (p.stages & kStageAir)
        chainAir(s, p.airPole, p.airMix, ch, nch, n);
    if ((p.stages & kStageDelay) && p.delayBuf)
        chainDelay(s, *p.delayBuf, p.delayTarget, p.delayMax, p.delaySmooth, ch, nch, n);
    chainGainPan(s, p.distanceGain, p.pan, ch, nch, L, R, n);
    if (p.stages & kStageHead)
        chainHead(s, p.head, L, R, n);
    if (p.hrtf.enabled)
        chainHrtf(p.hrtf, s.hrtf, L, R, n);
    chainTaps(s, L, R, p.bus, (p.stages & kStageSend) ? p.send : nullptr, n);
    if (p.delayBuf && (p.reflectionCount > 0 || s.reflectionPrimed[0] || s.reflectionPrimed[1] ||
                       s.reflectionPrimed[2] || s.reflectionPrimed[3]))
        chainReflections(p, s, n);
}

} // namespace broaudio
