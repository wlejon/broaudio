#pragma once

// The voice node (synth_dsp.h includes this after its helpers): a glottal
// source through a vocal tract, a throat's sound from first principles.
//
// Source. The glottal flow over one period is KLGLOTT88's: in the open phase
// (the first `open` of the period, t = phase / open) the flow is t^2 (1 - t),
// then the folds close and it is 0 until the next period. Its derivative,
// t (2 - 3 t), is what radiates from the lips (the flow differentiated): a
// smooth rise, a sharp fall to -1 at closure, and a step back to 0 there.
// That step, which makes the voice's bright harmonics, is rounded by the
// six-point BLEP and the corners at opening and closure by its integral
// (BLAMP), so nothing folds back. A pressed throat (small `open`)
// closes fast and is bright; a lax one (large `open`) is soft and dark.
// Each period draws its own length (jitter) and amplitude (shimmer), and
// `sub` alternates the amplitude and length of every other period: a
// subharmonic an octave down, the creak of a growl or a roar. Breath is noise
// lowpassed at 2 kHz, loudest while the folds are open (gated by the flow):
// at 1 about as loud as a modal voice.
//
// Tract. Four formants in cascade, each a resonant peak of Q = freq /
// bandwidth: unity gain away from it, Q (an all-pole resonance's height) at
// it, x + (1 - 1/Q) * bandpass. A tube has formants all the way up, whose
// rises cancel each other's fall, so the tract adds no tilt of its own and
// the voice keeps the source's -6 dB per octave into the air band (four
// lowpasses alone, Klatt's cascade without its higher-pole correction, fall
// 48 dB per octave past the fourth). `tract` scales every formant: 1 an
// adult man's, under 1 a larger throat, over 1 a smaller.
//
// Slots: freq, open, breath, sub, f1, f2, f3, f4, gain. kBase: jitter,
// shimmer, tract, b1..b4. Words: phase, rng (int), 1 - amplitude, length
// deviation, parity, 2 per formant, the return phase's lowpass, the breath's
// lowpass. Prep
// (formants not wired): 4 coefficients per formant.

namespace broaudio::synthdsp {

constexpr int kVoiceFormants = 4;
// The output's scale: a neutral vowel at 110 Hz peaks near +-0.5 (a pressed
// one higher, a lax one lower).
constexpr float kVoiceLevel = 0.4f;

template <class O, class Cx>
void voiceFormantCoefs(const NodePlan& nd, Cx& cx, int f, typename O::F freq, typename O::F* out)
{
    using F = typename O::F;
    F bw = O::min(O::max(cx.k(nd.kBase + 3 + f), O::c(10.0f)), O::c(1e5f));
    F hz = freq * cx.k(nd.kBase + 2);
    filterCoefs<O>(hz, hz / bw, cx.k(LayerPlan::kInvFs), out);
}

template <class O, class Cx>
void voicePrep(const NodePlan& nd, int j, Cx& cx)
{
    using F = typename O::F;
    for (int f = 0; f < kVoiceFormants; ++f) {
        const SlotPlan& s = nd.slots[4 + f];
        if (s.wired()) continue;
        F v[4];
        voiceFormantCoefs<O>(nd, cx, f, cx.k(s.k), v);
        for (int q = 0; q < 4; ++q) cx.pre(j, 4 * f + q) = v[q];
    }
}

template <class O, class Cx>
typename O::F voiceStep(const NodePlan& nd, int j, Cx& cx, const typename O::F* sig)
{
    using F = typename O::F;
    using I = typename O::I;
    const int s = nd.sBase;
    const F invFs = cx.k(LayerPlan::kInvFs);

    // Three draws a frame, whether or not a period starts: the stream
    // depends only on the frame count.
    I r1 = cx.i(s + 1) * O::ic(1664525) + O::ic(1013904223);
    I r2 = r1 * O::ic(1664525) + O::ic(1013904223);
    I r3 = r2 * O::ic(1664525) + O::ic(1013904223);
    cx.i(s + 1) = r3;
    F u1 = O::itof(O::ashr8(r1)) * kNoiseScale;
    F u2 = O::itof(O::ashr8(r2)) * kNoiseScale;
    F w = O::itof(O::ashr8(r3)) * kNoiseScale;

    F p = cx.f(s);
    F amp = 1.0f - cx.f(s + 2);
    F dev = cx.f(s + 3);
    F parity = cx.f(s + 4);
    // At most a sixth of a cycle a sample: the edges' six-sample windows
    // stay within a period.
    F inc = O::min(O::max(slot<O>(nd.slots[0], cx, sig) * (1.0f + dev) * invFs, O::c(1e-6f)), O::c(0.16f));
    F idt = 1.0f / inc;
    F oq = O::min(O::max(slot<O>(nd.slots[1], cx, sig), O::c(0.2f)), O::c(0.95f));
    F ioq = 1.0f / oq;
    F t = p * ioq;
    auto opened = O::lt(p, oq);
    F g = O::sel(opened, t * (2.0f - t * 3.0f), O::c(0.0f));
    // Band-limited: the closure's step of +1 ((step / 2) * BLEP at the phase
    // since closure), and the corners where the slope (per cycle) jumps from
    // 0 to 2 / open at opening and from -4 / open to 0 at closure (the
    // change per sample times BLAMP).
    F closed = frac<O>(p - oq + 1.0f);
    F corner = inc * ioq;
    g = g + 0.5f * blep<O>(closed, inc, idt, 1.0f - inc) +
        corner * (2.0f * blamp<O>(p, idt) + 4.0f * blamp<O>(closed, idt));
    // The return phase: folds close over a moment, not at once (the LF
    // model's Ta), a first-order lowpass on the pulses at 700 Hz *
    // (0.6 / open)^2: a pressed throat closes fast and bright, a lax one slow
    // and dark.
    F ro = 0.6f / oq;
    F wc = O::max(O::min(ro * ro * (4398.22972f * invFs), O::c(10.0f)), O::c(0.0f));
    F tilted = cx.f(s + 13) + wc / (1.0f + wc) * (g * amp - cx.f(s + 13));
    cx.f(s + 13) = tilted;
    // Breath: turbulence at the folds, darker than white (a first-order
    // lowpass at 2 kHz), loudest while they are open.
    F wb = O::max(O::min(12566.3706f * invFs, O::c(10.0f)), O::c(0.0f));
    F hiss = cx.f(s + 14) + wb / (1.0f + wb) * (w - cx.f(s + 14));
    cx.f(s + 14) = hiss;
    F flow = O::sel(opened, t * t * (1.0f - t) * 6.75f, O::c(0.0f));
    F breath = slot<O>(nd.slots[2], cx, sig);
    F x = tilted + hiss * breath * (0.15f + flow * 0.35f);

    // The next period: its length, amplitude and parity.
    F np = p + inc;
    auto same = O::lt(np, O::c(1.0f));
    F sub = O::min(O::max(slot<O>(nd.slots[3], cx, sig), O::c(0.0f)), O::c(1.0f));
    F nparity = 1.0f - parity;
    F ndev = cx.k(nd.kBase) * u1 + sub * (nparity * 0.06f - 0.03f);
    F namp = (1.0f - cx.k(nd.kBase + 1) * (u2 * 0.5f + 0.5f)) * (1.0f - sub * nparity);
    cx.f(s) = np - O::floor(np);
    cx.f(s + 2) = O::sel(same, cx.f(s + 2), 1.0f - namp);
    cx.f(s + 3) = O::sel(same, dev, ndev);
    cx.f(s + 4) = O::sel(same, parity, nparity);

    // The tract: the formants' peaks in cascade (an SVF each: kk = 1/Q, and
    // kk * v1 its bandpass, unity at the peak).
    for (int f = 0; f < kVoiceFormants; ++f) {
        const SlotPlan& fs = nd.slots[4 + f];
        F kk, a1, a2, a3;
        if (fs.wired()) {
            F v[4];
            voiceFormantCoefs<O>(nd, cx, f, sig[fs.node], v);
            kk = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3];
        } else {
            kk = cx.pre(j, 4 * f); a1 = cx.pre(j, 4 * f + 1); a2 = cx.pre(j, 4 * f + 2); a3 = cx.pre(j, 4 * f + 3);
        }
        const int w0 = s + 5 + 2 * f;
        F ic1 = cx.f(w0), ic2 = cx.f(w0 + 1);
        F v3 = x - ic2;
        F v1 = a1 * ic1 + a2 * v3;
        F v2 = ic2 + a2 * ic1 + a3 * v3;
        cx.f(w0) = v1 + v1 - ic1;
        cx.f(w0 + 1) = v2 + v2 - ic2;
        x = x + (1.0f - kk) * v1;
    }
    return x * kVoiceLevel;
}

} // namespace broaudio::synthdsp
