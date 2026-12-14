#pragma once

// The table-driven nodes' per-sample arithmetic (synth_dsp.h's helpers in
// scope): partials, a harmonic series whose every level follows a table, and
// bank, a band filter bank whose every band's gain does. The glue
// (synth_voice.cpp) writes each level word and its per-sample slope k at
// every sub-block; here a level is read, then moved by its slope.

namespace broaudio::synthdsp {

// sum over h of level_h sin(2 pi h phase), every harmonic at or past half
// the sample rate silent. sin(h x) by the recurrence s(h+1) = 2 cos(x) s(h)
// - s(h-1), from one sine and one cosine (its error grows as h / sin(x):
// under 1e-3 at 64 harmonics of 50 Hz).
template <class O, class Cx>
typename O::F partialsStep(const NodePlan& nd, Cx& cx, typename O::F freq)
{
    using F = typename O::F;
    const int s = nd.sBase;
    F inc = O::min(O::max(freq * cx.k(LayerPlan::kInvFs), O::c(0.0f)), O::c(0.5f));
    F ph = cx.f(s);
    F s1 = sin01<O>(ph);
    F c2 = sin01<O>(ph + 0.25f);
    c2 = c2 + c2;
    F prev = O::c(0.0f);
    F cur = s1;
    F acc = O::c(0.0f);
    for (int h = 1; h <= nd.count; ++h) {
        F a = cx.f(s + h);
        cx.f(s + h) = a + cx.k(nd.kBase + h - 1);
        F term = O::sel(O::lt(inc * static_cast<float>(h), O::c(0.5f)), a * cur, O::c(0.0f));
        acc = acc + term;
        F next = c2 * cur - prev;
        prev = cur;
        cur = next;
    }
    cx.f(s) = frac<O>(ph + inc);
    return acc;
}

// One state-variable bandpass step (the filter node's, unity at its centre)
// on the two state words at w.
template <class O, class Cx>
typename O::F svfBandpass(Cx& cx, int w, typename O::F x, typename O::F kk, typename O::F a1, typename O::F a2,
                          typename O::F a3)
{
    using F = typename O::F;
    F ic1 = cx.f(w), ic2 = cx.f(w + 1);
    F v3 = x - ic2;
    F v1 = a1 * ic1 + a2 * v3;
    F v2 = ic2 + a2 * ic1 + a3 * v3;
    cx.f(w) = v1 + v1 - ic1;
    cx.f(w + 1) = v2 + v2 - ic2;
    return kk * v1;
}

// sum over b of level_b band_b(x): each band two of the bandpasses in
// cascade (the same coefficients, from the glue), so its skirts fall 12 dB
// an octave and many bands' skirts do not add to a floor under a steep
// spectrum.
template <class O, class Cx>
typename O::F bankStep(const NodePlan& nd, Cx& cx, typename O::F x)
{
    using F = typename O::F;
    const int s = nd.sBase, B = nd.count;
    F acc = O::c(0.0f);
    for (int b = 0; b < B; ++b) {
        const int kc = nd.kBase + 4 * b;
        F kk = cx.k(kc), a1 = cx.k(kc + 1), a2 = cx.k(kc + 2), a3 = cx.k(kc + 3);
        F y = svfBandpass<O>(cx, s + 4 * b, x, kk, a1, a2, a3);
        y = svfBandpass<O>(cx, s + 4 * b + 2, y, kk, a1, a2, a3);
        F a = cx.f(s + 4 * B + b);
        cx.f(s + 4 * B + b) = a + cx.k(nd.kBase + 4 * B + b);
        acc = acc + a * y;
    }
    return acc;
}

} // namespace broaudio::synthdsp
