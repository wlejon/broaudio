#pragma once

// The table-driven nodes' per-sample arithmetic (synth_dsp.h's helpers in
// scope): partials, a harmonic series whose every level follows a table, and
// bank, a band filter bank whose every band's gain does. The glue
// (synth_voice.cpp) writes each level word and its per-sample slope k at
// every sub-block; here a level is read, then moved by its slope.

namespace broaudio::synthdsp {

// sum over h of (a_h sin(2 pi h phase) + b_h cos(2 pi h phase)), every
// harmonic at or past half the sample rate silent: harmonic h is
// level_h sin(2 pi h phase + phi_h) with a_h = level_h cos(phi_h) and b_h =
// level_h sin(phi_h) (the glue's columns: a_1..a_H, then b_1..b_H). sin(h x)
// and cos(h x) by the recurrence s(h+1) = 2 cos(x) s(h) - s(h-1), from one
// sine and one cosine (its error grows as h / sin(x): under 1e-3 at 64
// harmonics of 50 Hz).
template <class O, class Cx>
typename O::F partialsStep(const NodePlan& nd, Cx& cx, typename O::F freq)
{
    using F = typename O::F;
    const int s = nd.sBase, H = nd.count;
    F inc = O::min(O::max(freq * cx.k(LayerPlan::kInvFs), O::c(0.0f)), O::c(0.5f));
    F ph = cx.f(s);
    F s1 = sin01<O>(ph);
    F c1 = sin01<O>(ph + 0.25f);
    F c2 = c1 + c1;
    F sPrev = O::c(0.0f), sCur = s1;
    F cPrev = O::c(1.0f), cCur = c1;
    F acc = O::c(0.0f);
    for (int h = 1; h <= H; ++h) {
        F a = cx.f(s + h);
        F b = cx.f(s + H + h);
        cx.f(s + h) = a + cx.k(nd.kBase + h - 1);
        cx.f(s + H + h) = b + cx.k(nd.kBase + H + h - 1);
        F term = O::sel(O::lt(inc * static_cast<float>(h), O::c(0.5f)), a * sCur + b * cCur, O::c(0.0f));
        acc = acc + term;
        F sNext = c2 * sCur - sPrev;
        sPrev = sCur;
        sCur = sNext;
        F cNext = c2 * cCur - cPrev;
        cPrev = cCur;
        cCur = cNext;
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

// sum over b of level_b band_b(x): each band three of the bandpasses in
// cascade (the same coefficients, from the glue), so its skirts fall 18 dB
// an octave and many bands' skirts do not add to a floor under a steep
// spectrum (a band's half an octave off is about 21 dB down).
template <class O, class Cx>
typename O::F bankStep(const NodePlan& nd, Cx& cx, typename O::F x)
{
    using F = typename O::F;
    const int s = nd.sBase, B = nd.count;
    F acc = O::c(0.0f);
    for (int b = 0; b < B; ++b) {
        const int kc = nd.kBase + 4 * b;
        F kk = cx.k(kc), a1 = cx.k(kc + 1), a2 = cx.k(kc + 2), a3 = cx.k(kc + 3);
        F y = svfBandpass<O>(cx, s + 6 * b, x, kk, a1, a2, a3);
        if (nd.variant == 1) {
            // Flat: the first stage over its own level (its |y| followed at
            // the band's width; never more than twice |y| / |y| while the
            // follower catches up at onset), so the later stages trim what
            // the division spreads; scaled so a steady band is unit rms.
            F e = cx.f(s + 7 * B + b);
            e = e + cx.k(nd.kBase + 5 * B + b) * (O::abs(y) - e);
            cx.f(s + 7 * B + b) = e;
            y = y * (O::c(1.5184f) / O::max(O::max(e, O::abs(y) * O::c(0.5f)), O::c(1e-20f)));
        }
        y = svfBandpass<O>(cx, s + 6 * b + 2, y, kk, a1, a2, a3);
        y = svfBandpass<O>(cx, s + 6 * b + 4, y, kk, a1, a2, a3);
        F a = cx.f(s + 6 * B + b);
        cx.f(s + 6 * B + b) = a + cx.k(nd.kBase + 4 * B + b);
        acc = acc + a * y;
    }
    return acc;
}

} // namespace broaudio::synthdsp
