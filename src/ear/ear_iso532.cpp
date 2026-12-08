// ISO 532-1:2017 loudness (Zwicker), stationary and time-varying, ported
// from the standard's Annex A.4 program. The tables and the order of the
// arithmetic are the program's; constants the program writes as float
// literals (0.1f, .0635f, the critical-band tables) stay float here, since
// they decide, among other things, how many of the 240 Bark bins each slope
// segment fills. Validated against the Annex A.4 program and the Annex B
// results (tests/test_ear_loudness.cpp).

#include "ear_iso532.h"

#include <algorithm>
#include <cmath>

namespace broaudio::ear::iso532 {

namespace {

constexpr int kStages = 3;
constexpr double kRefIntensity = 4e-10;  // (20 uPa)^2
constexpr double kTiny = 1e-12;

// Third-octave filters at 48 kHz: three biquads per band, each
// reference - difference (b0 b1 b2 a0 a1 a2); only a1 and a2 differ.
constexpr double kFilterRef[kStages][6] = {
    {1, 2, 1, 1, -2, 1},
    {1, 0, -1, 1, -2, 1},
    {1, -2, 1, 1, -2, 1},
};
// {a1, a2} differences per band and stage.
constexpr double kFilterDiff[kThirdOctaveBands][kStages][2] = {
    {{-6.70260e-004, 6.59453e-004}, {-3.75071e-004, 3.61926e-004}, {-3.06523e-004, 2.97634e-004}},
    {{-8.47258e-004, 8.30131e-004}, {-4.76448e-004, 4.55616e-004}, {-3.88773e-004, 3.74685e-004}},
    {{-1.07210e-003, 1.04496e-003}, {-6.06567e-004, 5.73553e-004}, {-4.94004e-004, 4.71677e-004}},
    {{-1.35836e-003, 1.31535e-003}, {-7.74327e-004, 7.22007e-004}, {-6.29154e-004, 5.93771e-004}},
    {{-1.72380e-003, 1.65564e-003}, {-9.91780e-004, 9.08866e-004}, {-8.03529e-004, 7.47455e-004}},
    {{-2.19188e-003, 2.08388e-003}, {-1.27545e-003, 1.14406e-003}, {-1.02976e-003, 9.40900e-004}},
    {{-2.79386e-003, 2.62274e-003}, {-1.64828e-003, 1.44006e-003}, {-1.32520e-003, 1.18438e-003}},
    {{-3.57182e-003, 3.30071e-003}, {-2.14252e-003, 1.81258e-003}, {-1.71397e-003, 1.49082e-003}},
    {{-4.58305e-003, 4.15355e-003}, {-2.80413e-003, 2.28135e-003}, {-2.23006e-003, 1.87646e-003}},
    {{-5.90655e-003, 5.22622e-003}, {-3.69947e-003, 2.87118e-003}, {-2.92205e-003, 2.36178e-003}},
    {{-7.65243e-003, 6.57493e-003}, {-4.92540e-003, 3.61318e-003}, {-3.86007e-003, 2.97240e-003}},
    {{-1.00023e-002, 8.29610e-003}, {-6.63788e-003, 4.55999e-003}, {-5.15982e-003, 3.75306e-003}},
    {{-1.31230e-002, 1.04220e-002}, {-9.02274e-003, 5.73132e-003}, {-6.94543e-003, 4.71734e-003}},
    {{-1.73693e-002, 1.30947e-002}, {-1.24176e-002, 7.20526e-003}, {-9.46002e-003, 5.93145e-003}},
    {{-2.31934e-002, 1.64308e-002}, {-1.73009e-002, 9.04761e-003}, {-1.30358e-002, 7.44926e-003}},
    {{-3.13292e-002, 2.06370e-002}, {-2.44342e-002, 1.13731e-002}, {-1.82108e-002, 9.36778e-003}},
    {{-4.28261e-002, 2.59325e-002}, {-3.49619e-002, 1.43046e-002}, {-2.57855e-002, 1.17912e-002}},
    {{-5.91733e-002, 3.25054e-002}, {-5.06072e-002, 1.79513e-002}, {-3.69401e-002, 1.48094e-002}},
    {{-8.26348e-002, 4.05894e-002}, {-7.40348e-002, 2.24476e-002}, {-5.34977e-002, 1.85371e-002}},
    {{-1.17018e-001, 5.08116e-002}, {-1.09516e-001, 2.81387e-002}, {-7.85097e-002, 2.32872e-002}},
    {{-1.67714e-001, 6.37872e-002}, {-1.63378e-001, 3.53729e-002}, {-1.16419e-001, 2.93723e-002}},
    {{-2.42528e-001, 7.98576e-002}, {-2.45161e-001, 4.43370e-002}, {-1.73972e-001, 3.70015e-002}},
    {{-3.53142e-001, 9.96330e-002}, {-3.69163e-001, 5.53535e-002}, {-2.61399e-001, 4.65428e-002}},
    {{-5.16316e-001, 1.24177e-001}, {-5.55473e-001, 6.89403e-002}, {-3.93998e-001, 5.86715e-002}},
    {{-7.56635e-001, 1.55023e-001}, {-8.34281e-001, 8.58123e-002}, {-5.94547e-001, 7.43960e-002}},
    {{-1.10165e+000, 1.91713e-001}, {-1.23939e+000, 1.05243e-001}, {-8.91666e-001, 9.40354e-002}},
    {{-1.58477e+000, 2.39049e-001}, {-1.80505e+000, 1.28794e-001}, {-1.32500e+000, 1.21333e-001}},
    {{-2.50630e+000, 1.42308e-001}, {-2.19464e+000, 2.76470e-001}, {-1.90231e+000, 1.47304e-001}},
};
// Input gain of each band's first stage (the other two are 1).
constexpr double kFilterGain[kThirdOctaveBands] = {
    4.30764e-011, 8.59340e-011, 1.71424e-010, 3.41944e-010, 6.82035e-010, 1.36026e-009, 2.71261e-009,
    5.40870e-009, 1.07826e-008, 2.14910e-008, 4.28228e-008, 8.54316e-008, 1.70009e-007, 3.38215e-007,
    6.71990e-007, 1.33531e-006, 2.65172e-006, 5.25477e-006, 1.03780e-005, 2.04870e-005, 4.05198e-005,
    7.97914e-005, 1.56511e-004, 3.04954e-004, 5.99157e-004, 1.16544e-003, 2.27488e-003, 3.91006e-003,
};

// Level ranges (RAP) and the low-frequency level reductions within them
// (DLL) for the equal-loudness correction of the 11 bands up to 315 Hz.
constexpr int kRapRanges = 8;
constexpr int kLowBands = 11;
constexpr float kRap[kRapRanges] = {45.f, 55.f, 65.f, 71.f, 80.f, 90.f, 100.f, 120.f};
constexpr float kDll[kRapRanges][kLowBands] = {
    {-32.f, -24.f, -16.f, -10.f, -5.f, 0.f, -7.f, -3.f, 0.f, -2.f, 0.f},
    {-29.f, -22.f, -15.f, -10.f, -4.f, 0.f, -7.f, -2.f, 0.f, -2.f, 0.f},
    {-27.f, -19.f, -14.f, -9.f, -4.f, 0.f, -6.f, -2.f, 0.f, -2.f, 0.f},
    {-25.f, -17.f, -12.f, -9.f, -3.f, 0.f, -5.f, -2.f, 0.f, -2.f, 0.f},
    {-23.f, -16.f, -11.f, -7.f, -3.f, 0.f, -4.f, -1.f, 0.f, -1.f, 0.f},
    {-20.f, -14.f, -10.f, -6.f, -3.f, 0.f, -4.f, -1.f, 0.f, -1.f, 0.f},
    {-18.f, -12.f, -9.f, -6.f, -2.f, 0.f, -3.f, -1.f, 0.f, -1.f, 0.f},
    {-15.f, -10.f, -8.f, -4.f, -2.f, 0.f, -3.f, -1.f, 0.f, -1.f, 0.f},
};
// Critical-band level at threshold in quiet (LTQ), the ear's transmission
// (A0), free minus diffuse field (DDF), third-octave to critical-band
// bandwidth (DCB), per core band.
constexpr float kLtq[20] = {30.f, 18.f, 12.f, 8.f, 7.f, 6.f, 5.f, 4.f, 3.f, 3.f,
                            3.f,  3.f,  3.f,  3.f, 3.f, 3.f, 3.f, 3.f, 3.f, 3.f};
constexpr float kA0[20] = {0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f, 0.0f, 0.0f, 0.0f,
                           -0.5f, -1.6f, -3.2f, -5.4f, -5.6f, -4.0f, -1.5f, 2.0f, 5.0f, 12.0f};
constexpr float kDdf[20] = {0.0f, 0.0f, 0.5f,  0.9f,  1.2f,  1.6f,  2.3f, 2.8f, 3.0f, 2.0f,
                            0.0f, -1.4f, -2.0f, -1.9f, -1.0f, 0.5f, 3.0f, 4.0f, 4.3f, 4.0f};
constexpr float kDcb[20] = {-.25f, -0.6f, -0.8f, -0.8f, -0.5f, 0.0f, 0.5f, 1.1f, 1.5f, 1.7f,
                            1.8f,  1.8f,  1.7f,  1.6f,  1.4f,  1.2f, 0.8f, 0.5f, 0.0f, -0.5f};
// Upper limits of the approximated critical bands, Bark (ZUP).
constexpr float kZup[kCoreBands] = {0.9f,  1.8f,  2.8f,  3.5f,  4.4f,  5.4f,  6.6f,
                                    7.9f,  9.2f,  10.6f, 12.3f, 13.8f, 15.2f, 16.7f,
                                    18.1f, 19.3f, 20.6f, 21.8f, 22.7f, 23.6f, 24.0f};
// Specific-loudness ranges (RNS) and the upper slopes' steepness within
// them per critical band (USL).
constexpr int kRnsRanges = 18;
constexpr int kCbRanges = 8;
constexpr float kRns[kRnsRanges] = {21.5f, 18.0f, 15.1f, 11.5f, 9.0f, 6.1f, 4.4f,  3.1f,  2.13f,
                                    1.36f, 0.82f, 0.42f, 0.30f, 0.22f, 0.15f, 0.10f, 0.035f, 0.0f};
constexpr float kUsl[kRnsRanges][kCbRanges] = {
    {13.00f, 8.20f, 6.30f, 5.50f, 5.50f, 5.50f, 5.50f, 5.50f},
    {9.00f, 7.50f, 6.00f, 5.10f, 4.50f, 4.50f, 4.50f, 4.50f},
    {7.80f, 6.70f, 5.60f, 4.90f, 4.40f, 3.90f, 3.90f, 3.90f},
    {6.20f, 5.40f, 4.60f, 4.00f, 3.50f, 3.20f, 3.20f, 3.20f},
    {4.50f, 3.80f, 3.60f, 3.20f, 2.90f, 2.70f, 2.70f, 2.70f},
    {3.70f, 3.00f, 2.80f, 2.35f, 2.20f, 2.20f, 2.20f, 2.20f},
    {2.90f, 2.30f, 2.10f, 1.90f, 1.80f, 1.70f, 1.70f, 1.70f},
    {2.40f, 1.70f, 1.50f, 1.35f, 1.30f, 1.30f, 1.30f, 1.30f},
    {1.95f, 1.45f, 1.30f, 1.15f, 1.10f, 1.10f, 1.10f, 1.10f},
    {1.50f, 1.20f, 0.94f, 0.86f, 0.82f, 0.82f, 0.82f, 0.82f},
    {0.72f, 0.67f, 0.64f, 0.63f, 0.62f, 0.62f, 0.62f, 0.62f},
    {0.59f, 0.53f, 0.51f, 0.50f, 0.42f, 0.42f, 0.42f, 0.42f},
    {0.40f, 0.33f, 0.26f, 0.24f, 0.22f, 0.22f, 0.22f, 0.22f},
    {0.27f, 0.21f, 0.20f, 0.18f, 0.17f, 0.17f, 0.17f, 0.17f},
    {0.16f, 0.15f, 0.14f, 0.12f, 0.11f, 0.11f, 0.11f, 0.11f},
    {0.12f, 0.11f, 0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f},
    {0.09f, 0.08f, 0.07f, 0.06f, 0.06f, 0.06f, 0.06f, 0.05f},
    {0.06f, 0.05f, 0.03f, 0.02f, 0.02f, 0.02f, 0.02f, 0.02f},
};

// Nonlinear temporal decay (block NL) time constants, and the inner
// iterations (virtual upsampling) of NL and the temporal weighting.
constexpr double kTShort = 0.005;
constexpr double kTLong = 0.015;
constexpr double kTVar = 0.075;
constexpr int kNlIter = 24;
constexpr int kLpIter = 24;

double centerFrequency(int band) { return std::pow(10.0, (static_cast<double>(band) - 16) / 10.) * 1000; }

// Band `band`'s three biquads over `x` into `y` (direct form II).
void filterBand(const std::vector<double>& x, std::vector<double>& y, int band) {
    y.assign(x.size(), 0.0);
    const double* in = x.data();
    for (int s = 0; s < kStages; ++s) {
        const double b0 = kFilterRef[s][0], b1 = kFilterRef[s][1], b2 = kFilterRef[s][2];
        const double a1 = kFilterRef[s][4] - kFilterDiff[band][s][0];
        const double a2 = kFilterRef[s][5] - kFilterDiff[band][s][1];
        const double gain = s == 0 ? kFilterGain[band] : 1.0;
        double w1 = 0, w2 = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double w0 = in[i] * gain - a1 * w1 - a2 * w2;
            y[i] = b0 * w0 + b1 * w1 + b2 * w2;
            w2 = w1;
            w1 = w0;
        }
        in = y.data();
    }
}

double level(double meanSquare) { return 10 * std::log10((meanSquare + kTiny) / kRefIntensity); }

// --- Core loudness -------------------------------------------------------

using Core = std::array<double, kCoreBands>;

Core coreLoudness(const Levels& lv, SoundField field) {
    // Equal-loudness correction of the low bands, and their intensities.
    double intens[kLowBands];
    for (int i = 0; i < kLowBands; ++i) {
        int r = 0;
        while (lv[i] > kRap[r] - kDll[r][i] && r < kRapRanges - 1) ++r;
        intens[i] = std::pow(10., (lv[i] + kDll[r][i]) / 10.);
    }
    // The first three critical bands' levels from those (LCB).
    double lcb[3] = {0, 0, 0};
    for (int i = 0; i < 6; ++i) lcb[0] += intens[i];
    for (int i = 6; i < 9; ++i) lcb[1] += intens[i];
    for (int i = 9; i < kLowBands; ++i) lcb[2] += intens[i];
    for (double& v : lcb) {
        if (v > 0.) v = 10. * std::log10(v);
    }
    Core core{};
    for (int c = 0; c < kCoreBands - 1; ++c) {
        double le = c < 3 ? lcb[c] : lv[c + 8];
        le -= kA0[c];
        if (field == SoundField::Diffuse) le += kDdf[c];
        const double ltq = kLtq[c];
        if (le > ltq) {
            le -= kDcb[c];
            const double s = .25;
            const double mp1 = .0635f * std::pow(10., 0.025 * ltq);
            const double mp2 = std::pow(1. - s + s * std::pow(10., 0.1 * (le - ltq)), .25) - 1.0f;
            core[c] = std::max(0.0, mp1 * mp2);
        }
    }
    core[kCoreBands - 1] = 0.;
    // The lowest critical band's run of threshold in quiet.
    const double corr = 0.4f + 0.32f * std::pow(core[0], .2);
    if (corr < 1.) core[0] *= corr;
    return core;
}

// --- Block NL: nonlinear temporal decay of the core loudness --------------

struct NlState {
    double b[6] = {};
    double uoLast = 0, u2Last = 0;
};

NlState nlInit(double rate) {
    NlState st;
    const double dt = 1 / rate;
    const double p = (kTVar + kTLong) / (kTVar * kTShort);
    const double q = 1 / (kTShort * kTVar);
    const double l1 = -p / 2 + std::sqrt(p * p / 4 - q);
    const double l2 = -p / 2 - std::sqrt(p * p / 4 - q);
    const double den = kTVar * (l1 - l2);
    const double e1 = std::exp(l1 * dt), e2 = std::exp(l2 * dt);
    st.b[0] = (e1 - e2) / den;
    st.b[1] = ((kTVar * l2 + 1) * e1 - (kTVar * l1 + 1) * e2) / den;
    st.b[2] = ((kTVar * l1 + 1) * e1 - (kTVar * l2 + 1) * e2) / den;
    st.b[3] = (kTVar * l1 + 1) * (kTVar * l2 + 1) * (e1 - e2) / den;
    st.b[4] = std::exp(-dt / kTLong);
    st.b[5] = std::exp(-dt / kTVar);
    return st;
}

double nlStep(double ui, NlState& st) {
    double uo, u2;
    if (ui < st.uoLast) {
        if (st.uoLast > st.u2Last) {
            u2 = st.uoLast * st.b[0] - st.u2Last * st.b[1];
            uo = st.uoLast * st.b[2] - st.u2Last * st.b[3];
            if (uo < ui) uo = ui;
            if (u2 > uo) u2 = uo;
        } else {
            uo = st.uoLast * st.b[4];
            if (uo < ui) uo = ui;
            u2 = uo;
        }
    } else if (std::fabs(ui - st.uoLast) < 1e-5) {
        uo = ui;
        u2 = uo > st.u2Last ? (st.u2Last - ui) * st.b[5] + ui : ui;
    } else {
        uo = ui;
        u2 = (st.u2Last - ui) * st.b[5] + ui;
    }
    st.uoLast = uo;
    st.u2Last = u2;
    return uo;
}

// One core band's series through NL, in place, with linear interpolation
// over kNlIter inner steps per 2 kHz sample.
void nlSeries(std::vector<double>& v, const NlState& init) {
    NlState st = init;
    st.uoLast = st.u2Last = 0;
    const size_t n = v.size();
    if (n == 0) return;
    for (size_t t = 0; t + 1 < n; ++t) {
        const double delta = (v[t + 1] - v[t]) / static_cast<double>(kNlIter);
        double ui = v[t];
        v[t] = nlStep(ui, st);
        ui += delta;
        for (int i = 1; i < kNlIter; ++i) {
            nlStep(ui, st);
            ui += delta;
        }
    }
    v[n - 1] = nlStep(v[n - 1], st);
}

// --- Slopes: specific loudness and its integral -----------------------

double slopes(const Core& core, float* ns) {
    double n1 = 0., z = 0.1f, z1 = 0., total = 0;
    int iRns = 0, iNs = 0;
    for (int c = 0; c < kCoreBands; ++c) {
        const double coreL = core[c];
        double zup = kZup[c];
        zup += .0001f;
        const int iCb = std::clamp(c - 1, 0, kCbRanges - 1);
        bool next = false;
        double n2, z2, zk;
        do {
            if (n1 > coreL) {
                // Upper slope of the previous band's excitation.
                const double usl = kUsl[iRns][iCb];
                n2 = kRns[iRns];
                if (n2 < coreL) n2 = coreL;
                double dz = (n1 - n2) / usl;
                z2 = z1 + dz;
                if (z2 > zup) {
                    next = true;
                    z2 = zup;
                    dz = z2 - z1;
                    n2 = n1 - dz * usl;
                }
                total += dz * (n1 + n2) / 2.;
                for (zk = z; zk <= z2; zk = zk + 0.1f) {
                    if (ns && iNs < kBarkBins) ns[iNs] = static_cast<float>(n1 - (zk - z1) * usl);
                    ++iNs;
                }
                z = zk;
            } else {
                // The band's own (non-masked) loudness.
                if (n1 < coreL) {
                    iRns = 0;
                    while (iRns < kRnsRanges && kRns[iRns] >= coreL) ++iRns;
                    iRns = std::min(iRns, kRnsRanges - 1);
                }
                next = true;
                z2 = zup;
                n2 = coreL;
                total += n2 * (z2 - z1);
                zk = z;
                while (zk <= z2) {
                    if (ns && iNs < kBarkBins) ns[iNs] = static_cast<float>(n2);
                    ++iNs;
                    zk = zk + 0.1f;
                }
                z = zk;
            }
            while (iRns < kRnsRanges - 1 && n2 <= kRns[iRns]) ++iRns;
            z1 = z2;
            n1 = n2;
        } while (!next);
        if (total < 0.) total = 0;
    }
    return total;
}

// --- Temporal weighting of total loudness ------------------------------

// First-order low-pass over kLpIter linearly interpolated inner steps.
void lowpassInterp(const std::vector<double>& x, std::vector<double>& y, double tau, double rate) {
    const double a1 = std::exp(-1 / (rate * kLpIter * tau));
    const double b0 = 1 - a1;
    y.assign(x.size(), 0.0);
    double y1 = 0;
    for (size_t t = 0; t < x.size(); ++t) {
        double x0 = x[t];
        y1 = b0 * x0 + a1 * y1;
        y[t] = y1;
        if (t + 1 < x.size()) {
            const double xd = (x[t + 1] - x0) / static_cast<double>(kLpIter);
            for (int i = 1; i < kLpIter; ++i) {
                x0 += xd;
                y1 = b0 * x0 + a1 * y1;
            }
        }
    }
}

} // namespace

Levels stationaryLevels(const std::vector<double>& pressure, size_t skip) {
    Levels lv{};
    std::vector<double> y;
    const size_t n = pressure.size();
    for (int b = 0; b < kThirdOctaveBands; ++b) {
        double ms = 0;
        if (skip < n) {
            filterBand(pressure, y, b);
            for (size_t i = skip; i < n; ++i) ms += y[i] * y[i];
            ms /= static_cast<double>(n - skip);
        }
        lv[b] = level(ms);
    }
    return lv;
}

std::vector<Levels> timeVaryingLevels(const std::vector<double>& pressure) {
    const size_t frames = pressure.size() / kLevelDecimation;
    std::vector<Levels> out(frames);
    std::vector<double> y;
    for (int b = 0; b < kThirdOctaveBands; ++b) {
        filterBand(pressure, y, b);
        const double fc = centerFrequency(b);
        const double tau = fc <= 1000 ? 2 / (3 * fc) : 2 / (3 * 1000.);
        for (double& v : y) v = v * v;
        const double a1 = std::exp(-1 / (static_cast<double>(kRate) * tau));
        const double b0 = 1 - a1;
        for (int pass = 0; pass < 3; ++pass) {
            double y1 = 0;
            for (double& v : y) {
                v = b0 * v + a1 * y1;
                y1 = v;
            }
        }
        for (size_t f = 0; f < frames; ++f) out[f][b] = level(y[f * kLevelDecimation]);
    }
    return out;
}

void loudnessFromLevels(const std::vector<Levels>& levels, SoundField field, bool timeVarying,
                        std::vector<double>& total, std::vector<float>* specific, int specificStride) {
    const size_t frames = levels.size();
    total.assign(frames, 0.0);
    if (specific) specific->clear();
    if (frames == 0) return;

    // Core loudness per band, as series (NL runs along time per band).
    std::vector<std::vector<double>> core(kCoreBands, std::vector<double>(frames));
    for (size_t t = 0; t < frames; ++t) {
        const Core c = coreLoudness(levels[t], field);
        for (int b = 0; b < kCoreBands; ++b) core[b][t] = c[b];
    }
    if (timeVarying) {
        const NlState init = nlInit(static_cast<double>(kLevelRate) * kNlIter);
        for (auto& series : core) nlSeries(series, init);
    }

    const int stride = std::max(1, specificStride);
    if (specific) specific->assign((frames + stride - 1) / stride * kBarkBins, 0.0f);
    float scratch[kBarkBins];
    for (size_t t = 0; t < frames; ++t) {
        Core c;
        for (int b = 0; b < kCoreBands; ++b) c[b] = core[b][t];
        float* row = scratch;
        if (specific && t % stride == 0) row = specific->data() + t / stride * kBarkBins;
        std::fill(row, row + kBarkBins, 0.0f);
        total[t] = slopes(c, row);
    }

    if (timeVarying) {
        std::vector<double> fast, slow;
        lowpassInterp(total, fast, 3.5e-3, kLevelRate);
        lowpassInterp(total, slow, 70e-3, kLevelRate);
        for (size_t t = 0; t < frames; ++t) total[t] = 0.47 * fast[t] + 0.53 * slow[t];
    }
}

} // namespace broaudio::ear::iso532
