// Binaural / stereo spatial analysis (include/broaudio/ear/spatial.h).
// Uses regularized GCC-PHAT for phase-accurate ITD recovery (resistant to
// head-shadow one-pole lowpass bias), normalized time-domain / low-mid band
// cross-correlation for IACC, spherical-head Newton inversion for
// azimuth, and cubic fractional delay alignment for comb-free Mid/Side timbre.

#include "broaudio/ear/spatial.h"
#include "ear_internal.h"
#include "broaudio/dsp/fft.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::ear {

namespace {

constexpr double kMinPower = 1e-12;
constexpr double kPi = std::numbers::pi;

// Fractional cubic Catmull-Rom interpolation at position `pos` in `x[0..n-1]`.
float sampleCubic(const float* x, size_t n, double pos) {
    if (n == 0) return 0.0f;
    if (pos <= 0.0) return x[0];
    if (pos >= static_cast<double>(n - 1)) return x[n - 1];
    const size_t i1 = static_cast<size_t>(std::floor(pos));
    const double t = pos - static_cast<double>(i1);
    const size_t i0 = i1 > 0 ? i1 - 1 : 0;
    const size_t i2 = std::min(i1 + 1, n - 1);
    const size_t i3 = std::min(i1 + 2, n - 1);
    const double y0 = x[i0], y1 = x[i1], y2 = x[i2], y3 = x[i3];
    const double a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    const double a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const double a2 = -0.5 * y0 + 0.5 * y2;
    const double a3 = y1;
    return static_cast<float>(((a0 * t + a1) * t + a2) * t + a3);
}

// Inverse FFT using broaudio::fft via conjugation.
void ifft(std::vector<float>& re, std::vector<float>& im, int n) {
    for (int i = 0; i < n; ++i) im[i] = -im[i];
    broaudio::fft(re.data(), im.data(), n);
    const float inv = 1.0f / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        re[i] *= inv;
        im[i] = -im[i] * inv;
    }
}

// Parabolic sub-sample refinement around peak index `bestLag` in `vals[lag + maxLag]`.
double parabolicRefine(const std::vector<double>& vals, int bestIdx) {
    if (bestIdx <= 0 || bestIdx + 1 >= static_cast<int>(vals.size())) return 0.0;
    const double ym = vals[bestIdx - 1];
    const double y0 = vals[bestIdx];
    const double yp = vals[bestIdx + 1];
    const double denom = ym - 2.0 * y0 + yp;
    if (std::fabs(denom) < 1e-12) return 0.0;
    return std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
}

// The azimuth whose spherical-head ITD is `itdSec`. A sphere delays low
// sounds more than high ones (Kuhn 1977):
//   |tau| * (c / a) = 3 sin(theta)          to 500 Hz
//                   = theta + sin(theta)    from 2 kHz (Woodworth)
// blended between by the log of `hz`, the middle of what the ITD was measured
// from. 8 Newton iterations.
double invertHeadItdDeg(double itdSec, double hz, double headRadius, double speedOfSound) {
    if (headRadius <= 0.0 || speedOfSound <= 0.0) return 0.0;
    const double sign = itdSec < 0.0 ? -1.0 : 1.0;
    const double high = std::clamp(std::log(std::max(hz, 1.0) / 500.0) / std::log(4.0), 0.0, 1.0);
    const double s = high + 3.0 * (1.0 - high);   // y = high theta + s sin(theta)
    const double maxY = high * kPi * 0.5 + s;
    const double y = std::clamp(std::fabs(itdSec) * (speedOfSound / headRadius), 0.0, maxY);
    double theta = std::min(kPi * 0.5, y / (high + s));
    for (int iter = 0; iter < 8; ++iter) {
        const double f = high * theta + s * std::sin(theta) - y;
        const double df = high + s * std::cos(theta);
        if (df < 1e-9) break;
        theta = std::clamp(theta - f / df, 0.0, kPi * 0.5);
    }
    return sign * theta * (180.0 / kPi);
}

struct WindowMetrics {
    double leftRmsDb = detail::kFloorDb;
    double rightRmsDb = detail::kFloorDb;
    double rmsDb = detail::kFloorDb;
    double itdSec = 0.0;
    double iacc = 0.0;
    double ildDb = 0.0;
    double ildLowDb = 0.0;
    double ildHighDb = 0.0;
    double azimuthDeg = NAN;
    double azimuthConfidence = 0.0;
    double alignedCentroidHz = 0.0;
    double highBandShareDb = detail::kFloorDb;
    double sideToMidDb = detail::kFloorDb;
    double combLossDb = 0.0;
};

// Accumulate band powers and spectral centroid of a signal using Hann-windowed STFT.
void measureBandPowers(const float* sig, size_t n, int sr,
                       double& lowPow, double& highPow, double& totalPow,
                       double& above2kPow, double& centroidHz) {
    lowPow = highPow = totalPow = above2kPow = centroidHz = 0.0;
    if (n == 0 || sr <= 0) return;
    const int nfft = std::clamp(detail::nextPow2(std::min<int>(static_cast<int>(n), detail::defaultFftSize(sr))),
                                256, 8192);
    const int hop = std::max(64, nfft / 2);
    const int bins = nfft / 2 + 1;
    const double binHz = static_cast<double>(sr) / nfft;

    std::vector<float> win(nfft);
    for (int i = 0; i < nfft; ++i) {
        win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / nfft));
    }
    std::vector<float> re(nfft), im(nfft);
    std::vector<double> avgPow(bins, 0.0);
    int frames = 0;
    for (size_t start = 0; start < n; start += static_cast<size_t>(hop)) {
        for (int i = 0; i < nfft; ++i) {
            const size_t idx = start + static_cast<size_t>(i);
            re[i] = idx < n ? sig[idx] * win[i] : 0.0f;
            im[i] = 0.0f;
        }
        broaudio::fft(re.data(), im.data(), nfft);
        for (int k = 0; k < bins; ++k) {
            avgPow[k] += static_cast<double>(re[k]) * re[k] + static_cast<double>(im[k]) * im[k];
        }
        ++frames;
        if (start + static_cast<size_t>(nfft) >= n) break;
    }
    if (frames == 0) return;
    const double invF = 1.0 / frames;
    double weightedF = 0.0;
    for (int k = 1; k < bins; ++k) {
        const double p = avgPow[k] * invF;
        const double hz = k * binHz;
        totalPow += p;
        weightedF += hz * p;
        if (hz < 700.0) lowPow += p;
        if (hz > 1500.0) highPow += p;
        if (hz >= 2000.0) above2kPow += p;
    }
    if (totalPow > 1e-30) centroidHz = weightedF / totalPow;
}

// Compute time-domain normalized cross-correlation over [-maxLag, +maxLag].
// Positive lag d compares R[n] with L[n + d] (Right leads Left).
void timeDomainXCorr(const float* L, const float* R, size_t n, int maxLag,
                     std::vector<double>& corrOut, int& bestIdx, double& peakCorr) {
    corrOut.assign(static_cast<size_t>(2 * maxLag + 1), 0.0);
    bestIdx = maxLag;
    peakCorr = 0.0;
    if (n <= static_cast<size_t>(maxLag) + 2) return;

    for (int d = -maxLag; d <= maxLag; ++d) {
        const size_t startR = d < 0 ? static_cast<size_t>(-d) : 0;
        const size_t endR = d > 0 ? n - static_cast<size_t>(d) : n;
        if (endR <= startR) continue;
        double dot = 0.0, eL = 0.0, eR = 0.0;
        for (size_t i = startR; i < endR; ++i) {
            const double r = R[i];
            const double l = L[static_cast<size_t>(static_cast<ptrdiff_t>(i) + d)];
            dot += r * l;
            eR += r * r;
            eL += l * l;
        }
        const double denom = std::sqrt(eL * eR);
        const double c = denom > 1e-18 ? dot / denom : 0.0;
        const int idx = d + maxLag;
        corrOut[idx] = c;
        if (c > peakCorr) {
            peakCorr = c;
            bestIdx = idx;
        }
    }
}

// Compute regularized GCC-PHAT over overlapped blocks and low-band (<= 1800 Hz)
// normalized cross-correlation for IACC immunity to head-shadow LP tilt.
void computeGccAndLowIacc(const float* L, const float* R, size_t n, int sr, int maxLag,
                          double& gccLagSamples, double& gccPeakNorm, double& lowBandIacc,
                          double& middleHz) {
    gccLagSamples = 0.0;
    middleHz = 0.0;
    gccPeakNorm = 0.0;
    lowBandIacc = 0.0;
    if (n < 16 || sr <= 0) return;

    // Long enough to tell 20 Hz from 40, as far as the window goes.
    const int nfft = std::clamp(detail::nextPow2(std::max<int>(static_cast<int>(std::min<size_t>(n, 4096)), 4 * maxLag)),
                                512, 4096);
    const int hop = nfft / 2;
    const int bins = nfft / 2 + 1;
    const double binHz = static_cast<double>(sr) / nfft;

    std::vector<float> win(nfft);
    for (int i = 0; i < nfft; ++i) {
        win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / nfft));
    }

    // Accumulate cross-spectrum S_LR = sum(X_L * conj(X_R)) and auto-spectra.
    // Using X_L * conj(X_R) places a positive delay on L (Right leads Left) at +lag.
    std::vector<double> crossRe(bins, 0.0), crossIm(bins, 0.0);
    std::vector<double> powL(bins, 0.0), powR(bins, 0.0);
    std::vector<float> reL(nfft), imL(nfft), reR(nfft), imR(nfft);

    for (size_t start = 0; start < n; start += static_cast<size_t>(hop)) {
        for (int i = 0; i < nfft; ++i) {
            const size_t idx = start + static_cast<size_t>(i);
            const float w = win[i];
            reL[i] = idx < n ? L[idx] * w : 0.0f;
            imL[i] = 0.0f;
            reR[i] = idx < n ? R[idx] * w : 0.0f;
            imR[i] = 0.0f;
        }
        broaudio::fft(reL.data(), imL.data(), nfft);
        broaudio::fft(reR.data(), imR.data(), nfft);
        for (int k = 0; k < bins; ++k) {
            const double lr = reL[k], li = imL[k];
            const double rr = reR[k], ri = imR[k];
            crossRe[k] += lr * rr + li * ri;
            crossIm[k] += li * rr - lr * ri;
            powL[k] += lr * lr + li * li;
            powR[k] += rr * rr + ri * ri;
        }
        if (start + static_cast<size_t>(nfft) >= n) break;
    }

    // 1) Regularized GCC-PHAT for accurate pure-delay ITD.
    double maxCrossMag = 0.0;
    for (int k = 1; k < bins; ++k) {
        maxCrossMag = std::max(maxCrossMag, std::hypot(crossRe[k], crossIm[k]));
    }
    if (maxCrossMag <= 1e-18) return;

    const double reg = maxCrossMag * 0.005;
    std::vector<float> gRe(nfft, 0.0f), gIm(nfft, 0.0f);
    double weightSum = 0.0, logHz = 0.0, halfSum = 0.0;
    for (int k = 1; k < bins; ++k) {
        const double mag = std::hypot(crossRe[k], crossIm[k]);
        const double inv = 1.0 / (mag + reg);
        const float wr = static_cast<float>(crossRe[k] * inv);
        const float wi = static_cast<float>(crossIm[k] * inv);
        gRe[k] = wr;
        gIm[k] = wi;
        weightSum += mag * inv;
        halfSum += mag * inv;
        logHz += mag * inv * std::log(k * binHz);
        if (k < nfft / 2) {
            gRe[nfft - k] = wr;
            gIm[nfft - k] = -wi;
            weightSum += mag * inv;
        }
    }
    if (halfSum > 0.0) middleHz = std::exp(logHz / halfSum);
    ifft(gRe, gIm, nfft);

    std::vector<double> gccVals(static_cast<size_t>(2 * maxLag + 1), 0.0);
    int bestIdx = maxLag;
    double bestVal = -1e30;
    for (int d = -maxLag; d <= maxLag; ++d) {
        const int idx = d >= 0 ? d : (nfft + d);
        const double v = static_cast<double>(gRe[idx]);
        gccVals[d + maxLag] = v;
        if (v > bestVal) {
            bestVal = v;
            bestIdx = d + maxLag;
        }
    }
    const double frac = parabolicRefine(gccVals, bestIdx);
    gccLagSamples = static_cast<double>(bestIdx - maxLag) + frac;
    gccPeakNorm = weightSum > 1e-9 ? std::clamp((bestVal * nfft) / weightSum, 0.0, 1.0) : 0.0;

    // 2) Low-mid binaural band (<= 1800 Hz) normalized IACC via cross-spectrum IFFT.
    std::vector<float> cRe(nfft, 0.0f), cIm(nfft, 0.0f);
    double lowEL = 0.0, lowER = 0.0;
    for (int k = 1; k < bins; ++k) {
        const double hz = k * binHz;
        if (hz > 1800.0) continue;
        // Raised-cosine rolloff from 1400..1800 Hz to avoid ringing.
        double w = 1.0;
        if (hz > 1400.0) {
            const double t = (hz - 1400.0) / 400.0;
            w = 0.5 * (1.0 + std::cos(kPi * t));
        }
        const double w2 = w * w;
        const float cr = static_cast<float>(crossRe[k] * w2);
        const float ci = static_cast<float>(crossIm[k] * w2);
        cRe[k] = cr;
        cIm[k] = ci;
        const double mult = (k < nfft / 2) ? 2.0 : 1.0;
        lowEL += powL[k] * w2 * mult;
        lowER += powR[k] * w2 * mult;
        if (k < nfft / 2) {
            cRe[nfft - k] = cr;
            cIm[nfft - k] = -ci;
        }
    }
    const double lowDenom = std::sqrt(lowEL * lowER);
    if (lowDenom > 1e-18) {
        ifft(cRe, cIm, nfft);
        double peak = 0.0;
        for (int d = -maxLag; d <= maxLag; ++d) {
            const int idx = d >= 0 ? d : (nfft + d);
            peak = std::max(peak, static_cast<double>(cRe[idx]) * nfft / lowDenom);
        }
        lowBandIacc = std::clamp(peak, 0.0, 1.0);
    }
}

WindowMetrics analyzeWindow(const float* L, const float* R, size_t n, int channels,
                            int sr, const SpatialOptions& opts) {
    WindowMetrics m;
    if (n == 0 || sr <= 0) return m;

    double sumL = 0.0, sumR = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double l = L[i];
        sumL += l * l;
        if (channels >= 2) {
            const double r = R[i];
            sumR += r * r;
        }
    }
    const double msL = sumL / static_cast<double>(n);
    const double msR = (channels >= 2) ? (sumR / static_cast<double>(n)) : msL;
    m.leftRmsDb = detail::powerDb(msL);
    m.rightRmsDb = detail::powerDb(msR);
    m.rmsDb = detail::powerDb(0.5 * (msL + msR));

    // Mono path: populate spectral metrics, leave azimuth NaN.
    if (channels < 2) {
        m.iacc = msL > kMinPower ? 1.0 : 0.0;
        double lowP = 0, highP = 0, totP = 0, ab2k = 0;
        measureBandPowers(L, n, sr, lowP, highP, totP, ab2k, m.alignedCentroidHz);
        if (totP > 1e-30 && ab2k > 0.0) {
            m.highBandShareDb = std::max(detail::kFloorDb, 10.0 * std::log10(ab2k / totP));
        }
        return m;
    }

    if (msL <= kMinPower && msR <= kMinPower) return m;

    // Broadband and band-split ILD (+ = Right louder).
    m.ildDb = m.rightRmsDb - m.leftRmsDb;
    double lowL = 0, highL = 0, totL = 0, ab2kL = 0, centL = 0;
    double lowR = 0, highR = 0, totR = 0, ab2kR = 0, centR = 0;
    measureBandPowers(L, n, sr, lowL, highL, totL, ab2kL, centL);
    measureBandPowers(R, n, sr, lowR, highR, totR, ab2kR, centR);
    if (lowL > 1e-24 || lowR > 1e-24) {
        m.ildLowDb = 10.0 * std::log10(std::max(lowR, 1e-24) / std::max(lowL, 1e-24));
    }
    if (highL > 1e-24 || highR > 1e-24) {
        m.ildHighDb = 10.0 * std::log10(std::max(highR, 1e-24) / std::max(highL, 1e-24));
    }

    // Remove DC offset on local copies for ITD / IACC correlation so a constant
    // bias never inflates interaural coherence.
    double meanL = 0.0, meanR = 0.0;
    for (size_t i = 0; i < n; ++i) {
        meanL += L[i];
        meanR += R[i];
    }
    meanL /= static_cast<double>(n);
    meanR /= static_cast<double>(n);
    std::vector<float> acL(n), acR(n);
    for (size_t i = 0; i < n; ++i) {
        acL[i] = static_cast<float>(L[i] - meanL);
        acR[i] = static_cast<float>(R[i] - meanR);
    }

    // ITD & IACC.
    const int maxLag = std::clamp(static_cast<int>(std::ceil(opts.maxItdSec * sr)), 1, 512);
    std::vector<double> tdCorr;
    int tdBestIdx = maxLag;
    double tdIacc = 0.0;
    timeDomainXCorr(acL.data(), acR.data(), n, maxLag, tdCorr, tdBestIdx, tdIacc);

    double gccLag = 0.0, gccPeakNorm = 0.0, lowIacc = 0.0, middleHz = 0.0;
    computeGccAndLowIacc(acL.data(), acR.data(), n, sr, maxLag, gccLag, gccPeakNorm, lowIacc, middleHz);

    m.iacc = std::clamp(std::max(tdIacc, lowIacc), 0.0, 1.0);

    // Choose ITD estimate: GCC-PHAT is immune to head-shadow LP phase delay when
    // broadband correlation is strong; fall back to time-domain peak if GCC is flat.
    double itdSamples = 0.0;
    if (gccPeakNorm >= 0.08 && m.iacc >= 0.25) {
        itdSamples = gccLag;
    } else if (m.iacc >= 0.25) {
        itdSamples = static_cast<double>(tdBestIdx - maxLag) + parabolicRefine(tdCorr, tdBestIdx);
    }
    m.itdSec = itdSamples / static_cast<double>(sr);

    // Azimuth estimation: spherical-head inversion on ITD when a real
    // interaural delay is present, or ILD-based lateral estimate when panning is
    // pure level (equal-power / non-HRTF).
    const double itdAz = invertHeadItdDeg(m.itdSec, middleHz, opts.headRadiusMeters, opts.speedOfSound);
    const double ildRef = std::fabs(m.ildHighDb) > 0.25 ? (0.65 * m.ildHighDb + 0.35 * m.ildDb) : m.ildDb;
    const double ildPan = std::tanh(ildRef / 14.0);
    const double ildAz = std::asin(std::clamp(ildPan, -1.0, 1.0)) * (180.0 / kPi);

    if (m.iacc >= 0.35 && std::fabs(m.itdSec) > 1.5e-5) {
        // Strong binaural ITD cue: the sphere's geometry gives the angle.
        m.azimuthDeg = itdAz;
        // Confidence combines coherence and sign agreement with ILD.
        const double signAgree = (ildRef * m.itdSec >= -0.25e-4) ? 1.0 : 0.65;
        m.azimuthConfidence = std::clamp(m.iacc * signAgree, 0.0, 1.0);
    } else if (m.iacc >= 0.35 && std::fabs(m.ildDb) > 0.35) {
        // Coherent signal with ~0 ITD (equal-power / ILD-only panning).
        m.azimuthDeg = ildAz;
        m.azimuthConfidence = std::clamp(0.75 * m.iacc, 0.0, 1.0);
    } else if (m.iacc >= 0.35) {
        // Centered coherent source.
        m.azimuthDeg = 0.0;
        m.azimuthConfidence = std::clamp(m.iacc, 0.0, 1.0);
    } else {
        // Diffuse / decorrelated field.
        m.azimuthDeg = std::fabs(m.ildDb) > 1.0 ? ildAz : 0.0;
        m.azimuthConfidence = std::clamp(m.iacc * 0.6, 0.0, 0.35);
    }

    // Delay-aligned Mid/Side decomposition to measure comb-free timbre.
    // Right leads Left by `itdSamples > 0` => Left lags Right => advance Left
    // (equivalently delay Right by `itdSamples`) to bring both ears into phase.
    const double alignLag = (m.iacc >= 0.35) ? itdSamples : 0.0;
    const size_t pad = static_cast<size_t>(std::ceil(std::fabs(alignLag))) + 2;
    const size_t start = (n > 2 * pad + 16) ? pad : 0;
    const size_t end = (n > 2 * pad + 16) ? (n - pad) : n;
    const size_t len = end > start ? (end - start) : 0;

    std::vector<float> alMid(len, 0.0f);
    double eRawMid = 0.0, eAlMid = 0.0, eAlSide = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const size_t idx = start + i;
        const float lRaw = L[idx];
        const float rRaw = R[idx];
        const float rawM = 0.5f * (lRaw + rRaw);
        eRawMid += static_cast<double>(rawM) * rawM;

        float lAl = lRaw;
        float rAl = rRaw;
        if (alignLag > 0.0) {
            rAl = sampleCubic(R, n, static_cast<double>(idx) - alignLag);
        } else if (alignLag < 0.0) {
            lAl = sampleCubic(L, n, static_cast<double>(idx) + alignLag);
        }
        const float mid = 0.5f * (lAl + rAl);
        const float side = 0.5f * (lAl - rAl);
        alMid[i] = mid;
        eAlMid += static_cast<double>(mid) * mid;
        eAlSide += static_cast<double>(side) * side;
    }

    if (eAlMid > 1e-24) {
        m.sideToMidDb = std::max(detail::kFloorDb,
                                 10.0 * std::log10(std::max(eAlSide, 1e-30) / eAlMid));
        if (eRawMid > 1e-24) {
            m.combLossDb = std::max(0.0, 10.0 * std::log10(eAlMid / eRawMid));
        }
    }

    double lowM = 0, highM = 0, totM = 0, ab2kM = 0;
    measureBandPowers(alMid.data(), alMid.size(), sr, lowM, highM, totM, ab2kM, m.alignedCentroidHz);
    if (totM > 1e-30 && ab2kM > 0.0) {
        m.highBandShareDb = std::max(detail::kFloorDb, 10.0 * std::log10(ab2kM / totM));
    }

    return m;
}

} // namespace

SpatialMeasurement analyzeSpatial(const float* interleaved,
                                  size_t frames,
                                  int channels,
                                  int sampleRate,
                                  const SpatialOptions& opts) {
    SpatialMeasurement out;
    out.sampleRate = sampleRate;
    out.channels = std::max(0, channels);
    out.duration = (sampleRate > 0 && frames > 0)
                       ? static_cast<double>(frames) / static_cast<double>(sampleRate)
                       : 0.0;
    if (!interleaved || frames == 0 || channels <= 0 || sampleRate <= 0) return out;

    std::vector<float> left(frames), right(channels >= 2 ? frames : 0);
    if (channels == 1) {
        std::copy(interleaved, interleaved + frames, left.begin());
    } else {
        for (size_t i = 0; i < frames; ++i) {
            const float* f = interleaved + i * static_cast<size_t>(channels);
            left[i] = f[0];
            right[i] = f[1];
        }
    }

    const WindowMetrics full = analyzeWindow(left.data(), channels >= 2 ? right.data() : nullptr,
                                             frames, channels, sampleRate, opts);
    out.leftRmsDb = full.leftRmsDb;
    out.rightRmsDb = full.rightRmsDb;
    out.itdSec = full.itdSec;
    out.iacc = full.iacc;
    out.ildDb = full.ildDb;
    out.ildLowDb = full.ildLowDb;
    out.ildHighDb = full.ildHighDb;
    out.azimuthDeg = full.azimuthDeg;
    out.azimuthConfidence = full.azimuthConfidence;
    out.alignedCentroidHz = full.alignedCentroidHz;
    out.highBandShareDb = full.highBandShareDb;
    out.sideToMidDb = full.sideToMidDb;
    out.combLossDb = full.combLossDb;

    if (opts.slices > 0 && frames >= 32) {
        const int slices = std::clamp(opts.slices, 1, 128);
        out.timeline.reserve(static_cast<size_t>(slices));
        for (int s = 0; s < slices; ++s) {
            const size_t a = (frames * static_cast<size_t>(s)) / static_cast<size_t>(slices);
            const size_t b = (frames * static_cast<size_t>(s + 1)) / static_cast<size_t>(slices);
            if (b <= a) continue;
            const WindowMetrics wm = analyzeWindow(
                left.data() + a,
                channels >= 2 ? (right.data() + a) : nullptr,
                b - a, channels, sampleRate, opts);
            SpatialSlice sl;
            sl.time = static_cast<double>(a) / static_cast<double>(sampleRate);
            sl.duration = static_cast<double>(b - a) / static_cast<double>(sampleRate);
            sl.rmsDb = wm.rmsDb;
            sl.ildDb = wm.ildDb;
            sl.itdSec = wm.itdSec;
            sl.iacc = wm.iacc;
            sl.azimuthDeg = wm.azimuthDeg;
            sl.alignedCentroidHz = wm.alignedCentroidHz;
            out.timeline.push_back(sl);
        }
    }

    return out;
}

} // namespace broaudio::ear
