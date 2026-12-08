// Spherical Bessel / Hankel functions, Legendre polynomials, the sphere's
// radiation transfer, and an FFT for the impact reference.

#include "ref_internal.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace broaudio::reference::detail {

void sphericalJ(int nmax, double x, std::vector<double>& out) {
    out.assign(static_cast<size_t>(nmax) + 1, 0.0);
    if (x < 1e-12) {
        out[0] = 1.0;
        return;
    }
    // Downward from well above both nmax and x, where j_n is negligible.
    const int start = std::max(nmax, static_cast<int>(x)) + 40;
    double fNext = 0.0, f = 1e-30;
    for (int k = start; k >= 0; --k) {
        if (k <= nmax) out[k] = f;
        const double fPrev = (2.0 * k + 1.0) / x * f - fNext;
        fNext = f;
        f = fPrev;
        if (std::fabs(f) > 1e250) {  // rescale everything kept so far
            for (int i = k; i <= nmax; ++i) out[i] *= 1e-250;
            f *= 1e-250;
            fNext *= 1e-250;
        }
    }
    // Normalise by whichever of j_0, j_1 is better conditioned here.
    const double j0 = std::sin(x) / x;
    const double j1 = std::sin(x) / (x * x) - std::cos(x) / x;
    double scale;
    if (std::fabs(j0) >= std::fabs(j1) || nmax < 1) {
        scale = j0 / out[0];
    } else {
        scale = j1 / out[1];
    }
    for (double& v : out) v *= scale;
}

double sphericalJPrime(int n, double x, const std::vector<double>& j) {
    if (n == 0) return -j[1];
    return j[n - 1] - (n + 1.0) / x * j[n];
}

void sphericalH(int nmax, double x, std::vector<cplx>& out) {
    out.resize(static_cast<size_t>(nmax) + 1);
    const cplx i(0.0, 1.0);
    const cplx e = std::exp(i * x);
    out[0] = -i * e / x;
    if (nmax >= 1) out[1] = -e * (x + i) / (x * x);
    for (int n = 1; n < nmax; ++n) out[n + 1] = (2.0 * n + 1.0) / x * out[n] - out[n - 1];
}

void legendre(int nmax, double c, std::vector<double>& out) {
    out.resize(static_cast<size_t>(nmax) + 1);
    out[0] = 1.0;
    if (nmax >= 1) out[1] = c;
    for (int n = 1; n < nmax; ++n) out[n + 1] = ((2.0 * n + 1.0) * c * out[n] - n * out[n - 1]) / (n + 1.0);
}

void sphereRadiation(int nmax, double omega, double a, double r, double cosTheta, double rho, double c,
                     RadiationScratch& s, std::vector<cplx>& outPerDegree) {
    const double k = omega / c;
    sphericalH(nmax, k * r, s.hr);
    sphericalH(nmax + 1, k * a, s.ha);
    legendre(nmax, cosTheta, s.p);
    outPerDegree.resize(static_cast<size_t>(nmax) + 1);
    const cplx i(0.0, 1.0);
    for (int n = 0; n <= nmax; ++n) {
        // h_n'(x) = h_{n-1}(x) - (n+1)/x h_n(x); h_0' = -h_1.
        const cplx hp = (n == 0) ? -s.ha[1] : s.ha[n - 1] - (n + 1.0) / (k * a) * s.ha[n];
        outPerDegree[n] = i * rho * c * s.hr[n] / hp * s.p[n];
    }
}

void fft(std::vector<cplx>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const cplx wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            cplx w(1.0, 0.0);
            for (size_t k = 0; k < len / 2; ++k) {
                const cplx u = a[i + k];
                const cplx v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                // Recompute the twiddle every 64 steps to hold rounding down.
                w = ((k + 1) % 64 == 0) ? std::polar(1.0, ang * static_cast<double>(k + 1)) : w * wl;
            }
        }
    }
    if (inverse) {
        for (cplx& v : a) v /= static_cast<double>(n);
    }
}

} // namespace broaudio::reference::detail
