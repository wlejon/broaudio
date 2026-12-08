// The spheroidal modes of a free, homogeneous, isotropic elastic sphere
// (Lamb 1882), axisymmetric order m = 0. Displacement u = grad(phi) +
// curl curl(r psi) with phi = A j_n(h r) P_n, psi = B j_n(k r) P_n,
// h = omega / c_p, k = omega / c_s, so
//
//   U(r) = A h j_n'(h r) + B n(n+1) j_n(k r) / r            (radial, x P_n)
//   V(r) = A j_n(h r) / r + B [j_n(k r) / r + k j_n'(k r)]  (tangential, x dP_n/dtheta)
//
// and the free surface r = a has sigma_rr = sigma_rtheta = 0. With x = k a,
// y = h a those two conditions, times a^2, are
//
//   A [-lambda y^2 j(y) + 2 mu (-2 y j'(y) - (y^2 - n(n+1)) j(y))] + B 2 mu n(n+1) [x j'(x) - j(x)] = 0
//   A 2 [y j'(y) - j(y)] + B [(2(n^2+n-1) - x^2) j(x) - 2 x j'(x)] = 0
//
// and a mode is a root of their determinant (for n = 0 only the first holds:
// the breathing mode is purely radial).

#include "ref_internal.h"

#include <algorithm>
#include <cmath>

namespace broaudio::reference {

namespace {

using detail::kPi;

struct Lame {
    double lambda, mu, cs, cp;
};

Lame lame(const Material& m) {
    Lame l;
    l.mu = m.youngPa / (2.0 * (1.0 + m.poisson));
    l.lambda = m.youngPa * m.poisson / ((1.0 + m.poisson) * (1.0 - 2.0 * m.poisson));
    l.cs = std::sqrt(l.mu / m.density);
    l.cp = std::sqrt((l.lambda + 2.0 * l.mu) / m.density);
    return l;
}

struct Rows {
    double a1, b1, a2, b2;
};

// The boundary rows at shear root x for degree n, divided by mu.
Rows rows(int n, double x, const Lame& l, std::vector<double>& jx, std::vector<double>& jy) {
    const double y = x * l.cs / l.cp;
    detail::sphericalJ(n + 1, x, jx);
    detail::sphericalJ(n + 1, y, jy);
    const double jxn = jx[n], jxp = detail::sphericalJPrime(n, x, jx);
    const double jyn = jy[n], jyp = detail::sphericalJPrime(n, y, jy);
    const double nn = n * (n + 1.0);
    const double lm = l.lambda / l.mu;
    Rows r;
    r.a1 = -lm * y * y * jyn + 2.0 * (-2.0 * y * jyp - (y * y - nn) * jyn);
    r.b1 = 2.0 * nn * (x * jxp - jxn);
    r.a2 = 2.0 * (y * jyp - jyn);
    r.b2 = (2.0 * (n * n + n - 1.0) - x * x) * jxn - 2.0 * x * jxp;
    return r;
}

double determinant(int n, double x, const Lame& l, std::vector<double>& jx, std::vector<double>& jy) {
    const Rows r = rows(n, x, l, jx, jy);
    if (n == 0) return r.a1;
    return r.a1 * r.b2 - r.a2 * r.b1;
}

// U(r) and V(r) of the shape with coefficients (A, B).
void shape(int n, double r, double h, double k, double A, double B, std::vector<double>& jh,
           std::vector<double>& jk, double& U, double& V) {
    detail::sphericalJ(n + 1, h * r, jh);
    detail::sphericalJ(n + 1, k * r, jk);
    const double jhp = detail::sphericalJPrime(n, h * r, jh);
    const double jkp = detail::sphericalJPrime(n, k * r, jk);
    U = A * h * jhp + B * n * (n + 1.0) * jk[n] / r;
    // dP_0/dtheta = 0: the breathing mode has no tangential motion.
    V = n == 0 ? 0.0 : A * jh[n] / r + B * (jk[n] / r + k * jkp);
}

} // namespace

std::vector<SphereMode> sphereModes(const Material& m, double radius, double maxHz) {
    std::vector<SphereMode> modes;
    if (!(m.youngPa > 0 && m.density > 0 && radius > 0 && maxHz > 0)) return modes;
    const Lame l = lame(m);
    const double xmax = 2.0 * kPi * maxHz * radius / l.cs;
    const double step = 0.004;
    std::vector<double> jx, jy, jh, jk;
    int emptyDegrees = 0;
    for (int n = 0; n < 200 && emptyDegrees < 3; ++n) {
        int found = 0;
        double x0 = 0.02, d0 = determinant(n, x0, l, jx, jy);
        for (double x1 = x0 + step; x1 <= xmax + step; x1 += step) {
            const double d1 = determinant(n, x1, l, jx, jy);
            if ((d0 < 0) != (d1 < 0) && d0 != 0) {
                double lo = x0, hi = x1, dlo = d0;
                for (int it = 0; it < 80; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double dm = determinant(n, mid, l, jx, jy);
                    if ((dm < 0) == (dlo < 0)) {
                        lo = mid;
                        dlo = dm;
                    } else {
                        hi = mid;
                    }
                }
                const double x = 0.5 * (lo + hi);
                if (x <= xmax) {
                    SphereMode mode;
                    mode.degree = n;
                    mode.overtone = found;
                    mode.shearKa = x;
                    mode.freqHz = x * l.cs / (2.0 * kPi * radius);
                    // Coefficients from the better-conditioned row.
                    const Rows r = rows(n, x, l, jx, jy);
                    double A, B;
                    if (n == 0) {
                        A = 1.0;
                        B = 0.0;
                    } else if (std::hypot(r.a1, r.b1) >= std::hypot(r.a2, r.b2)) {
                        A = r.b1;
                        B = -r.a1;
                    } else {
                        A = r.b2;
                        B = -r.a2;
                    }
                    const double h = x * l.cs / l.cp / radius, k = x / radius;
                    double Ua, Va;
                    shape(n, radius, h, k, A, B, jh, jk, Ua, Va);
                    // Modal mass of the shape scaled to U(a) = 1 (Simpson over r).
                    const int steps = 800;
                    double sum = 0, peak = std::fabs(Ua);
                    for (int i = 0; i <= steps; ++i) {
                        const double rr = std::max(1e-9 * radius, radius * i / steps);
                        double U, V;
                        shape(n, rr, h, k, A, B, jh, jk, U, V);
                        peak = std::max({peak, std::fabs(U), std::fabs(V)});
                        const double w = (i == 0 || i == steps) ? 1.0 : (i % 2 ? 4.0 : 2.0);
                        sum += w * (U * U + n * (n + 1.0) * V * V) * rr * rr;
                    }
                    const double integral = sum * (radius / steps) / 3.0;
                    // A mode with (almost) no radial motion at the surface is
                    // neither driven by a normal force nor heard.
                    if (std::fabs(Ua) > 1e-6 * peak) {
                        mode.modalMass = m.density * 4.0 * kPi / (2.0 * n + 1.0) * integral / (Ua * Ua);
                        mode.surfaceRadial = 1.0;
                        modes.push_back(mode);
                    }
                    ++found;
                }
            }
            x0 = x1;
            d0 = d1;
        }
        emptyDegrees = found == 0 ? emptyDegrees + 1 : 0;
    }
    std::sort(modes.begin(), modes.end(), [](const SphereMode& a, const SphereMode& b) { return a.freqHz < b.freqHz; });
    return modes;
}

} // namespace broaudio::reference
