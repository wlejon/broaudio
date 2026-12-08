#pragma once

// Shared numerics of the impact reference: spherical Bessel and Hankel
// functions, the sphere's radiation transfer, and an FFT. Internal; the
// public contract is include/broaudio/reference/impact.h.

#include "broaudio/reference/impact.h"

#include <complex>
#include <vector>

namespace broaudio::reference::detail {

using cplx = std::complex<double>;

inline constexpr double kPi = 3.14159265358979323846;

// j_0(x) .. j_nmax(x) into out (size nmax + 1), stable for every n and x >= 0
// (Miller's downward recurrence normalised by j_0).
void sphericalJ(int nmax, double x, std::vector<double>& out);

// j_n'(x) from the j values (n <= nmax, x > 0).
double sphericalJPrime(int n, double x, const std::vector<double>& j);

// h_0^(1)(x) .. h_nmax^(1)(x) (outgoing for an exp(-i omega t) time
// dependence) by upward recurrence, which is stable for h; x > 0.
void sphericalH(int nmax, double x, std::vector<cplx>& out);

// Legendre P_0(c) .. P_nmax(c).
void legendre(int nmax, double c, std::vector<double>& out);

// Pressure at (r, cos theta) from a sphere of radius a whose surface radial
// velocity is W P_n(cos theta) with W = 1, at angular frequency omega, in the
// exp(-i omega t) convention: i rho c h_n(kr) / h_n'(ka) P_n(cos theta).
// Scratch vectors avoid allocation in loops.
struct RadiationScratch {
    std::vector<cplx> hr, ha;
    std::vector<double> p;
};
void sphereRadiation(int nmax, double omega, double a, double r, double cosTheta, double rho, double c,
                     RadiationScratch& s, std::vector<cplx>& outPerDegree);

// In-place radix-2 complex FFT; size a power of two. inverse divides by n.
void fft(std::vector<cplx>& a, bool inverse);

} // namespace broaudio::reference::detail
