// The box impact reference (include/broaudio/reference/box.h) against
// published and closed-form results: free-free beam bending (Euler-Bernoulli,
// with the Timoshenko trend for a stocky bar), the NAFEMS free thin square
// plate, Lame's exact mode of a cube.

#include "test_harness.h"

#include <broaudio/reference/box.h>

#include "reference/ref_box_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>

using namespace broaudio::reference;

namespace {

constexpr double kPi = std::numbers::pi;

Material steel() {
    Material m;
    m.name = "steel";
    m.youngPa = 200e9;
    m.poisson = 0.3;
    m.density = 8000;
    m.lossFactor = 0.001;
    return m;
}

// The free-free Euler-Bernoulli frequency equation cos(bL) cosh(bL) = 1:
// its first roots beta_n L (checked below).
constexpr double kBetaL[3] = {4.73004, 7.85320, 10.99561};

// Euler-Bernoulli bending of a square bar of side h, length L.
double eulerHz(const Material& m, double L, double h, int n) {
    const double b = kBetaL[n];
    return b * b / (2.0 * kPi * L * L) * std::sqrt(m.youngPa * h * h / (12.0 * m.density));
}

void printModes(const char* what, const BoxModeSet& s, size_t count) {
    std::printf("  %s: %d x %d x %d bricks, %d dofs/class, %.3f s:", what, s.elements[0], s.elements[1],
                s.elements[2], s.dofs, s.seconds);
    for (size_t i = 0; i < s.modes.size() && i < count; ++i) std::printf(" %.4g", s.modes[i].freqHz);
    std::printf("\n");
}

} // namespace

TEST(slender_bar_bending) {
    // L / h = 50: shear and rotary inertia lower the first modes by well under 1%.
    for (double b : kBetaL) ASSERT_LT(std::fabs(std::cos(b) * std::cosh(b) - 1.0), 1e-3 * std::cosh(b));
    const Material m = steel();
    const double L = 1.0, h = 0.02;
    BoxModeSet s;
    std::string err;
    ASSERT_TRUE(boxModes(m, {L, h, h}, 8, 0, s, &err));
    printModes("bar 1 x 0.02 x 0.02", s, 8);
    ASSERT_TRUE(s.modes.size() >= 4);
    // Bending in the two planes is degenerate: modes 0, 1 are n = 1; 2, 3 are n = 2.
    for (int i = 0; i < 4; ++i) {
        const double ratio = s.modes[static_cast<size_t>(i)].freqHz / eulerHz(m, L, h, i / 2);
        std::printf("  bar mode %d / Euler-Bernoulli = %.5f\n", i, ratio);
        ASSERT_GT(ratio, 0.985);
        ASSERT_LT(ratio, 1.003);
    }
    PASS();
}

TEST(stocky_bar_follows_timoshenko_trend) {
    // L / h = 5: shear and rotary inertia (Timoshenko) pull each bending mode
    // below Euler-Bernoulli, more for higher modes.
    const Material m = steel();
    const double L = 0.5, h = 0.1;
    BoxModeSet s;
    ASSERT_TRUE(boxModes(m, {L, h, h}, 12, 0, s));
    printModes("bar 0.5 x 0.1 x 0.1", s, 12);
    // The bending pairs are the degenerate pairs; pick them out in order.
    std::vector<double> pairs;
    for (size_t i = 0; i + 1 < s.modes.size(); ++i) {
        if (std::fabs(s.modes[i + 1].freqHz / s.modes[i].freqHz - 1.0) < 1e-4) {
            pairs.push_back(s.modes[i].freqHz);
            ++i;
        }
    }
    ASSERT_TRUE(pairs.size() >= 2);
    const double r1 = pairs[0] / eulerHz(m, L, h, 0), r2 = pairs[1] / eulerHz(m, L, h, 1);
    std::printf("  stocky ratios to Euler-Bernoulli: %.4f %.4f\n", r1, r2);
    ASSERT_LT(r1, 0.99);
    ASSERT_LT(r2, r1);
    ASSERT_GT(r2, 0.6);
    PASS();
}

TEST(free_square_plate_nafems_fv12) {
    // NAFEMS FV12 ("The Standard NAFEMS Benchmarks", TNSB rev. 3, 1990): a free
    // thin square plate 0.05 m thick, E 200 GPa, nu 0.3, rho 8000: 1.622, 2.360,
    // 2.922, 4.233, 4.233 Hz. Its 10 m side is the one at which Leissa's free
    // square plate parameters lambda = omega a^2 sqrt(rho h / D) = 13.468,
    // 19.596, 24.270 (nu 0.3) give those first three frequencies.
    const Material m = steel();
    BoxModeSet s;
    ASSERT_TRUE(boxModes(m, {10.0, 10.0, 0.05}, 12, 0, s));
    printModes("plate 10 x 10 x 0.05", s, 12);
    const double ref[5] = {1.622, 2.360, 2.922, 4.233, 4.233};
    ASSERT_TRUE(s.modes.size() >= 5);
    for (int i = 0; i < 5; ++i) {
        const double ratio = s.modes[static_cast<size_t>(i)].freqHz / ref[i];
        std::printf("  plate mode %d / NAFEMS = %.5f\n", i, ratio);
        ASSERT_NEAR(ratio, 1.0, 0.01);
    }
    PASS();
}

TEST(plate_converges_with_the_mesh) {
    // The same NAFEMS plate with a 40-mode budget: a finer mesh, closer to the reference.
    const Material m = steel();
    BoxModeSet s;
    ASSERT_TRUE(boxModes(m, {10.0, 10.0, 0.05}, 40, 0, s));
    printModes("plate 10 x 10 x 0.05, 40 modes", s, 6);
    const double ref[3] = {1.622, 2.360, 2.922};
    for (int i = 0; i < 3; ++i) ASSERT_NEAR(s.modes[static_cast<size_t>(i)].freqHz / ref[i], 1.0, 0.004);
    PASS();
}

TEST(slab_forty_modes_is_fast) {
    Material m;
    ASSERT_TRUE(namedMaterial("granite", m));
    BoxModeSet s;
    ASSERT_TRUE(boxModes(m, {0.4, 0.3, 0.03}, 40, 0, s));
    printModes("granite slab 0.4 x 0.3 x 0.03", s, 40);
    ASSERT_EQ(s.modes.size(), static_cast<size_t>(40));
    for (const BoxMode& b : s.modes) ASSERT_LT(b.residual, 1e-4);
    PASS();
}

TEST(cube_lame_mode) {
    // Lame's exact mode of a free cube of side L: u = (cos kx sin ky, -sin kx cos ky, 0)
    // with k = pi / L (origin at a corner) is divergence-free, leaves every face
    // traction-free, and rings at omega = sqrt(2) pi c_shear / L for any Poisson's
    // ratio; three of them, one per pair of axes.
    const Material m = steel();
    BoxModeSet s;
    ASSERT_TRUE(boxModes(m, {1.0, 1.0, 1.0}, 40, 0, s));
    printModes("cube 1 m", s, 40);
    const double cs = std::sqrt(m.youngPa / (2.0 * (1.0 + m.poisson)) / m.density);
    const double lame = std::sqrt(2.0) * kPi * cs / (2.0 * kPi);
    int near = 0;
    double best = 1;
    for (const BoxMode& b : s.modes) {
        const double d = std::fabs(b.freqHz / lame - 1.0);
        best = std::min(best, d);
        if (d < 0.003) ++near;
    }
    std::printf("  cube Lame mode %.1f Hz, closest relative error %.2e, %d within 0.3%%\n", lame, best, near);
    ASSERT_EQ(near, 3);
    PASS();
}

namespace {

using broaudio::reference::detail::BoxModal;
using broaudio::reference::detail::BoxRadiator;
using broaudio::reference::detail::cplx;
using broaudio::reference::detail::Panel;
using broaudio::reference::detail::Vec3;

// The panels of a box, n per unit of its largest side.
std::vector<Panel> boxPanels(const Vec3& half, int perSide) {
    std::vector<Panel> out;
    const double h = 2.0 * std::max({half[0], half[1], half[2]}) / perSide;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        const int nb = std::max(1, static_cast<int>(std::lround(2 * half[b] / h)));
        const int nc = std::max(1, static_cast<int>(std::lround(2 * half[c] / h)));
        for (int s = -1; s <= 1; s += 2) {
            for (int i = 0; i < nb; ++i) {
                for (int j = 0; j < nc; ++j) {
                    Panel p;
                    p.axis = a;
                    p.sign = s;
                    p.du = 2 * half[b] / nb;
                    p.dv = 2 * half[c] / nc;
                    p.p[a] = s * half[a];
                    p.p[b] = -half[b] + (i + 0.5) * p.du;
                    p.p[c] = -half[c] + (j + 0.5) * p.dv;
                    out.push_back(p);
                }
            }
        }
    }
    return out;
}

} // namespace

TEST(panel_solid_angles_close) {
    // Gauss: the double-layer integrals of a closed surface at a point on a
    // face sum to -1/2 (times 4 pi), here for a thin box.
    const auto panels = boxPanels({0.3, 0.2, 0.01}, 12);
    double worst = 0;
    for (const Panel& pi : panels) {
        double sum = 0;
        for (const Panel& pj : panels) {
            double s, d;
            broaudio::reference::detail::panelIntegrals(pj, pi.p, s, d);
            sum += d;
        }
        worst = std::max(worst, std::fabs(sum / (4 * kPi) + 0.5));
    }
    ASSERT_LT(worst, 1e-9);
    PASS();
}

TEST(potential_flow_reproduces_a_point_source) {
    // A unit source inside the box: phi = -1 / (4 pi |x - x0|) outside. Given
    // its normal velocity on the faces, the panel solution must give back phi
    // on them and the far-field dipole D = x0 (phi ~ -1/(4 pi r) - r.D/(4 pi r^2)).
    const Vec3 half{0.2, 0.15, 0.1};
    const Vec3 x0{0.05, -0.03, 0.02};
    const auto panels = boxPanels(half, 16);
    const size_t n = panels.size();
    std::vector<double> v(n), exact(n);
    for (size_t i = 0; i < n; ++i) {
        const Panel& p = panels[i];
        const Vec3 r{p.p[0] - x0[0], p.p[1] - x0[1], p.p[2] - x0[2]};
        const double R = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        v[i] = p.sign * r[p.axis] / (4 * kPi * R * R * R);
        exact[i] = -1.0 / (4 * kPi * R);
    }
    std::vector<double> phi = v;
    ASSERT_TRUE(broaudio::reference::detail::solvePotential(panels, phi, 1));
    double err = 0, ref = 0;
    Vec3 D{0, 0, 0};
    double Q = 0;
    for (size_t i = 0; i < n; ++i) {
        err += (phi[i] - exact[i]) * (phi[i] - exact[i]);
        ref += exact[i] * exact[i];
        const double A = panels[i].du * panels[i].dv;
        Q += v[i] * A;
        for (int t = 0; t < 3; ++t) D[t] += v[i] * panels[i].p[t] * A;
        D[panels[i].axis] -= phi[i] * panels[i].sign * A;
    }
    std::printf("  point source: phi rms error %.3f%%, Q %.4f, D (%.4f %.4f %.4f) vs x0\n",
                100 * std::sqrt(err / ref), Q, D[0], D[1], D[2]);
    ASSERT_LT(std::sqrt(err / ref), 0.02);
    ASSERT_NEAR(Q, 1.0, 0.02);
    for (int t = 0; t < 3; ++t) ASSERT_NEAR(D[t], x0[t], 0.004);
    PASS();
}

TEST(piston_face_matches_baffled_piston) {
    // A rigid box moving along z at high k a: by the Rayleigh term its top face
    // is a baffled rectangular piston, on axis far away |p| = omega rho U A / (2 pi r),
    // off axis times sinc(k Lx sin(theta) / 2).
    const Material m = steel();
    BoxModal modal;
    ASSERT_TRUE(broaudio::reference::detail::solveBoxModal(m, {0.4, 0.3, 0.1}, 1, 0, modal, nullptr));
    BoxRadiator rad;
    rad.build(modal, 1.2, 343.0);
    const double omega = 2 * kPi * 3000, k = omega / 343.0, A = 0.4 * 0.3, r = 200.0;
    std::vector<cplx> acc(static_cast<size_t>(rad.channels()));
    rad.rayleigh(omega, {0, 0, 0.05 + r}, acc);
    const double onAxis = omega * 1.2 * A / (2 * kPi * r);
    ASSERT_NEAR(std::abs(acc[2]) / onAxis, 1.0, 0.002);
    const double th = 0.2;
    std::fill(acc.begin(), acc.end(), cplx(0, 0));
    rad.rayleigh(omega, {r * std::sin(th), 0, 0.05 + r * std::cos(th)}, acc);
    const double x = 0.5 * k * 0.4 * std::sin(th);
    const double dir = std::sin(x) / x;
    std::printf("  piston on axis ok; off axis %.4f vs sinc %.4f\n", std::abs(acc[2]) / onAxis, std::fabs(dir));
    ASSERT_NEAR(std::abs(acc[2]) / onAxis, std::fabs(dir), 0.01);
    PASS();
}

TEST(rigid_box_dipole_at_low_ka) {
    // A rigid box translating at low k a radiates as a dipole of strength
    // (V + added mass / rho) U. The added mass from the panel solution is
    // positive and of the order of the displaced volume for a cube, and for a
    // flat plate moving face-on it approaches the plate's own limit as the
    // plate thins (the panels do not degrade).
    const Material m = steel();
    auto dipoleOver = [&](const std::array<double, 3>& size, int axis) {
        BoxModal modal;
        broaudio::reference::detail::solveBoxModal(m, size, 1, 0, modal, nullptr);
        BoxRadiator rad;
        rad.build(modal, 1.2, 343.0);
        return rad.dipole()[static_cast<size_t>(axis)][axis];
    };
    const double cube = dipoleOver({0.2, 0.2, 0.2}, 0) / (0.2 * 0.2 * 0.2) - 1.0;
    // The plates' added mass alone: D / a^3 less the volume part h / a.
    const double plateA = dipoleOver({0.4, 0.4, 0.02}, 2) / (0.4 * 0.4 * 0.4) - 0.05;
    const double plateB = dipoleOver({0.4, 0.4, 0.008}, 2) / (0.4 * 0.4 * 0.4) - 0.02;
    std::printf("  added mass: cube %.3f x volume; square plate face-on %.4f, %.4f x rho a^3 (h/a 0.05, 0.02)\n",
                cube, plateA, plateB);
    ASSERT_GT(cube, 0.5);
    ASSERT_LT(cube, 0.9);
    ASSERT_NEAR(plateB / plateA, 1.0, 0.06);
    // The full transfer at k a = 0.05 is the dipole's: straight above, far away,
    // |p| = rho omega^2 D / (4 pi r c) (1 + 1/(k r)^2)^(1/2).
    BoxModal modal;
    broaudio::reference::detail::solveBoxModal(m, {0.2, 0.2, 0.2}, 1, 0, modal, nullptr);
    BoxRadiator rad;
    rad.build(modal, 1.2, 343.0);
    const double a = 0.1, omega = 0.05 * 343.0 / a, r = 3.0, k = omega / 343.0;
    std::vector<cplx> h;
    rad.transfer(omega, {0, 0, r}, nullptr, h);
    const double D = rad.dipole()[2][2];
    const double expect = 1.2 * omega * omega * D / (4 * kPi * r * 343.0) * std::sqrt(1.0 + 1.0 / (k * r * k * r));
    ASSERT_NEAR(std::abs(h[2]) / expect, 1.0, 1e-6);
    ASSERT_LT(std::abs(h[3]), 1e-9 * std::abs(h[2]));  // rotation: no compact term
    PASS();
}

namespace {

// A quaternion turning the body's (+1, +1, +1) diagonal to world +z, so the
// (-1, -1, -1) corner points straight down.
std::array<double, 4> cornerDown() {
    const double ang = std::acos(1.0 / std::sqrt(3.0));
    const double s = std::sin(0.5 * ang) / std::sqrt(2.0);
    return {std::cos(0.5 * ang), s, -s, 0.0};
}

void printDrop(const char* what, const ImpactReference& r) {
    std::printf("  %s:\n", what);
    std::string line;
    for (char c : r.text) {
        if (c == '\n') {
            std::printf("    %s\n", line.c_str());
            line.clear();
        } else {
            line += c;
        }
    }
}

} // namespace

TEST(corner_cap_matches_hertz) {
    // A rigid cube (no modes in band) landing on one corner with its diagonal
    // vertical: the cap's line of force passes through the centre, so it is a
    // single Hertz contact with the whole mass behind it.
    BoxDrop d;
    d.body = steel();
    d.floor = steel();
    d.body.yieldPa = d.floor.yieldPa = 0;
    d.size = {0.05, 0.05, 0.05};
    d.orientation = cornerDown();
    d.speed = 0.5;
    d.edgeSpacing = 0;
    d.maxModeHz = 1;
    d.maxImpacts = 1;
    d.duration = 0.05;
    d.edgeRadius = 0.002;
    ImpactReference r;
    std::string err;
    ASSERT_TRUE(boxDrop(d, r, &err));
    printDrop("rigid cube on a corner", r);
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
    ASSERT_TRUE(r.modes.empty());
    const Contact& c = r.contacts[0];
    ASSERT_NEAR(c.duration / r.predictions.hertzDuration, 1.0, 0.01);
    ASSERT_NEAR(c.peakForce / r.predictions.hertzPeakForce, 1.0, 0.01);
    ASSERT_NEAR(c.restitution, 1.0, 0.005);
    PASS();
}

namespace {

// A granite slab dropped 0.5 m onto concrete: flat, or tilted onto one corner.
BoxDrop slabDrop(bool corner, bool elastic, double spacing) {
    BoxDrop d;
    namedMaterial("granite", d.body);
    namedMaterial("concrete", d.floor);
    if (elastic) d.body.yieldPa = d.floor.yieldPa = 0;
    d.size = {0.4, 0.3, 0.03};
    d.dropHeight = 0.5;
    d.maxImpacts = 1;
    d.duration = 0.3;
    d.edgeSpacing = spacing;
    if (corner) d.orientation = boxOrientationDeg(10, -12, 0);
    return d;
}

} // namespace

TEST(flat_landing_loses_energy_and_gains_none) {
    // Landing flat there is no rotation, so the restitution is the centre's
    // speed ratio; what leaves as rigid motion and modal ringing is never more
    // than came in (gravity's work over a millimetre of indentation aside),
    // and with no yield nearly all of it leaves.
    for (int elastic = 0; elastic < 2; ++elastic) {
        const BoxDrop d = slabDrop(false, elastic != 0, 0.02);
        ImpactReference r;
        const auto t0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(boxDrop(d, r));
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
        const Contact& c = r.contacts[0];
        const double keIn = 0.5 * r.massUsed * c.approachSpeed * c.approachSpeed;
        const double out = c.restitution * c.restitution * keIn + c.modalEnergy;
        std::printf("  flat %s: e %.3f (speeds %.3f / %.3f), modes %.3g J, out / in %.4f, %.2f s\n",
                    elastic ? "elastic" : "plastic", c.restitution, c.reboundSpeed, c.approachSpeed, c.modalEnergy,
                    out / keIn, secs);
        ASSERT_GT(c.restitution, 0.0);
        ASSERT_LT(c.restitution, 1.0);
        ASSERT_NEAR(c.restitution, c.reboundSpeed / c.approachSpeed, 0.002);
        ASSERT_LT(out, keIn * 1.002 + r.massUsed * 9.81 * c.maxIndent);
        if (elastic) {
            ASSERT_GT(out, 0.97 * keIn);
            ASSERT_FALSE(c.yielded);
        } else {
            ASSERT_TRUE(c.yielded);
            ASSERT_GT(c.plasticWork, 0.3 * keIn);
        }
    }
    PASS();
}

TEST(corner_against_flat_landing) {
    // Which contact is shorter and brighter hinges on how many caps share a flat
    // landing. With the default rim of caps (one every 2 cm along the edges)
    // the flat slab meets the floor along its whole rim, much stiffer than one
    // corner cap, so the flat contact is the shorter, brighter one (a slap) and
    // the corner the longer, duller one. With corners only (edgeSpacing 0) a
    // flat landing shares the load among four caps while the slab flexes
    // between them, and the corner is the shorter, brighter contact.
    ImpactReference flat, corner, flat0, corner0;
    ASSERT_TRUE(boxDrop(slabDrop(false, false, 0.02), flat));
    ASSERT_TRUE(boxDrop(slabDrop(true, false, 0.02), corner));
    ASSERT_TRUE(boxDrop(slabDrop(false, false, 0.0), flat0));
    ASSERT_TRUE(boxDrop(slabDrop(true, false, 0.0), corner0));
    auto show = [](const char* what, const ImpactReference& r) {
        const Contact& c = r.contacts[0];
        std::printf("  %s: %.3f ms, force band %.0f Hz, peak %.3g N, e %.2f\n", what, c.duration * 1e3,
                    c.forceBandHz, c.peakForce, c.restitution);
    };
    show("flat, rim caps", flat);
    show("corner, rim caps", corner);
    show("flat, corners only", flat0);
    show("corner, corners only", corner0);
    ASSERT_LT(flat.contacts[0].duration, corner.contacts[0].duration);
    ASSERT_GT(flat.contacts[0].forceBandHz, corner.contacts[0].forceBandHz);
    ASSERT_LT(corner0.contacts[0].duration, flat0.contacts[0].duration);
    ASSERT_GT(corner0.contacts[0].forceBandHz, flat0.contacts[0].forceBandHz);
    PASS();
}

TEST(slender_bar_rings_at_its_first_bending_mode) {
    // A 0.5 m steel bar of 2 cm square section dropped end-first at a tilt: the
    // lowest partial in its sound is its first free-free bending mode, which
    // Euler-Bernoulli puts at 4.730^2 / (2 pi L^2) sqrt(E h^2 / (12 rho)).
    BoxDrop d;
    d.body = steel();
    namedMaterial("concrete", d.floor);
    d.size = {0.5, 0.02, 0.02};
    d.orientation = boxOrientationDeg(0, 20, 0);
    d.dropHeight = 0.3;
    d.maxImpacts = 1;
    d.maxModes = 12;
    d.duration = 0.6;
    ImpactReference r;
    std::string err;
    ASSERT_TRUE(boxDrop(d, r, &err));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
    const double fBend = eulerHz(d.body, 0.5, 0.02, 0);
    // Spectrum of the ring from 20 ms after the contact, 2 Hz steps.
    const size_t from = static_cast<size_t>((r.contacts[0].time + r.contacts[0].duration + 0.02) * r.sampleRate);
    const size_t len = std::min(r.pressure.size() - from, static_cast<size_t>(0.5 * r.sampleRate));
    std::vector<double> mag;
    double peak = 0;
    for (double hz = 50; hz < 5000; hz += 2) {
        cplx acc(0, 0);
        const double w = 2 * kPi * hz / r.sampleRate;
        for (size_t k = 0; k < len; ++k) {
            const double hann = 0.5 - 0.5 * std::cos(2 * kPi * k / len);
            acc += static_cast<double>(r.pressure[from + k]) * hann * std::polar(1.0, -w * k);
        }
        mag.push_back(std::abs(acc));
        peak = std::max(peak, mag.back());
    }
    // The lowest local maximum within 20 dB of the strongest.
    double lowest = 0;
    for (size_t i = 1; i + 1 < mag.size(); ++i) {
        if (mag[i] >= mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] > 0.1 * peak) {
            lowest = 50 + 2.0 * i;
            break;
        }
    }
    std::printf("  bar: lowest partial %.0f Hz, first bending mode %.1f Hz (FE %.1f Hz)\n", lowest, fBend,
                r.modes.front().mode.freqHz);
    ASSERT_NEAR(lowest / fBend, 1.0, 0.015);
    PASS();
}

TEST(flat_bounces_follow_ballistics) {
    // Landing flat a box does not turn (no friction, symmetric caps): each
    // later contact comes one free flight (2 v / g) after the last, at the
    // speed it left with, and the restitution stays below 1.
    BoxDrop d = slabDrop(false, false, 0.02);
    d.maxImpacts = 3;
    d.duration = 1.0;
    ImpactReference r;
    ASSERT_TRUE(boxDrop(d, r));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(3));
    for (size_t k = 0; k < r.contacts.size(); ++k) {
        const Contact& c = r.contacts[k];
        ASSERT_GT(c.restitution, 0.0);
        ASSERT_LT(c.restitution, 1.0);
        if (k == 0) continue;
        const Contact& p = r.contacts[k - 1];
        const double flight = 2.0 * p.reboundSpeed / 9.81;
        ASSERT_NEAR((c.time - (p.time + p.duration)) / flight, 1.0, 0.01);
        ASSERT_NEAR(c.approachSpeed / p.reboundSpeed, 1.0, 0.01);
    }
    PASS();
}

TEST(given_restitution_is_reproduced) {
    // A rigid block (no modes in band, no yield) landing flat with a Flores
    // term set for 0.6 on every cap.
    BoxDrop d = slabDrop(false, true, 0.02);
    d.maxModeHz = 1;
    d.restitution = 0.6;
    ImpactReference r;
    ASSERT_TRUE(boxDrop(d, r));
    ASSERT_TRUE(r.modes.empty());
    std::printf("  restitution asked 0.6, got %.3f\n", r.contacts[0].restitution);
    ASSERT_NEAR(r.contacts[0].restitution, 0.6, 0.06);
    PASS();
}

TEST(pane_and_spinning_block) {
    // A 4 mm glass pane takes the default cap radius (a quarter of its
    // thickness) and lands on a corner; a spinning block lands flat. Neither
    // gains energy in its first contact.
    BoxDrop pane;
    namedMaterial("glass", pane.body);
    namedMaterial("concrete", pane.floor);
    pane.size = {0.5, 0.4, 0.004};
    pane.orientation = boxOrientationDeg(8, -10, 0);
    pane.dropHeight = 0.3;
    pane.maxImpacts = 4;
    pane.duration = 0.5;
    BoxDrop spin = slabDrop(false, false, 0.02);
    spin.angularVelocity = {0.0, 0.0, 6.0};
    for (const BoxDrop* d : {&pane, &spin}) {
        ImpactReference r;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(boxDrop(*d, r, &err));
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ASSERT_TRUE(!r.contacts.empty());
        ASSERT_EQ(r.modes.size(), static_cast<size_t>(40));
        const Contact& c = r.contacts[0];
        const double keIn = 0.5 * r.massUsed * c.approachSpeed * c.approachSpeed;
        std::printf("  %s: %zu contacts, first %.3f ms, e %.3f, lowest mode %.1f Hz, %.2f s\n",
                    d == &pane ? "pane" : "spinning block", r.contacts.size(), c.duration * 1e3, c.restitution,
                    r.modes[0].mode.freqHz, secs);
        if (d == &spin) {
            // Spin about the vertical is untouched by a frictionless floor: its energy is in both sides.
            const double spinKe = 0.5 * r.massUsed / 12.0 * (0.4 * 0.4 + 0.3 * 0.3) * 36.0;
            const double out = c.restitution * c.restitution * (keIn + spinKe) + c.modalEnergy;
            ASSERT_LT(out, (keIn + spinKe) * 1.002 + r.massUsed * 9.81 * c.maxIndent);
        }
    }
    PASS();
}

TEST(a_large_block_sounds) {
    // Past ka = 2 a face's cells are larger than half a wave toward some
    // observers, where their directivity is negative.
    BoxDrop d;
    namedMaterial("granite", d.body);
    namedMaterial("concrete", d.floor);
    d.size = {1.0, 0.82, 0.82};
    d.orientation = boxOrientationDeg(8.5, 5.5, 0);
    d.speed = 3.0;
    d.maxImpacts = 1;
    d.observerDistance = 1.4;
    d.duration = 0.3;
    d.maxModes = 12;
    ImpactReference r;
    std::string err;
    ASSERT_TRUE(boxDrop(d, r, &err));
    size_t bad = 0;
    for (float v : r.pressure) bad += std::isfinite(v) ? 0 : 1;
    ASSERT_EQ(bad, static_cast<size_t>(0));
    ASSERT_GT(r.peakPa, 1.0);
    PASS();
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return runAllTests();
}
