// The box impact reference (include/broaudio/reference/box.h) against
// published and closed-form results: free-free beam bending (Euler-Bernoulli,
// with the Timoshenko trend for a stocky bar), the NAFEMS free thin square
// plate, Lame's exact mode of a cube.

#include "test_harness.h"

#include <broaudio/reference/box.h>

#include <algorithm>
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

// Free-free Euler-Bernoulli roots beta_n L of cos(bL) cosh(bL) = 1
// (Blevins, "Formulas for Natural Frequency and Mode Shape", table 8-1).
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
    // 10 m x 10 m x 0.05 m plate, E 200 GPa, nu 0.3, rho 8000: 1.622, 2.360,
    // 2.922, 4.233, 4.233 Hz. In Leissa's parameter lambda = omega a^2 sqrt(rho h / D)
    // the first three are 13.468, 19.596, 24.270.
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
    ASSERT_LT(s.seconds, 3.0);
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

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return runAllTests();
}
