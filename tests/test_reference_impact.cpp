// The impact reference (include/broaudio/reference/impact.h) against closed
// forms: the sphere's breathing and n = 2 mode roots, Hertz's contact time
// and peak force with a restitution of 1, Thornton's elastic-plastic
// restitution, and the compact-dipole pressure of a slow, soft impact.

#include "test_harness.h"

#include <broaudio/reference/impact.h>

#include <algorithm>
#include <cmath>
#include <numbers>

using namespace broaudio::reference;

namespace {

constexpr double kPi = std::numbers::pi;

Material poissonQuarter() {
    Material m;
    m.name = "test";
    m.youngPa = 100e9;
    m.poisson = 0.25;
    m.density = 5000;
    m.lossFactor = 0.001;
    return m;
}

double shearSpeed(const Material& m) { return std::sqrt(m.youngPa / (2.0 * (1.0 + m.poisson)) / m.density); }

// A sphere drop with no modes in band and no yield, for the Hertz checks.
SphereDrop elasticDrop() {
    SphereDrop d;
    namedMaterial("steel", d.sphere);
    namedMaterial("steel", d.floor);
    d.sphere.yieldPa = d.floor.yieldPa = 0;
    d.radius = 0.02;
    d.speed = 1.0;
    d.duration = 0.05;
    d.maxModeHz = 10;  // the lowest mode of a 2 cm steel ball is ~80 kHz anyway
    return d;
}

} // namespace

TEST(breathing_mode_root) {
    // n = 0 with lambda = mu: tan y = 4y / (4 - 3y^2), y = omega a / c_p; x = y sqrt(3).
    double lo = 2.3, hi = 2.8;
    auto f = [](double y) { return std::tan(y) - 4.0 * y / (4.0 - 3.0 * y * y); };
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        if ((f(mid) < 0) == (f(lo) < 0)) lo = mid;
        else hi = mid;
    }
    const double xExact = 0.5 * (lo + hi) * std::sqrt(3.0);
    const Material m = poissonQuarter();
    const double radius = 0.1;
    const auto modes = sphereModes(m, radius, 3.0 * shearSpeed(m) / radius);
    const SphereMode* breathing = nullptr;
    for (const SphereMode& s : modes) {
        if (s.degree == 0 && s.overtone == 0) breathing = &s;
    }
    ASSERT_TRUE(breathing != nullptr);
    ASSERT_NEAR(breathing->shearKa, xExact, 1e-4);
    ASSERT_GT(breathing->modalMass, 0.0);
    PASS();
}

TEST(lowest_mode_is_lamb_n2) {
    // Lamb: for Poisson's ratio 1/4 the gravest spheroidal mode is n = 2 at omega a / c_s = 2.640.
    const Material m = poissonQuarter();
    const double radius = 0.25;
    const auto modes = sphereModes(m, radius, 3.0 * shearSpeed(m) / radius);
    ASSERT_TRUE(!modes.empty());
    ASSERT_EQ(modes.front().degree, 2);
    ASSERT_NEAR(modes.front().shearKa, 2.640, 0.003);
    // Modal mass of the n = 2 mode normalised to U(a) = 1 is a fraction of the sphere's mass.
    const double sphereMass = m.density * 4.0 / 3.0 * kPi * radius * radius * radius;
    ASSERT_GT(modes.front().modalMass, 0.01 * sphereMass);
    ASSERT_LT(modes.front().modalMass, sphereMass);
    PASS();
}

TEST(hertz_elastic_contact) {
    const SphereDrop d = elasticDrop();
    ImpactReference r;
    std::string err;
    ASSERT_TRUE(sphereDrop(d, r, &err));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
    const Contact& c = r.contacts[0];
    ASSERT_NEAR(c.duration / r.predictions.hertzDuration, 1.0, 0.01);
    ASSERT_NEAR(c.peakForce / r.predictions.hertzPeakForce, 1.0, 0.01);
    ASSERT_NEAR(c.restitution, 1.0, 0.005);
    ASSERT_FALSE(c.yielded);
    ASSERT_TRUE(r.modes.empty());
    PASS();
}

TEST(thornton_restitution) {
    SphereDrop d = elasticDrop();
    d.floor.yieldPa = 1.0e9;
    d.speed = 2.0;
    ImpactReference r;
    ASSERT_TRUE(sphereDrop(d, r));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
    const Contact& c = r.contacts[0];
    ASSERT_TRUE(c.yielded);
    // Thornton (1997), eq. 34.
    const double q = r.predictions.yieldSpeed / d.speed;
    ASSERT_LT(q, 1.0);
    const double eTh = std::sqrt(6.0 * std::sqrt(3.0) / 5.0) * std::sqrt(1.0 - q * q / 6.0) *
                       std::pow(q / (q + 2.0 * std::sqrt(6.0 / 5.0 - q * q / 5.0)), 0.25);
    ASSERT_NEAR(c.restitution, eTh, 0.02 * eTh);
    ASSERT_GT(c.duration, r.predictions.hertzDuration);
    ASSERT_GT(c.plasticWork, 0.0);
    PASS();
}

TEST(given_restitution_is_reproduced) {
    SphereDrop d = elasticDrop();
    d.restitution = 0.6;
    ImpactReference r;
    ASSERT_TRUE(sphereDrop(d, r));
    ASSERT_NEAR(r.contacts[0].restitution, 0.6, 0.06);
    PASS();
}

TEST(plastic_bounces_follow_ballistics) {
    // Stone onto concrete: every contact is plastic and leaves a dent. Each
    // later contact comes one free flight (2 v / g) after the last, at the
    // speed it left with, and none gains energy.
    SphereDrop d;
    namedMaterial("granite", d.sphere);
    namedMaterial("concrete", d.floor);
    d.radius = 0.1;
    d.dropHeight = 1.0;
    d.maxImpacts = 3;
    d.duration = 1.5;
    d.maxModeHz = 100;
    ImpactReference r;
    ASSERT_TRUE(sphereDrop(d, r));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(3));
    for (size_t k = 0; k < r.contacts.size(); ++k) {
        const Contact& c = r.contacts[k];
        ASSERT_TRUE(c.yielded);
        ASSERT_GT(c.restitution, 0.0);
        ASSERT_LT(c.restitution, 1.0);
        if (k == 0) continue;
        const Contact& p = r.contacts[k - 1];
        const double flight = 2.0 * p.reboundSpeed / 9.81;
        ASSERT_NEAR(c.time - (p.time + p.duration), flight, 0.01 * flight);
        ASSERT_NEAR(c.approachSpeed, p.reboundSpeed, 0.01 * p.reboundSpeed);
    }
    PASS();
}

TEST(mode_budget_keeps_the_lowest) {
    // A soft, large sphere: hundreds of modes under 22 kHz. A budget of 12
    // keeps exactly the 12 lowest the full search finds.
    SphereDrop d;
    namedMaterial("rubber", d.sphere);
    namedMaterial("concrete", d.floor);
    d.radius = 0.1;
    d.speed = 1.0;
    d.duration = 0.1;
    d.maxModes = 12;
    ImpactReference r;
    ASSERT_TRUE(sphereDrop(d, r));
    ASSERT_EQ(r.modes.size(), static_cast<size_t>(12));
    const std::vector<SphereMode> all = sphereModes(d.sphere, d.radius, 3.0 * r.modes.back().mode.freqHz);
    ASSERT_GT(all.size(), static_cast<size_t>(12));
    for (size_t i = 0; i < 12; ++i) ASSERT_NEAR(r.modes[i].mode.freqHz, all[i].freqHz, 1e-6 * all[i].freqHz);
    PASS();
}

TEST(compact_dipole_pressure) {
    // A soft rubber ball: a ~2 ms contact, so the sphere is acoustically small
    // and its pressure is the dipole's rho a^3 cos(theta) / (2 r) (a_dot / c + a / r)
    // at the retarded time, in free field straight above.
    SphereDrop d;
    namedMaterial("rubber", d.sphere);
    namedMaterial("steel", d.floor);
    d.radius = 0.02;
    d.speed = 1.0;
    d.duration = 0.05;
    d.maxModeHz = 10;
    d.floorMirror = false;
    d.observerDistance = 2.0;
    d.observerElevationDeg = 90;
    ImpactReference r;
    ASSERT_TRUE(sphereDrop(d, r));
    ASSERT_EQ(r.contacts.size(), static_cast<size_t>(1));
    ASSERT_TRUE(r.contacts[0].duration > 1e-3);
    // Predicted from the force history at the internal rate, then sampled at the output rate.
    const double rate = r.forceRate, m = r.massUsed, a = d.radius, rr = d.observerDistance - a;
    const double c = d.soundSpeed, rho = d.airDensity;
    const size_t n = r.force.size();
    double predPeak = 0;
    for (size_t k = 1; k + 1 < n; ++k) {
        const double acc = r.force[k] / m;
        const double jerk = (r.force[k + 1] - r.force[k - 1]) * rate / (2.0 * m);
        predPeak = std::max(predPeak, std::fabs(rho * a * a * a / (2.0 * rr) * (jerk / c + acc / rr)));
    }
    double simPeak = 0;
    for (float v : r.rigid) simPeak = std::max(simPeak, static_cast<double>(std::fabs(v)));
    ASSERT_NEAR(simPeak / predPeak, 1.0, 0.1);
    ASSERT_GT(r.rigidEnergyShare, 0.99);
    PASS();
}

TEST(rejects_bad_specs) {
    SphereDrop d = elasticDrop();
    ImpactReference r;
    std::string err;
    d.radius = 0;
    ASSERT_FALSE(sphereDrop(d, r, &err));
    ASSERT_FALSE(err.empty());
    d = elasticDrop();
    d.speed = 0;
    ASSERT_FALSE(sphereDrop(d, r, &err));
    d = elasticDrop();
    d.observerDistance = 0.01;
    ASSERT_FALSE(sphereDrop(d, r, &err));
    Material unknown;
    ASSERT_FALSE(namedMaterial("unobtainium", unknown));
    ASSERT_TRUE(namedMaterial("stone", unknown));
    ASSERT_TRUE(unknown.name == "granite");
    PASS();
}

int main() { return runAllTests(); }
