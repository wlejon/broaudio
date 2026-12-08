// The box drop's motion (include/broaudio/reference/box.h).
//
// The state is the body's centre and velocity, its orientation (a unit
// quaternion, body to world) and body-frame angular velocity, plus every
// mode's coordinate and velocity (unit modal mass). Each cap k sits at body
// point P_k; its height is the centre's plus n . (P_k + u_k), n the floor
// normal in the body frame and u_k = sum_j phi_j(P_k) q_j the modes'
// displacement there. Its Thornton force pushes the centre up, torques the
// body about its centre and drives mode j by (phi_j(P_k) . n) F_k.
//
// Away from the floor the modes advance by their exact damped step and the
// rigid motion by one RK4 step per internal sample (8 x the output rate).
// Near and in contact everything advances together by RK4 at substeps of the
// internal sample sized from the active caps' stiffness and the highest mode
// (0.3 / sqrt(Lambda) with Lambda = w_max^2 + sum k_c (1/m + |r x z|^2 / I_min
// + sum_j (phi_j . n)^2)), each cap's loading history frozen across a step's
// stages as in the sphere drop.

#include "ref_box_internal.h"

#include <cstdio>

namespace broaudio::reference::detail {

namespace {

constexpr double kGravity = 9.81;
constexpr int kOversample = 8;
constexpr double kHoldTime = 2e-4;  // no cap touching for this long ends a contact

double effectiveModulus(const Material& a, const Material& b) {
    return 1.0 / ((1.0 - a.poisson * a.poisson) / a.youngPa + (1.0 - b.poisson * b.poisson) / b.youngPa);
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char buf[512];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

struct Cap {
    Vec3 p{};
    CapLaw law;
    bool touching = false;
};

struct ModeState {
    double omega = 0, c = 0, sigma = 0, omegaD = 0;
    cplx lambda, stepFactor, transfer;
    double q = 0, qd = 0;
    cplx amplitude() const { return cplx(q, -(qd + sigma * q) / omegaD); }
};

} // namespace

bool simulateBoxDrop(const BoxDrop& spec, const BoxModal& modal, const BoxRadiator& rad, ImpactReference& out,
                     BoxRun& run, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    const Material& bm = spec.body;
    const Material& fm = spec.floor;
    if (!(fm.youngPa > 0 && fm.density > 0 && fm.poisson > -1 && fm.poisson < 0.5)) {
        return fail("the floor needs a positive Young's modulus and density and a Poisson's ratio in (-1, 0.5)");
    }
    if (!(bm.lossFactor > 0 && bm.lossFactor < 1)) return fail("the body's loss factor must be in (0, 1)");
    if (spec.sampleRate < 8000 || spec.sampleRate > 192000) return fail("sampleRate must be 8000..192000");
    if (!(spec.duration > 0.01 && spec.duration <= 30)) return fail("duration must be in (0.01, 30] s");
    const double v0 = spec.dropHeight > 0 ? std::sqrt(2.0 * kGravity * spec.dropHeight) : spec.speed;
    if (!(v0 > 0 && v0 < 1000)) return fail("give a positive speed or dropHeight");
    const Vec3 half = modal.half;
    const double minHalf = std::min({half[0], half[1], half[2]});
    const double capR = capRadius(spec);
    if (!(spec.edgeRadius >= 0 && capR <= minHalf)) {
        return fail("edgeRadius must be >= 0 (0 = automatic) and at most half the smallest dimension");
    }
    if (!(spec.edgeSpacing >= 0)) return fail("edgeSpacing must be >= 0");
    if (!(spec.observerDistance > 0)) return fail("observerDistance must be positive");
    if (!(spec.observerElevationDeg > 0 && spec.observerElevationDeg <= 90)) {
        return fail("observerElevationDeg must be in (0, 90]");
    }
    Quat q0 = spec.orientation;
    {
        const double n = std::sqrt(q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]);
        if (!(n > 0)) return fail("orientation must be a nonzero quaternion");
        for (double& v : q0) v /= n;
    }

    const double volume = 8.0 * half[0] * half[1] * half[2];
    const double materialMass = bm.density * volume;
    const double m = spec.mass > 0 ? spec.mass : materialMass;
    const Vec3 L{2 * half[0], 2 * half[1], 2 * half[2]};
    const Vec3 inertia{m / 12.0 * (L[1] * L[1] + L[2] * L[2]), m / 12.0 * (L[0] * L[0] + L[2] * L[2]),
                       m / 12.0 * (L[0] * L[0] + L[1] * L[1])};
    const double iMin = std::min({inertia[0], inertia[1], inertia[2]});
    const double es = effectiveModulus(bm, fm);
    double py = 0;
    if (bm.yieldPa > 0) py = bm.yieldPa;
    if (fm.yieldPa > 0) py = py > 0 ? std::min(py, fm.yieldPa) : fm.yieldPa;
    const double e = spec.restitution;

    // Caps: the 8 corners, then evenly spaced points inside each of the 12 edges.
    std::vector<Cap> caps;
    for (int s = 0; s < 8; ++s) {
        Cap c;
        c.p = {(s & 1 ? 1 : -1) * half[0], (s & 2 ? 1 : -1) * half[1], (s & 4 ? 1 : -1) * half[2]};
        caps.push_back(c);
    }
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, cc = (a + 2) % 3;
        const int inner = spec.edgeSpacing > 0
            ? std::clamp(static_cast<int>(std::lround(L[a] / spec.edgeSpacing)) - 1, 0, 63) : 0;
        for (int sb = -1; sb <= 1; sb += 2) {
            for (int sc = -1; sc <= 1; sc += 2) {
                for (int i = 1; i <= inner; ++i) {
                    Cap c;
                    c.p[a] = -half[a] + i * L[a] / (inner + 1);
                    c.p[b] = sb * half[b];
                    c.p[cc] = sc * half[cc];
                    caps.push_back(c);
                }
            }
        }
    }
    for (Cap& c : caps) c.law.init(es, capR, py);
    const size_t ncap = caps.size();

    // Modes and their shapes at the caps.
    const size_t nm = modal.modes.size();
    std::vector<ModeState> modes(nm);
    const int rate = spec.sampleRate;
    const double fsInt = static_cast<double>(rate) * kOversample;
    const double dt = 1.0 / fsInt;
    double omegaMax = 0;
    for (size_t j = 0; j < nm; ++j) {
        ModeState& ms = modes[j];
        ms.omega = modal.modes[j].omega;
        ms.c = bm.lossFactor * ms.omega;
        ms.sigma = 0.5 * ms.c;
        ms.omegaD = std::sqrt(ms.omega * ms.omega - ms.sigma * ms.sigma);
        ms.lambda = cplx(-ms.sigma, ms.omegaD);
        ms.stepFactor = std::exp(ms.lambda * dt);
        omegaMax = std::max(omegaMax, ms.omega);
    }
    std::vector<Vec3> phi(ncap * nm);
    std::vector<double> phiMax(nm, 0.0);
    for (size_t k = 0; k < ncap; ++k) {
        for (size_t j = 0; j < nm; ++j) {
            const Vec3 u = modal.displacement(modal.modes[j], caps[k].p);
            phi[k * nm + j] = u;
            phiMax[j] = std::max(phiMax[j], std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]));
        }
    }

    // Pose at first touch: the lowest cap a short pre-roll above the floor.
    const double preRoll = 0.002;
    const std::array<double, 9> r0 = quatMatrix(q0);
    double minZ = 1e300;
    size_t firstCap = 0;
    for (size_t k = 0; k < ncap; ++k) {
        const double z = mulM(r0, caps[k].p)[2];
        if (z < minZ) {
            minZ = z;
            firstCap = k;
        }
    }
    const size_t ns = 13 + 2 * nm;
    std::vector<double> y(ns, 0.0);
    y[2] = -minZ + v0 * preRoll;
    y[5] = -v0;
    for (int t = 0; t < 4; ++t) y[6 + t] = q0[static_cast<size_t>(t)];
    {
        const Vec3 wb = mulMT(r0, spec.angularVelocity);
        for (int t = 0; t < 3; ++t) y[10 + t] = wb[static_cast<size_t>(t)];
    }

    // Observer: from the floor point under the centre at first touch.
    {
        const double el = spec.observerElevationDeg * kPi / 180.0, az = spec.observerAzimuthDeg * kPi / 180.0;
        const double D = spec.observerDistance;
        run.observer = {D * std::cos(el) * std::cos(az), D * std::cos(el) * std::sin(az), D * std::sin(el)};
        run.image = {run.observer[0], run.observer[1], -run.observer[2]};
        run.mirror = spec.floorMirror;
        const double toCentre = std::hypot(run.observer[0], run.observer[1], run.observer[2] - (-minZ));
        const double reach = std::sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]);
        if (toCentre < 1.05 * reach) return fail("the observer is inside (or touching) the box's bounding sphere");
    }

    // What physics predicts before simulating: Hertz for the first cap with the
    // body's effective mass there.
    Predictions& pr = out.predictions;
    pr.effectiveModulus = es;
    pr.materialMass = materialMass;
    pr.massRatio = m / materialMass;
    double mEff = m;
    {
        const Vec3 r = mulM(r0, caps[firstCap].p);
        const Vec3 rxn{r[1], -r[0], 0.0};  // r x z
        const Vec3 b = mulMT(r0, rxn);
        mEff = 1.0 / (1.0 / m + b[0] * b[0] / inertia[0] + b[1] * b[1] / inertia[1] + b[2] * b[2] / inertia[2]);
        const double R = capR;
        const CapLaw& law = caps[0].law;
        pr.hertzDuration = 2.868 * std::pow(mEff * mEff / (R * es * es * v0), 0.2);
        const double dmaxH = std::pow(15.0 * mEff * v0 * v0 / (16.0 * es * std::sqrt(R)), 0.4);
        pr.hertzPeakForce = law.kh * std::pow(dmaxH, 1.5);
        pr.hertzMeanPressure = pr.hertzPeakForce / (kPi * R * dmaxH);
        pr.yieldSpeed = py > 0 ? std::sqrt(16.0 * es * std::sqrt(R) * std::pow(law.dy, 2.5) / (15.0 * mEff)) : 0.0;
    }
    pr.lowestModeHz = nm ? modal.modes.front().omega / (2.0 * kPi) : 0.0;

    const size_t total = static_cast<size_t>(std::ceil(spec.duration * fsInt));
    run.fsInt = fsInt;
    run.total = total;
    run.modal.assign(total, 0.0);
    run.windows.clear();
    run.modePeak.assign(nm, 0.0);
    run.modeEnergySum.assign(nm, 0.0);
    run.modeEnergyAfterFirst.assign(nm, 0.0);
    run.modeSigma.resize(nm);
    for (size_t j = 0; j < nm; ++j) run.modeSigma[j] = modes[j].sigma;
    run.ramp = static_cast<size_t>(std::max(0.003, nm ? 10.0 / pr.lowestModeHz : 0.0) * fsInt);

    bool gravity = false;
    std::vector<size_t> active;
    std::vector<double> sk(nm), qm(nm);
    struct Push {
        double fz = 0;
        Vec3 tau{};
    };
    // Derivative of state s with the active caps; also the floor's push.
    auto deriv = [&](const std::vector<double>& s, std::vector<double>& d, Push& push) {
        Quat qq{s[6], s[7], s[8], s[9]};
        const double qn = std::sqrt(qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]);
        for (double& v : qq) v /= qn;
        const std::array<double, 9> R = quatMatrix(qq);
        const Vec3 nb{R[6], R[7], R[8]};
        const Vec3 wb{s[10], s[11], s[12]};
        const Vec3 ww = mulM(R, wb);
        push = Push{};
        std::fill(qm.begin(), qm.end(), 0.0);
        for (size_t k : active) {
            const Vec3 r = mulM(R, caps[k].p);
            double zm = 0, vm = 0;
            const Vec3* ph = &phi[k * nm];
            for (size_t j = 0; j < nm; ++j) {
                sk[j] = ph[j][0] * nb[0] + ph[j][1] * nb[1] + ph[j][2] * nb[2];
                zm += sk[j] * s[13 + j];
                vm += sk[j] * s[13 + nm + j];
            }
            const double z = s[2] + r[2] + zm;
            const double vz = s[5] + (ww[0] * r[1] - ww[1] * r[0]) + vm;
            const double f = caps[k].law.force(-z, -vz);
            if (f <= 0) continue;
            push.fz += f;
            push.tau[0] += r[1] * f;
            push.tau[1] -= r[0] * f;
            for (size_t j = 0; j < nm; ++j) qm[j] += sk[j] * f;
        }
        d[0] = s[3];
        d[1] = s[4];
        d[2] = s[5];
        d[3] = 0;
        d[4] = 0;
        d[5] = push.fz / m - (gravity ? kGravity : 0.0);
        d[6] = -0.5 * (qq[1] * wb[0] + qq[2] * wb[1] + qq[3] * wb[2]);
        d[7] = 0.5 * (qq[0] * wb[0] + qq[2] * wb[2] - qq[3] * wb[1]);
        d[8] = 0.5 * (qq[0] * wb[1] + qq[3] * wb[0] - qq[1] * wb[2]);
        d[9] = 0.5 * (qq[0] * wb[2] + qq[1] * wb[1] - qq[2] * wb[0]);
        const Vec3 tb = mulMT(R, push.tau);
        const Vec3 Iw{inertia[0] * wb[0], inertia[1] * wb[1], inertia[2] * wb[2]};
        const Vec3 gyro{wb[1] * Iw[2] - wb[2] * Iw[1], wb[2] * Iw[0] - wb[0] * Iw[2], wb[0] * Iw[1] - wb[1] * Iw[0]};
        for (int t = 0; t < 3; ++t) d[10 + t] = (tb[t] - gyro[t]) / inertia[t];
        for (size_t j = 0; j < nm; ++j) {
            d[13 + j] = s[13 + nm + j];
            d[13 + nm + j] = -modes[j].c * s[13 + nm + j] - modes[j].omega * modes[j].omega * s[13 + j] + qm[j];
        }
    };
    // A cap's indentation and approach rate in state s.
    auto capNow = [&](const std::vector<double>& s, size_t k, double& depth, double& vz) {
        Quat qq{s[6], s[7], s[8], s[9]};
        const double qn = std::sqrt(qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]);
        for (double& v : qq) v /= qn;
        const std::array<double, 9> R = quatMatrix(qq);
        const Vec3 nb{R[6], R[7], R[8]};
        const Vec3 ww = mulM(R, Vec3{s[10], s[11], s[12]});
        const Vec3 r = mulM(R, caps[k].p);
        double zm = 0, vm = 0;
        for (size_t j = 0; j < nm; ++j) {
            const Vec3& ph = phi[k * nm + j];
            const double sj = ph[0] * nb[0] + ph[1] * nb[1] + ph[2] * nb[2];
            zm += sj * s[13 + j];
            vm += sj * s[13 + nm + j];
        }
        depth = -(s[2] + r[2] + zm);
        vz = s[5] + (ww[0] * r[1] - ww[1] * r[0]) + vm;
    };
    auto rigidEnergy = [&](const std::vector<double>& s) {
        return 0.5 * m * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]) +
               0.5 * (inertia[0] * s[10] * s[10] + inertia[1] * s[11] * s[11] + inertia[2] * s[12] * s[12]);
    };
    auto modalEnergy = [&](const std::vector<double>& s) {
        double e2 = 0;
        for (size_t j = 0; j < nm; ++j) {
            const double qq = s[13 + j], vv = s[13 + nm + j];
            e2 += 0.5 * (vv * vv + modes[j].omega * modes[j].omega * qq * qq);
        }
        return e2;
    };

    std::vector<double> k1(ns), k2(ns), k3(ns), k4(ns), ys(ns);
    auto rk4 = [&](double h, Push& avg) {
        Push p1, p2, p3, p4;
        deriv(y, k1, p1);
        for (size_t q = 0; q < ns; ++q) ys[q] = y[q] + 0.5 * h * k1[q];
        deriv(ys, k2, p2);
        for (size_t q = 0; q < ns; ++q) ys[q] = y[q] + 0.5 * h * k2[q];
        deriv(ys, k3, p3);
        for (size_t q = 0; q < ns; ++q) ys[q] = y[q] + h * k3[q];
        deriv(ys, k4, p4);
        for (size_t q = 0; q < ns; ++q) y[q] += h / 6.0 * (k1[q] + 2 * k2[q] + 2 * k3[q] + k4[q]);
        const double qn = std::sqrt(y[6] * y[6] + y[7] * y[7] + y[8] * y[8] + y[9] * y[9]);
        for (int t = 6; t < 10; ++t) y[static_cast<size_t>(t)] /= qn;
        avg.fz = (p1.fz + 2 * p2.fz + 2 * p3.fz + p4.fz) / 6.0;
        for (int t = 0; t < 3; ++t) avg.tau[t] = (p1.tau[t] + 2 * p2.tau[t] + 2 * p3.tau[t] + p4.tau[t]) / 6.0;
    };

    bool inContact = false, done = false, windowOpen = false;
    int impacts = 0;
    double touchTime = 0, lastForce = -1, energyIn = 0, energyOut = 0, keIn = 0, keOut = 0, vzOut = 0, modalOut = 0;
    size_t lastForceSample = 0;
    Contact cur;
    double capPeak = 0;
    const double halfDiag = std::sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]);
    auto finishContact = [&]() {
        inContact = false;
        cur.duration = lastForce - cur.time;
        cur.reboundSpeed = std::max(0.0, vzOut);
        cur.restitution = keIn > 0 ? std::sqrt(std::max(0.0, keOut) / keIn) : 0.0;
        cur.modalEnergy = modalOut;
        cur.plasticWork = std::max(0.0, energyIn - energyOut);
        if (cur.contactRadius > 0) cur.meanPressure = capPeak / (kPi * cur.contactRadius * cur.contactRadius);
        if (impacts == 0) {
            for (size_t j = 0; j < nm; ++j) {
                const double qq = modes[j].q, vv = modes[j].qd;
                run.modeEnergyAfterFirst[j] = 0.5 * (vv * vv + modes[j].omega * modes[j].omega * qq * qq);
            }
        }
        out.contacts.push_back(cur);
        if (windowOpen) run.windows.back().contactEnd = lastForceSample;
        ++impacts;
        // Settled: not enough energy left to lift the centre 1/8 mm above its lowest resting height
        // or to bounce it 5 cm/s.
        const double avail = rigidEnergy(y) + m * kGravity * (y[2] - minHalf);
        if (avail < 0.5 * m * 0.05 * 0.05) {
            done = true;
        } else if (impacts >= spec.maxImpacts) {
            done = true;
            out.notes.push_back(fmt("stopped at maxImpacts (%.0f) with %.3g J of motion left: later contacts are "
                                    "not simulated",
                                    static_cast<double>(impacts), avail));
        }
    };

    for (size_t i = 0; i < total; ++i) {
        const double t = static_cast<double>(i) * dt;
        bool near = false;
        active.clear();
        if (!done) {
            double bound = 0;
            for (size_t j = 0; j < nm; ++j) bound += phiMax[j] * std::fabs(modes[j].q);
            // The lowest point moves at most |v| + |w| halfDiag.
            const double spin = std::sqrt(y[10] * y[10] + y[11] * y[11] + y[12] * y[12]);
            const double speed = std::sqrt(y[3] * y[3] + y[4] * y[4] + y[5] * y[5]) + spin * halfDiag;
            if (inContact || y[2] - halfDiag - bound < (speed + 1e-6) * dt * 4) {
                for (size_t j = 0; j < nm; ++j) {
                    y[13 + j] = modes[j].q;
                    y[13 + nm + j] = modes[j].qd;
                }
                Quat qq{y[6], y[7], y[8], y[9]};
                const std::array<double, 9> R = quatMatrix(qq);
                const Vec3 ww = mulM(R, Vec3{y[10], y[11], y[12]});
                for (size_t k = 0; k < ncap; ++k) {
                    const Vec3 r = mulM(R, caps[k].p);
                    const double z = y[2] + r[2];
                    const double vz = y[5] + (ww[0] * r[1] - ww[1] * r[0]);
                    if (caps[k].touching || z < (std::max(0.0, -vz) + 1e-6) * dt * 3 + bound) active.push_back(k);
                }
            }
            near = !active.empty() || inContact;
        }
        if (near && !windowOpen) {
            BoxWindow win;
            win.start = i;
            win.rot = quatMatrix(Quat{y[6], y[7], y[8], y[9]});
            win.centre = {y[0], y[1], y[2]};
            for (const ModeState& ms : modes) win.zStart.push_back(ms.amplitude());
            win.qd.resize(nm);
            // The modes' free ring from here on radiates at this pose.
            const Vec3 ob = mulMT(win.rot, Vec3{run.observer[0] - y[0], run.observer[1] - y[1], run.observer[2] - y[2]});
            const Vec3 ib = mulMT(win.rot, Vec3{run.image[0] - y[0], run.image[1] - y[1], run.image[2] - y[2]});
            std::vector<cplx> hh;
            for (size_t j = 0; j < nm; ++j) {
                rad.transfer(modes[j].omegaD, ob, run.mirror ? &ib : nullptr, hh);
                modes[j].transfer = std::conj(hh[6 + j]);
            }
            run.windows.push_back(std::move(win));
            windowOpen = true;
        }
        std::array<float, 6> acc{};
        if (near) {
            for (size_t j = 0; j < nm; ++j) {
                y[13 + j] = modes[j].q;
                y[13 + nm + j] = modes[j].qd;
            }
            // Substeps from the stiffest coupling the active caps can reach this sample.
            double lam = omegaMax * omegaMax;
            {
                Quat qq{y[6], y[7], y[8], y[9]};
                const std::array<double, 9> R = quatMatrix(qq);
                const Vec3 nb{R[6], R[7], R[8]};
                for (size_t k : active) {
                    double depth, vz;
                    capNow(y, k, depth, vz);
                    const double kc = caps[k].law.stiffness(std::max(depth, 0.0) + std::max(0.0, -vz) * dt);
                    if (kc <= 0) continue;
                    const Vec3 r = mulM(R, caps[k].p);
                    double g = 1.0 / m + (r[0] * r[0] + r[1] * r[1]) / iMin;
                    for (size_t j = 0; j < nm; ++j) {
                        const Vec3& ph = phi[k * nm + j];
                        const double sj = ph[0] * nb[0] + ph[1] * nb[1] + ph[2] * nb[2];
                        g += sj * sj;
                    }
                    lam += kc * g;
                }
            }
            const int nsub = std::clamp(static_cast<int>(std::ceil(dt * std::sqrt(lam) / 0.3)), 2, 4000);
            const double h = dt / nsub;
            double impFz = 0;
            Vec3 impTau{0, 0, 0};
            const bool firstOpen = out.contacts.empty();
            for (int sub = 0; sub < nsub && !done; ++sub) {
                for (size_t k : active) {
                    if (caps[k].touching) continue;
                    double depth, vz;
                    capNow(y, k, depth, vz);
                    const double vin = std::max(1e-6, -vz);
                    caps[k].law.damp = (e >= 0 && e < 1) ? 8.0 * (1.0 - std::max(e, 0.01)) / (5.0 * std::max(e, 0.01) * vin) : 0.0;
                }
                Push avg;
                rk4(h, avg);
                impFz += avg.fz * h;
                for (int q = 0; q < 3; ++q) impTau[q] += avg.tau[q] * h;
                const double tNow = t + (sub + 1) * h;

                double fTotal = 0, deepest = 0, deepestForce = 0;
                bool anyDepth = false;  // a cap pushing (one inside its own dent does not)
                for (size_t k : active) {
                    double depth, vz;
                    capNow(y, k, depth, vz);
                    CapLaw& law = caps[k].law;
                    const double f = law.force(depth, -vz);
                    if (depth > 0) {
                        if (f > 0) anyDepth = true;
                        if (!caps[k].touching) caps[k].touching = true;
                        if (law.py > 0 && depth > law.dy && depth > law.dmax && inContact) cur.yielded = true;
                        law.update(depth);
                    }
                    if (caps[k].touching && f <= 0 && (depth <= 0 || (law.plastic && depth <= law.dp))) {
                        caps[k].touching = false;
                    }
                    fTotal += f;
                    if (depth > deepest) {
                        deepest = depth;
                        deepestForce = f;
                    }
                }
                if (!inContact && anyDepth) {
                    inContact = true;
                    gravity = true;
                    if (windowOpen) run.windows.back().contactEnd = SIZE_MAX;
                    cur = Contact{};
                    capPeak = 0;
                    cur.time = tNow;
                    cur.approachSpeed = -y[5];
                    keIn = rigidEnergy(y);
                    energyIn = keIn + m * kGravity * y[2] + modalEnergy(y);
                    lastForce = tNow;
                    lastForceSample = i;
                }
                if (inContact) {
                    if (fTotal > 0) {
                        lastForce = tNow;
                        lastForceSample = i;
                        touchTime += h;
                        vzOut = y[5];
                        keOut = rigidEnergy(y);
                        modalOut = modalEnergy(y);
                        energyOut = keOut + m * kGravity * y[2] + modalOut;
                    }
                    if (fTotal > cur.peakForce) cur.peakForce = fTotal;
                    if (deepest > cur.maxIndent) {
                        cur.maxIndent = deepest;
                        cur.contactRadius = std::sqrt(capR * deepest);
                        capPeak = deepestForce;
                    }
                    if (tNow - lastForce > kHoldTime) {
                        finishContact();
                    } else if (touchTime > spec.maxContactTime) {
                        out.notes.push_back(fmt("the body touched the floor for %.3g s in all and is taken to have "
                                                "settled at %.3g s (resting contact is not simulated)",
                                                touchTime, tNow));
                        finishContact();
                        done = true;
                    }
                }
            }
            for (size_t j = 0; j < nm; ++j) {
                modes[j].q = y[13 + j];
                modes[j].qd = y[13 + nm + j];
            }
            if (firstOpen && (impFz > 0 || inContact)) out.force.push_back(static_cast<float>(impFz / dt));
            // The floor's acceleration of the body, world frame.
            const std::array<double, 9> R = quatMatrix(Quat{y[6], y[7], y[8], y[9]});
            const Vec3 tb = mulMT(R, Vec3{impTau[0] / dt, impTau[1] / dt, impTau[2] / dt});
            const Vec3 alpha = mulM(R, Vec3{tb[0] / inertia[0], tb[1] / inertia[1], tb[2] / inertia[2]});
            acc = {0.0f, 0.0f, static_cast<float>(impFz / (m * dt)), static_cast<float>(alpha[0]),
                   static_cast<float>(alpha[1]), static_cast<float>(alpha[2])};
        } else {
            // Free flight: the rigid body by one RK4 step, the modes exactly.
            active.clear();
            Push avg;
            rk4(dt, avg);
            for (ModeState& ms : modes) {
                const cplx z = ms.amplitude() * ms.stepFactor;
                ms.q = z.real();
                ms.qd = (ms.lambda * z).real();
            }
        }
        if (windowOpen) {
            BoxWindow& win = run.windows.back();
            for (size_t j = 0; j < nm; ++j) win.qd[j].push_back(static_cast<float>(modes[j].qd));
            win.acc.push_back(acc);
            if (!near && !inContact && win.contactEnd != SIZE_MAX && i >= win.contactEnd + run.ramp) windowOpen = false;
        }
        // Each mode as a narrow resonance; weighted out around the contacts later.
        double p = 0;
        const bool keep = !windowOpen && (i % kOversample) == 0;
        for (size_t j = 0; j < nm; ++j) {
            ModeState& ms = modes[j];
            const double pj = (ms.transfer * ms.lambda * ms.amplitude()).real();
            p += pj;
            if (keep) {
                run.modePeak[j] = std::max(run.modePeak[j], std::fabs(pj));
                run.modeEnergySum[j] += pj * pj;
            }
        }
        run.modal[i] = p;
    }
    if (inContact) {
        out.notes.push_back("the run ended during a contact; lengthen duration");
        finishContact();
    }
    out.massUsed = m;
    out.speedUsed = v0;
    out.forceRate = fsInt;
    out.sampleRate = rate;
    if (pr.massRatio < 0.67 || pr.massRatio > 1.5) {
        out.notes.push_back(fmt("mass %.3g kg is %.3gx what this box weighs in its material (%.4g kg); the modes "
                                "follow the material, the rigid motion the mass given",
                                m, pr.massRatio, materialMass));
    }
    return true;
}

} // namespace broaudio::reference::detail
