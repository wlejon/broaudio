// The sphere drop of include/broaudio/reference/impact.h.
//
// The state is the sphere's rigid height and velocity plus every driven
// mode's coordinate and velocity. Away from the floor the modes advance by
// their exact damped-oscillator step; near and in contact everything is
// integrated together with RK4 at 1/64 of the internal sample period
// (8 x the output rate), the contact law's loading history frozen across a
// step's stages. The force at the contact point drives mode j through
// s_j = (-1)^(n+1) (the shape at the bottom pole, U(a) = 1), and the modes
// move the contact point by w = sum s_j q_j, so the contact feels them.
//
// Sound: the rigid part is the sphere's acceleration F/m through the exact
// degree-1 radiation transfer (an FFT over the whole run: the acceleration
// is a few short pulses). Each mode is a narrow resonance, so its pressure
// is its complex velocity amplitude times the transfer at its own
// frequency, every internal sample.

#include "ref_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace broaudio::reference {

namespace {

using detail::cplx;
using detail::kPi;

constexpr double kGravity = 9.81;
constexpr int kOversample = 8;
constexpr int kSubsteps = 64;

double effectiveModulus(const Material& a, const Material& b) {
    return 1.0 / ((1.0 - a.poisson * a.poisson) / a.youngPa + (1.0 - b.poisson * b.poisson) / b.youngPa);
}

// Thornton (1997): Hertz up to the limiting contact pressure py, then
// F = Fy + pi py R (d - dy) on loading, and Hertzian unloading from the
// peak with an enlarged radius Rp onto a permanent dent dp.
struct ContactLaw {
    double es = 0, radius = 0, py = 0, dy = 0, fy = 0, kh = 0;
    double dmax = 0, fmax = 0, rp = 0, dp = 0;
    bool plastic = false;
    double damp = 0;  // Flores restitution term, per m/s of approach

    void init(double effModulus, double r, double limitPressure) {
        es = effModulus;
        radius = r;
        py = limitPressure;
        kh = 4.0 / 3.0 * es * std::sqrt(radius);
        if (py > 0) {
            const double t = kPi * py / (2.0 * es);
            dy = t * t * radius;
            fy = kh * std::pow(dy, 1.5);
        }
    }
    void reset() {
        dmax = fmax = rp = dp = 0;
        plastic = false;
    }
    double loading(double d) const {
        if (py <= 0 || d <= dy) return kh * std::pow(d, 1.5);
        return fy + kPi * py * radius * (d - dy);
    }
    double force(double d, double rate) const {
        if (d <= 0) return 0.0;
        double f;
        if (!plastic || d >= dmax) {
            f = loading(d);
        } else {
            if (d <= dp) return 0.0;
            f = 4.0 / 3.0 * es * std::sqrt(rp) * std::pow(d - dp, 1.5);
        }
        return std::max(0.0, f * (1.0 + damp * rate));
    }
    void update(double d) {
        if (d <= dmax) return;
        dmax = d;
        fmax = loading(d);
        if (py > 0 && d > dy) {
            plastic = true;
            const double ap = std::sqrt((2.0 * fmax + fy) / (2.0 * kPi * py));  // contact radius at the peak
            rp = 4.0 * es * ap * ap * ap / (3.0 * fmax);
            dp = dmax - std::pow(3.0 * fmax / (4.0 * es * std::sqrt(rp)), 2.0 / 3.0);
        }
    }
};

struct ModeState {
    SphereMode mode;
    double omega = 0, c = 0, sigma = 0, omegaD = 0, s = 1;
    cplx lambda, stepFactor, transfer;
    double q = 0, qd = 0;
    double peak = 0, energySum = 0, energyAfterFirst = 0;

    cplx amplitude() const {  // Z with q = Re Z, qd = Re(lambda Z)
        return cplx(q, -(qd + sigma * q) / omegaD);
    }
};

struct Geometry {
    double r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    bool mirror = true;
};

// Pressure at the observer per unit surface-velocity amplitude of degrees
// 0..nmax, in the exp(+i omega t) convention of the FFT (the conjugate of
// the exp(-i omega t) physics), floor image included.
void transferAll(int nmax, double omega, const SphereDrop& s, const Geometry& g, detail::RadiationScratch& sc,
                 std::vector<cplx>& tmp, std::vector<cplx>& out) {
    detail::sphereRadiation(nmax, omega, s.radius, g.r1, g.c1, s.airDensity, s.soundSpeed, sc, out);
    if (g.mirror) {
        detail::sphereRadiation(nmax, omega, s.radius, g.r2, g.c2, s.airDensity, s.soundSpeed, sc, tmp);
        for (int n = 0; n <= nmax; ++n) out[n] += tmp[n];
    }
    for (cplx& v : out) v = std::conj(v);
}

cplx transfer(int n, double omega, const SphereDrop& s, const Geometry& g, detail::RadiationScratch& sc,
              std::vector<cplx>& tmp) {
    std::vector<cplx> all;
    transferAll(n, omega, s, g, sc, tmp, all);
    return all[n];
}

// The band limit applied before decimating: flat to 0.42 x the output rate,
// a raised cosine to zero at 0.48 x.
double bandLimit(double hz, double rate) {
    const double lo = 0.42 * rate, hi = 0.48 * rate;
    if (hz >= hi) return 0.0;
    if (hz <= lo) return 1.0;
    return 0.5 * (1.0 + std::cos(kPi * (hz - lo) / (hi - lo)));
}

// The modes' motion around one or more contacts, recorded at the internal
// rate: there the force moves them quasi-statically and broadband, so that
// stretch is radiated with the full transfer instead of each mode's own.
struct ModalWindow {
    size_t start = 0;                    // first recorded internal sample
    size_t contactEnd = SIZE_MAX;        // where its last contact ended
    std::vector<cplx> zStart;            // each mode's amplitude just before start
    std::vector<std::vector<float>> qd;  // each mode's velocity from start
};

// Where the force pulse's spectrum first falls 20 dB under its DC value.
double forceBand(const std::vector<float>& f, double rate) {
    double dc = 0;
    for (float v : f) dc += v;
    if (!(dc > 0)) return 0.0;
    for (double hz = 20.0; hz < rate / 2; hz *= 1.02) {
        cplx acc(0, 0);
        const double w = 2.0 * kPi * hz / rate;
        for (size_t k = 0; k < f.size(); ++k) acc += static_cast<double>(f[k]) * std::polar(1.0, -w * k);
        if (std::abs(acc) < 0.1 * dc) return hz;
    }
    return rate / 2;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0, double e = 0,
                double g = 0, double h = 0) {
    char buf[512];
    std::snprintf(buf, sizeof buf, f, a, b, c, d, e, g, h);
    return buf;
}

} // namespace

bool sphereDrop(const SphereDrop& spec, ImpactReference& out, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    const Material& sm = spec.sphere;
    const Material& fm = spec.floor;
    if (!(spec.radius > 0 && spec.radius < 100)) return fail("radius must be in (0, 100) m");
    if (!(sm.youngPa > 0 && sm.density > 0 && fm.youngPa > 0 && fm.density > 0)) {
        return fail("both materials need a positive Young's modulus and density");
    }
    if (!(sm.poisson > -1 && sm.poisson < 0.5 && fm.poisson > -1 && fm.poisson < 0.5)) {
        return fail("Poisson's ratio must be in (-1, 0.5)");
    }
    if (!(sm.lossFactor > 0 && sm.lossFactor < 1)) return fail("the sphere's loss factor must be in (0, 1)");
    if (spec.sampleRate < 8000 || spec.sampleRate > 192000) return fail("sampleRate must be 8000..192000");
    if (!(spec.duration > 0.01 && spec.duration <= 30)) return fail("duration must be in (0.01, 30] s");
    const double v0 = spec.dropHeight > 0 ? std::sqrt(2.0 * kGravity * spec.dropHeight) : spec.speed;
    if (!(v0 > 0 && v0 < 1000)) return fail("give a positive speed or dropHeight");
    if (!(spec.observerDistance > 0)) return fail("observerDistance must be positive");
    if (!(spec.observerElevationDeg > 0 && spec.observerElevationDeg <= 90)) {
        return fail("observerElevationDeg must be in (0, 90]");
    }

    out = ImpactReference{};
    const double R = spec.radius;
    const double materialMass = sm.density * 4.0 / 3.0 * kPi * R * R * R;
    const double m = spec.mass > 0 ? spec.mass : materialMass;
    const double es = effectiveModulus(sm, fm);
    double py = 0;
    if (sm.yieldPa > 0) py = sm.yieldPa;
    if (fm.yieldPa > 0) py = py > 0 ? std::min(py, fm.yieldPa) : fm.yieldPa;
    ContactLaw law;
    law.init(es, R, py);
    const double e = spec.restitution;

    Geometry geo;
    {
        const double el = spec.observerElevationDeg * kPi / 180.0;
        const double hx = spec.observerDistance * std::cos(el), z = spec.observerDistance * std::sin(el);
        geo.r1 = std::hypot(hx, z - R);
        geo.c1 = (z - R) / geo.r1;
        geo.r2 = std::hypot(hx, z + R);
        geo.c2 = (-z - R) / geo.r2;
        geo.mirror = spec.floorMirror;
        if (geo.r1 < R * 1.02) return fail("the observer is inside (or touching) the sphere");
    }

    // What physics predicts before simulating.
    Predictions& pr = out.predictions;
    pr.effectiveModulus = es;
    pr.materialMass = materialMass;
    pr.massRatio = m / materialMass;
    pr.hertzDuration = 2.868 * std::pow(m * m / (R * es * es * v0), 0.2);
    {
        const double dmaxH = std::pow(15.0 * m * v0 * v0 / (16.0 * es * std::sqrt(R)), 0.4);
        pr.hertzPeakForce = law.kh * std::pow(dmaxH, 1.5);
        pr.hertzMeanPressure = pr.hertzPeakForce / (kPi * R * dmaxH);
        pr.yieldSpeed = py > 0 ? std::sqrt(16.0 * es * std::sqrt(R) * std::pow(law.dy, 2.5) / (15.0 * m)) : 0.0;
    }

    const int rate = spec.sampleRate;
    const int fsInt = rate * kOversample;
    const double dt = 1.0 / fsInt;
    const size_t total = static_cast<size_t>(std::ceil(spec.duration * fsInt));
    const double maxHz = std::min(spec.maxModeHz, 0.46 * rate);

    detail::RadiationScratch sc;
    std::vector<cplx> tmp;
    std::vector<ModeState> modes;
    // With a mode budget, search upward from a low bound until it holds enough: the
    // search costs far more at high frequencies, where the modes crowd.
    std::vector<SphereMode> found;
    if (spec.maxModes > 0) {
        for (double hz = std::min(maxHz, 250.0);; hz = std::min(maxHz, hz * 2.0)) {
            found = sphereModes(sm, R, hz);
            if (static_cast<int>(found.size()) >= spec.maxModes || hz >= maxHz) break;
        }
        if (static_cast<int>(found.size()) > spec.maxModes) {
            found.resize(static_cast<size_t>(spec.maxModes));
            out.notes.push_back(fmt("only the lowest %.0f modes are simulated (up to %.0f Hz)",
                                    static_cast<double>(spec.maxModes), found.back().freqHz));
        }
    } else {
        found = sphereModes(sm, R, maxHz);
    }
    for (const SphereMode& sm0 : found) {
        ModeState ms;
        ms.mode = sm0;
        ms.omega = 2.0 * kPi * sm0.freqHz;
        ms.c = sm.lossFactor * ms.omega;
        ms.sigma = 0.5 * ms.c;
        ms.omegaD = std::sqrt(ms.omega * ms.omega - ms.sigma * ms.sigma);
        ms.lambda = cplx(-ms.sigma, ms.omegaD);
        ms.stepFactor = std::exp(ms.lambda * dt);
        ms.s = (sm0.degree % 2) ? 1.0 : -1.0;
        ms.transfer = transfer(sm0.degree, ms.omegaD, spec, geo, sc, tmp);
        modes.push_back(ms);
    }
    pr.lowestModeHz = modes.empty() ? 0.0 : modes.front().mode.freqHz;
    const size_t nm = modes.size();

    // State: [zb, V, q_0.., qd_0..]; zb is the rigid height of the sphere's lowest point.
    std::vector<double> y(2 + 2 * nm), k1(y.size()), k2(y.size()), k3(y.size()), k4(y.size()), ys(y.size());
    bool gravity = false;
    auto deriv = [&](const std::vector<double>& s, std::vector<double>& d, double& force) {
        double w = 0, wd = 0;
        for (size_t j = 0; j < nm; ++j) {
            w += modes[j].s * s[2 + j];
            wd += modes[j].s * s[2 + nm + j];
        }
        const double indent = -(s[0] + w);
        force = law.force(indent, -(s[1] + wd));
        d[0] = s[1];
        d[1] = force / m - (gravity ? kGravity : 0.0);
        for (size_t j = 0; j < nm; ++j) {
            const ModeState& ms = modes[j];
            d[2 + j] = s[2 + nm + j];
            d[2 + nm + j] = -ms.c * s[2 + nm + j] - ms.omega * ms.omega * s[2 + j] + ms.s * force / ms.mode.modalMass;
        }
    };

    const double preRoll = 0.005;
    y[0] = v0 * preRoll;
    y[1] = -v0;
    std::vector<double> accel(total, 0.0), modal(total, 0.0);
    bool inContact = false, done = false;
    int impacts = 0;
    Contact cur;
    double contactEnergyIn = 0;
    std::vector<ModalWindow> windows;
    bool windowOpen = false;
    const size_t ramp = nm == 0 ? 0
        : static_cast<size_t>(std::max(0.003, 10.0 / pr.lowestModeHz) * fsInt);
    for (size_t i = 0; i < total; ++i) {
        double w = 0;
        for (size_t j = 0; j < nm; ++j) w += modes[j].s * modes[j].q;
        const bool near = !done && (inContact || y[0] + w < (std::fabs(y[1]) + 1e-6) * dt * 2.0);
        if (near && !windowOpen && nm > 0) {
            ModalWindow win;
            win.start = i;
            for (const ModeState& ms : modes) win.zStart.push_back(ms.amplitude());
            win.qd.resize(nm);
            windows.push_back(std::move(win));
            windowOpen = true;
        }
        if (near) {
            const bool firstOpen = out.contacts.empty();
            for (size_t j = 0; j < nm; ++j) {
                y[2 + j] = modes[j].q;
                y[2 + nm + j] = modes[j].qd;
            }
            const double h = dt / kSubsteps;
            double impulse = 0;
            for (int sub = 0; sub < kSubsteps; ++sub) {
                if (!inContact) {
                    const double vin = std::max(1e-6, -y[1]);
                    law.damp = (e >= 0 && e < 1) ? 8.0 * (1.0 - std::max(e, 0.01)) / (5.0 * std::max(e, 0.01) * vin) : 0.0;
                }
                double f1, f2, f3, f4;
                deriv(y, k1, f1);
                for (size_t q = 0; q < y.size(); ++q) ys[q] = y[q] + 0.5 * h * k1[q];
                deriv(ys, k2, f2);
                for (size_t q = 0; q < y.size(); ++q) ys[q] = y[q] + 0.5 * h * k2[q];
                deriv(ys, k3, f3);
                for (size_t q = 0; q < y.size(); ++q) ys[q] = y[q] + h * k3[q];
                deriv(ys, k4, f4);
                for (size_t q = 0; q < y.size(); ++q) y[q] += h / 6.0 * (k1[q] + 2 * k2[q] + 2 * k3[q] + k4[q]);
                impulse += h / 6.0 * (f1 + 2 * f2 + 2 * f3 + f4);

                double ws = 0, wds = 0;
                for (size_t j = 0; j < nm; ++j) {
                    ws += modes[j].s * y[2 + j];
                    wds += modes[j].s * y[2 + nm + j];
                }
                const double indent = -(y[0] + ws);
                const double fNow = law.force(indent, -(y[1] + wds));
                if (indent > 0 && !inContact) {
                    inContact = true;
                    gravity = true;
                    if (windowOpen) windows.back().contactEnd = SIZE_MAX;
                    law.reset();
                    cur = Contact{};
                    cur.time = (i + static_cast<double>(sub + 1) / kSubsteps) * dt;
                    cur.approachSpeed = -y[1];
                    contactEnergyIn = 0.5 * m * y[1] * y[1];
                }
                if (inContact) {
                    law.update(indent);
                    if (fNow > cur.peakForce) {
                        cur.peakForce = fNow;
                        cur.contactRadius = std::sqrt(R * std::max(indent, 0.0));
                    }
                    cur.maxIndent = std::max(cur.maxIndent, indent);
                    cur.yielded = cur.yielded || law.plastic;
                    const bool separating = (y[1] + wds) > 0;
                    if ((indent <= 0 || (law.plastic && indent <= law.dp)) && separating && fNow <= 0) {
                        inContact = false;
                        cur.duration = (i + static_cast<double>(sub + 1) / kSubsteps) * dt - cur.time;
                        cur.reboundSpeed = std::max(0.0, y[1]);
                        cur.restitution = cur.reboundSpeed / cur.approachSpeed;
                        if (cur.contactRadius > 0) {
                            cur.meanPressure = cur.peakForce / (kPi * cur.contactRadius * cur.contactRadius);
                        }
                        double modalE = 0;
                        for (size_t j = 0; j < nm; ++j) {
                            const ModeState& ms = modes[j];
                            const double qq = y[2 + j], vv = y[2 + nm + j];
                            const double ej = 0.5 * ms.mode.modalMass * (vv * vv + ms.omega * ms.omega * qq * qq);
                            modalE += ej;
                            if (impacts == 0) modes[j].energyAfterFirst = ej;
                        }
                        cur.modalEnergy = modalE;
                        cur.plasticWork = std::max(0.0, contactEnergyIn - 0.5 * m * cur.reboundSpeed * cur.reboundSpeed - modalE);
                        out.contacts.push_back(cur);
                        if (windowOpen) windows.back().contactEnd = i;
                        ++impacts;
                        if (impacts >= spec.maxImpacts || cur.reboundSpeed < 0.05) done = true;
                        // It leaves a dent dp deep. The next bounce lands on a fresh spot of the
                        // floor: shift the datum by the dent so the sphere starts that flight just
                        // touching it, and forget the dent's loading history.
                        y[0] += law.dp;
                        law.reset();
                        if (done) break;
                    }
                }
            }
            for (size_t j = 0; j < nm; ++j) {
                modes[j].q = y[2 + j];
                modes[j].qd = y[2 + nm + j];
            }
            // A step that ended the last contact drops its leftover substeps (under 3 us of free flight).
            accel[i] = impulse / (m * dt);
            if (firstOpen && (impulse > 0 || inContact)) out.force.push_back(static_cast<float>(impulse / dt));
        } else {
            y[0] += y[1] * dt - (gravity ? 0.5 * kGravity * dt * dt : 0.0);
            y[1] -= gravity ? kGravity * dt : 0.0;
            for (ModeState& ms : modes) {
                const cplx z = ms.amplitude() * ms.stepFactor;
                ms.q = z.real();
                ms.qd = (ms.lambda * z).real();
            }
        }
        if (windowOpen) {
            ModalWindow& win = windows.back();
            for (size_t j = 0; j < nm; ++j) win.qd[j].push_back(static_cast<float>(modes[j].qd));
            if (!near && !inContact && win.contactEnd != SIZE_MAX && i >= win.contactEnd + ramp) windowOpen = false;
        }
        // Each mode as a narrow resonance; weighted out around the contacts below.
        double p = 0;
        const bool keep = !windowOpen && (i % kOversample) == 0;
        for (ModeState& ms : modes) {
            const double pj = (ms.transfer * ms.lambda * ms.amplitude()).real();
            p += pj;
            if (keep) {
                ms.peak = std::max(ms.peak, std::fabs(pj));
                ms.energySum += pj * pj;
            }
        }
        modal[i] = p;
    }
    if (inContact) out.notes.push_back("the run ended during a contact; lengthen duration");

    // Around each contact: w rises over `ramp` before the window, is 1 through
    // its last contact and falls over `ramp` after. The narrow-resonance
    // pressure takes 1 - w; the recorded velocities times w go through the
    // full transfer.
    if (!windows.empty()) {
        std::vector<float> weight(total, 0.0f);
        auto rampUp = [&](size_t k) { return 0.5 - 0.5 * std::cos(kPi * static_cast<double>(k) / ramp); };
        for (ModalWindow& win : windows) {
            if (win.contactEnd == SIZE_MAX) win.contactEnd = win.start + win.qd[0].size() - 1;
            const size_t s0 = win.start >= ramp ? win.start - ramp : 0;
            const size_t s1 = std::min(total, win.contactEnd + ramp + 1);
            for (size_t i = s0; i < s1; ++i) {
                double wv = 1.0;
                if (i < win.start) wv = rampUp(i - (win.start - ramp));
                else if (i > win.contactEnd) wv = rampUp(win.contactEnd + ramp - i);
                weight[i] = std::max(weight[i], static_cast<float>(wv));
            }
        }
        for (size_t i = 0; i < total; ++i) modal[i] *= 1.0 - weight[i];

        int nmax = 0;
        for (const ModeState& ms : modes) nmax = std::max(nmax, ms.mode.degree);
        std::vector<cplx> h;
        for (const ModalWindow& win : windows) {
            const size_t s0 = win.start >= ramp ? win.start - ramp : 0;
            const size_t s1 = std::min(total, win.contactEnd + ramp + 1);
            const size_t len = s1 - s0;
            size_t n = 1;
            while (n < len + static_cast<size_t>(0.012 * fsInt)) n <<= 1;
            std::vector<std::vector<cplx>> byDegree(static_cast<size_t>(nmax) + 1);
            std::vector<cplx> buf;
            for (size_t j = 0; j < nm; ++j) {
                const ModeState& ms = modes[j];
                buf.assign(n, cplx(0, 0));
                for (size_t k = 0; k < len; ++k) {
                    const size_t i = s0 + k;
                    double v;
                    if (i < win.start) {
                        const double back = -static_cast<double>(win.start - i) * dt;
                        v = (ms.lambda * win.zStart[j] * std::exp(ms.lambda * back)).real();
                    } else {
                        const size_t r = i - win.start;
                        v = r < win.qd[j].size() ? win.qd[j][r] : 0.0;
                    }
                    buf[k] = v * weight[i];
                }
                detail::fft(buf, false);
                auto& acc = byDegree[static_cast<size_t>(ms.mode.degree)];
                if (acc.empty()) acc.assign(n, cplx(0, 0));
                for (size_t k = 0; k <= n / 2; ++k) acc[k] += buf[k];
            }
            std::vector<cplx> pw(n, cplx(0, 0));
            for (size_t k = 0; k <= n / 2; ++k) {
                const double hz = static_cast<double>(k) * fsInt / n;
                const double gain = bandLimit(hz, rate);
                if (gain <= 0) continue;
                transferAll(nmax, 2.0 * kPi * std::max(hz, 0.05), spec, geo, sc, tmp, h);
                cplx sum(0, 0);
                for (int d = 0; d <= nmax; ++d) {
                    if (!byDegree[static_cast<size_t>(d)].empty()) sum += h[d] * byDegree[static_cast<size_t>(d)][k];
                }
                pw[k] = sum * gain;
                if (k > 0 && k < n / 2) pw[n - k] = std::conj(pw[k]);
            }
            pw[n / 2] = cplx(pw[n / 2].real(), 0.0);
            detail::fft(pw, true);
            for (size_t k = 0; k < n && s0 + k < total; ++k) modal[s0 + k] += pw[k].real();
        }
    }

    // The rigid part: acceleration through the degree-1 transfer, band-limited
    // to 0.46 x the output rate, then decimated.
    size_t nfft = 1;
    while (nfft < total + static_cast<size_t>(0.02 * fsInt)) nfft <<= 1;
    std::vector<cplx> spec1(nfft, cplx(0, 0));
    for (size_t i = 0; i < total; ++i) spec1[i] = accel[i];
    detail::fft(spec1, false);
    for (size_t k = 0; k <= nfft / 2; ++k) {
        const double hz = static_cast<double>(k) * fsInt / nfft;
        const double gain = bandLimit(hz, rate);
        cplx h(0, 0);
        if (gain > 0) {
            const double omega = 2.0 * kPi * std::max(hz, 0.05);
            h = transfer(1, omega, spec, geo, sc, tmp) / cplx(0.0, omega) * gain;
        }
        spec1[k] *= h;
        if (k > 0 && k < nfft / 2) spec1[nfft - k] = std::conj(spec1[k]);
    }
    spec1[nfft / 2] = cplx(spec1[nfft / 2].real(), 0.0);
    detail::fft(spec1, true);

    const size_t outN = total / kOversample;
    const size_t fade = std::min(outN / 4, static_cast<size_t>(0.03 * rate));
    out.sampleRate = rate;
    out.pressure.resize(outN);
    out.rigid.resize(outN);
    out.modal.resize(outN);
    double eRigid = 0, eModal = 0;
    for (size_t i = 0; i < outN; ++i) {
        double g = 1.0;
        if (i + fade >= outN) g = static_cast<double>(outN - i) / static_cast<double>(fade + 1);
        const double r = spec1[i * kOversample].real() * g;
        const double md = modal[i * kOversample] * g;
        out.rigid[i] = static_cast<float>(r);
        out.modal[i] = static_cast<float>(md);
        out.pressure[i] = static_cast<float>(r + md);
        out.peakPa = std::max(out.peakPa, std::fabs(r + md));
        eRigid += r * r;
        eModal += md * md;
    }
    const double eSplit = eRigid + eModal;
    out.rigidEnergyShare = eSplit > 0 ? eRigid / eSplit : 0.0;
    out.peakSplDb = out.peakPa > 0 ? 20.0 * std::log10(out.peakPa / 20e-6) : -120.0;
    out.massUsed = m;
    out.speedUsed = v0;
    out.forceRate = fsInt;
    for (const ModeState& ms : modes) {
        ModeResult r;
        r.mode = ms.mode;
        r.t60 = 6.9078 / ms.sigma;
        r.energy = ms.energyAfterFirst;
        r.radiatedPeakPa = ms.peak;
        r.radiatedEnergyShare = eSplit > 0 ? ms.energySum / eSplit : 0.0;
        out.modes.push_back(r);
    }
    if (!out.contacts.empty()) {
        out.contacts[0].forceBandHz = forceBand(out.force, fsInt);
        pr.contactToModePeriod = out.contacts[0].duration * pr.lowestModeHz;
    } else {
        pr.contactToModePeriod = pr.hertzDuration * pr.lowestModeHz;
        out.notes.push_back("no contact happened within the run");
    }

    // Notes on what was assumed or looks off.
    if (pr.massRatio < 0.67 || pr.massRatio > 1.5) {
        out.notes.push_back(fmt("mass %.3g kg is %.3gx what a sphere of radius %.3g m weighs in this material "
                                "(%.4g kg); contact time and bandwidth follow the mass given",
                                m, pr.massRatio, R, materialMass));
    }
    if (!out.contacts.empty() && out.contacts[0].yielded) {
        out.notes.push_back(fmt("Hertz would reach %.3g MPa mean pressure, past the %.3g MPa limit: the contact is "
                                "plastic (crushing / flow), longer and softer than elastic",
                                pr.hertzMeanPressure / 1e6, py / 1e6));
    }
    if (pr.contactToModePeriod > 1.0) {
        out.notes.push_back(fmt("the contact lasts %.2g periods of the lowest mode (%.0f Hz): the modes are barely "
                                "excited, so the sound is mostly the sphere's sudden stop",
                                pr.contactToModePeriod, pr.lowestModeHz));
    }
    out.notes.push_back(fmt("modes above %.0f Hz are left out; the floor is rigid for the sound (its own vibration "
                            "is not modelled)", maxHz));

    // The report.
    std::string& t = out.text;
    t = "sphere " + sm.name + fmt(" r=%.3f m, %.3g kg (material mass %.4g kg) at %.3g m/s onto ", R, m, materialMass, v0) +
        fm.name + fmt("; observer %.2f m at %.0f deg", spec.observerDistance, spec.observerElevationDeg) +
        (geo.mirror ? ", floor reflects\n" : ", free field\n");
    t += fmt("hertz: E* %.3g GPa, duration %.3g ms, peak %.3g N, mean pressure %.3g MPa", es / 1e9,
             pr.hertzDuration * 1e3, pr.hertzPeakForce, pr.hertzMeanPressure / 1e6);
    if (py > 0) t += fmt("; yields above %.3g m/s (limit %.3g MPa)", pr.yieldSpeed, py / 1e6);
    t += "\n";
    for (size_t c = 0; c < out.contacts.size(); ++c) {
        const Contact& k = out.contacts[c];
        t += fmt("contact %.0f t=%.2fms dur %.3gms in %.3g out %.3g m/s e=%.2f peak %.3gN", c + 1.0, k.time * 1e3,
                 k.duration * 1e3, k.approachSpeed, k.reboundSpeed, k.restitution, k.peakForce);
        t += fmt(" indent %.3gmm a=%.3gmm mean %.3gMPa", k.maxIndent * 1e3, k.contactRadius * 1e3, k.meanPressure / 1e6);
        if (k.yielded) t += " plastic";
        t += fmt(", lost %.3gJ, modes %.3gJ", k.plasticWork, k.modalEnergy);
        if (c == 0) t += fmt(", force band (-20dB) %.0fHz", k.forceBandHz);
        t += "\n";
    }
    t += fmt("pressure: peak %.3g Pa (%.1f dB SPL), rigid stop %.1f%% of the energy, modes %.1f%%\n", out.peakPa,
             out.peakSplDb, out.rigidEnergyShare * 100, (1 - out.rigidEnergyShare) * 100);
    std::vector<const ModeResult*> loud;
    for (const ModeResult& r : out.modes) loud.push_back(&r);
    std::sort(loud.begin(), loud.end(), [](auto* a, auto* b) { return a->radiatedEnergyShare > b->radiatedEnergyShare; });
    t += fmt("modes: %.0f below %.0f Hz, lowest %.0f Hz; loudest:\n", static_cast<double>(out.modes.size()), maxHz,
             pr.lowestModeHz);
    for (size_t i = 0; i < loud.size() && i < 6; ++i) {
        const ModeResult& r = *loud[i];
        t += fmt("  n=%.0f l=%.0f %.0fHz t60 %.3gs energy %.3gJ peak %.3gPa share %.2f%%\n", r.mode.degree,
                 r.mode.overtone, r.mode.freqHz, r.t60, r.energy, r.radiatedPeakPa, r.radiatedEnergyShare * 100);
    }
    for (const std::string& n : out.notes) t += "note: " + n + "\n";
    return true;
}

} // namespace broaudio::reference
