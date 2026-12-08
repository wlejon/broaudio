// The box drop's sound and report (include/broaudio/reference/box.h), and
// its public entry.
//
// Outside the contact windows each mode radiates as a narrow resonance: its
// complex velocity amplitude times the transfer at its own frequency, at the
// pose of the window before (ref_box_drop.cpp). Inside each window the
// modes' recorded velocities and the floor's acceleration of the body (as
// body-frame translation and rotation velocities) go through the full
// transfer by FFT, at the pose the window opened in. Both are band-limited
// to 0.46 x the output rate and decimated.

#include "ref_box_internal.h"

#include <cstdio>

namespace broaudio::reference::detail {

namespace {

constexpr int kOversample = 8;

double bandLimit(double hz, double rate) {
    const double lo = 0.42 * rate, hi = 0.48 * rate;
    if (hz >= hi) return 0.0;
    if (hz <= lo) return 1.0;
    return 0.5 * (1.0 + std::cos(kPi * (hz - lo) / (hi - lo)));
}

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

// Transfers at bins 0..kmax of an n-point FFT at rate fs, for one observer,
// conjugated to the FFT's exp(+i omega t). Where the bins are finer than the
// transfer varies, it is evaluated on a coarser grid and interpolated with
// the bulk delay to the body's centre taken out.
void binTransfers(const BoxRadiator& rad, const Vec3& obs, double c, size_t n, double fs, size_t kmax,
                  std::vector<std::vector<cplx>>& out) {
    const int nch = rad.channels();
    out.assign(kmax + 1, std::vector<cplx>(static_cast<size_t>(nch), cplx(0, 0)));
    const double df = fs / static_cast<double>(n);
    const double r0 = std::sqrt(obs[0] * obs[0] + obs[1] * obs[1] + obs[2] * obs[2]);
    const double grid = c / (2.0 * kPi * std::max(rad.charRadius(), 1e-3) * 6.0);
    const size_t step = std::max<size_t>(1, static_cast<size_t>(grid / df));
    std::vector<cplx> h;
    auto eval = [&](size_t k, std::vector<cplx>& dst) {
        const double omega = 2.0 * kPi * std::max(static_cast<double>(k) * df, 0.05);
        rad.transfer(omega, obs, nullptr, h);
        const cplx undelay = std::polar(1.0, -omega / c * r0);
        dst.resize(static_cast<size_t>(nch));
        for (int ch = 0; ch < nch; ++ch) dst[static_cast<size_t>(ch)] = h[static_cast<size_t>(ch)] * undelay;
    };
    std::vector<cplx> a, b;
    size_t k0 = 1;
    eval(k0, a);
    while (k0 <= kmax) {
        const size_t k1 = std::min(kmax, k0 + step);
        if (k1 > k0) eval(k1, b);
        else b = a;
        for (size_t k = k0; k <= k1; ++k) {
            const double t = k1 > k0 ? static_cast<double>(k - k0) / static_cast<double>(k1 - k0) : 0.0;
            const double omega = 2.0 * kPi * static_cast<double>(k) * df;
            const cplx delay = std::polar(1.0, omega / c * r0);
            for (int ch = 0; ch < nch; ++ch) {
                const size_t u = static_cast<size_t>(ch);
                out[k][u] = std::conj(((1.0 - t) * a[u] + t * b[u]) * delay);
            }
        }
        if (k1 == kmax) break;
        k0 = k1;
        a.swap(b);
    }
}

} // namespace

void finishBoxDrop(const BoxDrop& spec, const BoxModal& modal, const BoxRadiator& rad, BoxRun& run,
                   ImpactReference& out) {
    const size_t total = run.total;
    const double fsInt = run.fsInt;
    const double dt = 1.0 / fsInt;
    const int rate = spec.sampleRate;
    const size_t nm = modal.modes.size();
    const size_t ramp = run.ramp;
    std::vector<double> rigid(total, 0.0);
    std::vector<double>& modalP = run.modal;

    std::vector<float> weight(total, 0.0f);
    auto rampUp = [&](size_t k) { return 0.5 - 0.5 * std::cos(kPi * static_cast<double>(k) / ramp); };
    for (BoxWindow& win : run.windows) {
        if (win.contactEnd == SIZE_MAX || win.contactEnd < win.start) win.contactEnd = win.start + win.acc.size() - 1;
        const size_t s0 = win.start >= ramp ? win.start - ramp : 0;
        const size_t s1 = std::min(total, win.contactEnd + ramp + 1);
        for (size_t i = s0; i < s1; ++i) {
            double wv = 1.0;
            if (i < win.start) wv = rampUp(i - (win.start - ramp));
            else if (i > win.contactEnd) wv = rampUp(win.contactEnd + ramp - i);
            weight[i] = std::max(weight[i], static_cast<float>(wv));
        }
    }
    for (size_t i = 0; i < total; ++i) modalP[i] *= 1.0 - weight[i];

    const int nch = rad.channels();
    for (const BoxWindow& win : run.windows) {
        const size_t s0 = win.start >= ramp ? win.start - ramp : 0;
        const size_t s1 = std::min(total, win.contactEnd + ramp + 1);
        const size_t len = s1 - s0;
        size_t n = 1;
        while (n < len + static_cast<size_t>(0.012 * fsInt)) n <<= 1;
        // Channel signals: body-frame velocities of the floor's push (from
        // its acceleration, divided by i omega below) and the modes' velocities.
        std::vector<std::vector<cplx>> x(static_cast<size_t>(nch), std::vector<cplx>(n, cplx(0, 0)));
        for (size_t k = 0; k < len; ++k) {
            const size_t i = s0 + k;
            if (i < win.start) continue;
            const size_t r = i - win.start;
            if (r >= win.acc.size()) continue;
            const std::array<float, 6>& a = win.acc[r];
            const Vec3 lin = mulMT(win.rot, Vec3{a[0], a[1], a[2]});
            const Vec3 ang = mulMT(win.rot, Vec3{a[3], a[4], a[5]});
            for (int t = 0; t < 3; ++t) {
                x[static_cast<size_t>(t)][k] = lin[static_cast<size_t>(t)];
                x[static_cast<size_t>(3 + t)][k] = ang[static_cast<size_t>(t)];
            }
        }
        for (size_t j = 0; j < nm; ++j) {
            std::vector<cplx>& buf = x[6 + j];
            for (size_t k = 0; k < len; ++k) {
                const size_t i = s0 + k;
                double v;
                if (i < win.start) {
                    const double back = -static_cast<double>(win.start - i) * dt;
                    const double omega = modal.modes[j].omega, sigma = run.modeSigma[j];
                    const cplx lambda(-sigma, std::sqrt(omega * omega - sigma * sigma));
                    v = (lambda * win.zStart[j] * std::exp(lambda * back)).real();
                } else {
                    const size_t r = i - win.start;
                    v = r < win.qd[j].size() ? win.qd[j][r] : 0.0;
                }
                buf[k] = v * weight[i];
            }
        }
        for (auto& buf : x) fft(buf, false);
        size_t kmax = 0;
        while (kmax + 1 <= n / 2 && bandLimit(static_cast<double>(kmax + 1) * fsInt / n, rate) > 0) ++kmax;
        const Vec3 ob = mulMT(win.rot, Vec3{run.observer[0] - win.centre[0], run.observer[1] - win.centre[1],
                                            run.observer[2] - win.centre[2]});
        const Vec3 ib = mulMT(win.rot, Vec3{run.image[0] - win.centre[0], run.image[1] - win.centre[1],
                                            run.image[2] - win.centre[2]});
        std::vector<std::vector<cplx>> hd, hi;
        binTransfers(rad, ob, spec.soundSpeed, n, fsInt, kmax, hd);
        if (run.mirror) binTransfers(rad, ib, spec.soundSpeed, n, fsInt, kmax, hi);
        std::vector<cplx> pr(n, cplx(0, 0)), pm(n, cplx(0, 0));
        for (size_t k = 1; k <= kmax; ++k) {
            const double hz = static_cast<double>(k) * fsInt / n;
            const double gain = bandLimit(hz, rate);
            const cplx iw(0.0, 2.0 * kPi * hz);
            cplx sr(0, 0), sm(0, 0);
            for (int ch = 0; ch < nch; ++ch) {
                const size_t u = static_cast<size_t>(ch);
                cplx h = hd[k][u];
                if (run.mirror) h += hi[k][u];
                if (ch < 6) sr += h * x[u][k] / iw;
                else sm += h * x[u][k];
            }
            pr[k] = sr * gain;
            pm[k] = sm * gain;
            if (k < n / 2) {
                pr[n - k] = std::conj(pr[k]);
                pm[n - k] = std::conj(pm[k]);
            }
        }
        fft(pr, true);
        fft(pm, true);
        for (size_t k = 0; k < n && s0 + k < total; ++k) {
            rigid[s0 + k] += pr[k].real();
            modalP[s0 + k] += pm[k].real();
        }
    }

    // Decimate.
    const size_t outN = total / kOversample;
    const size_t fade = std::min(outN / 4, static_cast<size_t>(0.03 * rate));
    out.pressure.resize(outN);
    out.rigid.resize(outN);
    out.modal.resize(outN);
    double eRigid = 0, eModal = 0;
    for (size_t i = 0; i < outN; ++i) {
        double g = 1.0;
        if (i + fade >= outN) g = static_cast<double>(outN - i) / static_cast<double>(fade + 1);
        const double r = rigid[i * kOversample] * g;
        const double md = modalP[i * kOversample] * g;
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

    const Material& bm = spec.body;
    const double cs = std::sqrt(bm.youngPa / (2.0 * (1.0 + bm.poisson)) / bm.density);
    const double aMax = std::max({modal.half[0], modal.half[1], modal.half[2]});
    for (size_t j = 0; j < nm; ++j) {
        const BoxModal::Mode& md = modal.modes[j];
        ModeResult r;
        r.mode.degree = md.cls;
        r.mode.overtone = md.rank;
        r.mode.freqHz = md.omega / (2.0 * kPi);
        r.mode.shearKa = md.omega * aMax / cs;
        r.mode.modalMass = surfaceModalMass(modal, md);
        r.mode.surfaceRadial = 1.0;
        r.t60 = 6.9078 / run.modeSigma[j];
        // Energy for unit modal mass is the same for any scaling of the shape.
        r.energy = run.modeEnergyAfterFirst[j];
        r.radiatedPeakPa = run.modePeak[j];
        r.radiatedEnergyShare = eSplit > 0 ? run.modeEnergySum[j] / eSplit : 0.0;
        out.modes.push_back(r);
    }
    Predictions& pr = out.predictions;
    if (!out.contacts.empty()) {
        out.contacts[0].forceBandHz = forceBand(out.force, fsInt);
        pr.contactToModePeriod = out.contacts[0].duration * pr.lowestModeHz;
    } else {
        pr.contactToModePeriod = pr.hertzDuration * pr.lowestModeHz;
        out.notes.push_back("no contact happened within the run");
    }
}

} // namespace broaudio::reference::detail

namespace broaudio::reference {

std::array<double, 4> boxOrientationDeg(double rx, double ry, double rz) {
    auto axis = [](int a, double deg) {
        const double h = 0.5 * deg * detail::kPi / 180.0;
        std::array<double, 4> q{std::cos(h), 0, 0, 0};
        q[static_cast<size_t>(1 + a)] = std::sin(h);
        return q;
    };
    auto mul = [](const std::array<double, 4>& a, const std::array<double, 4>& b) {
        return std::array<double, 4>{a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                                     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                                     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
    };
    // About x first, then y, then z, all world axes: q = qz qy qx.
    return mul(axis(2, rz), mul(axis(1, ry), axis(0, rx)));
}

bool boxDrop(const BoxDrop& spec, ImpactReference& out, std::string* error) {
    using namespace detail;
    out = ImpactReference{};
    if (!(spec.sampleRate >= 8000 && spec.sampleRate <= 192000)) {
        if (error) *error = "sampleRate must be 8000..192000";
        return false;
    }
    const double maxHz = std::min(spec.maxModeHz, 0.46 * spec.sampleRate);
    if (!(maxHz > 0)) {
        if (error) *error = "maxModeHz must be positive";
        return false;
    }
    BoxModal modal;
    if (!solveBoxModal(spec.body, spec.size, spec.maxModes, maxHz, modal, error)) return false;
    BoxRadiator rad;
    rad.build(modal, spec.airDensity, spec.soundSpeed);
    BoxRun run;
    if (!simulateBoxDrop(spec, modal, rad, out, run, error)) return false;
    finishBoxDrop(spec, modal, rad, run, out);

    // Notes on what was assumed.
    const Predictions& pr = out.predictions;
    std::vector<std::string> notes;
    if (!out.contacts.empty() && out.contacts[0].yielded) {
        notes.push_back(fmt("the first contact is plastic (Hertz at a %.3g mm cap passes the %.3g MPa limit): "
                            "longer and softer than elastic",
                            capRadius(spec) * 1e3, std::max(spec.body.yieldPa, spec.floor.yieldPa) / 1e6));
    }
    {
        double deepest = 0;
        for (const Contact& c : out.contacts) deepest = std::max(deepest, c.maxIndent);
        if (deepest > 0.3 * capRadius(spec)) {
            notes.push_back(fmt("a cap indents %.3g mm, past 30%% of its %.3g mm radius: the cap law is beyond its "
                                "range there (the edge crushes rather than indents), so contact times are rough",
                                deepest * 1e3, capRadius(spec) * 1e3));
        }
    }
    if (pr.contactToModePeriod > 1.0) {
        notes.push_back(fmt("the first contact lasts %.2g periods of the lowest mode (%.0f Hz): the modes are "
                            "barely excited, so the sound is mostly the body's sudden stop",
                            pr.contactToModePeriod, pr.lowestModeHz));
    }
    if (!modal.modes.empty()) {
        notes.push_back(fmt("the lowest %.0f modes are simulated (to %.0f Hz); the floor is rigid for the sound",
                            static_cast<double>(modal.modes.size()), modal.modes.back().omega / (2 * kPi)));
    }
    {
        int caps = 8;  // as ref_box_drop.cpp places them
        for (int a = 0; a < 3; ++a) {
            if (spec.edgeSpacing > 0) {
                caps += 4 * std::clamp(static_cast<int>(std::lround(spec.size[static_cast<size_t>(a)] / spec.edgeSpacing)) - 1, 0, 63);
            }
        }
        notes.push_back(fmt("contact through %.0f caps of radius %.3g mm at the corners and along the edges; no "
                            "friction; a face lying flat bears on its rim",
                            static_cast<double>(caps), capRadius(spec) * 1e3));
    }
    notes.push_back("radiation: compact monopole + dipole below ka 0.5, baffled Rayleigh over the faces that face "
                    "the observer above ka 2; narrow faces over-radiate in the Rayleigh term");
    for (std::string& n : notes) out.notes.push_back(std::move(n));

    // The report.
    std::string& t = out.text;
    t = "box " + spec.body.name + fmt(" %.3g x %.3g x %.3g m, %.3g kg (material mass %.4g kg) at %.3g m/s onto ",
                                      spec.size[0], spec.size[1], spec.size[2], out.massUsed, pr.materialMass,
                                      out.speedUsed) +
        spec.floor.name + fmt("; observer %.2f m at %.0f deg", spec.observerDistance, spec.observerElevationDeg) +
        (spec.floorMirror ? ", floor reflects\n" : ", free field\n");
    t += fmt("hertz (first cap, effective mass): E* %.3g GPa, duration %.3g ms, peak %.3g N, mean pressure %.3g MPa",
             pr.effectiveModulus / 1e9, pr.hertzDuration * 1e3, pr.hertzPeakForce, pr.hertzMeanPressure / 1e6);
    if (pr.yieldSpeed > 0) t += fmt("; yields above %.3g m/s", pr.yieldSpeed);
    t += "\n";
    for (size_t c = 0; c < out.contacts.size(); ++c) {
        const Contact& k = out.contacts[c];
        t += fmt("contact %.0f t=%.2fms dur %.3gms in %.3g out %.3g m/s e=%.2f peak %.3gN", c + 1.0, k.time * 1e3,
                 k.duration * 1e3, k.approachSpeed, k.reboundSpeed, k.restitution, k.peakForce);
        t += fmt(" indent %.3gmm", k.maxIndent * 1e3);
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
    t += fmt("modes: %.0f, lowest %.0f Hz; loudest:\n", static_cast<double>(out.modes.size()), pr.lowestModeHz);
    for (size_t i = 0; i < loud.size() && i < 6; ++i) {
        const ModeResult& r = *loud[i];
        t += fmt("  class %.0f #%.0f %.0fHz t60 %.3gs energy %.3gJ peak %.3gPa share %.2f%%\n", r.mode.degree,
                 r.mode.overtone, r.mode.freqHz, r.t60, r.energy, r.radiatedPeakPa, r.radiatedEnergyShare * 100);
    }
    for (const std::string& n : out.notes) t += "note: " + n + "\n";
    return true;
}

} // namespace broaudio::reference
