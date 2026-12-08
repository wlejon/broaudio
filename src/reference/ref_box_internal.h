#pragma once

// Internals of the box drop (include/broaudio/reference/box.h): the
// elastic-plastic law of one contact cap, and the radiation of the box's
// surface motions to an observer.

#include "ref_fe.h"
#include "ref_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace broaudio::reference::detail {

// Thornton (1997) for one cap, as the sphere drop uses it: Hertz up to the
// limiting contact pressure py, then F = Fy + pi py R (d - dy) on loading,
// and Hertzian unloading from the peak with an enlarged radius Rp onto a
// permanent dent dp; a Flores term on top when a restitution is imposed.
struct CapLaw {
    double es = 0, radius = 0, py = 0, dy = 0, fy = 0, kh = 0;
    double dmax = 0, fmax = 0, rp = 0, dp = 0;
    bool plastic = false;
    double damp = 0;  // per m/s of approach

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
    // dF/dd near depth d, an upper bound over the next short stretch.
    double stiffness(double d) const {
        const double dd = std::max(d, dmax);
        double k = 2.0 * es * std::sqrt(radius * std::max(dd, 0.0));
        if (plastic) k = std::max(k, 2.0 * es * std::sqrt(rp * std::max(dmax - dp, 0.0)));
        return k;
    }
    void update(double d) {
        if (d <= dmax) return;
        dmax = d;
        fmax = loading(d);
        if (py > 0 && d > dy) {
            plastic = true;
            const double ap = std::sqrt((2.0 * fmax + fy) / (2.0 * kPi * py));
            rp = 4.0 * es * ap * ap * ap / (3.0 * fmax);
            dp = dmax - std::pow(3.0 * fmax / (4.0 * es * std::sqrt(rp)), 2.0 / 3.0);
        }
    }
};

// The box's surface motions, radiated. Channels 0..2 are translations along
// the body axes, 3..5 rotations about them (rad/s), then one per mode (its
// generalised velocity, unit modal mass). Positions are in the body frame,
// origin at the centre.
class BoxRadiator {
public:
    // Builds the face cells (the mesh's node spacing), each channel's normal
    // velocity on them, and the compact multipole from the potential-flow
    // panel solution.
    void build(const BoxModal& modal, double rho, double c);

    int channels() const { return nch_; }
    double charRadius() const { return a_; }

    // Pressure at `obs` (and at `image` too when given) per unit velocity of
    // each channel, exp(-i omega t) convention.
    void transfer(double omega, const Vec3& obs, const Vec3* image, std::vector<cplx>& out) const;

    // The two limits by themselves (tests and the blend).
    void rayleigh(double omega, const Vec3& obs, std::vector<cplx>& acc) const;
    void compact(double omega, const Vec3& obs, std::vector<cplx>& acc) const;
    static double compactWeight(double ka);

    // Monopole (volume velocity) and dipole moment per unit channel velocity.
    const std::vector<double>& monopole() const { return q_; }
    const std::vector<Vec3>& dipole() const { return d_; }

    struct Cell {
        Vec3 p;
        int axis = 0;
        double sign = 1, area = 0, du = 0, dv = 0;  // du along axis + 1, dv along axis + 2 (mod 3)
    };
    const std::vector<Cell>& cells() const { return cells_; }
    // Normal velocity of channel ch on cell i.
    double vn(int ch, size_t i) const { return vn_[i * static_cast<size_t>(nch_) + static_cast<size_t>(ch)]; }

private:
    Vec3 half_{};
    double rho_ = 1.204, c_ = 343, a_ = 0;
    int nch_ = 0;
    std::vector<Cell> cells_;
    std::vector<double> vn_;  // cell-major: cell i's channels together
    std::vector<double> q_;
    std::vector<Vec3> d_;
};

// The caps' radius: edgeRadius, or by default 3 mm or a quarter of the
// smallest dimension, whichever is less (so a pane's edge stays inside it).
inline double capRadius(const BoxDrop& s) {
    if (s.edgeRadius > 0) return s.edgeRadius;
    return std::min(0.003, 0.25 * std::min({s.size[0], s.size[1], s.size[2]}));
}

using Quat = std::array<double, 4>;  // w, x, y, z

// Rotation matrix (row major) of a unit quaternion.
inline std::array<double, 9> quatMatrix(const Quat& q) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}
inline Vec3 mulM(const std::array<double, 9>& r, const Vec3& v) {
    return {r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
            r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
}
inline Vec3 mulMT(const std::array<double, 9>& r, const Vec3& v) {
    return {r[0] * v[0] + r[3] * v[1] + r[6] * v[2], r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
            r[2] * v[0] + r[5] * v[1] + r[8] * v[2]};
}

// The stretch around one or more contacts, recorded at the internal rate:
// there the modes move broadband and the body is accelerated by the floor, so
// both are radiated through the full transfer at the pose the window opened in.
struct BoxWindow {
    size_t start = 0;
    size_t contactEnd = SIZE_MAX;
    std::array<double, 9> rot{};           // body to world at opening
    Vec3 centre{};
    std::vector<cplx> zStart;              // each mode's amplitude just before start
    std::vector<std::vector<float>> qd;    // each mode's velocity from start
    std::vector<std::array<float, 6>> acc; // the floor's linear (m/s^2) and angular (rad/s^2) acceleration, world frame
};

// What the simulation hands to the sound stage.
struct BoxRun {
    double fsInt = 0;
    size_t total = 0;
    size_t ramp = 0;
    Vec3 observer{}, image{};              // world frame
    bool mirror = true;
    std::vector<double> modal;             // the modes as narrow resonances, outside the windows' weight
    std::vector<BoxWindow> windows;
    std::vector<double> modePeak, modeEnergySum, modeEnergyAfterFirst;
    std::vector<double> modeSigma;
};

// Runs the drop: contacts and predictions into `out`, the recorded motion
// into `run`. False with `error` for a bad spec.
bool simulateBoxDrop(const BoxDrop& spec, const BoxModal& modal, const BoxRadiator& rad, ImpactReference& out,
                     BoxRun& run, std::string* error);

// Radiates the windows, decimates, and fills the pressure, modes and report.
void finishBoxDrop(const BoxDrop& spec, const BoxModal& modal, const BoxRadiator& rad, BoxRun& run,
                   ImpactReference& out);

// Potential flow around the box (Laplace, exterior Neumann) by constant
// rectangular panels, collocated at their centres with exact panel
// integrals. Each panel: centre, normal axis and sign, extents.
struct Panel {
    Vec3 p;
    int axis = 0;
    double sign = 1, du = 0, dv = 0;
};
// int over the panel of 1 / |x - y| dS_y, and of n_y . (x - y) / |x - y|^3 dS_y.
void panelIntegrals(const Panel& pn, const Vec3& x, double& single, double& dbl);
// Surface potential phi for each right-hand side of normal velocities (one
// per panel, rhs-major), in place.
bool solvePotential(const std::vector<Panel>& panels, std::vector<double>& rhsToPhi, int nrhs);

} // namespace broaudio::reference::detail
