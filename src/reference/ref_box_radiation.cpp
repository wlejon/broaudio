// The box's radiation (ref_box_internal.h): face cells carrying each
// channel's normal velocity, the Rayleigh integral over the faces that face
// the observer, the compact monopole and dipole from potential flow, and
// the blend between them.

#include "ref_box_internal.h"

#include <cmath>

namespace broaudio::reference::detail {

namespace {

// int int dX dY / R and int int Z / R^3 dX dY, corner terms of a rectangle.
double singleCorner(double X, double Y, double Z) {
    const double R = std::sqrt(X * X + Y * Y + Z * Z);
    auto logSum = [&](double t, double other) {
        // log(t + R), stable when t is negative and close to -R.
        if (t >= 0) return std::log(t + R);
        const double q = other * other + Z * Z;
        return q > 0 ? std::log(q / (R - t)) : 0.0;
    };
    double f = 0;
    if (X != 0) f += X * logSum(Y, X);
    if (Y != 0) f += Y * logSum(X, Y);
    if (Z != 0 && R > 0) f -= Z * std::atan(X * Y / (Z * R));
    return f;
}

double solidCorner(double X, double Y, double Z) {
    if (Z == 0) return 0.0;
    const double R = std::sqrt(X * X + Y * Y + Z * Z);
    return std::atan(X * Y / (Z * R));
}

double sinc(double x) { return std::fabs(x) < 1e-8 ? 1.0 : std::sin(x) / x; }

} // namespace

void panelIntegrals(const Panel& pn, const Vec3& x, double& single, double& dbl) {
    const int a = pn.axis, b = (a + 1) % 3, c = (a + 2) % 3;
    const double Z = x[a] - pn.p[a];
    const double X1 = pn.p[b] - 0.5 * pn.du - x[b], X2 = pn.p[b] + 0.5 * pn.du - x[b];
    const double Y1 = pn.p[c] - 0.5 * pn.dv - x[c], Y2 = pn.p[c] + 0.5 * pn.dv - x[c];
    single = singleCorner(X2, Y2, Z) - singleCorner(X1, Y2, Z) - singleCorner(X2, Y1, Z) + singleCorner(X1, Y1, Z);
    const double om = solidCorner(X2, Y2, Z) - solidCorner(X1, Y2, Z) - solidCorner(X2, Y1, Z) + solidCorner(X1, Y1, Z);
    dbl = pn.sign * om;
}

// Exterior Neumann problem, collocated at the panel centres:
//   phi_i / 2 - sum_j phi_j int_j dG/dn_y = - sum_j v_j int_j G,  G = 1 / (4 pi |x - y|),
// n out of the body into the air.
bool solvePotential(const std::vector<Panel>& panels, std::vector<double>& rhsToPhi, int nrhs) {
    const size_t n = panels.size();
    std::vector<double> A(n * n), B(n * n);
    const double inv4pi = 1.0 / (4.0 * kPi);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double s, d;
            panelIntegrals(panels[j], panels[i].p, s, d);
            A[i * n + j] = (i == j ? 0.5 : 0.0) - d * inv4pi;
            B[i * n + j] = s * inv4pi;
        }
    }
    // Right-hand sides -B v.
    std::vector<double> rhs(rhsToPhi.size(), 0.0);
    for (int r = 0; r < nrhs; ++r) {
        const double* v = &rhsToPhi[static_cast<size_t>(r) * n];
        double* o = &rhs[static_cast<size_t>(r) * n];
        for (size_t i = 0; i < n; ++i) {
            double s = 0;
            for (size_t j = 0; j < n; ++j) s += B[i * n + j] * v[j];
            o[i] = -s;
        }
    }
    // LU with partial pivoting.
    std::vector<size_t> piv(n);
    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        for (size_t i = k + 1; i < n; ++i) {
            if (std::fabs(A[i * n + k]) > std::fabs(A[p * n + k])) p = i;
        }
        if (!(std::fabs(A[p * n + k]) > 1e-300)) return false;
        piv[k] = p;
        if (p != k) {
            for (size_t j = 0; j < n; ++j) std::swap(A[k * n + j], A[p * n + j]);
        }
        const double inv = 1.0 / A[k * n + k];
        for (size_t i = k + 1; i < n; ++i) {
            const double f = A[i * n + k] * inv;
            A[i * n + k] = f;
            if (f == 0.0) continue;
            for (size_t j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
        }
    }
    for (int r = 0; r < nrhs; ++r) {
        double* x = &rhs[static_cast<size_t>(r) * n];
        for (size_t k = 0; k < n; ++k) std::swap(x[k], x[piv[k]]);
        for (size_t i = 0; i < n; ++i) {
            double s = x[i];
            for (size_t j = 0; j < i; ++j) s -= A[i * n + j] * x[j];
            x[i] = s;
        }
        for (size_t i = n; i-- > 0;) {
            double s = x[i];
            for (size_t j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
            x[i] = s / A[i * n + i];
        }
    }
    rhsToPhi.swap(rhs);
    return true;
}

double BoxRadiator::compactWeight(double ka) {
    constexpr double lo = 0.5, hi = 2.0;
    if (ka <= lo) return 1.0;
    if (ka >= hi) return 0.0;
    return 0.5 * (1.0 + std::cos(kPi * std::log(ka / lo) / std::log(hi / lo)));
}

void BoxRadiator::build(const BoxModal& modal, double rho, double c) {
    half_ = modal.half;
    rho_ = rho;
    c_ = c;
    a_ = std::max({half_[0], half_[1], half_[2]});
    const int nm = static_cast<int>(modal.modes.size());
    nch_ = 6 + nm;

    // Cells at the mesh's node spacing on each face.
    cells_.clear();
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, cc = (a + 2) % 3;
        const int nb = 2 * modal.fullElements[b], nc = 2 * modal.fullElements[cc];
        const double du = 2.0 * half_[b] / nb, dv = 2.0 * half_[cc] / nc;
        for (int s = -1; s <= 1; s += 2) {
            for (int i = 0; i < nb; ++i) {
                for (int j = 0; j < nc; ++j) {
                    Cell cl;
                    cl.axis = a;
                    cl.sign = s;
                    cl.p[a] = s * half_[a];
                    cl.p[b] = -half_[b] + (i + 0.5) * du;
                    cl.p[cc] = -half_[cc] + (j + 0.5) * dv;
                    cl.du = du;
                    cl.dv = dv;
                    cl.area = du * dv;
                    cells_.push_back(cl);
                }
            }
        }
    }
    const size_t ncell = cells_.size();
    vn_.assign(ncell * static_cast<size_t>(nch_), 0.0);
    for (size_t i = 0; i < ncell; ++i) {
        const Cell& cl = cells_[i];
        Vec3 n{0, 0, 0};
        n[cl.axis] = cl.sign;
        double* v = &vn_[i * nch_];
        for (int t = 0; t < 3; ++t) v[t] = n[t];
        // Rotation about axis t: velocity e_t x p.
        const Vec3& p = cl.p;
        v[3] = (0.0 * n[0]) + (-p[2]) * n[1] + p[1] * n[2];
        v[4] = p[2] * n[0] + 0.0 * n[1] + (-p[0]) * n[2];
        v[5] = (-p[1]) * n[0] + p[0] * n[1];
        for (int j = 0; j < nm; ++j) {
            const Vec3 u = modal.displacement(modal.modes[static_cast<size_t>(j)], p);
            v[6 + j] = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
        }
    }

    // Compact multipole: Q = int v_n dS, D = int (v_n y - phi n) dS.
    q_.assign(static_cast<size_t>(nch_), 0.0);
    d_.assign(static_cast<size_t>(nch_), Vec3{0, 0, 0});
    for (size_t i = 0; i < ncell; ++i) {
        const Cell& cl = cells_[i];
        for (int ch = 0; ch < nch_; ++ch) {
            const double f = vn_[i * nch_ + ch] * cl.area;
            q_[static_cast<size_t>(ch)] += f;
            for (int t = 0; t < 3; ++t) d_[static_cast<size_t>(ch)][t] += f * cl.p[t];
        }
    }
    // Panels: up to 14 along the largest dimension, at least one per face side.
    std::vector<Panel> panels;
    std::vector<int> cellPanel(ncell);
    const double hp = 2.0 * a_ / 14.0;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, cc = (a + 2) % 3;
        const int pb = std::max(1, static_cast<int>(std::lround(2.0 * half_[b] / hp)));
        const int pc = std::max(1, static_cast<int>(std::lround(2.0 * half_[cc] / hp)));
        for (int s = -1; s <= 1; s += 2) {
            const size_t base = panels.size();
            for (int i = 0; i < pb; ++i) {
                for (int j = 0; j < pc; ++j) {
                    Panel pn;
                    pn.axis = a;
                    pn.sign = s;
                    pn.du = 2.0 * half_[b] / pb;
                    pn.dv = 2.0 * half_[cc] / pc;
                    pn.p[a] = s * half_[a];
                    pn.p[b] = -half_[b] + (i + 0.5) * pn.du;
                    pn.p[cc] = -half_[cc] + (j + 0.5) * pn.dv;
                    panels.push_back(pn);
                }
            }
            for (size_t k = 0; k < ncell; ++k) {
                const Cell& cl = cells_[k];
                if (cl.axis != a || cl.sign != s) continue;
                const int i = std::min(pb - 1, static_cast<int>((cl.p[b] + half_[b]) / (2.0 * half_[b] / pb)));
                const int j = std::min(pc - 1, static_cast<int>((cl.p[cc] + half_[cc]) / (2.0 * half_[cc] / pc)));
                cellPanel[k] = static_cast<int>(base) + i * pc + j;
            }
        }
    }
    const size_t np = panels.size();
    std::vector<double> rhs(np * static_cast<size_t>(nch_), 0.0);
    for (size_t k = 0; k < ncell; ++k) {
        const size_t pi = static_cast<size_t>(cellPanel[k]);
        const double w = cells_[k].area / (panels[pi].du * panels[pi].dv);
        for (int ch = 0; ch < nch_; ++ch) rhs[static_cast<size_t>(ch) * np + pi] += w * vn_[k * nch_ + ch];
    }
    if (solvePotential(panels, rhs, nch_)) {
        for (int ch = 0; ch < nch_; ++ch) {
            for (size_t j = 0; j < np; ++j) {
                const double f = rhs[static_cast<size_t>(ch) * np + j] * panels[j].du * panels[j].dv;
                d_[static_cast<size_t>(ch)][panels[j].axis] -= f * panels[j].sign;
            }
        }
    }
}

void BoxRadiator::rayleigh(double omega, const Vec3& obs, std::vector<cplx>& acc) const {
    const double k = omega / c_;
    const cplx pre = cplx(0.0, -omega * rho_ / (2.0 * kPi));
    const size_t ncell = cells_.size();
    for (size_t i = 0; i < ncell; ++i) {
        const Cell& cl = cells_[i];
        // Only a face that faces the observer radiates to it.
        if (cl.sign * obs[cl.axis] <= half_[cl.axis]) continue;
        const Vec3 r{obs[0] - cl.p[0], obs[1] - cl.p[1], obs[2] - cl.p[2]};
        const double R = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        const int b = (cl.axis + 1) % 3, cc = (cl.axis + 2) % 3;
        const double shape = sinc(0.5 * k * cl.du * r[b] / R) * sinc(0.5 * k * cl.dv * r[cc] / R);
        // (std::polar takes no negative length, and `shape` changes sign.)
        const cplx g = pre * (cl.area * shape / R) * std::polar(1.0, k * R);
        const double* v = &vn_[i * nch_];
        for (int ch = 0; ch < nch_; ++ch) acc[static_cast<size_t>(ch)] += v[ch] * g;
    }
}

void BoxRadiator::compact(double omega, const Vec3& obs, std::vector<cplx>& acc) const {
    const double k = omega / c_;
    const double r = std::sqrt(obs[0] * obs[0] + obs[1] * obs[1] + obs[2] * obs[2]);
    const Vec3 u{obs[0] / r, obs[1] / r, obs[2] / r};
    const cplx e = std::polar(1.0, k * r);
    const cplx iwr = cplx(0.0, omega * rho_);
    const cplx mono = -e / (4.0 * kPi * r);
    const cplx dip = -(cplx(1.0, -k * r)) * e / (4.0 * kPi * r * r);
    for (int ch = 0; ch < nch_; ++ch) {
        const Vec3& d = d_[static_cast<size_t>(ch)];
        acc[static_cast<size_t>(ch)] += iwr * (q_[static_cast<size_t>(ch)] * mono + (u[0] * d[0] + u[1] * d[1] + u[2] * d[2]) * dip);
    }
}

void BoxRadiator::transfer(double omega, const Vec3& obs, const Vec3* image, std::vector<cplx>& out) const {
    out.assign(static_cast<size_t>(nch_), cplx(0, 0));
    const double w = compactWeight(omega / c_ * a_);
    std::vector<cplx> tmp(static_cast<size_t>(nch_));
    for (int pass = 0; pass < (image ? 2 : 1); ++pass) {
        const Vec3& o = pass == 0 ? obs : *image;
        if (w > 0) {
            std::fill(tmp.begin(), tmp.end(), cplx(0, 0));
            compact(omega, o, tmp);
            for (int ch = 0; ch < nch_; ++ch) out[static_cast<size_t>(ch)] += w * tmp[static_cast<size_t>(ch)];
        }
        if (w < 1) {
            std::fill(tmp.begin(), tmp.end(), cplx(0, 0));
            rayleigh(omega, o, tmp);
            for (int ch = 0; ch < nch_; ++ch) out[static_cast<size_t>(ch)] += (1.0 - w) * tmp[static_cast<size_t>(ch)];
        }
    }
}

} // namespace broaudio::reference::detail
