// The box's free-free modes (include/broaudio/reference/box.h): mesh sizing,
// the eight parity classes solved on one octant and merged, and the mode
// shapes evaluated anywhere on the whole body.

#include "ref_fe.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace broaudio::reference::detail {

namespace {

constexpr double kPiD = 3.14159265358979323846;

// The bricks per half wave at the wavenumber of the highest wanted mode.
constexpr double kElemsPerHalfWave = 2.0;

// Half-wave triples (i, j, l), not all zero, with
// sqrt((i/Lx)^2 + (j/Ly)^2 + (l/Lz)^2) <= K: a count of the box's modes
// below that wavenumber, one per standing-wave pattern.
long countPatterns(const std::array<double, 3>& L, double K) {
    long c = 0;
    const int imax = static_cast<int>(K * L[0]);
    for (int i = 0; i <= imax; ++i) {
        const double ri = K * K - (i / L[0]) * (i / L[0]);
        if (ri < 0) break;
        const int jmax = static_cast<int>(std::sqrt(ri) * L[1]);
        for (int j = 0; j <= jmax; ++j) {
            const double rj = ri - (j / L[1]) * (j / L[1]);
            if (rj < 0) break;
            c += static_cast<long>(std::sqrt(rj) * L[2]) + 1;
        }
    }
    return c - 1;
}

} // namespace

Vec3 BoxModal::displacement(const Mode& mode, const Vec3& p) const {
    double sh[3][3];
    int e[3];
    for (int a = 0; a < 3; ++a) {
        const double q = std::min(std::fabs(p[a]), half[a]);
        const double t = q / half[a] * mesh.elems[a];
        e[a] = std::min(static_cast<int>(t), mesh.elems[a] - 1);
        quadShape(2.0 * (t - e[a]) - 1.0, sh[a]);
    }
    Vec3 u{0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double wij = sh[0][i] * sh[1][j];
            if (wij == 0.0) continue;
            for (int k = 0; k < 3; ++k) {
                const double w = wij * sh[2][k];
                if (w == 0.0) continue;
                const size_t node = static_cast<size_t>(mesh.nodeIndex(2 * e[0] + i, 2 * e[1] + j, 2 * e[2] + k));
                for (int c = 0; c < 3; ++c) u[c] += w * mode.u[node * 3 + c];
            }
        }
    }
    // Reflect into the point's octant: u(R x) = eps R u(x) per mirror.
    for (int a = 0; a < 3; ++a) {
        if (p[a] >= 0) continue;
        const double eps = ((mode.cls >> a) & 1) ? -1.0 : 1.0;
        for (int c = 0; c < 3; ++c) u[c] *= (c == a) ? -eps : eps;
    }
    return u;
}

double surfaceModalMass(const BoxModal& modal, const BoxModal::Mode& md) {
    // The largest displacement on the octant's outer faces, which reflect onto the whole surface.
    const OctantMesh& mesh = modal.mesh;
    double peak = 0;
    for (int ix = 0; ix < mesh.nodes[0]; ++ix) {
        for (int iy = 0; iy < mesh.nodes[1]; ++iy) {
            for (int iz = 0; iz < mesh.nodes[2]; ++iz) {
                if (ix != mesh.nodes[0] - 1 && iy != mesh.nodes[1] - 1 && iz != mesh.nodes[2] - 1) continue;
                const size_t n = static_cast<size_t>(mesh.nodeIndex(ix, iy, iz)) * 3;
                peak = std::max(peak, md.u[n] * md.u[n] + md.u[n + 1] * md.u[n + 1] + md.u[n + 2] * md.u[n + 2]);
            }
        }
    }
    return peak > 0 ? 1.0 / peak : 0.0;
}

bool solveBoxModal(const Material& mat, const std::array<double, 3>& size, int maxModes, double maxHz,
                   BoxModal& out, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    const auto t0 = std::chrono::steady_clock::now();
    out = BoxModal{};
    for (double s : size) {
        if (!(s > 0 && s < 100)) return fail("each box dimension must be in (0, 100) m");
    }
    if (!(mat.youngPa > 0 && mat.density > 0 && mat.poisson > -1 && mat.poisson < 0.5)) {
        return fail("the body needs a positive Young's modulus and density and a Poisson's ratio in (-1, 0.5)");
    }
    if (maxModes < 1 || maxModes > 400) return fail("maxModes must be 1..400");

    // Mesh: the wavenumber below which the box has about maxModes + 6 patterns.
    double lo = 0, hi = 1.0 / std::min({size[0], size[1], size[2]});
    while (countPatterns(size, hi) < maxModes + 6) hi *= 1.5;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (countPatterns(size, mid) >= maxModes + 6) hi = mid;
        else lo = mid;
    }
    const double K = hi;  // half waves per metre
    OctantMesh& mesh = out.mesh;
    for (int a = 0; a < 3; ++a) {
        out.half[a] = 0.5 * size[a];
        const int full = std::max(2, static_cast<int>(std::ceil(kElemsPerHalfWave * K * size[a])));
        mesh.elems[a] = (full + 1) / 2;
        mesh.nodes[a] = 2 * mesh.elems[a] + 1;
        out.fullElements[a] = 2 * mesh.elems[a];
    }
    mesh.half = out.half;
    mesh.order = {0, 1, 2};
    std::sort(mesh.order.begin(), mesh.order.end(), [&](int a, int b) { return mesh.nodes[a] > mesh.nodes[b]; });
    {
        const double n = 3.0 * mesh.nodeCount();
        const double plane = 3.0 * mesh.nodes[mesh.order[1]] * mesh.nodes[mesh.order[2]];
        if (n * (2 * plane) * (2 * plane) > 4e10) {
            return fail("the box needs too fine a mesh for that many modes (its proportions are extreme); "
                        "ask for fewer modes");
        }
    }

    const BrickMatrices brick = brickMatrices(
        mat, {out.half[0] / mesh.elems[0], out.half[1] / mesh.elems[1], out.half[2] / mesh.elems[2]});

    // A shift below the lowest flexural mode: a free-free beam's first bending
    // mode across the thinnest dimension, or a shear wave across the longest.
    std::array<double, 3> s = size;
    std::sort(s.begin(), s.end());
    const double cs = std::sqrt(mat.youngPa / (2.0 * (1.0 + mat.poisson)) / mat.density);
    const double wBeam = 22.37 * s[0] / (s[2] * s[2]) * std::sqrt(mat.youngPa / (12.0 * mat.density));
    const double wEst = std::min(wBeam, kPiD * cs / s[2]);
    const double shift = -0.2 * wEst * wEst;
    const double lamMax = maxHz > 0 ? std::pow(2.0 * kPiD * maxHz, 2) : 1e300;

    struct ClassRun {
        ClassSystem sys;
        BandMatrix factor;
        int want = 0;
        std::vector<EigenPair> pairs;
    };
    std::vector<ClassRun> runs(8);
    for (int c = 0; c < 8; ++c) {
        ClassRun& r = runs[static_cast<size_t>(c)];
        assembleClass(mesh, brick, c, r.sys);
        out.maxDofs = std::max(out.maxDofs, r.sys.n);
        r.factor = r.sys.k;
        for (size_t i = 0; i < r.factor.a.size(); ++i) r.factor.a[i] -= shift * r.sys.m.a[i];
        if (!r.factor.cholesky()) return fail("the stiffness factorisation failed (degenerate mesh)");
        r.want = (3 * maxModes + 15) / 16 + 2;
        lanczosLowest(r.sys, r.factor, shift, r.want, r.pairs);
    }
    // Every class must reach past the global cut, or it may hold more modes below it.
    for (int round = 0; round < 8; ++round) {
        std::vector<double> all;
        for (const ClassRun& r : runs) {
            for (const EigenPair& e : r.pairs) {
                if (e.lambda <= lamMax) all.push_back(e.lambda);
            }
        }
        std::sort(all.begin(), all.end());
        const double cut = static_cast<int>(all.size()) >= maxModes ? all[static_cast<size_t>(maxModes - 1)] : lamMax;
        bool again = false;
        for (ClassRun& r : runs) {
            const int cap = r.sys.n - (r.sys.rigid.empty() ? 0 : 1);
            if (static_cast<int>(r.pairs.size()) < r.want || r.want >= cap) continue;
            if (r.pairs.back().lambda < cut) {
                r.want = std::min(cap, r.want * 2);
                lanczosLowest(r.sys, r.factor, shift, r.want, r.pairs);
                again = true;
            }
        }
        if (!again) break;
    }

    // Merge, lowest first, and expand each shape to the octant's nodes.
    const double scale = 1.0 / std::sqrt(8.0);  // unit modal mass over the whole body
    for (int c = 0; c < 8; ++c) {
        const ClassRun& r = runs[static_cast<size_t>(c)];
        for (size_t i = 0; i < r.pairs.size(); ++i) {
            const EigenPair& e = r.pairs[i];
            if (e.lambda > lamMax || !(e.lambda > 0)) continue;
            BoxModal::Mode m;
            m.omega = std::sqrt(e.lambda);
            m.cls = c;
            m.rank = static_cast<int>(i);
            m.residual = e.residual;
            m.u.assign(r.sys.dofOf.size(), 0.0);
            for (size_t d = 0; d < r.sys.dofOf.size(); ++d) {
                const int g = r.sys.dofOf[d];
                if (g >= 0) m.u[d] = e.x[static_cast<size_t>(g)] * scale;
            }
            out.modes.push_back(std::move(m));
        }
    }
    std::sort(out.modes.begin(), out.modes.end(), [](const BoxModal::Mode& a, const BoxModal::Mode& b) {
        return a.omega < b.omega;
    });
    if (static_cast<int>(out.modes.size()) > maxModes) out.modes.resize(static_cast<size_t>(maxModes));
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

} // namespace broaudio::reference::detail

namespace broaudio::reference {

bool boxModes(const Material& m, const std::array<double, 3>& size, int maxModes, double maxHz, BoxModeSet& out,
              std::string* error) {
    detail::BoxModal modal;
    if (!detail::solveBoxModal(m, size, maxModes, maxHz, modal, error)) return false;
    out = BoxModeSet{};
    out.elements = modal.fullElements;
    out.dofs = modal.maxDofs;
    out.seconds = modal.seconds;
    for (const detail::BoxModal::Mode& md : modal.modes) {
        BoxMode b;
        b.freqHz = md.omega / (2.0 * 3.14159265358979323846);
        b.symmetry = md.cls;
        b.rank = md.rank;
        b.residual = md.residual;
        b.modalMass = detail::surfaceModalMass(modal, md);
        out.modes.push_back(b);
    }
    return true;
}

} // namespace broaudio::reference
