// Banded matrices, the 27-node brick and the octant assembly of ref_fe.h.

#include "ref_fe.h"

#include <algorithm>
#include <cmath>

namespace broaudio::reference::detail {

void BandMatrix::resize(int size, int halfBand) {
    n = size;
    bw = halfBand;
    a.assign(static_cast<size_t>(n) * (bw + 1), 0.0);
}

void BandMatrix::multiply(const double* x, double* y) const {
    for (int i = 0; i < n; ++i) y[i] = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* row = &a[static_cast<size_t>(i) * (bw + 1)];
        const int j0 = std::max(0, i - bw);
        double s = 0.0;
        const double xi = x[i];
        for (int j = j0; j < i; ++j) {
            const double v = row[j - i + bw];
            s += v * x[j];
            y[j] += v * xi;
        }
        y[i] += s + row[bw] * xi;
    }
}

namespace {

// A dot product with four independent sums, so it pipelines without
// reassociation flags.
inline double dot4(const double* a, const double* b, int n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    for (; k < n; ++k) s0 += a[k] * b[k];
    return (s0 + s1) + (s2 + s3);
}

} // namespace

bool BandMatrix::cholesky() {
    const size_t stride = static_cast<size_t>(bw) + 1;
    for (int i = 0; i < n; ++i) {
        double* ri = &a[i * stride];
        const int j0 = std::max(0, i - bw);
        for (int j = j0; j <= i; ++j) {
            const double* rj = &a[j * stride];
            // Columns k in [i - bw, j) are stored in both rows.
            const int k0 = j0;
            double s = ri[j - i + bw];
            const double* pi = ri + (k0 - i + bw);
            const double* pj = rj + (k0 - j + bw);
            s -= dot4(pi, pj, j - k0);
            if (j == i) {
                if (!(s > 0)) return false;
                ri[bw] = std::sqrt(s);
            } else {
                ri[j - i + bw] = s / rj[bw];
            }
        }
    }
    return true;
}

void BandMatrix::solve(double* x) const {
    const size_t stride = static_cast<size_t>(bw) + 1;
    for (int i = 0; i < n; ++i) {
        const double* ri = &a[i * stride];
        const int k0 = std::max(0, i - bw);
        x[i] = (x[i] - dot4(ri + (k0 - i + bw), x + k0, i - k0)) / ri[bw];
    }
    for (int i = n - 1; i >= 0; --i) {
        const double* ri = &a[i * stride];
        x[i] /= ri[bw];
        const double xi = x[i];
        const int k0 = std::max(0, i - bw);
        for (int k = k0; k < i; ++k) x[k] -= ri[k - i + bw] * xi;
    }
}

void SparseRows::fromBand(const BandMatrix& b) {
    const int n = b.n;
    std::vector<int> count(static_cast<size_t>(n), 0);
    auto entry = [&](int i, int j) { return b.a[static_cast<size_t>(i) * (b.bw + 1) + (j - i + b.bw)]; };
    for (int i = 0; i < n; ++i) {
        for (int j = std::max(0, i - b.bw); j <= i; ++j) {
            if (entry(i, j) == 0.0) continue;
            ++count[static_cast<size_t>(i)];
            if (j != i) ++count[static_cast<size_t>(j)];
        }
    }
    start.assign(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < n; ++i) start[static_cast<size_t>(i) + 1] = start[static_cast<size_t>(i)] + count[static_cast<size_t>(i)];
    col.assign(static_cast<size_t>(start.back()), 0);
    val.assign(static_cast<size_t>(start.back()), 0.0);
    std::vector<int> fill(start.begin(), start.end() - 1);
    // Entry (i, j) of the lower band is also (j, i) of the upper.
    for (int i = 0; i < n; ++i) {
        for (int j = std::max(0, i - b.bw); j <= i; ++j) {
            const double v = entry(i, j);
            if (v == 0.0) continue;
            const size_t f = static_cast<size_t>(fill[static_cast<size_t>(i)]++);
            col[f] = j;
            val[f] = v;
            if (j != i) {
                const size_t g = static_cast<size_t>(fill[static_cast<size_t>(j)]++);
                col[g] = i;
                val[g] = v;
            }
        }
    }
}

void SparseRows::multiply(const double* x, double* y) const {
    const size_t n = start.size() - 1;
    for (size_t i = 0; i < n; ++i) {
        double s = 0;
        for (int k = start[i]; k < start[i + 1]; ++k) s += val[static_cast<size_t>(k)] * x[col[static_cast<size_t>(k)]];
        y[i] = s;
    }
}

void quadShape(double xi, double n[3]) {
    n[0] = 0.5 * xi * (xi - 1.0);
    n[1] = 1.0 - xi * xi;
    n[2] = 0.5 * xi * (xi + 1.0);
}

namespace {

void quadShapeD(double xi, double d[3]) {
    d[0] = xi - 0.5;
    d[1] = -2.0 * xi;
    d[2] = xi + 0.5;
}

// The 1D integrals over an element of length len: m = int N_i N_j,
// k = int N_i' N_j', g = int N_i' N_j.
struct Line {
    double m[3][3], k[3][3], g[3][3];
};

Line lineIntegrals(double len) {
    const double gx[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
    const double gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
    Line l{};
    for (int q = 0; q < 3; ++q) {
        double n[3], d[3];
        quadShape(gx[q], n);
        quadShapeD(gx[q], d);
        const double jac = 0.5 * len;  // dx / dxi
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                l.m[i][j] += gw[q] * n[i] * n[j] * jac;
                l.k[i][j] += gw[q] * d[i] * d[j] / jac;
                l.g[i][j] += gw[q] * d[i] * n[j];
            }
        }
    }
    return l;
}

} // namespace

BrickMatrices brickMatrices(const Material& mat, const Vec3& d) {
    const double E = mat.youngPa, nu = mat.poisson;
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const Line ln[3] = {lineIntegrals(d[0]), lineIntegrals(d[1]), lineIntegrals(d[2])};
    BrickMatrices b;
    b.k.assign(81 * 81, 0.0);
    b.m.assign(81 * 81, 0.0);
    auto idx = [](int node, int c) { return node * 3 + c; };
    for (int I = 0; I < 27; ++I) {
        const int Ii[3] = {I / 9, (I / 3) % 3, I % 3};
        for (int J = 0; J < 27; ++J) {
            const int Ji[3] = {J / 9, (J / 3) % 3, J % 3};
            // P[a][b] = int d_a phi_I d_b phi_J
            double P[3][3];
            for (int a = 0; a < 3; ++a) {
                for (int bb = 0; bb < 3; ++bb) {
                    double v = 1.0;
                    for (int ax = 0; ax < 3; ++ax) {
                        const Line& L = ln[ax];
                        const int i = Ii[ax], j = Ji[ax];
                        if (ax == a && ax == bb) v *= L.k[i][j];
                        else if (ax == a) v *= L.g[i][j];
                        else if (ax == bb) v *= L.g[j][i];
                        else v *= L.m[i][j];
                    }
                    P[a][bb] = v;
                }
            }
            const double lap = P[0][0] + P[1][1] + P[2][2];
            const double mass = mat.density * ln[0].m[Ii[0]][Ji[0]] * ln[1].m[Ii[1]][Ji[1]] * ln[2].m[Ii[2]][Ji[2]];
            for (int a = 0; a < 3; ++a) {
                for (int bb = 0; bb < 3; ++bb) {
                    double kv = lam * P[a][bb] + mu * P[bb][a];
                    if (a == bb) kv += mu * lap;
                    b.k[static_cast<size_t>(idx(I, a)) * 81 + idx(J, bb)] = kv;
                }
                b.m[static_cast<size_t>(idx(I, a)) * 81 + idx(J, a)] = mass;
            }
        }
    }
    return b;
}

Vec3 OctantMesh::nodePos(int ix, int iy, int iz) const {
    return {half[0] * ix / (nodes[0] - 1), half[1] * iy / (nodes[1] - 1), half[2] * iz / (nodes[2] - 1)};
}

void assembleClass(const OctantMesh& mesh, const BrickMatrices& brick, int cls, ClassSystem& out) {
    out.cls = cls;
    const int nn = mesh.nodeCount();
    out.dofOf.assign(static_cast<size_t>(nn) * 3, -1);
    int n = 0;
    const int a0 = mesh.order[0], a1 = mesh.order[1], a2 = mesh.order[2];
    int ijk[3];
    for (ijk[a0] = 0; ijk[a0] < mesh.nodes[a0]; ++ijk[a0]) {
        for (ijk[a1] = 0; ijk[a1] < mesh.nodes[a1]; ++ijk[a1]) {
            for (ijk[a2] = 0; ijk[a2] < mesh.nodes[a2]; ++ijk[a2]) {
                const int node = mesh.nodeIndex(ijk[0], ijk[1], ijk[2]);
                for (int c = 0; c < 3; ++c) {
                    bool fixed = false;
                    for (int ax = 0; ax < 3; ++ax) {
                        if (ijk[ax] != 0) continue;
                        const bool odd = (cls >> ax) & 1;
                        // Even under the mirror: no motion through the plane. Odd: none along it.
                        if (odd ? c != ax : c == ax) fixed = true;
                    }
                    if (!fixed) out.dofOf[static_cast<size_t>(node) * 3 + c] = n++;
                }
            }
        }
    }
    out.n = n;

    // Half-bandwidth from the elements' unknowns.
    int bw = 0;
    std::vector<int> g(81);
    auto gather = [&](int ex, int ey, int ez) {
        for (int l = 0; l < 27; ++l) {
            const int node = mesh.nodeIndex(2 * ex + l / 9, 2 * ey + (l / 3) % 3, 2 * ez + l % 3);
            for (int c = 0; c < 3; ++c) g[l * 3 + c] = out.dofOf[static_cast<size_t>(node) * 3 + c];
        }
    };
    for (int ex = 0; ex < mesh.elems[0]; ++ex) {
        for (int ey = 0; ey < mesh.elems[1]; ++ey) {
            for (int ez = 0; ez < mesh.elems[2]; ++ez) {
                gather(ex, ey, ez);
                int lo = n, hi = -1;
                for (int v : g) {
                    if (v < 0) continue;
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                if (hi >= lo) bw = std::max(bw, hi - lo);
            }
        }
    }
    out.k.resize(n, bw);
    out.m.resize(n, bw);
    for (int ex = 0; ex < mesh.elems[0]; ++ex) {
        for (int ey = 0; ey < mesh.elems[1]; ++ey) {
            for (int ez = 0; ez < mesh.elems[2]; ++ez) {
                gather(ex, ey, ez);
                for (int r = 0; r < 81; ++r) {
                    const int gi = g[r];
                    if (gi < 0) continue;
                    for (int s = 0; s < 81; ++s) {
                        const int gj = g[s];
                        if (gj < 0 || gj > gi) continue;
                        const size_t e = static_cast<size_t>(r) * 81 + s;
                        out.k.at(gi, gj) += brick.k[e];
                        if (brick.m[e] != 0.0) out.m.at(gi, gj) += brick.m[e];
                    }
                }
            }
        }
    }

    out.ks.fromBand(out.k);
    out.ms.fromBand(out.m);

    // The rigid-body mode of this class, if it holds one.
    out.rigid.clear();
    int kind = -1;  // 0..2 translation along that axis, 3..5 rotation about axis kind - 3
    switch (cls) {
    case 1: kind = 0; break;
    case 2: kind = 1; break;
    case 4: kind = 2; break;
    case 6: kind = 3; break;
    case 5: kind = 4; break;
    case 3: kind = 5; break;
    default: break;
    }
    if (kind < 0) return;
    std::vector<double> r(static_cast<size_t>(n), 0.0), mr(static_cast<size_t>(n));
    for (int ix = 0; ix < mesh.nodes[0]; ++ix) {
        for (int iy = 0; iy < mesh.nodes[1]; ++iy) {
            for (int iz = 0; iz < mesh.nodes[2]; ++iz) {
                const Vec3 p = mesh.nodePos(ix, iy, iz);
                Vec3 u{0, 0, 0};
                if (kind < 3) u[kind] = 1.0;
                else if (kind == 3) u = {0, -p[2], p[1]};
                else if (kind == 4) u = {p[2], 0, -p[0]};
                else u = {-p[1], p[0], 0};
                const int node = mesh.nodeIndex(ix, iy, iz);
                for (int c = 0; c < 3; ++c) {
                    const int d = out.dofOf[static_cast<size_t>(node) * 3 + c];
                    if (d >= 0) r[static_cast<size_t>(d)] = u[c];
                }
            }
        }
    }
    out.m.multiply(r.data(), mr.data());
    double nrm = 0;
    for (int i = 0; i < n; ++i) nrm += r[i] * mr[i];
    nrm = std::sqrt(nrm);
    for (double& v : r) v /= nrm;
    out.rigid = std::move(r);
}

} // namespace broaudio::reference::detail
