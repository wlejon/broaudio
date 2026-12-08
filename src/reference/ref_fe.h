#pragma once

// Finite elements for the box's free-free modes (include/broaudio/reference/box.h):
// symmetric banded matrices with a Cholesky factor, the 27-node brick's
// stiffness and mass, the octant mesh with each parity class's cut-plane
// conditions, and the shift-invert block Lanczos eigensolver. Internal.

#include "broaudio/reference/box.h"

#include <array>
#include <vector>

namespace broaudio::reference::detail {

using Vec3 = std::array<double, 3>;

// A symmetric matrix of half-bandwidth bw, its lower band stored by rows:
// row i holds columns i - bw .. i.
struct BandMatrix {
    int n = 0, bw = 0;
    std::vector<double> a;

    void resize(int size, int halfBand);
    double& at(int i, int j) { return a[static_cast<size_t>(i) * (bw + 1) + (j - i + bw)]; }  // i >= j >= i - bw
    void multiply(const double* x, double* y) const;  // y = A x
    bool cholesky();                                  // in place, A = L L^T; false if not positive definite
    void solve(double* x) const;                      // after cholesky(): x <- A^-1 x
};

// The same symmetric matrix as compressed full rows (both triangles, zeros
// dropped): a product costs its nonzeros, not its band.
struct SparseRows {
    std::vector<int> start, col;
    std::vector<double> val;

    void fromBand(const BandMatrix& b);
    void multiply(const double* x, double* y) const;
};

// The 81 x 81 stiffness and mass of a triquadratic brick of size d, exact
// (3 x 3 x 3 Gauss). Local dof = 3 * node + component, node = (i * 3 + j) * 3 + k
// for its grid offsets i, j, k in 0..2 along x, y, z.
struct BrickMatrices {
    std::vector<double> k, m;
};
BrickMatrices brickMatrices(const Material& mat, const Vec3& d);

// Quadratic Lagrange shape functions on [-1, 1] at nodes -1, 0, 1.
void quadShape(double xi, double n[3]);

// One octant of the box, [0, half] along each axis, as a regular grid of
// bricks, and one parity class's unknowns on it.
struct OctantMesh {
    Vec3 half{};                 // the octant's extent
    std::array<int, 3> elems{};  // bricks per axis
    std::array<int, 3> nodes{};  // 2 * elems + 1
    std::array<int, 3> order{};  // axes from slowest to fastest varying in the numbering

    int nodeCount() const { return nodes[0] * nodes[1] * nodes[2]; }
    int nodeIndex(int ix, int iy, int iz) const { return (ix * nodes[1] + iy) * nodes[2] + iz; }
    Vec3 nodePos(int ix, int iy, int iz) const;
};

struct ClassSystem {
    int cls = 0;
    std::vector<int> dofOf;    // node * 3 + component -> unknown, or -1 where the class fixes it
    int n = 0;
    BandMatrix k, m;
    SparseRows ks, ms;         // k and m for products
    std::vector<double> rigid; // the rigid-body mode this class holds (M-normalised), or empty
};

// Numbers the class's unknowns (slowest axis first) and assembles K and M.
void assembleClass(const OctantMesh& mesh, const BrickMatrices& brick, int cls, ClassSystem& out);

struct EigenPair {
    double lambda = 0;          // omega^2
    double residual = 0;
    std::vector<double> x;      // M-normalised over the octant's unknowns
};

// The lowest `want` eigenpairs of K x = lambda M x above the shift (which
// must lie below every eigenvalue), the class's rigid mode deflated.
// `factor` is K - shift M after cholesky().
void lanczosLowest(const ClassSystem& sys, const BandMatrix& factor, double shift, int want,
                   std::vector<EigenPair>& out);

// Eigenvalues (ascending) and orthonormal eigenvectors (columns of v, row
// major n x n) of a dense symmetric matrix by cyclic Jacobi.
void jacobiEigen(std::vector<double> a, int n, std::vector<double>& values, std::vector<double>& v);

// The box's modes, solved on its octant.
struct BoxModal {
    Vec3 half{};                // half sizes
    OctantMesh mesh;
    struct Mode {
        double omega = 0;
        int cls = 0, rank = 0;
        double residual = 0;
        std::vector<double> u;  // octant nodal displacement (3 per node), unit modal mass over the whole body
    };
    std::vector<Mode> modes;    // lowest first
    std::array<int, 3> fullElements{};
    int maxDofs = 0;
    double seconds = 0;

    // Displacement of mode j at a point of the whole body (origin at its centre).
    Vec3 displacement(const Mode& mode, const Vec3& p) const;
};

// The modal mass of `mode` for its shape scaled to unit largest displacement on the surface.
double surfaceModalMass(const BoxModal& modal, const BoxModal::Mode& mode);

bool solveBoxModal(const Material& m, const std::array<double, 3>& size, int maxModes, double maxHz,
                   BoxModal& out, std::string* error);

} // namespace broaudio::reference::detail
