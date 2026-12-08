#pragma once

// The impact reference for rectangular solids (blocks, beams, slabs, panes):
// the free-free elastic modes of a box by finite elements. 27-node
// triquadratic bricks on a regular grid of one octant, solved once per
// parity class of the box's three mirror planes (8 classes, each with
// symmetric or antisymmetric conditions on the cut planes), consistent mass,
// and K x = w^2 M x by shift-invert block Lanczos on a banded Cholesky factor
// with full reorthogonalisation. The six rigid-body modes are deflated. The
// mesh is sized from the wavenumber below which the box has as many
// standing-wave patterns as modes are wanted: two bricks per half wave
// there, and at least two along every dimension (so a pane has two through
// its thickness).
//
// Pure computation on the calling thread; deterministic.

#include "broaudio/reference/impact.h"

#include <array>
#include <string>
#include <vector>

namespace broaudio::reference {

// One free-free elastic mode of a box.
struct BoxMode {
    double freqHz = 0;
    int symmetry = 0;      // parity class: bit 0 set = odd under the x = 0 mirror, bit 1 y, bit 2 z
    int rank = 0;          // 0 for the lowest mode of its class
    double modalMass = 0;  // kg, for the shape scaled so its largest surface displacement is 1
    double residual = 0;   // |K x - w^2 M x| / |K x| of the computed shape
};

struct BoxModeSet {
    std::vector<BoxMode> modes;           // lowest first, rigid-body modes left out
    std::array<int, 3> elements{0, 0, 0}; // bricks along x, y, z over the whole body
    int dofs = 0;                         // unknowns of the largest class
    double seconds = 0;                   // wall time of the solve
};

// The lowest `maxModes` (1..400) free-free modes of a box of `size`
// (Lx, Ly, Lz, m) below maxHz (0 = no limit). False with `error` set for a
// bad spec or a mesh too large to solve.
bool boxModes(const Material& m, const std::array<double, 3>& size, int maxModes, double maxHz, BoxModeSet& out,
              std::string* error = nullptr);

} // namespace broaudio::reference
