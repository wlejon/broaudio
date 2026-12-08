#pragma once

// The impact reference for rectangular solids (blocks, beams, slabs, panes)
// dropped onto a floor. The result is the same ImpactReference the sphere
// drop fills (include/broaudio/reference/impact.h), so whatever reads one
// reads the other. The stages:
//
//   modes       the free-free elastic modes of the box by finite elements:
//               27-node triquadratic bricks on a regular grid of one octant,
//               solved once per parity class of the box's three mirror planes
//               (8 classes, each with symmetric or antisymmetric conditions
//               on the cut planes), consistent mass, and K x = w^2 M x by
//               shift-invert block Lanczos on a banded Cholesky factor with
//               full reorthogonalisation. The six rigid-body modes are
//               deflated. The mesh is sized from the wavenumber below which
//               the box has as many standing-wave patterns as modes are
//               wanted: two bricks per half wave there, and at least two
//               along every dimension (so a pane has two through its
//               thickness).
//   contact     the body is rigid in 6 DOF plus its modes. Its 8 corners and
//               points spaced edgeSpacing apart along its 12 edges are
//               spherical caps of radius edgeRadius (by default 3 mm, or a
//               quarter of the smallest dimension if less), each with its own
//               Thornton elastic-plastic law against the floor (Hertz, then
//               linear plastic loading past the limiting contact pressure,
//               elastic unloading onto a dent the cap keeps for its next
//               touch). A face landing flat bears on the caps along its rim
//               (its interior never touches, as a real face's high points are
//               at its edges), so a flat landing's stiffness grows with the
//               number of caps. No friction: the floor pushes only along its
//               normal. A cap's indentation includes the modes' displacement
//               there, and its force drives every mode through the mode's
//               shape at the cap. The body bounces and rocks under gravity
//               until maxImpacts contacts, maxContactTime of touching, or too
//               little energy left to bounce 5 cm/s.
//   radiation   each surface motion (three translations, three rotations,
//               every mode) radiates through a transfer that blends two
//               limits on k a (a = half the largest dimension): below
//               k a = 0.5 the compact multipole (the monopole of the net
//               volume velocity and the dipole including the air the body
//               carries along, from a potential-flow panel solution), above
//               k a = 2 the Rayleigh integral over each face that faces the
//               observer, as if that face sat in a rigid baffle (a face turned
//               away contributes nothing); a raised cosine in log k a between.
//               The floor is a rigid mirror (an image observer). The transfer
//               is taken at the body's pose when each contact window opens and
//               held until the next one.
//
// The limits of the radiation: a narrow face (a beam's side, a pane's edge)
// radiates in the Rayleigh term as if baffled, with no flow around it, so a
// slender bar's or thin pane's bending partials above k a = 2 come out louder
// than a free body's, most below the coincidence frequency; between k a 0.5
// and 2 neither limit holds and the blend is an interpolation; rotation has
// no compact term (a centred box's rotation is a quadrupole, left out); the
// air squeezed between a face and the floor is not modelled. A face turned
// to the floor reaches the observer only through the mirror, where at low
// frequency it nearly cancels the opposite face (the air the body pumps
// under itself): a slab lying flat rings about 10 dB below its free-field
// level in its lowest mode, and since the pose is held from the touch, it
// rings so through a bounce that lifts it clear.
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

struct BoxDrop {
    Material body;
    Material floor;
    std::array<double, 3> size{0.3, 0.2, 0.05};     // Lx, Ly, Lz, m; the body frame's origin is the centre
    std::array<double, 4> orientation{1, 0, 0, 0};  // unit quaternion (w, x, y, z), body to world, at first touch;
                                                    // the identity lands flat on the -z face
    std::array<double, 3> angularVelocity{0, 0, 0}; // rad/s, world frame, at first touch
    double mass = 0;             // kg; 0 = density x volume (the inertia scales with it, the modes keep the material)
    double speed = 0;            // downward speed of the centre at first touch, m/s (ignored when dropHeight > 0)
    double dropHeight = 0;       // free fall before the first touch, m
    double restitution = -1;     // < 0: what the contact law gives; 0..1: a Flores damping term on every cap
    double edgeRadius = 0;       // radius of curvature of the corners and edges: each cap's Hertz radius, m;
                                 // 0 = 3 mm or a quarter of the smallest dimension, whichever is less
    double edgeSpacing = 0.02;   // between caps along an edge, m (corners always); 0 = corners only
    int maxImpacts = 20;         // contacts simulated; a contact ends after 0.2 ms with no cap pushing
    double maxContactTime = 0.3; // s of touching in all, past which the body is taken to have settled
    double observerDistance = 1.0;     // from the floor point under the centre at first touch, m
    double observerElevationDeg = 45.0;
    double observerAzimuthDeg = 0.0;   // about the floor normal, from the world x axis
    bool floorMirror = true;
    double duration = 2.0;       // s
    int sampleRate = 48000;
    double maxModeHz = 22000;
    int maxModes = 40;           // the lowest this many modes (1..400) below maxModeHz
    double airDensity = 1.204;
    double soundSpeed = 343.0;
};

// The quaternion of a rotation by rx about x, then ry about y, then rz about
// z (world axes), in degrees.
std::array<double, 4> boxOrientationDeg(double rx, double ry, double rz);

// Simulates the drop. The result's fields as the box fills them:
//   contacts     one per contact (any cap touching until 0.2 ms with none
//                pushing): approachSpeed / reboundSpeed are the centre's
//                vertical speed (down at touch, up at separation, 0 if it
//                still falls); restitution is sqrt(rigid kinetic energy after /
//                before), rotation included (above 1 when gravity does work
//                through a long rocking contact); peakForce is the total floor
//                force; maxIndent, contactRadius (sqrt(R d)) and meanPressure
//                are the most indented cap's; modalEnergy is the modes' energy
//                at separation and plasticWork the rest of the energy lost
//                (gravity's work counted).
//   modes        mode.degree = the parity class (BoxMode::symmetry), overtone
//                = its rank in the class, modalMass as BoxMode's, shearKa =
//                omega (Lmax / 2) / c_shear; energy for unit modal mass.
//   predictions  Hertz for the first cap to touch, with the body's effective
//                mass there, 1 / (1/m + (r x n) . I^-1 (r x n)).
//   force        the first contact's total floor force.
// False with `error` set for a bad spec.
bool boxDrop(const BoxDrop& spec, ImpactReference& out, std::string* error = nullptr);

} // namespace broaudio::reference
