#pragma once

// The impact reference: what a solid sphere dropped onto a floor sounds like,
// computed from physics rather than designed, so a realtime voice can be
// judged against it. Slow and exact where it can be, and every stage is kept
// so a result can say why it sounds as it does:
//
//   contact     elastic-plastic normal contact (Hertz below the softer
//               material's limiting contact pressure, Thornton's linear
//               plastic loading and elastic unloading above it), integrated
//               with the sphere's rigid motion and its vibration modes at a
//               sub-microsecond step. The restitution comes out of it.
//   modes       the free elastic sphere's spheroidal modes (Lamb's
//               frequency equation, exact), the axisymmetric ones a normal
//               force at the contact point drives, with the material's loss
//               factor as damping.
//   radiation   exact pressure radiated into air by a sphere whose surface
//               moves as a rigid body (the "acceleration noise" of its
//               sudden stop) and as each mode (spherical Hankel series),
//               plus the floor as a rigid mirror (an image sphere; the
//               scattering between sphere and image is left out).
//
// What it leaves out: the floor's own vibration and radiation (the floor is
// an elastic half-space for the contact and a rigid plane for the sound),
// tangential friction, fracture and crushing noise, rolling. The output is
// the sound pressure in pascals at one observer point, so 0 dBFS in the ear's
// measurements reads 94 dB SPL.
//
// Pure computation on the calling thread; deterministic.

#include <string>
#include <vector>

namespace broaudio::reference {

// An isotropic elastic material.
struct Material {
    std::string name;
    double youngPa = 0;         // Young's modulus
    double poisson = 0.25;
    double density = 0;         // kg/m^3
    double lossFactor = 0.001;  // structural loss factor eta: a mode at f rings for t60 = 2.2 / (eta f) s
    double yieldPa = 0;         // limiting contact pressure (plastic flow or crushing under the contact); 0 = never yields
};

// Handbook values for a named material: granite (alias stone), concrete,
// steel (alias sheet_metal), glass, oak (alias wood), aluminium, brick,
// marble, rubber. False for an unknown name. The loss factors are typical
// mid-range figures, and yieldPa is the roughest number here: it stands for
// a material's resistance to local crushing or plastic flow under a small
// contact, which varies by grade and surface.
bool namedMaterial(const std::string& name, Material& out);
std::vector<std::string> materialNames();

// One spheroidal mode of a free elastic sphere, axisymmetric about the
// contact axis (order m = 0): radial displacement U(r) P_n(cos theta),
// tangential V(r) dP_n/dtheta.
struct SphereMode {
    int degree = 0;          // n (0 is the breathing mode)
    int overtone = 0;        // l: 0 for the lowest root of degree n
    double freqHz = 0;
    double shearKa = 0;      // omega a / c_shear, the dimensionless root
    double modalMass = 0;    // kg, for the shape scaled so U(a) = 1
    double surfaceRadial = 1;  // U(a) of that shape (1)
};

// The spheroidal (m = 0) modes of a free sphere of `radius` below `maxHz`,
// lowest first.
std::vector<SphereMode> sphereModes(const Material& m, double radius, double maxHz);

struct SphereDrop {
    Material sphere;
    Material floor;
    double radius = 0.1;         // m
    double mass = 0;             // kg; 0 = density x volume
    double speed = 0;            // impact speed, m/s (ignored when dropHeight > 0)
    double dropHeight = 0;       // fall of the lowest point before contact, m
    double restitution = -1;     // < 0: what the contact model gives; 0..1: a Flores damping term on top, for that
                                 // restitution, so a scene's tuned restitution can be reproduced
    int maxImpacts = 1;          // bounces simulated (each later impact falls under gravity from the rebound,
                                 // onto a fresh spot of the floor: a dent left by one contact is not under the next)
    double observerDistance = 1.0;   // from the contact point, m
    double observerElevationDeg = 45.0;  // above the floor plane (90 = straight up)
    bool floorMirror = true;     // the floor reflects (image sphere); false = the sphere alone in free air
    double duration = 2.0;       // s of output
    int sampleRate = 48000;
    double maxModeHz = 22000;
    int maxModes = 0;            // > 0: only the lowest this many below maxModeHz (a soft or large sphere has
                                 // hundreds, and both finding and simulating them grow with the count)
    double airDensity = 1.204;   // kg/m^3
    double soundSpeed = 343.0;   // m/s
};

// One contact, from touching to separating.
struct Contact {
    double time = 0;          // first touch, s
    double duration = 0;      // s
    double approachSpeed = 0; // m/s
    double reboundSpeed = 0;  // m/s
    double restitution = 0;
    double peakForce = 0;     // N
    double maxIndent = 0;     // m
    double contactRadius = 0; // m, at the peak
    double meanPressure = 0;  // peak force / contact area, Pa
    bool yielded = false;     // went past the limiting contact pressure
    double plasticWork = 0;   // J lost to the plastic part of the contact (and the restitution term, when given)
    double modalEnergy = 0;   // J left ringing in the sphere's modes when it separates
    double forceBandHz = 0;   // where the force pulse's spectrum falls 20 dB below its DC value
};

struct ModeResult {
    SphereMode mode;
    double t60 = 0;           // from the loss factor
    double energy = 0;        // J after the first contact
    // This mode's free ring at the observer, after the contacts (the forced
    // motion during a contact is radiated with all the modes together and
    // counted in ImpactReference::modal, not here).
    double radiatedPeakPa = 0;
    double radiatedEnergyShare = 0;  // of the total pressure energy at the observer
};

// What physics alone says, before any synthesis (Hertz closed forms for the
// first impact, the mass the material implies, and the slowest mode).
struct Predictions {
    double hertzDuration = 0;     // 2.87 (m^2 / (R E*^2 v))^(1/5), s
    double hertzPeakForce = 0;    // N
    double hertzMeanPressure = 0; // Pa
    double yieldSpeed = 0;        // impact speed at which the contact starts to yield, m/s
    double effectiveModulus = 0;  // E*, Pa
    double materialMass = 0;      // density x volume, kg
    double massRatio = 1;         // mass used / materialMass
    double lowestModeHz = 0;
    double contactToModePeriod = 0;  // first contact duration x lowest mode frequency: >> 1 and the modes
                                     // barely ring (the impact is too slow to excite them)
};

struct ImpactReference {
    std::vector<float> pressure;  // Pa at the observer, sampleRate
    std::vector<float> rigid;     // the rigid-body ("acceleration noise") part of pressure
    std::vector<float> modal;     // the modes' part
    int sampleRate = 0;
    double massUsed = 0;
    double speedUsed = 0;
    double peakPa = 0;
    double peakSplDb = 0;          // 20 log10(peak / 20 uPa)
    double rigidEnergyShare = 0;   // of the pressure energy at the observer
    std::vector<Contact> contacts;
    std::vector<ModeResult> modes;
    Predictions predictions;
    // The first contact's force history at forceRate, from touch to separation.
    std::vector<float> force;
    double forceRate = 0;
    std::vector<std::string> notes;  // what was assumed or found off (mass vs size, yield, truncation)
    std::string text;                // a compact multi-line report of all of the above
};

// Simulates the drop. False with `error` set for a bad spec.
bool sphereDrop(const SphereDrop& spec, ImpactReference& out, std::string* error = nullptr);

} // namespace broaudio::reference
