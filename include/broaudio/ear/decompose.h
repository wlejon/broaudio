#pragma once

// The ear's decomposition of a sound into the parts a SynthGraph is built
// from, and that graph. decompose() splits the sound, frame by frame and
// frequency by frequency, into
//
//   harmonic  what repeats at the tracked pitch: the energy on the pitch's
//             harmonics, read from a pitch-synchronous spectrum (the signal
//             resampled to a fixed number of samples per period, so a
//             gliding voice's harmonics stand still) over at least 8 periods
//             and 40 ms, where a harmonic's lobe must be a steady
//             sinusoid's (a noise band ringing at a pitch spreads wider)
//   noise     everything else: the floor between and under the harmonics,
//             and the whole of an unpitched frame
//
// and reads each part as a source through resonances, under an envelope and
// a flutter: its level over time, its long-term spectrum (tilt and resonant
// peaks), the rate, depth and regularity of the fast wobble of its level,
// and for the harmonic part the pitch contour and any subharmonic. Each part
// becomes a layer of a SynthGraph: the harmonic part a partials node on the
// pitch contour playing every harmonic's measured amplitude every 10 ms (up
// to 64 harmonics); the noise part white noise through a bank of
// third-octave bands from 40 Hz whose gains every 10 ms are solved against
// the noise's bands, then corrected by the layer's render. Each is times an
// impulse-gated flutter of the depth the render lacks, at the level whose
// A-weighted energy is the part's. `explained` is how much of what the ear
// hears in the original the graph's render reproduces: the sum of the
// smaller over the sum of the larger of their ISO 532-1 specific loudness
// N'(z, t), cell by cell (0.1 Bark, averaged over 10 ms, the ear's temporal
// window). Two renders of one noise differ too, so a noisy sound's ceiling
// is under 1: two seeds of a bandpassed noise score about 0.88, of a
// roar about 0.86, of a clean voice 0.99.
//
// A recording of two things at once decomposes into parts that sit apart:
// the decomposition does not separate sources, it describes what is there.
// Pure computation on the calling thread, deterministic.

#include "ear.h"

#include <string>
#include <vector>

namespace broaudio::ear {

struct DecompPoint {
    double time = 0;
    double value = 0;
};

struct DecompResonance {
    double hz = 0;
    double bandwidthHz = 0;   // between the -3 dB points
    double gainDb = 0;        // over the part's tilt line at hz
};

struct DecompPart {
    std::string kind;           // "harmonic" | "noise"
    double energyShare = 0;     // of the sound's energy, 0..1
    double onset = 0;           // s, first frame within 30 dB of the part's peak
    double peakTime = 0;
    double end = 0;             // s, last frame within 30 dB of its peak
    std::vector<DecompPoint> envelope;   // dB of the part's peak level, within 1 dB where 48 points allow
    // The long-term spectrum on the sixth-octave grid (Decomposition::bandHz),
    // dB of its strongest band: power per harmonic for the harmonic part,
    // power density for the noise part (what the source's filter does).
    std::vector<double> spectrumDb;
    double tiltDbPerOctave = 0;
    std::vector<DecompResonance> resonances;   // strongest first, at most 6
    // Harmonic part only (NaN / empty otherwise).
    double f0Hz = NAN, f0MinHz = NAN, f0MaxHz = NAN;   // median and range
    std::vector<DecompPoint> f0Contour;                // Hz, within 0.01 octave where 48 points allow
    double subharmonicDb = NAN;   // half-harmonic peaks against the harmonics
    // The wobble of the part's level faster than 8 Hz (and slower than half
    // the pitch): rate, rms depth of the dB envelope, and how regular it is
    // (the envelope's correlation one period on: 1 an engine, 0 a rasp).
    double flutterHz = NAN;
    double flutterDepthDb = 0;
    double flutterRegularity = 0;
};

struct DecomposeOptions {
    bool resynthesize = true;   // build, calibrate and render the graph
    double minShare = 0.03;     // parts under this share of the energy are dropped
};

struct Decomposition {
    int sampleRate = 0;
    double duration = 0;
    std::vector<double> bandHz;      // centres of the sixth-octave grid
    std::vector<DecompPart> parts;   // strongest first
    std::string graphJson;           // the SynthGraph description (empty without resynthesize)
    std::vector<float> resynthesis;  // its render, as long as the clip
    double explained = NAN;          // 0..1: sum of min over sum of max of the two specific loudnesses N'(z, t)
    std::string text;
};

Decomposition decompose(const Clip& clip, const DecomposeOptions& options = {});

} // namespace broaudio::ear
