#pragma once

// The ear's pitch tracker, shared by quality() and decompose(): normalized
// autocorrelation over 30 ms windows every 10 ms, and a frame's pitch refined
// from its harmonics. Internal.

#include "ear_internal.h"

#include <cmath>
#include <vector>

namespace broaudio::ear::detail {

struct PitchFrame {
    double time = 0, energy = 0, corr = 0, f0 = NAN;
    bool active = false;  // within `activeDb` of the loudest frame
};

struct PitchOptions {
    double minF0 = 45, maxF0 = 1500;
    double activeDb = 40;   // frames this far under the loudest are not judged
    double voiced = 0.5;    // correlation at which a frame gets a pitch
};

// For each lag, the correlation of the window with itself that many samples
// on; the frame's pitch is the first lag (shortest period) whose peak reaches
// 0.85 of the best, so a sound is not read an octave low. `corr` is the best
// correlation, at the top of the parabola through its lag.
std::vector<PitchFrame> trackPitch(const std::vector<double>& x, int rate, const PitchOptions& o = {});

// The track's value at `time` (nearest frame), NaN when unvoiced.
double f0At(const std::vector<PitchFrame>& track, double time);

// A frame's pitch, refined from its harmonics: each harmonic's peak, placed
// between bins by a parabola through the log power, fitted to h f0 by least
// squares weighted by the peak's power; first harmonics 1..8 (whose places
// the rough pitch finds), then every one to 12 kHz.
double refinePitch(const Stft& s, const float* p, double f0);

double median(std::vector<double> v);

} // namespace broaudio::ear::detail
