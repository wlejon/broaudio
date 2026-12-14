#pragma once

// decompose()'s stages (include/broaudio/ear/decompose.h). Internal.

#include "broaudio/ear/decompose.h"
#include "ear_internal.h"

#include <vector>

namespace broaudio::ear::detail {

// Sixth-octave bands from 40 Hz up to `topHz`.
struct BandGrid {
    std::vector<double> centre, lo, hi;
    int size() const { return static_cast<int>(centre.size()); }
};
BandGrid sixthOctaveGrid(double topHz);

// The pitch of each `voiced` STFT frame (NaN elsewhere): a harmonic sieve
// over the frame's whitened magnitude (each bin over its +-150 Hz mean, less
// 1, so a candidate between harmonics scores below nothing and a loud
// formant counts as one harmonic), summed over a candidate's harmonics up to
// 4 kHz over the square root of their count (so half the pitch, which hits
// every harmonic and as many places between, and twice it, which hits half
// of them, both score less), candidates 50..1000 Hz 1% apart; through each
// voiced stretch the path of the frames' best 8 that scores most less 4 per
// octave moved between frames. ear_decompose_pitch.cpp.
std::vector<double> sievePitch(const Stft& s, const std::vector<char>& voiced);

// From sample `at` on (to the next beat's), the oscillator runs at `hz`;
// `pulse` when a pitch pulse is there (not an unpitched stretch's step).
struct Beat {
    size_t at;
    double hz;
    bool pulse = true;
};

// The clip's pitch pulses as beats: in each pitched stretch of `f0` (per
// split frame of `hop` samples), the chain of the excitation's peaks (its
// power above 300 Hz over 1 ms, against the same over 20 ms) each about a
// period on from the last, best by their heights less their periods'
// distance from the pitch's, each moved to where its cycle best matches the
// one before, each period one beat at its own rate; outside them the held
// pitch every 10 ms. ear_decompose_beats.cpp.
std::vector<Beat> readBeats(const Clip& clip, const std::vector<double>& f0, int hop);
// What `x` holds locked to the pulses: each pulse's cycle (from a tenth of
// it before its beat) the mean of its neighbours' (up to 3 pulses either
// side in the same run, each from the same point before its own beat), so
// a pulse shape that repeats survives and a noise does not (the pulse's
// own samples left out, its noise does not carry over); zero elsewhere.
// ear_decompose_beats.cpp.
std::vector<float> pulseLocked(const std::vector<float>& x, const std::vector<Beat>& beats);
// The oscillator's running phase in cycles at each of n + 1 samples (0 at
// the first): what a partials node on the beats' rates plays.
std::vector<double> beatCycles(const std::vector<Beat>& beats, size_t n, int rate);

// A fourth-order Butterworth lowpass (two RBJ sections) in double.
// ear_decompose_motion.cpp.
std::vector<double> lowpass4(const std::vector<double>& x, double hz, int rate);

// A clip's energy split into harmonic and noise, frame by frame (a ~43 ms
// Hann STFT every 5 ms) and band by band.
struct Split {
    Stft s;
    BandGrid grid;
    std::vector<int> binBand;           // per STFT bin, -1 outside the grid
    std::vector<double> bandBins;       // STFT bins per band
    std::vector<double> f0;             // per frame, Hz; NaN unpitched
    std::vector<Beat> beats;            // the pitch pulses the harmonics are read between
    std::vector<double> cycles;         // per sample (n + 1), the beats' running phase in cycles
    std::vector<double> harm, noise;    // frames x bands, the STFT's power
    std::vector<double> harmE, noiseE;  // per frame, over the grid
    // The harmonic part's power per harmonic, interpolated onto the band
    // centres and summed over frames (the pitch-synchronous spectrum's
    // harmonic energies, so a narrow band between two harmonics still reads
    // the envelope); the noise part's power per bin, summed over frames.
    std::vector<double> harmShape, noiseShape;
    double subEnergy = 0, harmEnergy = 0;   // half-harmonic peaks, harmonics (voiced frames)
    // Harmonic h's amplitude per frame (h = 1..kHarmCols; 0 unpitched or
    // where h did not pass as a harmonic): frames x kHarmCols.
    static constexpr int kHarmCols = 64;
    std::vector<float> harmAmp;
    // Harmonic h's phase in that frame, radians: it is harmAmp cos(2 pi h u
    // + harmPhase) at u cycles past the frame's centre (where it has an
    // amplitude).
    std::vector<float> harmPhase;
    int bands() const { return grid.size(); }
    double band(const std::vector<double>& v, int f, int b) const { return v[static_cast<size_t>(f) * bands() + b]; }
};

// `f0` is the pitch per STFT frame (NaN where unpitched); empty tracks it.
// The harmonics are read between `beats` (each pitch-synchronous frame K
// cycles of them, so a pulse that comes early or late still lands on a
// cycle); empty reads them from the clip.
Split splitClip(const Clip& clip, std::vector<double> f0 = {}, std::vector<Beat> beats = {});

// The fast wobble of a part's level into part.flutter*: the clip's 1 ms band
// energies (a ~10 ms STFT) weighted by the part's share of each band
// (`share`, on the split's grid), in dB, less its 50 ms mean, smoothed over a
// quarter of `upperHz`. Rate from the wobble's zero crossings; regularity its
// best correlation one period on (+-20%). ear_decompose.cpp.
void readFlutter(const Clip& clip, const Split& sp, const std::vector<double>& share, double upperHz, DecompPart& part);

// The clip's level movement faster than 10 ms tables follow, per octave
// group (under 300 Hz, 300..600, .. 2.4k..4.8k, over 4.8k; groups that sum
// back to the clip), every 2 ms: the group's power over one period of `f0`
// (per split frame of `frameHop` samples; 8 ms unpitched, so the pitch's
// own pulses cancel and what is slower stays: a roar's rattle, a rasp's
// gating) over the same smoothed by a 60 ms Hann window, as an amplitude
// ratio (1 where the group is silent). ear_decompose_motion.cpp.
// `fine` is the same over two cycles of the group's lowest frequency (at
// least 2 ms; the lowest group a period) instead of a period: within each
// period too, what noise pulsed by a voice's pulses carries (the harmonics
// carry their own pulses and take `m`).
struct Motion {
    double hopSec = 0;
    std::vector<double> edges;            // group g spans edges[g] .. edges[g + 1] Hz
    std::vector<std::vector<double>> m;   // per group, per step
    std::vector<std::vector<double>> fine;
    int steps() const { return m.empty() ? 0 : static_cast<int>(m[0].size()); }
    int group(double hz) const;
    // The ratio at `hz` and time `t` (of `fine` when asked), linear between steps.
    double at(double hz, double t, bool inPeriod = false) const;
};
Motion readMotion(const Clip& clip, const std::vector<double>& f0, int frameHop);

// Per octave group of `x` (as the motion's), the variance of its level's
// fast movement: the dB of 4 ms windows less their mean over +-28 ms, over
// the windows where `ref`'s group is within 30 dB of its loudest.
std::vector<double> groupFlicker(const Clip& x, const Clip& ref);

// The clip with its motion divided out (each group by its ratio, at least
// 0.2): what the split reads as steady, a pulsed tone's harmonics as
// harmonics rather than spread into noise.
Clip steady(const Clip& clip, const Motion& mo);

// The STFT the split uses for a clip at `rate`.
int splitFftSize(int rate);
int splitHop(int rate);

} // namespace broaudio::ear::detail
