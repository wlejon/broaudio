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

// A clip's energy split into harmonic and noise, frame by frame (a ~43 ms
// Hann STFT every 5 ms) and band by band.
struct Split {
    Stft s;
    BandGrid grid;
    std::vector<int> binBand;           // per STFT bin, -1 outside the grid
    std::vector<double> bandBins;       // STFT bins per band
    std::vector<double> f0;             // per frame, Hz; NaN unpitched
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
    int bands() const { return grid.size(); }
    double band(const std::vector<double>& v, int f, int b) const { return v[static_cast<size_t>(f) * bands() + b]; }
};

// `f0` is the pitch per STFT frame (NaN where unpitched); empty tracks it.
Split splitClip(const Clip& clip, std::vector<double> f0 = {});

// The fast wobble of a part's level into part.flutter*: the clip's 1 ms band
// energies (a ~10 ms STFT) weighted by the part's share of each band
// (`share`, on the split's grid), in dB, less its 50 ms mean, smoothed over a
// quarter of `upperHz`. Rate from the wobble's zero crossings; regularity its
// best correlation one period on (+-20%). ear_decompose.cpp.
void readFlutter(const Clip& clip, const Split& sp, const std::vector<double>& share, double upperHz, DecompPart& part);

// The STFT the split uses for a clip at `rate`.
int splitFftSize(int rate);
int splitHop(int rate);

} // namespace broaudio::ear::detail
