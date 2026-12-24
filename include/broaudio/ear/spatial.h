#pragma once

// Binaural / stereo spatial analysis for bro.ear: measures interaural time and
// level cues (ITD, ILD, IACC), recovers perceived azimuth via spherical-head
// inversion (Kuhn's 3 sin(theta) for low sounds, Woodworth's for high), and computes delay-aligned Mid/Side spectral
// metrics so timbre and occlusion measurements are immune to ITD comb
// filtering that plain mono mixdown introduces.
//
// Pure computation on the calling thread: deterministic, no engine or locks.

#include <cmath>
#include <cstddef>
#include <vector>

namespace broaudio::ear {

struct SpatialOptions {
    // Maximum interaural lag searched for ITD / IACC (seconds).
    // Default 1.2 ms covers the spherical head's maximum (0.77 ms, low sounds)
    // with headroom for larger head radii or subtle filter group delay.
    double maxItdSec = 0.0012;
    // Spherical-head radius (metres) and speed of sound (m/s) for the
    // ITD -> azimuth inversion: |itd| = (a / c) * (|theta| + sin|theta|) from
    // 2 kHz up, 3 (a / c) sin|theta| to 500 Hz, and between the two between.
    double headRadiusMeters = 0.0875;
    double speedOfSound = 343.0;
    // Number of equal time slices in the timeline (0 disables timeline).
    int slices = 8;
};

struct SpatialSlice {
    double time = 0.0;
    double duration = 0.0;
    double rmsDb = -120.0;
    double ildDb = 0.0;               // + = right louder than left
    double itdSec = 0.0;              // + = right arrives before left (source right)
    double iacc = 0.0;                // interaural cross-correlation in [0, 1]
    double azimuthDeg = NAN;          // [-90, +90], + = right; NaN when silent/mono
    double alignedCentroidHz = 0.0;   // spectral centroid of ITD-aligned Mid
};

struct SpatialMeasurement {
    int sampleRate = 0;
    int channels = 0;
    double duration = 0.0;

    double leftRmsDb = -120.0;
    double rightRmsDb = -120.0;

    // Interaural cues. Positive itdSec and positive ildDb both indicate a
    // source to the listener's RIGHT (+azimuthDeg).
    double itdSec = 0.0;              // sub-sample interaural time difference (s)
    double iacc = 0.0;                // interaural cross-correlation coefficient [0, 1]
    double ildDb = 0.0;               // broadband ILD: 20*log10(rmsR / rmsL)
    double ildLowDb = 0.0;            // low-band ILD (< 700 Hz)
    double ildHighDb = 0.0;           // high-band ILD (> 1500 Hz)

    // Estimated lateral azimuth in [-90, +90] degrees (+ = right, - = left).
    // NaN when silent or single-channel.
    double azimuthDeg = NAN;
    double azimuthConfidence = 0.0;   // [0, 1]

    // Delay-aligned Mid/Side metrics: L and R are fractionally shifted by
    // itdSec before summing so ITD comb-filtering notches do not bias timbre.
    double alignedCentroidHz = 0.0;   // spectral centroid of delay-aligned Mid (Hz)
    double highBandShareDb = -120.0;  // energy > 2 kHz vs total aligned Mid (dB)
    double sideToMidDb = -120.0;      // delay-aligned Side vs aligned Mid (dB)
    double combLossDb = 0.0;          // 10*log10(E_alignedMid / E_rawMid), >= 0 when ITD caused mono cancellation

    std::vector<SpatialSlice> timeline;
};

// Analyze interleaved PCM (`frames * channels` floats). When `channels >= 2`,
// channels 0 and 1 are treated as Left and Right; mono input populates level
// and spectral metrics with zero ITD/ILD and NaN azimuth.
SpatialMeasurement analyzeSpatial(const float* interleaved,
                                  size_t frames,
                                  int channels,
                                  int sampleRate,
                                  const SpatialOptions& opts = SpatialOptions{});

} // namespace broaudio::ear
