#pragma once

// The ISO 532-1:2017 loudness model (Zwicker), ported from the standard's
// Annex A.4 program: its tables, its filter coefficients (48 kHz only) and
// its arithmetic, including the single-precision constants the program
// writes as float literals, so the two agree to rounding. Internal; the
// public contract is include/broaudio/ear/hearing.h.

#include "broaudio/ear/hearing.h"

#include <array>
#include <cstddef>
#include <vector>

namespace broaudio::ear::iso532 {

inline constexpr int kRate = 48000;        // the filter bank's only rate
inline constexpr int kLevelRate = 2000;    // third-octave levels' rate (time-varying)
inline constexpr int kLevelDecimation = kRate / kLevelRate;
inline constexpr int kOutputDecimation = 4;  // 2 kHz -> 500 Hz output
inline constexpr int kCoreBands = 21;

using Levels = std::array<double, kThirdOctaveBands>;

// Stationary method: each band's mean square from sample `skip` on, as a
// level in dB re 20 uPa. `pressure` is in pascals at 48 kHz.
Levels stationaryLevels(const std::vector<double>& pressure, size_t skip);

// Time-varying method: each band filtered, squared and smoothed by three
// first-order low-passes (time constant 2 / (3 fc), fc capped at 1 kHz),
// then every 24th sample as a level: frames = samples / 24 at 2 kHz.
std::vector<Levels> timeVaryingLevels(const std::vector<double>& pressure);

// Loudness from levels, one frame (stationary) or a 2 kHz series
// (time-varying: nonlinear decay on the core loudness, temporal weighting
// on the total). `total` gets N per frame; `specific` (frames x kBarkBins,
// may be null) N'(z) per frame, but only every `specificStride`-th frame
// (frame k * specificStride is row k).
void loudnessFromLevels(const std::vector<Levels>& levels, SoundField field, bool timeVarying,
                        std::vector<double>& total, std::vector<float>* specific, int specificStride);

} // namespace broaudio::ear::iso532
