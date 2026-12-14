#pragma once

// The ear's account of what is wrong with a sound, from the signal alone:
// no model trained on real recordings, so a synthesized or broken sound reads
// as plainly as a recorded one. quality() reports
//
//   faults      clipping (samples at full scale, flat-topped runs), clicks
//               (single-sample jumps far above their surroundings), DC offset
//   periodicity how much of the sound repeats at a pitch (a voice, a string)
//               against what does not (breath, hiss, noise): the harmonics-to-
//               noise ratio of the pitched frames and the aperiodic share
//   aliasing    what a curve or a naive waveform folds back past Nyquist,
//               heard as a hash over a pitched sound: energy where a steady
//               pitch's folded harmonics land, against where they do not
//   balance     the energy in the low, mid, presence and air bands
//   roughness   the 20-150 Hz flutter of the envelope (a growl's rasp)
//
// and verdicts in words ("aliased", "noisy", "clipped", "dull"...),
// each from a stated threshold. Pure computation on the calling thread,
// deterministic.

#include "ear.h"

#include <string>
#include <vector>

namespace broaudio::ear {

struct QualityBands {
    double lowDb = -120;        // under 250 Hz, dB of the total
    double midDb = -120;        // 250 Hz .. 2 kHz
    double presenceDb = -120;   // 2 .. 6 kHz
    double airDb = -120;        // over 6 kHz
};

struct Quality {
    int sampleRate = 0;
    double duration = 0;

    // Faults.
    double clippedPercent = 0;          // samples at |x| >= 0.999
    int flatTopRuns = 0;                // runs of 3+ equal samples at |x| > 0.5
    double dcOffset = 0;                // the mean sample
    std::vector<double> clickTimes;     // seconds, at most 32

    // Periodicity, over the frames within 40 dB of the loudest (30 ms
    // windows every 10 ms; pitch searched over 45 Hz .. 1.5 kHz).
    double voicedPercent = 0;           // frames repeating with correlation >= 0.5
    double periodicity = 0;             // median correlation of the active frames (0..1)
    double hnrDb = NAN;                 // median harmonics-to-noise ratio of the voiced frames
    double f0Hz = NAN;                  // median pitch of the voiced frames
    double noisePercent = 0;            // energy-weighted aperiodic share (1 - correlation)

    // Aliasing, over long frames whose pitch holds within 0.5 %. A harmonic
    // k f0 past Nyquist folds to fs - k f0, so fold-back lies on the harmonic
    // grid shifted by (fs mod f0): the energy on that grid above 1 kHz, less
    // the energy on a control grid between it and the harmonics (where noise
    // and inharmonic partials lie as much), dB of the frames' energy.
    double aliasDb = NAN;               // NaN with no steady pitched frame; -120 for none
    double aliasContrastDb = NAN;       // the alias grid's energy over the control grid's
    double aliasSpread = 0;             // share of the grid's points 6 dB over their control
    int steadyFrames = 0;

    QualityBands bands;
    // RMS of the envelope's 20-150 Hz flutter / its mean: a growl's rasp, a
    // low pitch's buzz; a character, not a fault, so no verdict reads it.
    double roughness = 0;

    std::vector<std::string> verdicts;  // each a short phrase with its number
    std::string text;                   // the verdicts in one line, or "clean"
};

Quality quality(const Clip& clip);

} // namespace broaudio::ear
