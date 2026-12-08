#pragma once

// Cues: what an impact's sound says about what made it, as numbers a
// designer can reason with. Each is a cue listeners are known to use, read
// straight off the clip, independent of any physical model:
//
//   material    the loss factor of each ringing partial, eta = 2.2 / (f t60):
//               how fast a tone dies against how high it is, which listeners
//               use to tell metal and glass (eta under ~0.002) from stone and
//               ceramic (~0.002 .. 0.01), wood (~0.01 .. 0.03) and plastic or
//               rubber (over ~0.03) (Wildes & Richards; Klatzky et al.).
//   resonances  how much of the body of the event (5 .. 150 ms after its
//               onset) stands in narrow peaks over a smooth spectrum (the
//               modes of something that rings: a bar, a bell, a pane), and
//               the broad peaks over the spectrum's trend (formants: the
//               coloured, vowel-like resonance of a cavity, a cupped hand, a
//               box, a soft resonator), against a solid stop's smooth hump.
//   glide       the dominant frequency's drift over the first 80 ms, in
//               octaves: an air cavity or a nonlinear contact slides in pitch,
//               a struck solid holds it.
//   bounces     for several hits, what their timing implies under gravity
//               (each gap is a flight: the speed it left with is g gap / 2,
//               the height v^2 / 2g, the restitution the ratio of successive
//               gaps) against what their levels imply (a hit's pressure grows
//               about in proportion to its impact speed): a bounce series whose
//               loudness falls faster or slower than its timing says reads as
//               the wrong weight.
//
// Pure computation; deterministic.

#include <broaudio/ear/ear.h>

#include <string>
#include <vector>

namespace broaudio::ear {

struct PartialLoss {
    double freqHz = 0;
    double t60 = 0;
    double lossFactor = 0;   // 2.2 / (freqHz t60)
    double levelDb = 0;      // its peak, dB under the event's strongest partial
};

struct Formant {
    double freqHz = 0;
    double prominenceDb = 0;  // over the spectrum's two-octave trend
};

struct Bounce {
    double time = 0;            // its onset, s
    double peakDb = -120;       // its peak, dBFS
    double gapBefore = 0;       // since the previous hit's onset, s (0 for the first)
    double impliedSpeed = 0;    // m/s into this hit, from the gap before it (g gap / 2); 0 for the first
    double impliedHeight = 0;   // m, the rebound height that flight means
    double levelChangeDb = 0;   // its peak against the previous hit's
    double expectedChangeDb = 0;  // what the speeds imply: 20 log10(speed ratio)
};

struct Cues {
    // Material.
    std::vector<PartialLoss> partials;  // of the loudest event, ringing partials within 40 dB of its strongest
    double lossFactor = 0;      // their level-weighted median; 0 when nothing rings long enough to tell
    std::string material;       // "metal or glass", "stone or ceramic", "wood", "plastic or rubber", or "" (nothing rings)

    // Resonances.
    double resonantShare = 0;   // energy in bins 10 dB or more over the third-octave median, of the body's energy (0 .. 1)
    int resonanceBands = 0;     // separate peaks 15 dB or more over the median, within 30 dB of the strongest
    std::vector<double> resonanceHz;  // their frequencies, strongest first
    // Broad resonances (a third of an octave or so wide, like a vowel's
    // formants or a cavity's): peaks of the body's third-octave spectral
    // envelope standing 4 dB or more over its two-octave trend, within 30 dB
    // of the envelope's top, a third of an octave apart; most prominent first.
    std::vector<Formant> formants;

    // Glide.
    double glideOctaves = 0;    // dominant frequency at 80 ms (or the end of the loud part) against at onset, octaves
    double glideStartHz = 0, glideEndHz = 0;

    // Bounces (all events, in time order).
    std::vector<Bounce> bounces;
    double impliedRestitution = 0;  // median ratio of successive gaps (0 with fewer than three hits)
    double bounceMismatchDb = 0;    // rms of levelChangeDb - expectedChangeDb over the hits after the second
                                    // (the first's speed is unknown without a calibrated level); 0 if too few

    std::string text;           // a few lines in words
};

Cues cues(const Clip& clip);

} // namespace broaudio::ear
