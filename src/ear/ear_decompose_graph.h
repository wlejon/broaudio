#pragma once

// decompose()'s SynthGraph (ear_decompose_graph.cpp). Internal.

#include "ear_decompose_internal.h"

#include <string>
#include <vector>

namespace broaudio::ear::detail {

struct GraphResult {
    std::string json;
    std::vector<float> samples;   // the graph's render, as long as the clip
    double explained = NAN;       // heardShare(clip, render)
};

// How much of what the ear hears in `a` a render `b` reproduces: the sum of
// the smaller over the sum of the larger of their ISO 532-1 specific
// loudness N'(z, t) (0.1 Bark, with the model's masking spread, threshold
// in quiet and temporal decay; 1.0 = 94 dB SPL), cell by cell, each cell
// averaged over 10 ms (the ear's temporal window).
double heardShare(const Clip& a, const Clip& b);

// A layer per part. The harmonic part plays a partials node on a track of
// the measured pitch whose table is the split's harmonic amplitudes and
// phases (each frame's pulse at phase 0) every 10 ms; the noise part, white
// noise through a bank of third-octave bands from 40 Hz whose gains every
// 10 ms are solved (non-negative least squares on relative error, over the
// bands' responses as the split's STFT reads them) against the frame's noise
// bands, then corrected twice by the layer's render. `target` is the split
// of the clip with `motion` divided out; the tables are expanded to the
// motion's 2 ms steps with it multiplied back in (per octave group, where
// each column sounds), renders are measured with it divided out again, and
// each layer's gain is set so its render's A-weighted energy matches the
// part's.
GraphResult buildGraph(const Clip& clip, const Split& target, const Motion& motion, const std::vector<DecompPart>& parts);

} // namespace broaudio::ear::detail
