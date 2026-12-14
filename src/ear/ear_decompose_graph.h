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

// A layer per part. The harmonic part plays a partials node on its pitch
// contour whose table is the split's harmonic amplitudes every 10 ms; the
// noise part, white noise through a bank of third-octave bands from 40 Hz
// whose gains every 10 ms are solved (non-negative least squares on relative
// error, over the bands' responses as the split's STFT reads them) against
// the frame's noise bands, then corrected twice by the layer's render. Each
// is times an impulse-gated flutter of the depth the render lacks, and each
// layer's gain is set so its render's A-weighted energy matches the part's.
// `shares[i]` is part i's share of each band (for its flutter), `upperHz`
// the fastest flutter read.
GraphResult buildGraph(const Clip& clip, const Split& target, const std::vector<DecompPart>& parts,
                       const std::vector<std::vector<double>>& shares, double upperHz);

} // namespace broaudio::ear::detail
