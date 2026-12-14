#pragma once

// decompose()'s SynthGraph (ear_decompose_graph.cpp). Internal.

#include "ear_decompose_internal.h"

#include <string>
#include <vector>

namespace broaudio::ear::detail {

struct GraphResult {
    std::string json;
    std::vector<float> samples;   // the graph's render, as long as the clip
    double explained = NAN;
};

// A layer per part: its source (a saw on the pitch contour, or white noise)
// through branches (the source itself, a 400 Hz lowpass, a 3 kHz highpass, a
// bandpass per resonance) mixed by gains solved so the render's long-term
// shape matches the part's (each branch rendered alone and measured by the
// same split, then non-negative least squares on relative error), times the
// envelope, times an impulse-gated flutter of the depth the render lacks;
// each layer's gain then set so the render's part energy matches.
// `shares[i]` is part i's share of each band (for its flutter), `upperHz`
// the fastest flutter read.
GraphResult buildGraph(const Clip& clip, const Split& target, const std::vector<DecompPart>& parts,
                       const std::vector<std::vector<double>>& shares, double upperHz);

} // namespace broaudio::ear::detail
