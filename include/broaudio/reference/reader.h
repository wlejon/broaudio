#pragma once

// The impact reader: a small trained network that reads an impact's features
// (impactFeatures() in bank.h) as the sphere drop that would have made it.
// For each physical quantity it gives a mean and a spread (a Gaussian in the
// label's units, logs natural as in bank.h) and so an 80% interval, and for
// the clip as a whole a misfit percentile: how unlike every training drop it
// is. It was trained on reference banks (bank.h): clean drops, and the same
// drops heard through random listening chains (chain.h: distance and air, a
// room's reflections and reverb, head filtering averaged to mono, EQ, other
// impacts and noise, a limiter or clip, 44.1/48 kHz, 16-bit), rendered as
// audio before their features were taken; on top of both, the grid perturbed
// in feature space (level offsets, spectral tilt, a noise floor, onset
// jitter). So a drop recorded from a game's mix reads as a drop. Noise
// bursts and white or pink noise read with a high misfit; steady tones,
// brown noise and sweeps often do not (a low, lightly damped mode heard in a
// reverberant room is nearly a steady tone), so a middling misfit does not
// make a clip a drop.
//
// The network is a multilayer perceptron: ReLU hidden layers, a linear output
// layer with two values per label (the mean and the log-variance, both in the
// label's standardised units). Its input is the 384 grid cells standardised
// per cell, then the clip's level standardised (0 when the level is not
// trusted) and a flag (1 when it is). Labels that need the absolute level
// (impact speed and energy) are only reported when the level is trusted: the
// level only means something when the clip is in pascals at 1 m, as a
// reference drop is.
//
// Misfit: two distances from the training drops, each placed among the same
// distance for held-out drops perturbed as in training (a percentile):
//
//   embedding  the Mahalanobis distance of the last hidden layer's activations
//              from their mean over training drops (under their inverse
//              covariance): what the network makes of the clip
//   input      the squared residual of the network input's grid part outside the
//              leading principal components of training inputs: grid shapes no drop
//              has, which the network may map onto ordinary activations
//
// The larger of the two percentiles is placed once more among held-out drops',
// so the misfit percentile is about uniform over drops: 50 is a typical drop;
// 99 and up means hardly any drop in the training distribution sounds like
// the clip, and the estimates are extrapolation.
//
// The weight file (little-endian). A text header, one item per line:
//
//   broaudio-impact-reader 1
//   cells 384 bands 24 frames 16
//   layers <n> <s0> <s1> ... <sn>    s0 = cells + 2 inputs, sn = 2 x labels outputs
//   labels <L> <name>...             bank.h label names, in output order
//   level <L> <0|1>...               1: the label is reported only with a trusted level
//   logit <L> <0|1>...               1: the network models logit(label) (a share in 0..1,
//                                    clamped to 1e-4 .. 1 - 1e-4; an interval end past
//                                    that clamp reads as 0 or 1)
//   weights f32|f16                  how the layer matrices are stored
//   misfit <Q>                       embedding distance table length
//   input <K> <Q2> <Q3>              principal components, input residual table length,
//                                    combined table length
//   end
//
// then binary blocks, float32 unless noted:
//
//   inputMean[s0] inputSd[s0]
//   labelMean[L] labelSd[L] intervalScale[L]   (sd multiplier calibrated on held-out drops)
//   per layer i: W[s(i+1) x s(i)] (row-major, out by in; float32 or IEEE half) then b[s(i+1)]
//   embedMean[D] embedPrecision[D x D]   D = s(n-1), the last hidden layer
//   misfitTable[Q]                       ascending squared distances
//   inputCenter[s0] inputBasis[K x s0]   orthonormal rows
//   inputTable[Q2]                       ascending squared residuals
//   combinedTable[Q3]                    ascending max(embedding, input) percentiles
//
// Pure computation on the calling thread; a loaded reader is read-only and
// may be shared across threads.

#include <broaudio/reference/bank.h>

#include <string>
#include <vector>

namespace broaudio::reference {

struct ImpactReader {
    std::vector<int> layers;               // sizes, inputs first
    std::vector<std::string> labels;       // output order
    std::vector<char> needsLevel;          // per label
    std::vector<char> logit;               // per label: modelled as logit(value)
    std::vector<std::vector<float>> weights, biases;  // per layer, W out x in
    std::vector<float> inputMean, inputSd;
    std::vector<float> labelMean, labelSd, intervalScale;
    std::vector<float> embedMean, embedPrecision;
    std::vector<float> misfitTable;        // embedding distances
    int inputComponents = 0;               // K
    std::vector<float> inputCenter, inputBasis, inputTable, combinedTable;
    bool halfWeights = false;              // store the layer matrices as IEEE half
};

bool loadImpactReader(const std::string& path, ImpactReader& out, std::string* error = nullptr);
bool saveImpactReader(const ImpactReader& r, const std::string& path, std::string* error = nullptr);

// The network input for a clip's features (layers[0] values).
void readerInput(const ImpactReader& r, const ImpactFeatures& f, bool levelTrusted, float* x);

// Runs the network on one input: `out` gets layers.back() values (mean and
// log-variance per label, standardised), `embed` (optional) the last hidden
// layer's activations.
void readerForward(const ImpactReader& r, const float* x, float* out, float* embed = nullptr);

// The squared Mahalanobis distance of an embedding; the squared residual of
// an input outside the principal components (0 without them); where a value
// falls in an ascending table, 0..100.
double readerEmbedDistance(const ImpactReader& r, const float* embed);
double readerInputResidual(const ImpactReader& r, const float* x);
double tablePercentile(const std::vector<float>& table, double value);
// The misfit percentile from the two distances.
double readerMisfitPercentile(const ImpactReader& r, double embedDistance, double inputResidual);

struct ImpactEstimate {
    std::string label;      // bank.h label name
    double mean = 0;        // in the label's units (logs natural); for a logit label the median
    double sd = 0;          // in the units the network models (logit units for a logit label)
    double low = 0, high = 0;  // the 80% interval: mean -+ 1.28 sd, mapped back through the logistic for a logit label
    bool reported = true;   // false for a level-dependent label read without a trusted level
};

struct ImpactReading {
    std::vector<ImpactEstimate> labels;  // the reader's labels, in its order
    double misfitPercentile = 0;         // 0..100
    double embedDistance = 0;            // squared Mahalanobis distance
    double inputResidual = 0;            // squared residual outside the principal components
    bool levelUsed = false;
    std::string text;                    // a few lines like the bank's query()
};

ImpactReading readImpact(const ImpactReader& r, const ImpactFeatures& f, bool levelTrusted);

} // namespace broaudio::reference
