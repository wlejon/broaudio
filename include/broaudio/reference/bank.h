#pragma once

// A bank of reference impacts: many sphereDrop()s with their physical
// parameters drawn at random, each kept as its labels (what made it) and its
// features (what a listener could have of it). It serves three uses:
//
//   reading a clip   the bank's nearest drops to a clip's features say what
//                    sphere drop would sound like it, how sure that is (the
//                    spread of their labels) and how well any of them fits
//                    (the misfit, against the bank's own nearest pairs);
//   identifiability  for each label, how much drops that sound alike agree on
//                    it, so a reader is only asked what sounds can tell;
//   training data    labels and features for a learned reader.
//
// The features: an onset-aligned grid of band energies, the 24 critical bands
// (Zwicker's edges, 0 .. 15.5 kHz) by 16 log-spaced time frames (edges 0, 0.5,
// 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450 ms after a point
// 1 ms before the onset), in dB under the grid's largest cell, floored at
// -80; and the clip's absolute level (energy in dB re 1 Pa^2 s), which only
// means something when the clip's scale does (pascals at a known distance).
//
// A heard bank holds the same drops heard through random listening chains
// (chain.h: distance, room, head, EQ, other sounds, a limiter): features of
// what a recording of a game's mix would have, whose level is in no known
// scale.
//
// Pure computation on the calling thread except generate(), which runs a
// pool of threads; deterministic for a given seed.

#include <broaudio/reference/chain.h>
#include <broaudio/reference/impact.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace broaudio::reference {

constexpr int kFeatureBands = 24;
constexpr int kFeatureFrames = 16;
constexpr int kFeatureCells = kFeatureBands * kFeatureFrames;

struct ImpactFeatures {
    double levelDb = -300;      // 10 log10(sum p^2 / rate), p in the clip's units
    std::vector<float> grid;    // kFeatureFrames x kFeatureBands, frame-major, dB under the largest cell
    bool ok = false;            // false for a silent clip
};

// Features of a mono clip (any rate; bands above Nyquist stay at the floor).
ImpactFeatures impactFeatures(const float* samples, size_t count, int sampleRate);

// The labels each bank entry carries, in this order. Logs are natural.
enum Label : int {
    kLogYoung, kPoisson, kLogDensity, kLogLoss, kHasYield, kLogYield, kLogRadius, kLogMassRatio, kLogSpeed,
    kLogMass, kLogEnergy, kLogContact, kLogLowestMode, kLogWaveSpeed, kRestitution, kModalShare, kShape,
    kLabelCount
};
const char* labelName(int label);

// The ranges drops are drawn from (log-uniform unless noted).
struct BankPrior {
    double youngMin = 5e6, youngMax = 250e9;       // Pa
    double poissonMin = 0.15, poissonMax = 0.45;   // uniform
    double densityMin = 400, densityMax = 9000;    // kg/m^3
    double lossMin = 1e-4, lossMax = 0.2;
    double yieldChance = 0.7;                      // else the contact never yields
    double yieldMin = 5e6, yieldMax = 1.5e9;       // Pa
    double radiusMin = 0.01, radiusMax = 0.4;      // m
    double massRatioMin = 0.05, massRatioMax = 1.5;  // mass / (density x volume)
    double speedMin = 0.3, speedMax = 8.0;         // m/s
    std::string floor = "concrete";
    double maxContact = 0.06;   // s: drops whose Hertz contact time would be longer are skipped (slow, rare)
    int maxModes = 40;
    double duration = 0.5;      // s rendered
    int sampleRate = 48000;
};

struct BankEntry {
    float labels[kLabelCount] = {};
    ImpactFeatures features;
};

struct Bank {
    std::vector<BankEntry> entries;
    // Each entry's nearest-neighbour distance within the bank, sorted, from a
    // subsample: what a typical fit looks like (filled by query() on demand).
    std::vector<double> selfNearest;
    bool heard = false;  // features heard through listening chains (chain.h); the level is in no known scale
};

// Listening chains for generate(): each kept drop is also heard through
// `variants` chains drawn from `prior`.
struct HeardOptions {
    int variants = 0;
    ChainPrior prior;
};

// Draws `count` drops from `prior` (seeded per index from `seed`), simulates
// them on `threads` threads, and keeps those that ran. `progress`, if given,
// is called with the number done, from the worker threads. With `heard`
// (variants > 0) and `heardBank`, the kept drops heard through chains go to
// `heardBank` (flagged heard): drop by drop in the clean bank's order, each
// drop's variants together; chain j of drop i is drawChain(prior, seed,
// i x variants + j).
Bank generate(const BankPrior& prior, int count, uint64_t seed, int threads,
              const std::function<void(int)>& progress = {}, const HeardOptions* heard = nullptr,
              Bank* heardBank = nullptr);

// One drop: the spec drawn for index `i`, false when it is skipped.
bool drawDrop(const BankPrior& prior, uint64_t seed, int i, SphereDrop& spec, float labels[kLabelCount]);

// A binary file: a text header (magic, label names, feature cell count, an
// optional "heard 1" line for a heard bank, row count), then float32 rows of
// labels, level and grid.
bool saveBank(const Bank& bank, const std::string& path, std::string* error = nullptr);
bool loadBank(const std::string& path, Bank& bank, std::string* error = nullptr);

// Mean squared difference of two grids, dB^2 (plus the level difference
// squared, weighted, when levelWeight > 0).
double featureDistance(const ImpactFeatures& a, const ImpactFeatures& b, double levelWeight = 0);

struct LabelEstimate {
    int label = 0;
    double median = 0, low = 0, high = 0;  // over the nearest entries; low/high are the 10th and 90th percentiles
};

struct BankReading {
    std::vector<int> nearest;          // entry indices, closest first
    std::vector<double> distances;     // their featureDistance
    double misfitPercentile = 0;       // where the closest distance falls among the bank's own nearest pairs (100 = worse than all)
    std::vector<LabelEstimate> labels; // every label
    std::string text;
};

// The k nearest entries to `f` and what they say. Fills bank.selfNearest the
// first time (a few seconds for a large bank).
BankReading query(Bank& bank, const ImpactFeatures& f, int k = 10, double levelWeight = 0);

struct Identifiability {
    int label = 0;
    double score = 0;          // 1 - median (neighbour spread / prior spread): 1 = sounds pin it down, 0 = a guess
    double neighbourRms = 0;   // the typical difference between an entry's label and its sound-alikes'
    double priorSd = 0;
};

// For each label, over `sample` entries (all when 0) and their k nearest.
std::vector<Identifiability> identifiability(const Bank& bank, int k = 10, double levelWeight = 0, int sample = 0);

} // namespace broaudio::reference
