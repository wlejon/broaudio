#pragma once

// Internal structures of synthesis graphs (synth/synth_graph.h).
//
// A graph is a list of layers. Each layer has a LayerPlan: its nodes in
// evaluation order, where each input slot reads either an earlier node's
// signal or a per-voice constant, and the layout of everything the layer's
// kernel reads and carries:
//
//   k[]      per-voice float constants: constant input slots, and the numbers
//            the glue computes (envelope segment coefficients, resonator mode
//            coefficients, comb constants). k[0] = 1 / sampleRate, k[1] =
//            the layer's gain.
//   ki[]     per-voice int constants (a comb's delay and mask).
//   words[]  carried state, 4-byte words, float or int by the plan.
//   bufs[]   per-voice memory (comb delay lines).
//
// The plan depends only on the layer's shape, so every layer with one shape
// key has one layout and runs one kernel. What feeds the constants from the
// voice's parameters is per graph (LayerData).

#include "broaudio/synth/synth_graph.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass {
class Module;
class Function;
}

namespace broaudio {

enum class SynthKind : uint8_t {
    Osc, Fm, Noise, Filter, Env, Shaper, Resonator, Comb, Mul, Mix, Impulses, Excite, Voice, Partials, Bank, Track,
};

enum class OscWave : uint8_t { Sine, Saw, Square, Triangle };
enum class ImpulseShape : uint8_t { Impulse, Rect, Hann, Decay };
enum class NoiseColor : uint8_t { White, Pink, Brown };
enum class FilterMode : uint8_t { Lowpass, Highpass, Bandpass, Notch };
enum class ShaperMode : uint8_t { Tanh, Clip, Fold };
enum class SegCurve : uint8_t { Linear, Exp, Decay };

// Limits (validated when parsing).
constexpr int kSynthMaxLayers = 16;
constexpr int kSynthMaxNodes = 48;       // per layer
constexpr int kSynthMaxModes = 24;       // per resonator
constexpr int kSynthMaxMixInputs = 16;
constexpr int kSynthMaxSegments = 64;     // control-rate glue: no per-sample cost
constexpr int kSynthMaxWords = 512;      // carried state words per layer
constexpr int kSynthMaxK = 1024;         // float constants per layer
constexpr int kSynthMaxKi = 64;
constexpr int kSynthMaxBufs = 8;
constexpr int kSynthMaxPrep = 16;        // prep values per node (a voice's 4 formants x 3)
constexpr int kSynthMaxPartials = 64;    // harmonics of a partials node
constexpr int kSynthMaxBands = 32;       // bands of a bank node
constexpr int kSynthMaxTableFrames = 8192;

// An input slot: an earlier node's output, or constant k[k].
struct SlotPlan {
    int16_t node = -1;
    int16_t k = -1;
    bool wired() const noexcept { return node >= 0; }
};

// Slot order per kind (the last slot is always the node's output gain):
//   Osc       freq, pm, pw, gain
//   Fm        freq, ratio, index, gain         kBase: feedback (radians)
//   Noise     gain
//   Filter    input, cutoff, q, gain
//   Env       gain                             kBase: m, c
//   Shaper    input, drive, gain               words: last input, its antiderivative
//   Resonator input, gain                      kBase: 3 per mode (b, a1, a2)
//   Comb      input, gain                      kBase: frac, feedback, damp; ki: delay, mask; buf
//   Mul       a, b, gain
//   Mix       in 0..N-1, gain                  kBase: N weights
//   Impulses  rate, gain                       kBase: jitter, ampJitter, grain step, decay multiplier
//                                              words: rng (int), phase, threshold, grain pos, amp, decay
//   Voice     freq, open, breath, sub,         kBase: jitter, shimmer, tract, 4 bandwidths
//             f1, f2, f3, f4, gain             words: phase, rng (int), 1 - amp, length deviation,
//                                              parity, 2 per formant, tilt, breath (synth_dsp_voice.h)
//   Partials  freq, gain                       kBase: 2 count level slopes (sine, then cosine)
//                                              words: phase, count sine levels, count cosine levels
//   Bank      input, gain                      kBase: 4 coefficients per band, then count level slopes,
//                                              then (variant 1, flat) count follower coefficients
//                                              words: 6 per band (3 filters), then count levels,
//                                              then (flat) count followed levels
//   Track     gain                             kBase: slope; words: value
// A partials, bank or track node's levels follow its table (TableDef): the glue
// writes each level and its per-sample slope at every sub-block, which it
// splits at the table's frames, so the kernel only adds the slope.
struct NodePlan {
    SynthKind kind = SynthKind::Mul;
    uint8_t variant = 0;
    uint8_t count = 0;            // resonator modes / mix inputs
    std::vector<SlotPlan> slots;
    int kBase = -1;
    int kiBase = -1;
    int buf = -1;
    int sBase = -1;               // first state word
    int sCount = 0;

    const SlotPlan& gain() const { return slots.back(); }
};

struct LayerPlan {
    std::vector<NodePlan> nodes;
    int output = 0;
    int kCount = 2;
    int kiCount = 0;
    int bufCount = 0;
    int words = 0;
    std::vector<uint8_t> wordIsInt;
    uint8_t exciteMask = 0;       // bit c set when any Excite node reads channel c
    std::string key;

    static constexpr int kInvFs = 0;
    static constexpr int kGain = 1;
};

// A layer kernel's per-call arguments. The kernel reads out[i] and writes
// out[i] + y * gain for each of its n frames.
struct SynthKernelArgs {
    float* out = nullptr;
    const float* k = nullptr;
    const int32_t* ki = nullptr;
    float* const* bufs = nullptr;
    const float* ex[kSynthExciteChannels] = {nullptr, nullptr, nullptr, nullptr};
};

struct SynthBatchArgs;
using SynthKernelFn = void (*)(const SynthKernelArgs* args, uint32_t* words, int32_t n);
using SynthBatchKernelFn = void (*)(const SynthBatchArgs* args, uint32_t* words, int32_t n);

// One interned layer shape: the plan and, once compiled, its kernel. Lives
// for the process (the registry is never freed), shared by every graph.
struct SynthShape {
    LayerPlan plan;
    mutable std::atomic<void*> entry{nullptr};
    mutable std::atomic<void*> batchEntry{nullptr};
    mutable std::atomic<bool> wanted{false};
    mutable std::atomic<bool> failed{false};
    mutable std::atomic<bool> batchFailed{false};
    mutable std::atomic<uint64_t> nsPer128Ema{0};
    mutable std::atomic<uint64_t> blockCount{0};

    SynthKernelFn kernel() const noexcept {
        return reinterpret_cast<SynthKernelFn>(entry.load(std::memory_order_acquire));
    }
    SynthBatchKernelFn batchKernel() const noexcept {
        return reinterpret_cast<SynthBatchKernelFn>(batchEntry.load(std::memory_order_acquire));
    }
    void recordBlockNs(uint64_t ns, int frames) const noexcept {
        if (frames <= 0) return;
        const uint64_t norm = (ns * 128ull) / static_cast<uint64_t>(frames);
        const uint64_t prev = nsPer128Ema.load(std::memory_order_relaxed);
        const uint64_t next = prev == 0 ? norm : (prev * 7ull + norm) / 8ull;
        nsPer128Ema.store(next, std::memory_order_relaxed);
    }
};

// The shape for a plan (plan.key filled), interned process-wide.
const SynthShape* internSynthShape(LayerPlan&& plan);
// Audio-thread safe: note that `shape` should be compiled (the engines'
// compile workers pick it up). Lock-free.
void requestSynthKernel(const SynthShape& shape) noexcept;
// Blocking compile + publish; true when published.
bool compileSynthKernelSync(const SynthShape& shape);
// Compile every requested shape not yet compiled (the engines' workers call
// this on their timer). Cheap when nothing new was requested.
void compilePendingSynthKernels();
// Emit the unoptimized MIR function for a layer plan into `mod` (synth_jit.cpp); null without brass.
brass::Function* buildSynthLayerMir(const LayerPlan& plan, brass::Module& mod);
// Emit + compile the kernel for a plan (synth_jit.cpp); null without brass.
void* buildSynthKernel(const LayerPlan& plan, std::shared_ptr<void>& keepAlive);

// The interpreted layer: exactly what the kernel computes.
void runLayerInterpreted(const LayerPlan& plan, const SynthKernelArgs& args, uint32_t* words, int n);

// --- Per-graph data --------------------------------------------------------

struct SegDef {
    int time = -1;       // param index (seconds)
    int level = -1;      // param index
    SegCurve curve = SegCurve::Linear;
};

struct EnvDef {
    int node = 0;        // node index in the layer
    bool amp = true;     // counts toward the voice's end (env); false: sweep
    int start = -1;      // param: level before the first segment
    std::vector<SegDef> segs;
    int hold = -1;       // hold after segment `hold` until release
    int gate = -1;       // param: release time (seconds from layer start), or -1
};

struct ModeDef { int ratio = -1, decay = -1, gain = -1; };

struct ResDef {
    int node = 0;
    int freq = -1;
    std::vector<ModeDef> modes;
};

struct CombDef {
    int node = 0;
    int freq = -1, feedback = -1, damp = -1;
};

struct ImpDef {
    int node = 0;
    int length = -1;     // param: grain length (seconds)
};

struct ExciteDef {
    int node = 0;
    int attack = -1;     // param: smoothing attack time (seconds; 0 = instant)
    int decay = -1;      // param: decay time to -60 dB (seconds; 0 = raw sample)
    uint8_t channel = 0; // 0..kSynthExciteChannels-1
};

// A partials or bank node's levels over time: frames of `columns` linear
// amplitudes, joined by straight lines and held before the first frame and
// after the last. Data, not params. A bank's columns are its bands; a
// partials node's are each harmonic's sine coefficient, then each one's
// cosine coefficient (level cos(phase), then level sin(phase)).
struct TableDef {
    int node = 0;
    int columns = 0;
    std::vector<double> times;     // seconds from the layer's start, increasing
    std::vector<float> amps;       // times.size() x columns
    std::vector<double> bandHz;    // bank: band centres
    double q = 2.87;               // bank: every band's Q
};

struct LayerData {
    std::string id;
    const SynthShape* shape = nullptr;
    std::vector<std::pair<int, int>> feeds;   // (k index, param index): k = value
    int offset = -1, gain = -1;               // params
    std::vector<EnvDef> envs;
    std::vector<ResDef> res;
    std::vector<CombDef> combs;
    std::vector<ImpDef> impulses;
    std::vector<ExciteDef> excites;
    std::vector<TableDef> tables;
    std::vector<int> rngWords;                // noise generators' rng state words
};

struct SynthGraphData {
    std::vector<SynthParamInfo> params;
    std::unordered_map<std::string, int> paramIndex;
    std::vector<LayerData> layers;
    int duration = -1;                        // param, or -1
    int ampEnvs = 0;
    bool hasExcite = false;
};

// Parse + validate + plan (synth_parse.cpp). Throws SynthGraphError.
std::unique_ptr<SynthGraphData> parseSynthGraph(std::string_view json);

// Canonical key and layout of a plan whose nodes, slots' wiring, kinds,
// variants and counts are set (synth_parse.cpp).
void layoutSynthPlan(LayerPlan& plan);

} // namespace broaudio
