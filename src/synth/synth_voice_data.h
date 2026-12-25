#pragma once

// A synthesis voice's state (synth/synth_graph.h's SynthVoice): the resolved
// parameter values, each layer's constants, carried words and memory, the
// envelope runs, and the end detection. synth_voice.cpp runs it;
// synth_loop.cpp drives it to cut loops.

#include "synth_plan.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace broaudio {

struct SynthEnvRun {
    const EnvDef* def = nullptr;
    int word = 0;        // y
    int kBase = 0;       // m, c
    int seg = 0;
    int64_t remaining = 0;
    int64_t gateAt = -1;
    bool holding = false;
    bool done = false;
    bool released = false;
};

// A partials or bank node's table, as the glue plays it: at a segment's first
// sub-block each level word is set to the table's value and each slope k to
// its change per sample until the next frame (where the sub-block is cut).
struct SynthTableRun {
    const TableDef* def = nullptr;
    int levelWord = 0;          // first level word
    int slopeK = 0;             // first slope constant
    size_t next = 0;            // the first frame later than the layer's time
    size_t written = SIZE_MAX;  // the `next` the levels were last written for
};

// synth_voice_table.cpp: a bank's band coefficients into a layer's k, and a
// layer run's table runs.
struct SynthLayerRun;
void computeTableConstants(const LayerData& L, double fs, std::vector<float>& outK);
void initTableRuns(SynthLayerRun& lr);

struct SynthLayerRun {
    const LayerData* L = nullptr;
    const SynthShape* shape = nullptr;
    std::vector<float> k;
    std::vector<int32_t> ki;
    std::vector<uint32_t> words;
    std::vector<std::vector<float>> bufMem;
    std::vector<float*> bufs;
    std::vector<SynthEnvRun> envs;
    std::vector<SynthTableRun> tables;
    int64_t offset = 0;
    int64_t time = 0;
    bool started = false;
};

struct SynthVoiceData {
    static constexpr int kExciteChunk = 1024;
    static constexpr uint32_t kExciteRingCap = 256;   // power of two
    static constexpr uint32_t kExciteRingMask = kExciteRingCap - 1;

    int fs = 48000;
    std::vector<float> values;
    std::vector<SynthLayerRun> layers;
    int64_t pos = 0;
    int64_t end = -1;
    int64_t duration = -1;
    bool done = false;
    // Never ends: no duration, no end of the envelopes, no silence floor
    // (a loop's source).
    bool endless = false;
    // Persistent excitation-driven voice: stays alive across silence gaps
    // and sleeps (skipping layer DSP) once output decays below floor.
    bool persistent = false;
    std::atomic<bool> idleSilent{false};
    int quietBlocks = 0;
    int ampPending = 0;
    bool ampDone = false;
    int64_t ampDoneAt = -1;
    float winPeak = 0.0f;
    int winFill = 0;

    // Lock-free SPSC excitation queue (control thread -> audio thread).
    SynthExcitation exciteRing[kExciteRingCap];
    std::atomic<uint32_t> exciteHead{0};
    std::atomic<uint32_t> exciteTail{0};
    float continuousLevel[kSynthExciteChannels] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Per-channel (1 - decayMul) unity-DC scaling so Continuous excitation tracks
    // `amplitude` at 0 dB steady state instead of integrating by 1/(1 - decayMul).
    float continuousScale[kSynthExciteChannels] = {1.0f, 1.0f, 1.0f, 1.0f};
    // Audio-thread scratch buffers for per-sample excitation channels.
    float exScratch[kSynthExciteChannels][kExciteChunk] = {};

    // Seq-locked hot-reconfigure staging for per-layer float constants (k[]).
    std::atomic<uint32_t> reconfigSeq{0};
    uint32_t reconfigAppliedSeq = 0;
    std::vector<std::vector<float>> reconfigLayerK;
    std::vector<float> reconfigStagingK;
    float reconfigContScale[kSynthExciteChannels] = {1.0f, 1.0f, 1.0f, 1.0f};
    std::atomic<uint32_t> stateClearReq{0};
    uint32_t stateClearSeen = 0;
    uint32_t baseSeed = 0;

    // Resolve the trigger's values (snapped to whole cycles over
    // `snapFrames` when > 0) and build every layer's state.
    void init(const SynthGraphData& g, int sampleRate, const SynthTrigger& t, int64_t snapFrames);
    // The values alone (init's first half: no layer state).
    void resolve(const SynthGraphData& g, int sampleRate, const SynthTrigger& t, int64_t snapFrames);
    // The next n frames into out (overwriting), as SynthVoice::render.
    bool render(float* out, int n, bool compiled);
    // Render with absolute engine sample timestamp for frame 0.
    bool renderAt(float* out, int n, uint64_t blockStartSample, bool compiled);
    // Queue a sample-timed excitation (lock-free SPSC).
    bool pushExcitation(const SynthExcitation& ev) noexcept;
    // Recompute per-layer k[] from `t` on control thread and publish lock-free.
    void publishReconfigure(const SynthGraphData& g, const SynthTrigger& t);
    void publishParams(const SynthGraphData& g, std::span<const std::pair<int, float>> changed);
    void publishConstants(const SynthGraphData& g);  // of `values`, which is the control thread's
    // Apply staged reconfigure on audio thread if ready.
    void pollReconfigure();
    // Clear resonator/filter/delay state on audio thread when requested (preserves exciteRing).
    void pollStateClear() noexcept;
    // An endless voice's next n frames layer by layer: layer l into outs[l]
    // (overwriting). mixSynthLayers of them is bit for bit what render()
    // gives for the same frames.
    void renderLayers(float* const* outs, int n, bool compiled);
    // Note-off for every envelope, at each layer's current time.
    void releaseAll();
    // An independent copy (its delay lines its own) that continues exactly
    // as this one would.
    std::unique_ptr<SynthVoiceData> clone() const;

    float level(int param) const { return param >= 0 ? values[param] : 0.0f; }
    int64_t frames(int param) const;

    void finish(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt);
    void enter(SynthLayerRun& lr, SynthEnvRun& e, int s, int64_t lt);
    void release(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt);
    void advance(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt);
    // Set a table's levels and slopes at layer time lt; the frames until its
    // next frame (or kInf past the last).
    int64_t playTable(SynthLayerRun& lr, SynthTableRun& t, int64_t lt);
    bool runLayer(SynthLayerRun& lr, float* out, int n, bool compiled,
                  const float* const* exPtrs = nullptr, int64_t chunkPos = -1);
    void snap(const SynthGraphData& g, int64_t loopFrames);
};

// A looping voice's loop, its release tail and where it is in them.
struct SynthLoopData {
    std::vector<float> loop;
    std::vector<float> tail;      // the voice released at the loop's seam
    std::vector<float> fadeIn;    // release crossfade gains, fade frames
    std::vector<float> fadeOut;
    int64_t pos = 0;              // in the loop
    int64_t rel = -1;             // frames since the release, -1 while looping
    int64_t relFrom = 0;          // loop position of the release
    int64_t played = 0;           // frames rendered
    int64_t end = -1;
    bool done = false;
};

// out[i] = sum of ins[0..layers)[i], added in layer order in the voice's FP
// mode: what a voice's render sums its layers to.
void mixSynthLayers(const float* const* ins, int layers, float* out, int n);

// Cut the loop from `v` (initialised with snapFrames = the loop's length when
// snapping, not yet rendered); `v` is left spent.
std::unique_ptr<SynthLoopData> buildSynthLoop(SynthVoiceData& v, const SynthGraphData& g,
                                              const SynthLoopOptions& o, bool compiled);

// The loop's length in frames at `fs` (what init's snapFrames must be).
int64_t synthLoopFrames(const SynthLoopOptions& o, int fs);

} // namespace broaudio
