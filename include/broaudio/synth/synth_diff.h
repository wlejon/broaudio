#pragma once

// Differentiable SynthGraph rendering via Brass MIR reverse-mode AD (`build_vjp`).
//
// Forward renders bit-identically to `renderSynth()` / `SynthVoice::render()` by
// running the exact same layer plans and sub-block event splits. Backward runs
// compiled Brass MIR VJP kernels across each layer's sub-blocks in reverse order
// (carrying float DSP state adjoints across sub-blocks) and chains through the
// control-rate parameter glue (feeds, layer gains, resonator modes, envelope
// segment levels/starts/times, and excitation attack/decay).

#include "broaudio/synth/synth_graph.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace broaudio {

struct SynthDiffOptions {
    int sampleRate = 48000;
    int numSamples = 4096;
    SynthTrigger trigger;
    std::vector<SynthOfflineExcitation> excitations;
    // Maximum frames per MIR VJP sub-block chunk (does not change forward samples).
    int chunkFrames = 256;
    // Differentiate every layer the way a layer without a compiled VJP is: central
    // differences of the whole render, one pair per parameter (a cross-check of the VJP).
    bool finiteDifference = false;
};

struct SynthDiffTape;

// Runs the SynthGraph forward for `options.numSamples` frames, writing mono
// samples into `outAudio` and capturing minimal per-chunk state for exact
// reverse-mode differentiation. Returns nullptr on invalid inputs (setting `outErr`).
// `outUsedMirVjp` is set to true when every layer's backward path uses compiled
// Brass MIR VJP kernels (false when a layer's VJP did not compile, JIT is off, or
// `finiteDifference` is set). Those layers' parameters are differentiated by central
// differences of the whole render.
std::shared_ptr<SynthDiffTape> renderSynthForwardForDiff(
    const std::shared_ptr<const SynthGraph>& graph,
    const SynthDiffOptions& options,
    std::vector<float>& outAudio,
    bool* outUsedMirVjp = nullptr,
    std::string* outErr = nullptr);

// Reverse-mode VJP through `tape` given incoming sample cotangents
// `dAudio[0..dAudioCount)`. Writes `outParamGrads` of length `graph->params().size()`
// containing exact `dL / d(param_i)` (respecting parameter range clamping).
bool backwardSynthDiff(
    const SynthDiffTape& tape,
    const float* dAudio,
    size_t dAudioCount,
    std::vector<float>& outParamGrads,
    std::string* outErr = nullptr);

// Convenience one-shot forward + backward evaluation.
struct SynthDiffResult {
    bool ok = false;
    bool usedMirVjp = false;
    std::string error;
    std::vector<float> audio;
    std::vector<float> paramGrads;
};

SynthDiffResult renderSynthDiff(
    const std::shared_ptr<const SynthGraph>& graph,
    const SynthDiffOptions& options,
    const float* dAudio,
    size_t dAudioCount);

} // namespace broaudio
