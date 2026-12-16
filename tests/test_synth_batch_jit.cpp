// Stage 4 verification: 8-wide SIMD-batched SynthGraph JIT (`f32x8`/`i32x8`)
// parity against `InterpOps` across all 8 lanes (resonator, noise, filters,
// shaper, impulses, sample-timed `excite` bursts & continuous scraping), plus
// 128-voice real-time throughput measurement.

#include "broaudio/engine.h"
#include "broaudio/synth/synth_graph.h"
#include "../src/synth/synth_batch_jit.h"
#include <brass/target/host_cpu.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

// Canonical excitation-driven physical body graph (resonator + noise + filter + shaper + excite).
constexpr const char* kPhysicalBodyJson = R"JSON({
  "nodes": {
    "ex_imp": { "type": "excite", "channel": "impact", "attack": 0.0005, "decay": 0.012 },
    "ex_sld": { "type": "excite", "channel": "slide",  "attack": 0.01,   "decay": 0.05 },
    "n_w":    { "type": "noise",  "color": "white" },
    "n_p":    { "type": "noise",  "color": "pink" },
    "n_b":    { "type": "noise",  "color": "brown" },
    "imp_ex": { "type": "mul",    "a": "ex_imp", "b": "n_w" },
    "res": {
      "type": "resonator",
      "input": "imp_ex",
      "freq": 420,
      "modes": [
        { "ratio": 1.0,  "decay": 0.55, "gain": 0.65 },
        { "ratio": 2.31, "decay": 0.35, "gain": 0.35 },
        { "ratio": 3.87, "decay": 0.22, "gain": 0.20 },
        { "ratio": 5.42, "decay": 0.14, "gain": 0.12 }
      ]
    },
    "sld_m":  { "type": "mul", "a": "ex_sld", "b": "n_p" },
    "sld_bp": { "type": "filter", "mode": "bandpass", "input": "sld_m", "cutoff": 1200, "q": 1.8 },
    "tr_lp":  { "type": "filter", "mode": "lowpass",  "input": "imp_ex", "cutoff": 2400, "q": 0.7 },
    "gr_imp": { "type": "impulses", "shape": "hann", "rate": 45, "length": 0.008, "jitter": 0.6, "ampJitter": 0.5 },
    "gr_m":   { "type": "mul", "a": "gr_imp", "b": "n_b", "gain": 0.05 },
    "sum":    { "type": "mix", "inputs": [
      { "node": "res",    "weight": 1.0 },
      { "node": "sld_bp", "weight": 0.5 },
      { "node": "tr_lp",  "weight": 0.35 },
      { "node": "gr_m",   "weight": 0.25 }
    ] },
    "sat":    { "type": "shaper", "mode": "tanh", "input": "sum", "drive": 1.4 }
  },
  "output": "sat"
})JSON";

void test_eight_lane_parity()
{
    auto graph = broaudio::SynthGraph::fromJson(kPhysicalBodyJson);
    CHECK(graph != nullptr);
    const bool compiled = graph->precompile();
    std::printf("test_synth_batch_jit: compiled=%d\n", compiled ? 1 : 0);
    if (!compiled) return; // Build without JIT backend
    // The 8-lane batch kernel is AVX2 code (synth_batch_jit.cpp); elsewhere
    // (arm64) no batch is built and every voice renders alone.
    if (!brass::host_has_avx2()) {
        std::printf("test_synth_batch_jit: no AVX2 on this host, no batch kernel to test\n");
        return;
    }

    constexpr int kFs = 48000;
    constexpr int kLanes = 8;
    constexpr int kBlock = 128;
    constexpr int kBlocks = 40; // ~106 ms
    constexpr int kTotal = kBlock * kBlocks;

    const int pFreq = graph->paramIndex("res.freq");
    const int pCut = graph->paramIndex("sld_bp.cutoff");
    const int pTr = graph->paramIndex("tr_lp.cutoff");
    CHECK(pFreq >= 0 && pCut >= 0 && pTr >= 0);

    std::vector<std::unique_ptr<broaudio::SynthVoice>> vRef(kLanes);
    std::vector<std::unique_ptr<broaudio::SynthVoice>> vBat(kLanes);
    for (int l = 0; l < kLanes; ++l) {
        broaudio::SynthTrigger trig;
        trig.seed = static_cast<uint32_t>(100 + l * 37);
        trig.overrides.push_back({pFreq, 180.0f + l * 135.0f});
        trig.overrides.push_back({pCut, 650.0f + l * 280.0f});
        trig.overrides.push_back({pTr, 1200.0f + l * 420.0f});
        vRef[l] = std::make_unique<broaudio::SynthVoice>(graph, kFs, trig, /*persistent=*/true);
        vBat[l] = std::make_unique<broaudio::SynthVoice>(graph, kFs, trig, /*persistent=*/true);

        // Schedule distinct sample-timed impact bursts + continuous slide on each lane.
        broaudio::SynthExcitation imp1{static_cast<uint64_t>(17 + l * 19), 0, broaudio::SynthExciteMode::Impulse, 0.7f + 0.1f * l};
        broaudio::SynthExcitation imp2{static_cast<uint64_t>(700 + l * 53), 0, broaudio::SynthExciteMode::Impulse, 0.5f + 0.08f * l};
        broaudio::SynthExcitation sld{static_cast<uint64_t>(300 + l * 29), 1, broaudio::SynthExciteMode::Continuous, 0.15f + 0.05f * l};
        vRef[l]->pushExcitation(imp1); vBat[l]->pushExcitation(imp1);
        vRef[l]->pushExcitation(sld);  vBat[l]->pushExcitation(sld);
        vRef[l]->pushExcitation(imp2); vBat[l]->pushExcitation(imp2);
    }

    std::vector<std::vector<float>> refOut(kLanes, std::vector<float>(kTotal, 0.0f));
    std::vector<std::vector<float>> batOut(kLanes, std::vector<float>(kTotal, 0.0f));

    const uint64_t beforeBatched = broaudio::batchedSynthVoiceBlocks();
    for (int b = 0; b < kBlocks; ++b) {
        const uint64_t tStart = static_cast<uint64_t>(b * kBlock);
        broaudio::SynthVoice* ptrs[kLanes];
        float* dsts[kLanes];
        bool handled[kLanes] = {};
        for (int l = 0; l < kLanes; ++l) {
            vRef[l]->renderAt(refOut[l].data() + b * kBlock, kBlock, tStart, /*compiled=*/false);
            ptrs[l] = vBat[l].get();
            dsts[l] = batOut[l].data() + b * kBlock;
        }
        const int nBat = broaudio::renderSynthVoiceBatch(ptrs, dsts, handled, kLanes, tStart, kBlock);
        CHECK(nBat >= (b == 0 ? 6 : kLanes));
        for (int l = 0; l < kLanes; ++l) CHECK(handled[l]);
    }
    const uint64_t afterBatched = broaudio::batchedSynthVoiceBlocks();
    CHECK(afterBatched - beforeBatched >= static_cast<uint64_t>((kBlocks - 1) * kLanes + 6));

    float maxDiff = 0.0f;
    float maxEnergy = 0.0f;
    int firstLane = -1, firstIdx = -1;
    float firstRef = 0.0f, firstBat = 0.0f;
    for (int l = 0; l < kLanes; ++l) {
        for (int i = 0; i < kTotal; ++i) {
            const float d = std::fabs(refOut[l][i] - batOut[l][i]);
            if (d > 1e-6f && firstLane < 0) {
                firstLane = l; firstIdx = i; firstRef = refOut[l][i]; firstBat = batOut[l][i];
            }
            if (d > maxDiff) maxDiff = d;
            if (std::fabs(refOut[l][i]) > maxEnergy) maxEnergy = std::fabs(refOut[l][i]);
        }
    }
    std::printf("8-lane VecJitOps vs InterpOps: maxDiff=%.9g, peak=%.4f (first diff l=%d i=%d ref=%.6g bat=%.6g)\n",
                maxDiff, maxEnergy, firstLane, firstIdx, firstRef, firstBat);
    std::fflush(stdout);
    CHECK(maxEnergy > 0.05f);
    CHECK(maxDiff <= 1e-6f);
}

void test_engine_live_batching_and_throughput()
{
    auto graph = broaudio::SynthGraph::fromJson(kPhysicalBodyJson);
    CHECK(graph && graph->precompile());

    constexpr int kFs = 48000;
    constexpr int kVoices = 128;
    constexpr int kBlock = 128;
    constexpr int kBlocks = 375; // 1.0 second @ 48 kHz

    const int pFreq = graph->paramIndex("res.freq");
    std::vector<std::unique_ptr<broaudio::SynthVoice>> voices(kVoices);
    std::vector<std::vector<float>> bufs(kVoices, std::vector<float>(kBlock, 0.0f));
    for (int i = 0; i < kVoices; ++i) {
        broaudio::SynthTrigger trig;
        trig.seed = static_cast<uint32_t>(1000 + i);
        trig.overrides.push_back({pFreq, 120.0f + (i % 32) * 45.0f});
        voices[i] = std::make_unique<broaudio::SynthVoice>(graph, kFs, trig, /*persistent=*/true);
        voices[i]->pushExcitation({0, 0, broaudio::SynthExciteMode::Impulse, 1.0f});
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < kBlocks; ++b) {
        const uint64_t ts = static_cast<uint64_t>(b * kBlock);
        for (int g = 0; g < kVoices; g += 8) {
            broaudio::SynthVoice* ptrs[8];
            float* dsts[8];
            bool handled[8] = {};
            for (int l = 0; l < 8; ++l) {
                ptrs[l] = voices[g + l].get();
                dsts[l] = bufs[g + l].data();
            }
            broaudio::renderSynthVoiceBatch(ptrs, dsts, handled, 8, ts, kBlock);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("128 persistent physical voices x 1.0s @ 48kHz (8-wide AVX2): %.2f ms (%.1f%% of 1 core)\n",
                ms, ms / 10.0);
    // 128 voices must comfortably stay well under 1 core real-time (1000 ms).
#if defined(BROAUDIO_COVERAGE_BUILD) || defined(__COVERAGE__)
    // Instrumented at -O0, the packing around the kernel is several times
    // slower: real time itself is the bound.
    CHECK(ms < 1000.0);
#else
    CHECK(ms < 400.0);
#endif

    // Also verify Engine::mixPlaybacks routes concurrent persistent SynthVoices through batcher.
    broaudio::Engine eng;
    CHECK(eng.initHeadless());
    const uint64_t b0 = broaudio::batchedSynthVoiceBlocks();
    for (int i = 0; i < 8; ++i) {
        broaudio::Engine::SynthPlayOptions opts;
        opts.persistent = true;
        opts.trigger.seed = static_cast<uint32_t>(50 + i);
        const int pb = eng.playSynth(graph, opts);
        CHECK(pb >= 0);
        eng.exciteSynth(pb, {0, 0, broaudio::SynthExciteMode::Impulse, 1.0f});
    }
    for (int b = 0; b < 4; ++b) eng.renderBlock(kBlock);
    const uint64_t b1 = broaudio::batchedSynthVoiceBlocks();
    std::printf("Engine live batched voice-blocks: %llu\n", static_cast<unsigned long long>(b1 - b0));
    CHECK(b1 > b0 || !brass::host_has_avx2());  // no batch kernel without AVX2
    eng.shutdown();
}

} // namespace

int main()
{
    test_eight_lane_parity();
    test_engine_live_batching_and_throughput();
    std::printf("PASS: test_synth_batch_jit\n");
    return 0;
}
