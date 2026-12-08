#pragma once

// 8-wide SIMD-batched execution of compiled SynthGraph layers (`f32x8` /
// `i32x8` via brass MIR). Voices sharing a `SynthShape` with no per-voice
// comb delay buffers (`plan.bufCount == 0`) evaluate 8 lanes per AVX2
// instruction using the exact same `synthdsp::prepNode` / `layerFrame`
// templates as `InterpOps` and scalar `JitOps`.

#include "synth_plan.h"

#include <cstdint>
#include <memory>

namespace broaudio {

class SynthVoice;

constexpr int kSynthBatchLanes = 8;

struct SynthBatchArgs {
    float* out = nullptr;                                         // [n][8] lane-interleaved accumulator
    const float* k = nullptr;                                     // [plan.kCount][8] SoA float constants
    const float* ex[kSynthExciteChannels] = {nullptr, nullptr, nullptr, nullptr}; // [n][8] per active channel
};

using SynthBatchKernelFn = void (*)(const SynthBatchArgs* args, uint32_t* words, int32_t n);

// Emit + compile the 8-wide SIMD kernel for `plan`; returns null when
// `plan.bufCount > 0` or the build has no brass JIT backend.
void* buildSynthBatchKernel(const LayerPlan& plan, std::shared_ptr<void>& keepAlive);

// Render a batch of up to 8 SynthVoices into `outs[0..count)` for `n` frames
// starting at `blockStartSample`. Any voice handled (either via 8-wide SIMD
// kernel or idle-sleep zero-fill) has `handled[i] = true` on return.
// Returns the number of voices that executed through the 8-wide SIMD kernel.
int renderSynthVoiceBatch(SynthVoice* const* voices,
                          float* const* outs,
                          bool* handled,
                          int count,
                          uint64_t blockStartSample,
                          int n);

// Process-wide counter of voice-blocks executed via the 8-wide SIMD batcher.
uint64_t batchedSynthVoiceBlocks() noexcept;

} // namespace broaudio
