// 8-wide SIMD-batched SynthGraph JIT compiler & audio-thread batch runner.
// Uses brass MIR `Type::f32x8()` and `Type::i32x8()` with `synth_dsp.h`'s
// shared templates so all 8 lanes match `InterpOps` bit-for-bit.

#include "synth_batch_jit.h"
#include "synth_dsp.h"
#include "synth_fp_mode.h"
#include "synth_voice_data.h"
#include "broaudio/synth/synth_graph.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

#if BROAUDIO_HAS_JIT
#include "../dsp/jit/audio_native_cache.h"
#include <brass/codegen/audio_builder.hpp>
#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/types.hpp>
#include <brass/target/host_cpu.hpp>
#endif

namespace broaudio {

namespace {

std::atomic<uint64_t> g_batchedVoiceBlocks{0};

constexpr float kBatchTailFloor = 1e-5f; // matches synth_voice.cpp kTailFloor (-100 dBFS)

// Audio-thread / worker-thread local zero-allocation scratch for 8-wide packing.
struct alignas(32) SynthBatchScratch {
    alignas(32) float out[SynthVoiceData::kExciteChunk * kSynthBatchLanes];
    alignas(32) float k[kSynthMaxK * kSynthBatchLanes];
    alignas(32) uint32_t words[kSynthMaxWords * kSynthBatchLanes];
    alignas(32) float ex[kSynthExciteChannels][SynthVoiceData::kExciteChunk * kSynthBatchLanes];
    alignas(32) float zeroEx[SynthVoiceData::kExciteChunk * kSynthBatchLanes];
    bool zeroInit = false;
};

SynthBatchScratch& batchScratch() {
    static thread_local SynthBatchScratch s;
    if (!s.zeroInit) {
        std::memset(s.zeroEx, 0, sizeof(s.zeroEx));
        s.zeroInit = true;
    }
    return s;
}

#if BROAUDIO_HAS_JIT

using brass::BasicBlock;
using brass::Builder;
using brass::Function;
using brass::Module;
using brass::Opcode;
using brass::Type;
using brass::Value;

thread_local Builder* tlVB = nullptr;
inline Builder& VB() { return *tlVB; }

struct VJF { Value* v = nullptr; };
struct VJI { Value* v = nullptr; };
struct VJB { Value* v = nullptr; };

inline VJF vcf(float x) {
    return {VB().build_vbroadcast(Type::f32x8(), VB().build_fconst_f32(x))};
}
inline VJI vci(int32_t x) {
    return {VB().build_vbroadcast(Type::i32x8(), VB().build_iconst_i32(x))};
}

inline VJF operator+(VJF a, VJF b) { return {VB().build_vadd(a.v, b.v)}; }
inline VJF operator-(VJF a, VJF b) { return {VB().build_vsub(a.v, b.v)}; }
inline VJF operator*(VJF a, VJF b) { return {VB().build_vmul(a.v, b.v)}; }
inline VJF operator/(VJF a, VJF b) { return {VB().build_vdiv(a.v, b.v)}; }
inline VJF operator-(VJF a) { return {VB().build_vneg(a.v)}; }
inline VJF operator+(VJF a, float b) { return a + vcf(b); }
inline VJF operator-(VJF a, float b) { return a - vcf(b); }
inline VJF operator*(VJF a, float b) { return a * vcf(b); }
inline VJF operator/(VJF a, float b) { return a / vcf(b); }
inline VJF operator+(float a, VJF b) { return vcf(a) + b; }
inline VJF operator-(float a, VJF b) { return vcf(a) - b; }
inline VJF operator*(float a, VJF b) { return vcf(a) * b; }
inline VJF operator/(float a, VJF b) { return vcf(a) / b; }

VJF operator+(VJF, double) = delete;
VJF operator-(VJF, double) = delete;
VJF operator*(VJF, double) = delete;
VJF operator/(VJF, double) = delete;
VJF operator+(double, VJF) = delete;
VJF operator-(double, VJF) = delete;
VJF operator*(double, VJF) = delete;
VJF operator/(double, VJF) = delete;

inline VJI operator+(VJI a, VJI b) { return {VB().build_vadd(a.v, b.v)}; }
inline VJI operator-(VJI a, VJI b) { return {VB().build_vsub(a.v, b.v)}; }
inline VJI operator*(VJI a, VJI b) { return {VB().build_vmul(a.v, b.v)}; }
inline VJI operator&(VJI a, VJI b) { return {VB().build_vand(a.v, b.v)}; }

struct VecJitOps {
    using F = VJF;
    using I = VJI;
    static F c(float v) { return vcf(v); }
    static F floor(F x) { return {VB().build_vfloor(x.v)}; }
    static F abs(F x) {
        Value* bits = VB().build_vbitcast(Type::i32x8(), x.v);
        Value* cleared = VB().build_vand(bits, vci(0x7FFFFFFF).v);
        return {VB().build_vbitcast(Type::f32x8(), cleared)};
    }
    static F min(F a, F b) { return {VB().build_vmin(a.v, b.v)}; }
    static F max(F a, F b) { return {VB().build_vmax(a.v, b.v)}; }
    static VJB lt(F a, F b) { return {VB().build_vcmp(Opcode::vcmp_lt, a.v, b.v)}; }
    static F sel(VJB c, F a, F b) { return {VB().build_vselect(c.v, a.v, b.v)}; }
    static I ic(int32_t v) { return vci(v); }
    static I ashr8(I v) { return {VB().build_vashr(v.v, vci(8).v)}; }
    static F itof(I v) { return {VB().build_vconvert(Type::f32x8(), v.v)}; }
    // Comb is excluded (`plan.bufCount == 0`); stubs satisfy template instantiation.
    static F load(Value*, I) { return vcf(0.0f); }
    static void store(Value*, I, F) {}
};

struct VecJitCx {
    std::vector<VJF> kv;
    std::vector<VJF> fw;
    std::vector<VJI> iw;
    std::vector<VJF> prev;
    Value* curExPtr[kSynthExciteChannels] = {};

    VJF k(int i) const { return kv[i]; }
    VJI ki(int) const { return vci(0); }
    VJF& f(int w) { return fw[w]; }
    VJI& i(int w) { return iw[w]; }
    VJF& pre(int j, int q) { return prev[static_cast<size_t>(j) * kSynthMaxPrep + q]; }
    Value* buf(int) const { return nullptr; }
    VJF ex(int c) const { return {VB().build_vload(Type::f32x8(), curExPtr[c], 0)}; }
};

constexpr int32_t off(size_t o) { return static_cast<int32_t>(o); }

void emitBatchLayer(Builder& b, const LayerPlan& plan, Value* A, Value* W, Value* N)
{
    tlVB = &b;
    const Type vf8 = Type::f32x8();
    const Type vi8 = Type::i32x8();
    const int32_t vecBytes = kSynthBatchLanes * 4; // 32 bytes

    Value* outBase = b.build_load(Type::ptr(), A, off(offsetof(SynthBatchArgs, out)));
    Value* kp = b.build_load(Type::ptr(), A, off(offsetof(SynthBatchArgs, k)));

    VecJitCx cx;
    cx.kv.resize(plan.kCount);
    for (int i = 0; i < plan.kCount; ++i) {
        cx.kv[i] = {b.build_vload(vf8, kp, vecBytes * i)};
    }

    int exSlots[kSynthExciteChannels] = {-1, -1, -1, -1};
    std::vector<Value*> exBases;
    for (int c = 0; c < kSynthExciteChannels; ++c) {
        if (plan.exciteMask & (1u << c)) {
            exSlots[c] = static_cast<int>(exBases.size());
            exBases.push_back(b.build_load(Type::ptr(), A,
                                           off(offsetof(SynthBatchArgs, ex) + c * sizeof(const float*))));
        }
    }

    cx.fw.resize(plan.words);
    cx.iw.resize(plan.words);
    cx.prev.resize(plan.nodes.size() * kSynthMaxPrep);
    for (size_t j = 0; j < plan.nodes.size(); ++j) {
        synthdsp::prepNode<VecJitOps>(plan.nodes[j], static_cast<int>(j), cx);
    }
    const VJF gain = cx.k(LayerPlan::kGain);

    // Loop carries: [words 0..plan.words-1, outPtr, active exPtrs...]
    std::vector<Value*> init;
    init.reserve(static_cast<size_t>(plan.words) + 1 + exBases.size());
    for (int w = 0; w < plan.words; ++w) {
        init.push_back(b.build_vload(plan.wordIsInt[w] ? vi8 : vf8, W, vecBytes * w));
    }
    const size_t outIdx = init.size();
    init.push_back(outBase);
    const size_t exStartIdx = init.size();
    for (Value* ep : exBases) init.push_back(ep);

    Value* step32 = b.build_iconst_i64(vecBytes);

    auto body = [&](Value*, const std::vector<Value*>& in) -> std::vector<Value*> {
        for (int w = 0; w < plan.words; ++w) {
            if (plan.wordIsInt[w]) cx.iw[w] = {in[w]};
            else cx.fw[w] = {in[w]};
        }
        for (int c = 0; c < kSynthExciteChannels; ++c) {
            if (exSlots[c] >= 0) cx.curExPtr[c] = in[exStartIdx + static_cast<size_t>(exSlots[c])];
        }

        VJF y = synthdsp::layerFrame<VecJitOps>(plan, cx);
        Value* curOut = in[outIdx];
        Value* prevOut = b.build_vload(vf8, curOut, 0);
        Value* sum = b.build_vadd(prevOut, (y * gain).v);
        b.build_vstore(vf8, curOut, 0, sum);

        std::vector<Value*> next(init.size());
        for (int w = 0; w < plan.words; ++w) {
            next[w] = plan.wordIsInt[w] ? cx.iw[w].v : cx.fw[w].v;
        }
        next[outIdx] = b.build_add(curOut, step32);
        for (size_t e = 0; e < exBases.size(); ++e) {
            next[exStartIdx + e] = b.build_add(in[exStartIdx + e], step32);
        }
        return next;
    };

    brass::codegen::AudioKernelBuilder kb(b);
    std::vector<Value*> fin = kb.for_range_reduce_n(b.build_iconst_i32(0), N, b.build_iconst_i32(1), init, body);
    for (int w = 0; w < plan.words; ++w) {
        b.build_vstore(plan.wordIsInt[w] ? vi8 : vf8, W, vecBytes * w, fin[w]);
    }
    tlVB = nullptr;
}

#endif // BROAUDIO_HAS_JIT

} // namespace

void* buildSynthBatchKernel(const LayerPlan& plan, std::shared_ptr<void>& keepAlive)
{
    if (plan.bufCount > 0 || plan.kiCount > 0) return nullptr;
#if BROAUDIO_HAS_JIT
    if (!brass::host_has_avx2()) return nullptr;
    using namespace brass::codegen;
    KernelOptions opts = KernelOptions::audio_realtime();
    opts.enable_fma = false;
    opts.enable_fp_reassociation = false;
    opts.enable_unroll = false;

    auto build = [&](brass::Module& mod) {
        mod.set_allow_fp_reassociation(false);
        Function* fn = mod.create_function("synth_batch_layer", Type::void_type(),
                                           {Type::ptr(), Type::ptr(), Type::i32()});
        fn->set_param_noalias(0);
        fn->set_param_noalias(1);
        AudioKernelBuilder akb(mod, fn);
        Builder& b = akb.builder();
        BasicBlock* entry = b.append_block("entry");
        Value* a = b.add_block_param(entry, Type::ptr());
        Value* w = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i32());
        akb.position_at_end(entry);
        emitBatchLayer(b, plan, a, w, n);
        b.build_ret_void();
    };
    // Keyed by the kernel's own MIR, so any change to the node arithmetic
    // (synth_dsp*.h) reaches the disk cache with no version to bump.
    brass::cache::KeyBuilder kb("broaudio.synth_batch/2");
    {
        brass::Module scratch("synth_batch_key");
        build(scratch);
        kb.add("mir", brass::to_string(scratch));
    }
    kb.add_u64("lanes", kSynthBatchLanes);
    detail::hash_kernel_options(kb, opts);

    KernelFunction kfn = detail::compile_cached_audio_kernel(
        kb.finish(),
        "synth_batch_module",
        "synth_batch_layer",
        opts,
        build);
    if (!kfn.is_valid()) return nullptr;
    auto holder = std::make_shared<KernelFunction>(std::move(kfn));
    void* entry = holder->entry_point();
    keepAlive = std::move(holder);
    return entry;
#else
    (void)plan;
    (void)keepAlive;
    return nullptr;
#endif
}

uint64_t batchedSynthVoiceBlocks() noexcept
{
    return g_batchedVoiceBlocks.load(std::memory_order_relaxed);
}

int renderSynthVoiceBatch(SynthVoice* const* voices,
                          float* const* outs,
                          bool* handled,
                          int count,
                          uint64_t blockStartSample,
                          int n)
{
    if (n <= 0 || count < 2) return 0;
    FpModeGuard fpMode;
    count = std::min(count, kSynthBatchLanes);

    // Group candidate persistent single-layer excitation/branchless voices by SynthShape.
    int totalBatched = 0;
    for (int first = 0; first < count; ++first) {
        if (handled[first]) continue;
        SynthVoice* v0 = voices[first];
        if (!v0 || v0->loop_ || !v0->d_ || v0->d_->done || !v0->d_->persistent) continue;
        if (v0->d_->layers.size() != 1) continue;
        const SynthLayerRun& lr0 = v0->d_->layers[0];
        // (Envelopes and tables need the glue's sub-blocks: such layers run alone.)
        if (!lr0.envs.empty() || !lr0.tables.empty() || !lr0.shape || lr0.offset > v0->d_->pos) continue;
        const SynthShape* shape = lr0.shape;
        SynthBatchKernelFn bfn = shape->batchKernel();
        if (!bfn) {
            requestSynthKernel(*shape);
            continue;
        }

        // Collect all voices in [first..count) sharing `shape`.
        int idxList[kSynthBatchLanes];
        int activeIdx[kSynthBatchLanes];
        int nActive = 0;
        int nSameShape = 0;
        for (int j = first; j < count; ++j) {
            if (handled[j]) continue;
            SynthVoice* vj = voices[j];
            if (!vj || vj->loop_ || !vj->d_ || vj->d_->done || !vj->d_->persistent) continue;
            if (vj->d_->layers.size() != 1) continue;
            const SynthLayerRun& lrj = vj->d_->layers[0];
            if (lrj.shape != shape || !lrj.envs.empty() || !lrj.tables.empty() || lrj.offset > vj->d_->pos) continue;
            idxList[nSameShape++] = j;
        }
        if (nSameShape < 2) continue;

        // Poll state clear & reconfigure, then separate idle-sleeping voices from active lanes.
        const uint64_t blockEnd = blockStartSample + static_cast<uint64_t>(n);
        for (int m = 0; m < nSameShape; ++m) {
            const int j = idxList[m];
            SynthVoiceData& vd = *voices[j]->d_;
            vd.pollStateClear();
            vd.pollReconfigure();
            const uint32_t qHead = vd.exciteHead.load(std::memory_order_acquire);
            uint32_t qScan = vd.exciteTail.load(std::memory_order_relaxed);
            bool hasDueEvent = false;
            while (qScan != qHead) {
                const SynthExcitation& ev = vd.exciteRing[qScan];
                if (ev.engineSample == 0 || ev.engineSample < blockEnd) {
                    hasDueEvent = true;
                    break;
                }
                qScan = (qScan + 1u) & SynthVoiceData::kExciteRingMask;
            }
            bool contActive = false;
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                if (std::fabs(vd.continuousLevel[c]) > 1e-6f) { contActive = true; break; }
            }
            if (vd.idleSilent.load(std::memory_order_relaxed) && !hasDueEvent && !contActive) {
                std::memset(outs[j], 0, sizeof(float) * static_cast<size_t>(n));
                vd.pos += n;
                handled[j] = true;
                continue;
            }
            activeIdx[nActive++] = j;
        }
        if (nActive < 2) continue;

        // Run the `nActive` voices (2..8) through the single 8-wide AVX2 kernel!
        SynthBatchScratch& sc = batchScratch();
        const LayerPlan& plan = shape->plan;
        const int kCount = plan.kCount;
        const int wCount = plan.words;

        // Pack per-voice k[] into SoA [kIdx][8] (zero-pad inactive lanes).
        std::memset(sc.k, 0, sizeof(float) * static_cast<size_t>(kCount) * kSynthBatchLanes);
        std::memset(sc.words, 0, sizeof(uint32_t) * static_cast<size_t>(wCount) * kSynthBatchLanes);
        for (int l = 0; l < nActive; ++l) {
            SynthLayerRun& lr = voices[activeIdx[l]]->d_->layers[0];
            lr.started = true;
            for (int ki = 0; ki < kCount; ++ki) sc.k[ki * kSynthBatchLanes + l] = lr.k[ki];
            for (int wi = 0; wi < wCount; ++wi) sc.words[wi * kSynthBatchLanes + l] = lr.words[wi];
        }

        const bool measure = (shape->blockCount.fetch_add(1, std::memory_order_relaxed) & 63u) == 0u;
        const auto t0 = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        int offset = 0;
        while (offset < n) {
            const int chunk = std::min(n - offset, SynthVoiceData::kExciteChunk);
            const uint64_t chunkStart = blockStartSample + static_cast<uint64_t>(offset);
            const uint64_t chunkEnd = chunkStart + static_cast<uint64_t>(chunk);

            bool chActive[kSynthExciteChannels] = {};
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                if (!(plan.exciteMask & (1u << c))) continue;
                bool anyLane = false;
                for (int l = 0; l < nActive; ++l) {
                    if (std::fabs(voices[activeIdx[l]]->d_->continuousLevel[c]) > 1e-7f) {
                        anyLane = true;
                        break;
                    }
                }
                if (anyLane) {
                    chActive[c] = true;
                    std::memset(sc.ex[c], 0, sizeof(float) * static_cast<size_t>(chunk) * kSynthBatchLanes);
                    for (int l = 0; l < nActive; ++l) {
                        const SynthVoiceData& vd = *voices[activeIdx[l]]->d_;
                        const float lvl = vd.continuousLevel[c] * vd.continuousScale[c];
                        if (lvl != 0.0f) {
                            for (int i = 0; i < chunk; ++i) sc.ex[c][i * kSynthBatchLanes + l] = lvl;
                        }
                    }
                }
            }

            // Drain each active lane's SPSC excitation ring for this chunk.
            for (int l = 0; l < nActive; ++l) {
                SynthVoiceData& vd = *voices[activeIdx[l]]->d_;
                const uint32_t head = vd.exciteHead.load(std::memory_order_acquire);
                uint32_t tail = vd.exciteTail.load(std::memory_order_relaxed);
                while (tail != head) {
                    const SynthExcitation& ev = vd.exciteRing[tail];
                    if (ev.engineSample >= chunkEnd && ev.mode != SynthExciteMode::Seed) break;
                    tail = (tail + 1u) & SynthVoiceData::kExciteRingMask;
                    if (ev.channel >= kSynthExciteChannels || !(plan.exciteMask & (1u << ev.channel))) continue;
                    const int c = ev.channel;
                    const int rel = ev.engineSample > chunkStart
                                        ? static_cast<int>(ev.engineSample - chunkStart)
                                        : 0;
                    if (!chActive[c]) {
                        std::memset(sc.ex[c], 0, sizeof(float) * static_cast<size_t>(chunk) * kSynthBatchLanes);
                        chActive[c] = true;
                    }
                    if (ev.mode == SynthExciteMode::Impulse) {
                        if (rel < chunk) {
                            sc.ex[c][rel * kSynthBatchLanes + l] += ev.amplitude;
                            if (std::fabs(ev.amplitude) > 1e-6f) {
                                vd.idleSilent.store(false, std::memory_order_relaxed);
                                vd.quietBlocks = 0;
                            }
                        }
                    } else if (ev.mode == SynthExciteMode::Seed) {
                        if (std::fabs(ev.amplitude) > 1e-6f) {
                            const SynthLayerRun& lr = vd.layers[0];
                            if (lr.L) {
                                for (const ExciteDef& ex : lr.L->excites) {
                                    if (ex.channel == c) {
                                        const NodePlan& nd = plan.nodes[ex.node];
                                        auto addWordF = [&](int wIdx, float delta) {
                                            float fv = 0.0f;
                                            std::memcpy(&fv, &sc.words[wIdx * kSynthBatchLanes + l], sizeof(float));
                                            fv += delta;
                                            std::memcpy(&sc.words[wIdx * kSynthBatchLanes + l], &fv, sizeof(float));
                                        };
                                        addWordF(nd.sBase, ev.amplitude);
                                        addWordF(nd.sBase + 1, ev.amplitude);
                                    }
                                }
                            }
                            if (rel < chunk) sc.ex[c][rel * kSynthBatchLanes + l] += ev.amplitude;
                            vd.idleSilent.store(false, std::memory_order_relaxed);
                            vd.quietBlocks = 0;
                        }
                    } else if (ev.mode == SynthExciteMode::Continuous) {
                        vd.continuousLevel[c] = ev.amplitude;
                        const float scaled = ev.amplitude * vd.continuousScale[c];
                        for (int i = rel; i < chunk; ++i) {
                            sc.ex[c][i * kSynthBatchLanes + l] = scaled;
                        }
                        if (std::fabs(ev.amplitude) > 1e-6f) {
                            vd.idleSilent.store(false, std::memory_order_relaxed);
                            vd.quietBlocks = 0;
                        }
                    }
                }
                vd.exciteTail.store(tail, std::memory_order_release);
            }

            std::memset(sc.out, 0, sizeof(float) * static_cast<size_t>(chunk) * kSynthBatchLanes);
            SynthBatchArgs args;
            args.out = sc.out;
            args.k = sc.k;
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                args.ex[c] = chActive[c] ? sc.ex[c] : sc.zeroEx;
            }
            bfn(&args, sc.words, chunk);

            for (int l = 0; l < nActive; ++l) {
                float* dst = outs[activeIdx[l]] + offset;
                for (int i = 0; i < chunk; ++i) dst[i] = sc.out[i * kSynthBatchLanes + l];
                voices[activeIdx[l]]->d_->layers[0].time += chunk;
            }
            offset += chunk;
        }

        if (measure) {
            const auto ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            // Per-voice amortized cost (total batch ns / nActive).
            shape->recordBlockNs(ns / static_cast<uint64_t>(nActive), n);
        }

        // Unpack updated SoA state words and update per-voice idle detection.
        for (int l = 0; l < nActive; ++l) {
            const int j = activeIdx[l];
            SynthVoiceData& vd = *voices[j]->d_;
            SynthLayerRun& lr = vd.layers[0];
            for (int wi = 0; wi < wCount; ++wi) lr.words[wi] = sc.words[wi * kSynthBatchLanes + l];
            float peak = 0.0f;
            for (int i = 0; i < n; ++i) peak = std::max(peak, std::fabs(outs[j][i]));
            bool contNow = false;
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                if (std::fabs(vd.continuousLevel[c]) > 1e-6f) { contNow = true; break; }
            }
            if (peak < kBatchTailFloor && !contNow) {
                if (++vd.quietBlocks >= 4) vd.idleSilent.store(true, std::memory_order_relaxed);
            } else {
                vd.quietBlocks = 0;
                vd.idleSilent.store(false, std::memory_order_relaxed);
            }
            vd.pos += n;
            handled[j] = true;
        }

        totalBatched += nActive;
        g_batchedVoiceBlocks.fetch_add(static_cast<uint64_t>(nActive), std::memory_order_relaxed);
    }

    return totalBatched;
}

} // namespace broaudio
