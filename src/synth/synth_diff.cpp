// Differentiable SynthGraph forward capture + Brass MIR VJP reverse-mode backward.
//
// Every layer shape (including stateful comb delay ring buffers) compiles a
// dedicated reverse-mode VJP kernel via `brass::build_vjp` directly over the
// exact same `synthdsp::prepNode` / `synthdsp::layerFrame` MIR as `synth_jit.cpp`,
// cached process-wide by `plan.key`.

#include "broaudio/synth/synth_diff.h"

#include "synth_dsp.h"
#include "synth_fp_mode.h"
#include "synth_voice_data.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if BROAUDIO_HAS_JIT
#include <brass/codegen/audio_builder.hpp>
#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/types.hpp>
#endif

namespace broaudio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLn1000 = 6.907755278982137;

inline float wordToFloat(uint32_t w)
{
    float f = 0.0f;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}

struct SynthAdVjpCall {
    const float* k = nullptr;
    const float* fWordsIn = nullptr;
    const int32_t* ki = nullptr;
    const int32_t* iWordsIn = nullptr;
    const float* ex[kSynthExciteChannels] = {};
    float* outScratch = nullptr;
    float* fWordsOutScratch = nullptr;
    float* gradK = nullptr;
    float* gradFWordsIn = nullptr;
    const float* gradOut = nullptr;
    const float* gradFWordsOut = nullptr;
    float* const* bufs = nullptr;
    float* const* gradBufs = nullptr;
};

using SynthAdVjpThunkFn = void (*)(const SynthAdVjpCall* call, int32_t n);

struct CompiledSynthVjp {
    bool ok = false;
    bool kActive = false;
    bool fWordsActive = false;
    std::string error;
    SynthAdVjpThunkFn thunk = nullptr;
    std::shared_ptr<void> keepAlive;
};

#if BROAUDIO_HAS_JIT

using brass::BasicBlock;
using brass::Builder;
using brass::Function;
using brass::Module;
using brass::Type;
using brass::Value;

thread_local Builder* tlAdB = nullptr;
inline Builder& adB() { return *tlAdB; }

struct AdJF { Value* v = nullptr; };
struct AdJI { Value* v = nullptr; };
struct AdJB { Value* v = nullptr; };

inline AdJF adCf(float x) { return {adB().build_fconst_f32(x)}; }
inline AdJF operator+(AdJF a, AdJF b) { return {adB().build_add(a.v, b.v)}; }
inline AdJF operator-(AdJF a, AdJF b) { return {adB().build_sub(a.v, b.v)}; }
inline AdJF operator*(AdJF a, AdJF b) { return {adB().build_mul(a.v, b.v)}; }
inline AdJF operator/(AdJF a, AdJF b) { return {adB().build_sdiv(a.v, b.v)}; }
inline AdJF operator-(AdJF a) { return {adB().build_neg(a.v)}; }
inline AdJF operator+(AdJF a, float b) { return a + adCf(b); }
inline AdJF operator-(AdJF a, float b) { return a - adCf(b); }
inline AdJF operator*(AdJF a, float b) { return a * adCf(b); }
inline AdJF operator/(AdJF a, float b) { return a / adCf(b); }
inline AdJF operator+(float a, AdJF b) { return adCf(a) + b; }
inline AdJF operator-(float a, AdJF b) { return adCf(a) - b; }
inline AdJF operator*(float a, AdJF b) { return adCf(a) * b; }
inline AdJF operator/(float a, AdJF b) { return adCf(a) / b; }
AdJF operator+(AdJF, double) = delete;
AdJF operator-(AdJF, double) = delete;
AdJF operator*(AdJF, double) = delete;
AdJF operator/(AdJF, double) = delete;
AdJF operator+(double, AdJF) = delete;
AdJF operator-(double, AdJF) = delete;
AdJF operator*(double, AdJF) = delete;
AdJF operator/(double, AdJF) = delete;

inline AdJI operator+(AdJI a, AdJI b) { return {adB().build_add(a.v, b.v)}; }
inline AdJI operator-(AdJI a, AdJI b) { return {adB().build_sub(a.v, b.v)}; }
inline AdJI operator*(AdJI a, AdJI b) { return {adB().build_mul(a.v, b.v)}; }
inline AdJI operator&(AdJI a, AdJI b) { return {adB().build_and(a.v, b.v)}; }

struct AdJitOps {
    using F = AdJF;
    using I = AdJI;
    static F c(float v) { return adCf(v); }
    static F floor(F x) { return {adB().build_floor_f32(x.v)}; }
    static F abs(F x) { return {adB().build_fabs_f32(x.v)}; }
    static F min(F a, F b) { return {adB().build_fmin_f32(a.v, b.v)}; }
    static F max(F a, F b) { return {adB().build_fmax_f32(a.v, b.v)}; }
    static AdJB lt(F a, F b) { return {adB().build_slt(a.v, b.v)}; }
    static F sel(AdJB c, F a, F b) { return {adB().build_select(c.v, a.v, b.v)}; }
    static I ic(int32_t v) { return {adB().build_iconst_i32(v)}; }
    static I ashr8(I v) { return {adB().build_ashr(v.v, adB().build_iconst_i32(8))}; }
    static F itof(I v) { return {adB().build_sitofp_f32_i32(v.v)}; }
    static F load(Value* p, I idx) { return {adB().build_load_indexed(Type::f32(), p, idx.v, 4)}; }
    static void store(Value* p, I idx, F v) { adB().build_store_indexed(Type::f32(), p, idx.v, 4, v.v); }
};

struct AdJitCx {
    std::vector<AdJF> kv;
    std::vector<AdJI> kiv;
    std::vector<Value*> bufv;
    Value* exv[kSynthExciteChannels] = {};
    Value* curIdx = nullptr;
    std::vector<AdJF> fw;
    std::vector<AdJI> iw;
    std::vector<AdJF> prev;

    AdJF k(int i) const { return kv[i]; }
    AdJI ki(int i) const { return kiv[i]; }
    AdJF& f(int w) { return fw[w]; }
    AdJI& i(int w) { return iw[w]; }
    AdJF& pre(int j, int q) { return prev[static_cast<size_t>(j) * kSynthMaxPrep + q]; }
    Value* buf(int b) const { return bufv[b]; }
    AdJF ex(int c) const { return {adB().build_load_indexed(Type::f32(), exv[c], curIdx, 4)}; }
};

constexpr int32_t adOff(size_t o) { return static_cast<int32_t>(o); }

std::shared_ptr<const CompiledSynthVjp> compileLayerVjp(const LayerPlan& plan, int maxChunkFrames)
{
    auto res = std::make_shared<CompiledSynthVjp>();

    auto mod = std::make_unique<Module>("synth_layer_ad");
    mod->set_allow_fp_reassociation(false);

    // Primal signature (11 + bufCount params):
    //   0: ptr k          (active)
    //   1: ptr fWordsIn   (active)
    //   2: ptr ki
    //   3: ptr iWordsIn
    //   4..7: ptr ex0..ex3
    //   8: ptr out        (output_ptr)
    //   9: ptr fWordsOut  (output_ptr)
    //  10: i32 n
    //  11..11+bufCount-1: ptr buf_0..buf_{B-1} (active mutable delay rings)
    constexpr size_t kBufParamBase = 11;
    std::vector<Type> pTypes = {
        Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(),
        Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(),
        Type::ptr(), Type::ptr(), Type::i32()
    };
    for (int b = 0; b < plan.bufCount; ++b) pTypes.push_back(Type::ptr());
    Function* fn = mod->create_function("synth_ad_primal", Type::void_type(), pTypes);
    {
        brass::codegen::AudioKernelBuilder kb(*mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        std::vector<Value*> ps;
        ps.reserve(pTypes.size());
        for (Type t : pTypes) ps.push_back(b.add_block_param(entry, t));
        kb.position_at_end(entry);
        tlAdB = &b;

        Value* kp = ps[0];
        Value* fwIn = ps[1];
        Value* kip = ps[2];
        Value* iwIn = ps[3];
        Value* out = ps[8];
        Value* fwOut = ps[9];
        Value* nVal = ps[10];

        AdJitCx cx;
        cx.kv.resize(plan.kCount);
        for (int i = 0; i < plan.kCount; ++i) cx.kv[i] = {b.build_load(Type::f32(), kp, 4 * i)};
        if (plan.kiCount > 0) {
            cx.kiv.resize(plan.kiCount);
            for (int i = 0; i < plan.kiCount; ++i) cx.kiv[i] = {b.build_load(Type::i32(), kip, 4 * i)};
        }
        cx.bufv.resize(plan.bufCount);
        for (int bi = 0; bi < plan.bufCount; ++bi) cx.bufv[bi] = ps[kBufParamBase + static_cast<size_t>(bi)];
        for (int c = 0; c < kSynthExciteChannels; ++c) cx.exv[c] = ps[4 + c];

        cx.fw.resize(plan.words);
        cx.iw.resize(plan.words);
        cx.prev.resize(plan.nodes.size() * kSynthMaxPrep);
        for (size_t j = 0; j < plan.nodes.size(); ++j)
            synthdsp::prepNode<AdJitOps>(plan.nodes[j], static_cast<int>(j), cx);
        const AdJF gain = cx.k(LayerPlan::kGain);

        std::vector<Value*> init;
        init.reserve(plan.words);
        for (int w = 0; w < plan.words; ++w) {
            if (plan.wordIsInt[w]) init.push_back(b.build_load(Type::i32(), iwIn, 4 * w));
            else init.push_back(b.build_load(Type::f32(), fwIn, 4 * w));
        }

        auto body = [&](Value* idx, const std::vector<Value*>& in) -> std::vector<Value*> {
            cx.curIdx = idx;
            for (int w = 0; w < plan.words; ++w) {
                if (plan.wordIsInt[w]) cx.iw[w] = {in[w]};
                else cx.fw[w] = {in[w]};
            }
            AdJF y = synthdsp::layerFrame<AdJitOps>(plan, cx);
            AdJF s = y * gain;
            b.build_store_indexed(Type::f32(), out, idx, 4, s.v);
            std::vector<Value*> acc(plan.words);
            for (int w = 0; w < plan.words; ++w) acc[w] = plan.wordIsInt[w] ? cx.iw[w].v : cx.fw[w].v;
            return acc;
        };

        std::vector<Value*> fin = kb.for_range_reduce_n(b.build_iconst_i32(0), nVal, b.build_iconst_i32(1), init, body);
        for (int w = 0; w < plan.words; ++w) {
            if (!plan.wordIsInt[w]) b.build_store(Type::f32(), fwOut, 4 * w, fin[w]);
        }
        b.build_ret_void();
        tlAdB = nullptr;
    }
    fn->rebuild_cfg_predecessors();

    brass::AdConfig cfg;
    cfg.active_params = {0};
    if (plan.words > 0) cfg.active_params.push_back(1);
    for (int bi = 0; bi < plan.bufCount; ++bi) {
        cfg.active_params.push_back(kBufParamBase + static_cast<size_t>(bi));
    }
    cfg.output_ptr_params = {8};
    if (plan.words > 0) cfg.output_ptr_params.push_back(9);
    // A `for (i = 0; i < n; ++i)` loop enters its header `n + 1` times (n body
    // iterations plus 1 exit iteration carrying final state to `fWordsOut`).
    cfg.max_loop_tape_iters = static_cast<uint32_t>(std::max(maxChunkFrames, 64) + 4);
    // Disable checkpoint replay when mutable ring buffers are present so each
    // chunk runs forward once on its exact entry snapshot and tapes all reads.
    cfg.checkpoint_slots = plan.bufCount > 0 ? 0 : 16;
    cfg.checkpoint_segment_len = 16;
    cfg.nan_safe_guards = true;
    cfg.prune_dead_primal = true;
    cfg.verify_output = true;

    brass::AdResult vjpRes = brass::build_vjp(*mod, *fn, cfg);
    if (!vjpRes.ok || !vjpRes.diff_fn) {
        res->error = "brass::build_vjp failed: " + vjpRes.diagnostic;
        return res;
    }

    // Determine exact shadow param indices appended by build_vjp.
    std::vector<size_t> shadowIndices = vjpRes.activity.resolved_active_params;
    for (size_t oi : cfg.output_ptr_params) {
        if (std::find(shadowIndices.begin(), shadowIndices.end(), oi) == shadowIndices.end())
            shadowIndices.push_back(oi);
    }
    for (size_t idx : vjpRes.activity.resolved_active_params) {
        if (idx == 0) res->kActive = true;
        if (idx == 1) res->fWordsActive = true;
    }

    // Build 2-arg C-ABI thunk: void synth_ad_vjp_thunk(const SynthAdVjpCall* c, int32_t n)
    Function* thunkFn = mod->create_function("synth_ad_vjp_thunk", Type::void_type(), {Type::ptr(), Type::i32()});
    {
        Builder tb(*thunkFn);
        BasicBlock* e = tb.append_block("entry");
        Value* cPtr = tb.add_block_param(e, Type::ptr());
        Value* nArg = tb.add_block_param(e, Type::i32());
        tb.position_at_end(e);

        auto ldPtr = [&](size_t offset) -> Value* { return tb.build_load(Type::ptr(), cPtr, adOff(offset)); };
        Value* bufsArr = plan.bufCount > 0 ? ldPtr(offsetof(SynthAdVjpCall, bufs)) : nullptr;
        Value* gradBufsArr = plan.bufCount > 0 ? ldPtr(offsetof(SynthAdVjpCall, gradBufs)) : nullptr;
        std::vector<Value*> cargs;
        cargs.reserve(kBufParamBase + static_cast<size_t>(plan.bufCount) + shadowIndices.size());
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, k)));
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, fWordsIn)));
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, ki)));
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, iWordsIn)));
        for (int c = 0; c < kSynthExciteChannels; ++c)
            cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, ex) + c * sizeof(const float*)));
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, outScratch)));
        cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, fWordsOutScratch)));
        cargs.push_back(nArg);
        for (int bi = 0; bi < plan.bufCount; ++bi) {
            cargs.push_back(tb.build_load(Type::ptr(), bufsArr, static_cast<int32_t>(bi * sizeof(float*))));
        }

        for (size_t idx : shadowIndices) {
            if (idx == 0) cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, gradK)));
            else if (idx == 1) cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, gradFWordsIn)));
            else if (idx == 8) cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, gradOut)));
            else if (idx == 9) cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, gradFWordsOut)));
            else if (idx >= kBufParamBase && idx < kBufParamBase + static_cast<size_t>(plan.bufCount)) {
                const size_t bi = idx - kBufParamBase;
                cargs.push_back(tb.build_load(Type::ptr(), gradBufsArr, static_cast<int32_t>(bi * sizeof(float*))));
            } else {
                cargs.push_back(ldPtr(offsetof(SynthAdVjpCall, gradK)));
            }
        }
        tb.build_call(vjpRes.diff_fn->name(), Type::void_type(), cargs);
        tb.build_ret_void();
    }
    thunkFn->rebuild_cfg_predecessors();

    brass::codegen::KernelOptions kopts = brass::codegen::KernelOptions::audio_realtime();
    kopts.enable_fma = false;
    kopts.enable_fp_reassociation = false;
    kopts.enable_unroll = false;
    auto jit = std::make_shared<brass::codegen::KernelJit>(kopts);
    auto compiled = jit->compile(*mod, "synth_ad_vjp_thunk");
    if (!compiled.is_valid()) {
        res->error = "KernelJit compile failed for synth_ad_vjp_thunk";
        return res;
    }

    struct Keep {
        std::shared_ptr<brass::codegen::KernelJit> jit;
        brass::codegen::KernelFunction fn;
    };
    auto keep = std::make_shared<Keep>(Keep{std::move(jit), std::move(compiled)});
    res->thunk = reinterpret_cast<SynthAdVjpThunkFn>(keep->fn.entry_point());
    res->keepAlive = std::move(keep);
    res->ok = true;
    return res;
}

#else

std::shared_ptr<const CompiledSynthVjp> compileLayerVjp(const LayerPlan&, int)
{
    auto res = std::make_shared<CompiledSynthVjp>();
    res->error = "broaudio built without brass JIT";
    return res;
}

#endif

struct VjpRegistry {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const CompiledSynthVjp>> cache;
};

VjpRegistry& vjpRegistry()
{
    static VjpRegistry* r = new VjpRegistry();
    return *r;
}

std::shared_ptr<const CompiledSynthVjp> getOrCompileLayerVjp(const LayerPlan& plan, int maxChunkFrames)
{
    const std::string key = plan.key + "|mc=" + std::to_string(maxChunkFrames);
    auto& reg = vjpRegistry();
    {
        std::lock_guard<std::mutex> lk(reg.mutex);
        auto it = reg.cache.find(key);
        if (it != reg.cache.end()) return it->second;
    }
    auto compiled = compileLayerVjp(plan, maxChunkFrames);
    {
        std::lock_guard<std::mutex> lk(reg.mutex);
        auto [it, inserted] = reg.cache.emplace(key, compiled);
        return it->second;
    }
}

struct EnvChunkMeta {
    int envIdx = -1;
    int word = 0;
    int kBase = 0;
    int seg = -1;          // active segment index during this chunk (-1 if holding/done)
    int64_t segFrames = 0; // total duration of active segment in frames
    float y0 = 0.0f;       // envelope value at segment entry
    float target = 0.0f;   // target level at segment end
    SegCurve curve = SegCurve::Linear;
    bool snappedAtStart = false;
    int snappedPrevSeg = -1;
    bool enteredAtStart = false;
};

struct LayerChunkRecord {
    int startSample = 0;
    int len = 0;
    std::vector<float> k;
    std::vector<float> fWordsIn;
    std::vector<int32_t> iWordsIn;
    std::vector<std::vector<float>> bufsIn;
    std::vector<EnvChunkMeta> envMeta;
};

struct LayerTapeRecord {
    int layerIdx = 0;
    std::vector<int32_t> ki;
    std::vector<size_t> bufSizes;
    std::shared_ptr<const CompiledSynthVjp> vjp;
    std::vector<LayerChunkRecord> chunks;
};

// Static zero excite buffer for chunks with no excitations.
alignas(64) const float kDiffZeroExcite[1024] = {};

} // namespace

struct SynthDiffTape {
    std::shared_ptr<const SynthGraph> graph;
    SynthDiffOptions options;
    int sampleRate = 48000;
    int numSamples = 0;
    std::vector<float> resolvedValues;
    std::vector<uint8_t> clampedMask;
    std::vector<float> exBufs[kSynthExciteChannels];
    bool hasExciteData = false;
    std::vector<LayerTapeRecord> layers;
    bool allMirVjp = true;
};

std::shared_ptr<SynthDiffTape> renderSynthForwardForDiff(
    const std::shared_ptr<const SynthGraph>& graph,
    const SynthDiffOptions& options,
    std::vector<float>& outAudio,
    bool* outUsedMirVjp,
    std::string* outErr)
{
    if (!graph) {
        if (outErr) *outErr = "renderSynthForwardForDiff: null graph";
        return nullptr;
    }
    const int sr = options.sampleRate > 0 ? options.sampleRate : 48000;
    const int N = std::max(0, options.numSamples);
    const int maxChunk = std::clamp(options.chunkFrames > 0 ? options.chunkFrames : 256, 32, 1024);

    auto tape = std::make_shared<SynthDiffTape>();
    tape->graph = graph;
    tape->options = options;
    tape->sampleRate = sr;
    tape->numSamples = N;

    SynthVoiceData vd;
    vd.init(graph->data(), sr, options.trigger, 0);
    tape->resolvedValues = vd.values;

    const auto& params = graph->params();
    tape->clampedMask.assign(params.size(), 0);
    for (const auto& [pi, rawVal] : options.trigger.overrides) {
        if (pi >= 0 && static_cast<size_t>(pi) < params.size()) {
            if (rawVal < params[pi].lo || rawVal > params[pi].hi) tape->clampedMask[pi] = 1;
        }
    }

    // Build excitation channels if any offline excitations were supplied.
    if (!options.excitations.empty() && N > 0) {
        tape->hasExciteData = true;
        for (int c = 0; c < kSynthExciteChannels; ++c) tape->exBufs[c].assign(N, 0.0f);
        for (const auto& ev : options.excitations) {
            if (ev.channel >= kSynthExciteChannels) continue;
            const int idx = static_cast<int>(std::llround(ev.time * static_cast<double>(sr)));
            if (idx < 0 || idx >= N) continue;
            if (ev.mode == SynthExciteMode::Impulse) {
                tape->exBufs[ev.channel][idx] += ev.amplitude;
            } else if (ev.mode == SynthExciteMode::Continuous) {
                const float scale = vd.continuousScale[ev.channel];
                for (int s = idx; s < N; ++s) tape->exBufs[ev.channel][s] = ev.amplitude * scale;
            }
        }
    }

    outAudio.assign(N, 0.0f);
    tape->layers.resize(vd.layers.size());
    tape->allMirVjp = true;

    FpModeGuard fpMode;
    for (size_t li = 0; li < vd.layers.size(); ++li) {
        SynthLayerRun& lr = vd.layers[li];
        const LayerPlan& plan = lr.shape->plan;
        LayerTapeRecord& lrec = tape->layers[li];
        lrec.layerIdx = static_cast<int>(li);
        lrec.ki = lr.ki;
        lrec.bufSizes.resize(plan.bufCount);
        for (int bi = 0; bi < plan.bufCount; ++bi) lrec.bufSizes[bi] = lr.bufMem[bi].size();
        lrec.vjp = options.finiteDifference ? nullptr : getOrCompileLayerVjp(plan, maxChunk);
        if (!lrec.vjp || !lrec.vjp->ok) tape->allMirVjp = false;

        // Track envelope entry state per segment for exact glue differentiation.
        std::vector<float> envSegY0(lr.envs.size(), 0.0f);
        std::vector<int64_t> envSegLen(lr.envs.size(), 0);
        std::vector<int> envLastSeg(lr.envs.size(), -2);

        int p = 0;
        if (!lr.started) {
            if (lr.offset >= N) continue;
            p = static_cast<int>(std::max<int64_t>(0, lr.offset));
            lr.started = true;
        }

        SynthKernelArgs a;
        a.k = lr.k.data();
        a.ki = lr.ki.data();
        a.bufs = lr.bufs.data();

        while (p < N) {
            const int64_t lt = lr.time;
            int64_t sub = std::min<int64_t>(N - p, maxChunk);

            std::vector<EnvChunkMeta> envMeta;
            envMeta.reserve(lr.envs.size());

            for (size_t ei = 0; ei < lr.envs.size(); ++ei) {
                SynthEnvRun& e = lr.envs[ei];
                const int prevSeg = e.seg;
                const bool wasDone = e.done;
                const bool wasHolding = e.holding;
                const bool snapNow = (!wasDone && !wasHolding && e.remaining == 0);
                vd.advance(lr, e, lt);
                if (!e.done && !e.holding) sub = std::min(sub, e.remaining);
                if (!e.released && e.gateAt >= 0) sub = std::min(sub, e.gateAt - lt);

                EnvChunkMeta em;
                em.envIdx = static_cast<int>(ei);
                em.word = e.word;
                em.kBase = e.kBase;
                em.snappedAtStart = snapNow;
                em.snappedPrevSeg = snapNow ? prevSeg : -1;

                if (!e.done && !e.holding && e.seg >= 0 && e.seg < static_cast<int>(e.def->segs.size())) {
                    if (e.seg != envLastSeg[ei] || snapNow) {
                        envSegY0[ei] = wordToFloat(lr.words[e.word]);
                        envSegLen[ei] = e.remaining;
                        envLastSeg[ei] = e.seg;
                        em.enteredAtStart = true;
                    }
                    em.seg = e.seg;
                    em.segFrames = envSegLen[ei];
                    em.y0 = envSegY0[ei];
                    em.target = vd.level(e.def->segs[e.seg].level);
                    SegCurve curve = e.def->segs[e.seg].curve;
                    if (curve == SegCurve::Exp &&
                        !(em.y0 != 0.0f && em.target != 0.0f && (em.y0 > 0.0f) == (em.target > 0.0f)))
                        curve = SegCurve::Linear;
                    em.curve = curve;
                } else {
                    envLastSeg[ei] = -1;
                }
                envMeta.push_back(em);
            }
            for (SynthTableRun& t : lr.tables) sub = std::min(sub, vd.playTable(lr, t, lt));

            const int m = static_cast<int>(sub);
            if (m <= 0) break;

            LayerChunkRecord rec;
            rec.startSample = p;
            rec.len = m;
            rec.k = lr.k;
            rec.fWordsIn.assign(plan.words, 0.0f);
            rec.iWordsIn.assign(plan.words, 0);
            for (int w = 0; w < plan.words; ++w) {
                if (plan.wordIsInt[w]) rec.iWordsIn[w] = static_cast<int32_t>(lr.words[w]);
                else rec.fWordsIn[w] = wordToFloat(lr.words[w]);
            }
            if (plan.bufCount > 0) rec.bufsIn = lr.bufMem;
            rec.envMeta = std::move(envMeta);
            lrec.chunks.push_back(std::move(rec));

            a.out = outAudio.data() + p;
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                a.ex[c] = tape->hasExciteData ? (tape->exBufs[c].data() + p) : kDiffZeroExcite;
            }
            SynthKernelFn fn = lr.shape->kernel();
            if (!fn && compileSynthKernelSync(*lr.shape)) fn = lr.shape->kernel();
            if (fn) fn(&a, lr.words.data(), m);
            else runLayerInterpreted(plan, a, lr.words.data(), m);

            for (SynthEnvRun& e : lr.envs)
                if (!e.done && !e.holding) e.remaining -= m;
            lr.time += m;
            p += m;
        }
    }

    if (outUsedMirVjp) *outUsedMirVjp = tape->allMirVjp;
    return tape;
}

bool backwardSynthDiff(
    const SynthDiffTape& tape,
    const float* dAudio,
    size_t dAudioCount,
    std::vector<float>& outParamGrads,
    std::string* outErr)
{
    if (!tape.graph || !dAudio) {
        if (outErr) *outErr = "backwardSynthDiff: null tape or dAudio";
        return false;
    }
    const SynthGraphData& gd = tape.graph->data();
    const size_t P = gd.params.size();
    outParamGrads.assign(P, 0.0f);
    if (tape.numSamples <= 0 || dAudioCount == 0) return true;

    std::vector<float> dAudioPad(tape.numSamples, 0.0f);
    const size_t copyN = std::min(static_cast<size_t>(tape.numSamples), dAudioCount);
    std::memcpy(dAudioPad.data(), dAudio, copyN * sizeof(float));

    const double fs = static_cast<double>(tape.sampleRate);
    std::vector<double> dParam(P, 0.0);

    // Parameters of layers the MIR VJP could not compile (ring-buffer comb delays): their
    // gradient is a central difference of the whole render, taken once after the loop. It holds
    // every layer's part, so it replaces what the VJP layers add for the same parameter.
    std::vector<int> fdParams;
    auto addFd = [&](int p) {
        if (p >= 0 && std::find(fdParams.begin(), fdParams.end(), p) == fdParams.end()) fdParams.push_back(p);
    };

    for (size_t li = 0; li < tape.layers.size(); ++li) {
        const LayerData& L = gd.layers[li];
        const LayerPlan& plan = L.shape->plan;
        const LayerTapeRecord& lrec = tape.layers[li];

        if (!lrec.vjp || !lrec.vjp->ok) {
            addFd(L.gain);
            for (const auto& [ki, p] : L.feeds) addFd(p);
            for (const auto& r : L.res) {
                addFd(r.freq);
                for (const auto& md : r.modes) { addFd(md.ratio); addFd(md.decay); addFd(md.gain); }
            }
            for (const auto& c : L.combs) { addFd(c.freq); addFd(c.feedback); addFd(c.damp); }
            for (const auto& e : L.envs) {
                addFd(e.start);
                for (const auto& sd : e.segs) { addFd(sd.level); addFd(sd.time); }
            }
            for (const auto& ex : L.excites) { addFd(ex.attack); addFd(ex.decay); }
            continue;
        }

        std::vector<float> dKTotal(plan.kCount, 0.0f);
        std::vector<float> dFWords(std::max(plan.words, 1), 0.0f);
        std::vector<float> dFWordsIn(std::max(plan.words, 1), 0.0f);
        std::vector<float> dKChunk(plan.kCount, 0.0f);
        std::vector<float> outScratch(std::max(tape.options.chunkFrames, 256), 0.0f);
        std::vector<float> fwOutScratch(std::max(plan.words, 1), 0.0f);
        std::vector<float> dummyZero(1, 0.0f);
        std::vector<std::vector<float>> bufWork(plan.bufCount);
        std::vector<std::vector<float>> gradBufs(plan.bufCount);
        std::vector<float*> bufWorkPtrs(plan.bufCount, nullptr);
        std::vector<float*> gradBufPtrs(plan.bufCount, nullptr);
        for (int bi = 0; bi < plan.bufCount; ++bi) {
            bufWork[bi].assign(lrec.bufSizes[bi], 0.0f);
            gradBufs[bi].assign(lrec.bufSizes[bi], 0.0f);
            bufWorkPtrs[bi] = bufWork[bi].data();
            gradBufPtrs[bi] = gradBufs[bi].data();
        }

        // Accumulated envelope segment (m, c) adjoints across chunks within the same segment.
        std::vector<double> envDmAcc(L.envs.size(), 0.0);
        std::vector<double> envDcAcc(L.envs.size(), 0.0);

        for (int ci = static_cast<int>(lrec.chunks.size()) - 1; ci >= 0; --ci) {
            const LayerChunkRecord& rec = lrec.chunks[ci];
            if (static_cast<int>(outScratch.size()) < rec.len) outScratch.resize(rec.len);
            std::fill(dKChunk.begin(), dKChunk.end(), 0.0f);
            std::fill(dFWordsIn.begin(), dFWordsIn.end(), 0.0f);
            for (int bi = 0; bi < plan.bufCount; ++bi) {
                std::memcpy(bufWork[bi].data(), rec.bufsIn[bi].data(),
                            bufWork[bi].size() * sizeof(float));
            }

            SynthAdVjpCall call;
            call.k = rec.k.data();
            call.fWordsIn = rec.fWordsIn.empty() ? dummyZero.data() : rec.fWordsIn.data();
            call.ki = lrec.ki.empty() ? nullptr : lrec.ki.data();
            call.iWordsIn = rec.iWordsIn.empty() ? nullptr : rec.iWordsIn.data();
            for (int c = 0; c < kSynthExciteChannels; ++c) {
                call.ex[c] = tape.hasExciteData ? (tape.exBufs[c].data() + rec.startSample) : kDiffZeroExcite;
            }
            call.outScratch = outScratch.data();
            call.fWordsOutScratch = fwOutScratch.data();
            call.gradK = dKChunk.data();
            call.gradFWordsIn = dFWordsIn.data();
            call.gradOut = dAudioPad.data() + rec.startSample;
            call.gradFWordsOut = dFWords.data();
            call.bufs = plan.bufCount > 0 ? bufWorkPtrs.data() : nullptr;
            call.gradBufs = plan.bufCount > 0 ? gradBufPtrs.data() : nullptr;

            lrec.vjp->thunk(&call, rec.len);

            // Accumulate envelope segment (m, c) adjoints, and separate static k adjoints.
            for (const EnvChunkMeta& em : rec.envMeta) {
                if (em.seg >= 0) {
                    envDmAcc[em.envIdx] += dKChunk[em.kBase];
                    envDcAcc[em.envIdx] += dKChunk[em.kBase + 1];
                }
                dKChunk[em.kBase] = 0.0f;
                dKChunk[em.kBase + 1] = 0.0f;
            }
            for (int j = 0; j < plan.kCount; ++j) dKTotal[j] += dKChunk[j];

            // Propagate envelope segment-entry derivatives and boundary snaps.
            for (const EnvChunkMeta& em : rec.envMeta) {
                const EnvDef& def = L.envs[em.envIdx];
                if (em.enteredAtStart && em.seg >= 0 && em.segFrames > 0) {
                    const SegDef& sd = def.segs[em.seg];
                    const double dm = envDmAcc[em.envIdx];
                    const double dc = envDcAcc[em.envIdx];
                    const double nf = static_cast<double>(em.segFrames);
                    const double y0 = static_cast<double>(em.y0);
                    const double target = static_cast<double>(em.target);
                    switch (em.curve) {
                    case SegCurve::Linear:
                        // c = (target - y0) / n
                        if (sd.level >= 0) dParam[sd.level] += dc / nf;
                        dFWordsIn[em.word] += static_cast<float>(-dc / nf);
                        if (sd.time >= 0) dParam[sd.time] += dc * (-(target - y0) / (nf * nf)) * fs;
                        break;
                    case SegCurve::Exp: {
                        // m = (target / y0)^(1/n)
                        const double ratio = target / y0;
                        const double m = std::pow(ratio, 1.0 / nf);
                        if (sd.level >= 0 && std::abs(target) > 1e-12)
                            dParam[sd.level] += dm * (m / (nf * target));
                        if (std::abs(y0) > 1e-12)
                            dFWordsIn[em.word] += static_cast<float>(dm * (-m / (nf * y0)));
                        if (sd.time >= 0)
                            dParam[sd.time] += dm * (m * (-std::log(std::max(ratio, 1e-12)) / (nf * nf))) * fs;
                        break;
                    }
                    case SegCurve::Decay: {
                        // m = exp(-kLn1000 / n), c = target * (1 - m)
                        const double m = std::exp(-kLn1000 / nf);
                        if (sd.level >= 0) dParam[sd.level] += dc * (1.0 - m);
                        if (sd.time >= 0) {
                            const double dmdn = m * (kLn1000 / (nf * nf));
                            dParam[sd.time] += (dm * dmdn + dc * (-target * dmdn)) * fs;
                        }
                        break;
                    }
                    }
                    envDmAcc[em.envIdx] = 0.0;
                    envDcAcc[em.envIdx] = 0.0;
                }

                if (em.snappedAtStart && em.snappedPrevSeg >= 0 &&
                    em.snappedPrevSeg < static_cast<int>(def.segs.size())) {
                    const SegDef& prevSd = def.segs[em.snappedPrevSeg];
                    if (prevSd.level >= 0) dParam[prevSd.level] += dFWordsIn[em.word];
                    dFWordsIn[em.word] = 0.0f;
                }
            }

            dFWords = dFWordsIn;
        }

        // Initial envelope start values at t = 0
        for (const EnvDef& def : L.envs) {
            const int word = plan.nodes[def.node].sBase;
            if (def.start >= 0 && word >= 0 && word < static_cast<int>(dFWords.size())) {
                dParam[def.start] += dFWords[word];
            }
        }

        // Static control-rate glue chain rule: dKTotal -> dParam
        if (L.gain >= 0) dParam[L.gain] += dKTotal[LayerPlan::kGain];
        for (const auto& [kIdx, p] : L.feeds) {
            if (p >= 0) dParam[p] += dKTotal[kIdx];
        }

        for (const ResDef& r : L.res) {
            const NodePlan& nd = plan.nodes[r.node];
            const double baseFreq = static_cast<double>(tape.resolvedValues[r.freq]);
            for (size_t m = 0; m < r.modes.size(); ++m) {
                const ModeDef& md = r.modes[m];
                const double ratio = static_cast<double>(tape.resolvedValues[md.ratio]);
                const double f = baseFreq * ratio;
                if (!(f > 0.0 && f < 0.49 * fs)) continue;
                const int c = nd.kBase + 3 * static_cast<int>(m);
                const double db = dKTotal[c];
                const double da1 = dKTotal[c + 1];
                const double da2 = dKTotal[c + 2];

                const double w = 2.0 * kPi * f / fs;
                const double decayRaw = static_cast<double>(tape.resolvedValues[md.decay]);
                const double decaySec = std::max(1e-4, decayRaw);
                const double rr = std::exp(-kLn1000 / (decaySec * fs));
                const double gain = static_cast<double>(tape.resolvedValues[md.gain]);
                const double sinW = std::sin(w);
                const double cosW = std::cos(w);

                // b = gain * sin(w), a1 = 2 * rr * cos(w), a2 = -rr^2
                if (md.gain >= 0) dParam[md.gain] += db * sinW;
                const double dw = db * gain * cosW + da1 * (-2.0 * rr * sinW);
                const double df = dw * (2.0 * kPi / fs);
                if (r.freq >= 0) dParam[r.freq] += df * ratio;
                if (md.ratio >= 0) dParam[md.ratio] += df * baseFreq;
                if (md.decay >= 0 && decayRaw > 1e-4) {
                    const double drr = da1 * (2.0 * cosW) + da2 * (-2.0 * rr);
                    const double drr_dDecay = rr * (kLn1000 / (decaySec * decaySec * fs));
                    dParam[md.decay] += drr * drr_dDecay;
                }
            }
        }

        for (const CombDef& c : L.combs) {
            const NodePlan& nd = plan.nodes[c.node];
            const double combFreq = static_cast<double>(tape.resolvedValues[c.freq]);
            const double D = fs / std::max(1.0, combFreq);
            if (c.freq >= 0 && combFreq > 1.0 && D > 2.0 && D < 262144.0) {
                dParam[c.freq] += static_cast<double>(dKTotal[nd.kBase]) * (-fs / (combFreq * combFreq));
            }
            if (c.feedback >= 0) dParam[c.feedback] += static_cast<double>(dKTotal[nd.kBase + 1]);
            if (c.damp >= 0) dParam[c.damp] -= static_cast<double>(dKTotal[nd.kBase + 2]);
        }

        for (const ExciteDef& ex : L.excites) {
            const NodePlan& nd = plan.nodes[ex.node];
            const double decSec = static_cast<double>(tape.resolvedValues[ex.decay]);
            const double attSec = static_cast<double>(tape.resolvedValues[ex.attack]);
            if (ex.decay >= 0 && decSec > 1e-6) {
                const double decayMul = std::exp(-kLn1000 / (decSec * fs));
                dParam[ex.decay] += dKTotal[nd.kBase] * decayMul * (kLn1000 / (decSec * decSec * fs));
            }
            if (ex.attack >= 0 && attSec > 1e-6) {
                const double eAtt = std::exp(-kLn1000 / (attSec * fs));
                dParam[ex.attack] += dKTotal[nd.kBase + 1] * (-eAtt * (kLn1000 / (attSec * attSec * fs)));
            }
        }
    }

    if (!fdParams.empty()) {
        auto dotRender = [&](int pIdx, float pVal) -> double {
            SynthDiffOptions opt2 = tape.options;
            opt2.trigger.overrides.clear();
            for (size_t k = 0; k < P; ++k) {
                float v = (static_cast<int>(k) == pIdx) ? pVal : tape.resolvedValues[k];
                opt2.trigger.overrides.emplace_back(static_cast<int>(k), v);
            }
            opt2.trigger.jitter = false;
            std::vector<float> aOut;
            renderSynthForwardForDiff(tape.graph, opt2, aOut);
            double dot = 0.0;
            const size_t n = std::min(aOut.size(), static_cast<size_t>(tape.numSamples));
            for (size_t s = 0; s < n; ++s) dot += static_cast<double>(aOut[s]) * dAudioPad[s];
            return dot;
        };
        for (int pi : fdParams) {
            if (tape.clampedMask[pi]) continue;
            const float v0 = tape.resolvedValues[pi];
            const float eps = std::max(1e-4f, std::abs(v0) * 1e-3f);
            const float vp = std::min(gd.params[pi].hi, v0 + eps);
            const float vm = std::max(gd.params[pi].lo, v0 - eps);
            dParam[pi] = vp - vm > 1e-7f
                ? (dotRender(pi, vp) - dotRender(pi, vm)) / static_cast<double>(vp - vm)
                : 0.0;
        }
    }

    for (size_t i = 0; i < P; ++i) {
        outParamGrads[i] = tape.clampedMask[i] ? 0.0f : static_cast<float>(dParam[i]);
    }
    return true;
}

SynthDiffResult renderSynthDiff(
    const std::shared_ptr<const SynthGraph>& graph,
    const SynthDiffOptions& options,
    const float* dAudio,
    size_t dAudioCount)
{
    SynthDiffResult r;
    auto tape = renderSynthForwardForDiff(graph, options, r.audio, &r.usedMirVjp, &r.error);
    if (!tape) return r;
    if (dAudio && dAudioCount > 0) {
        if (!backwardSynthDiff(*tape, dAudio, dAudioCount, r.paramGrads, &r.error)) return r;
    }
    r.ok = true;
    return r;
}

} // namespace broaudio
