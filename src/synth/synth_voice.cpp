// Synthesis voices: a graph's parameters resolved for one trigger (overrides,
// then seeded jitter), the per-voice constants and memory of each layer, and
// the glue that runs the layers block by block.
//
// The glue splits a block into sub-blocks at every event (an envelope segment
// ending, a gate, a layer starting) so that inside a sub-block every
// envelope is a fixed recurrence y = y * m + c the kernel runs without
// branches. Events fall on voice-time samples, never on block boundaries, and
// all state crosses sub-blocks in memory, exactly, so the samples a voice
// produces do not depend on how its renders are sized: an offline render and
// the engine's voice agree bit for bit.

#include "synth_fp_mode.h"
#include "synth_voice_data.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>

namespace broaudio {

namespace {

constexpr int64_t kInf = INT64_MAX / 4;
constexpr int kTailWindow = 256;
constexpr float kTailFloor = 1e-5f;   // -100 dBFS

inline uint32_t mix32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Uniform in [-1, 1), a pure function of (seed, i).
inline float unitNoise(uint32_t seed, uint32_t i)
{
    const uint32_t h = mix32(mix32(seed * 0x9E3779B9u + 0x632BE5ABu) ^ (i * 0x85EBCA6Bu + 0x27D4EB2Fu));
    return static_cast<float>(static_cast<int32_t>(h) >> 8) * 1.1920928955078125e-07f;
}

inline float wordF(const uint32_t* w, int i)
{
    float f;
    std::memcpy(&f, &w[i], sizeof f);
    return f;
}

inline void setWordF(uint32_t* w, int i, float f) { std::memcpy(&w[i], &f, sizeof f); }

// Static zero buffer used for unused Excite channels so kernels never branch on null.
alignas(64) const float kZeroExcite[SynthVoiceData::kExciteChunk] = {};

void computeLayerConstants(const LayerData& L, const std::vector<float>& vals, int sampleRate,
                           std::vector<float>& outK)
{
    const LayerPlan& plan = L.shape->plan;
    const double fs = static_cast<double>(sampleRate > 0 ? sampleRate : 48000);
    outK.assign(plan.kCount, 0.0f);
    outK[LayerPlan::kInvFs] = static_cast<float>(1.0 / fs);
    outK[LayerPlan::kGain] = L.gain >= 0 ? vals[L.gain] : 1.0f;
    for (const auto& [kIdx, param] : L.feeds) outK[kIdx] = vals[param];

    for (const ResDef& r : L.res) {
        const NodePlan& nd = plan.nodes[r.node];
        for (size_t m = 0; m < r.modes.size(); ++m) {
            const ModeDef& md = r.modes[m];
            const double f = static_cast<double>(vals[r.freq]) * vals[md.ratio];
            double b = 0, a1 = 0, a2 = 0;
            if (f > 0.0 && f < 0.49 * fs) {
                const double w = 2.0 * 3.14159265358979323846 * f / fs;
                const double decaySec = std::max(1e-4, static_cast<double>(vals[md.decay]));
                const double rr = std::exp(-6.907755278982137 / (decaySec * fs));
                b = vals[md.gain] * std::sin(w);
                a1 = 2.0 * rr * std::cos(w);
                a2 = -rr * rr;
            }
            const int c = nd.kBase + 3 * static_cast<int>(m);
            outK[c] = static_cast<float>(b);
            outK[c + 1] = static_cast<float>(a1);
            outK[c + 2] = static_cast<float>(a2);
        }
    }
    for (const CombDef& c : L.combs) {
        const NodePlan& nd = plan.nodes[c.node];
        const double combFreq = std::max(1.0, static_cast<double>(vals[c.freq]));
        const double D = std::clamp(fs / combFreq, 2.0, 262144.0);
        const int di = static_cast<int>(std::floor(D));
        outK[nd.kBase] = static_cast<float>(D - di);
        outK[nd.kBase + 1] = vals[c.feedback];
        outK[nd.kBase + 2] = 1.0f - vals[c.damp];
    }
    for (const ImpDef& d : L.impulses) {
        const NodePlan& nd = plan.nodes[d.node];
        const double len = std::max(1.0, static_cast<double>(vals[d.length]) * fs);
        outK[nd.kBase + 2] = static_cast<float>(1.0 / len);
        outK[nd.kBase + 3] = static_cast<float>(std::exp(-6.907755278982137 / len));
    }
    computeTableConstants(L, fs, outK);
    for (const ExciteDef& ex : L.excites) {
        const NodePlan& nd = plan.nodes[ex.node];
        const double decSec = static_cast<double>(vals[ex.decay]);
        const double attSec = static_cast<double>(vals[ex.attack]);
        const double decayMul = decSec > 1e-6 ? std::exp(-6.907755278982137 / (decSec * fs)) : 0.0;
        const double attackCoeff = attSec > 1e-6 ? (1.0 - std::exp(-6.907755278982137 / (attSec * fs))) : 1.0;
        outK[nd.kBase] = static_cast<float>(decayMul);
        outK[nd.kBase + 1] = static_cast<float>(attackCoeff);
    }
}

void updateContinuousScaleFromLayer(const LayerData& L, const std::vector<float>& k,
                                    float outScale[kSynthExciteChannels])
{
    const LayerPlan& plan = L.shape->plan;
    for (const ExciteDef& ex : L.excites) {
        if (ex.channel >= 0 && ex.channel < kSynthExciteChannels) {
            const float decayMul = k[plan.nodes[ex.node].kBase];
            outScale[ex.channel] = std::clamp(1.0f - decayMul, 1e-5f, 1.0f);
        }
    }
}

} // namespace

int64_t SynthVoiceData::frames(int param) const
{
    return static_cast<int64_t>(std::llround(static_cast<double>(std::max(0.0f, values[param])) * fs));
}

void SynthVoiceData::finish(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt)
{
    e.done = true;
    e.holding = false;
    e.remaining = kInf;
    e.seg = static_cast<int>(e.def->segs.size());
    lr.k[e.kBase] = 1.0f;
    lr.k[e.kBase + 1] = 0.0f;
    if (e.def->amp) {
        ampDoneAt = std::max(ampDoneAt, lr.offset + lt);
        if (--ampPending == 0) ampDone = true;
    }
}

// Start segment `s` from the envelope's current value, skipping empty
// segments (their level is reached at once).
void SynthVoiceData::enter(SynthLayerRun& lr, SynthEnvRun& e, int s, int64_t lt)
{
    const EnvDef& d = *e.def;
    uint32_t* w = lr.words.data();
    for (;;) {
        if (d.hold >= 0 && s == d.hold + 1 && !e.released) {
            // The sustain point. Holding silence with nothing to release it
            // is the end of a percussive envelope.
            if (d.gate < 0 && wordF(w, e.word) == 0.0f) { finish(lr, e, lt); return; }
            e.seg = s;
            e.holding = true;
            e.remaining = kInf;
            lr.k[e.kBase] = 1.0f;
            lr.k[e.kBase + 1] = 0.0f;
            return;
        }
        if (s >= static_cast<int>(d.segs.size())) { finish(lr, e, lt); return; }
        const SegDef& sd = d.segs[s];
        const int64_t n = frames(sd.time);
        const float target = level(sd.level);
        if (n <= 0) {
            setWordF(w, e.word, target);
            ++s;
            continue;
        }
        const float y0 = wordF(w, e.word);
        float m = 1.0f, c = 0.0f;
        SegCurve curve = sd.curve;
        if (curve == SegCurve::Exp && !(y0 != 0.0f && target != 0.0f && (y0 > 0.0f) == (target > 0.0f)))
            curve = SegCurve::Linear;
        switch (curve) {
        case SegCurve::Linear:
            c = (target - y0) / static_cast<float>(n);
            break;
        case SegCurve::Exp:
            m = static_cast<float>(std::pow(static_cast<double>(target) / y0, 1.0 / static_cast<double>(n)));
            break;
        case SegCurve::Decay:
            // 60 dB of the distance covered over the segment, then a snap.
            m = static_cast<float>(std::exp(-6.907755278982137 / static_cast<double>(n)));
            c = target * (1.0f - m);
            break;
        }
        e.seg = s;
        e.holding = false;
        e.remaining = n;
        lr.k[e.kBase] = m;
        lr.k[e.kBase + 1] = c;
        return;
    }
}

void SynthVoiceData::release(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt)
{
    if (e.released || e.done) return;
    e.released = true;
    if (e.def->hold >= 0 && (e.holding || e.seg <= e.def->hold)) enter(lr, e, e.def->hold + 1, lt);
}

void SynthVoiceData::advance(SynthLayerRun& lr, SynthEnvRun& e, int64_t lt)
{
    for (;;) {
        if (!e.released && e.gateAt >= 0 && lt >= e.gateAt) {
            release(lr, e, lt);
            continue;
        }
        if (!e.done && !e.holding && e.remaining == 0) {
            setWordF(lr.words.data(), e.word, level(e.def->segs[e.seg].level));
            enter(lr, e, e.seg + 1, lt);
            continue;
        }
        return;
    }
}

bool SynthVoiceData::runLayer(SynthLayerRun& lr, float* out, int n, bool compiled,
                              const float* const* exPtrs, int64_t chunkPos)
{
    const int64_t basePos = chunkPos >= 0 ? chunkPos : pos;
    int p = 0;
    if (!lr.started) {
        if (lr.offset >= basePos + n) return true;
        p = static_cast<int>(std::max<int64_t>(0, lr.offset - basePos));
        lr.started = true;
    }
    bool allCompiled = true;
    const LayerPlan& plan = lr.shape->plan;
    SynthKernelArgs a;
    a.k = lr.k.data();
    a.ki = lr.ki.data();
    a.bufs = lr.bufs.data();
    while (p < n) {
        const int64_t lt = lr.time;
        int64_t sub = std::min<int64_t>(n - p, kExciteChunk);
        for (SynthEnvRun& e : lr.envs) {
            advance(lr, e, lt);
            if (!e.done && !e.holding) sub = std::min(sub, e.remaining);
            if (!e.released && e.gateAt >= 0) sub = std::min(sub, e.gateAt - lt);
        }
        for (SynthTableRun& t : lr.tables) sub = std::min(sub, playTable(lr, t, lt));
        const int m = static_cast<int>(sub);
        a.out = out + p;
        for (int c = 0; c < kSynthExciteChannels; ++c) {
            a.ex[c] = (exPtrs && exPtrs[c]) ? (exPtrs[c] + p) : kZeroExcite;
        }
        SynthKernelFn fn = compiled ? lr.shape->kernel() : nullptr;
        const uint64_t bc = lr.shape->blockCount.fetch_add(1, std::memory_order_relaxed);
        const bool measure = (bc & 15u) == 0 && m >= 16;
        const auto t0 = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (fn) {
            fn(&a, lr.words.data(), m);
        } else {
            if (compiled) {
                requestSynthKernel(*lr.shape);
                allCompiled = false;
            }
            runLayerInterpreted(plan, a, lr.words.data(), m);
        }
        if (measure) {
            const auto ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            lr.shape->recordBlockNs(ns, m);
        }
        for (SynthEnvRun& e : lr.envs)
            if (!e.done && !e.holding) e.remaining -= m;
        lr.time += m;
        p += m;
    }
    return allCompiled;
}

namespace {

// A layer's constant slots, seen through constant folding: a slot is
// constant when it is a number, or wired to a `mix` or `mul` whose every
// input (and weight, and gain) is constant in turn. Setting a folded slot
// moves the first constant number feeding it that can carry the change (a
// mix's first input with a non-zero weight, a mul's first factor).
struct ConstFolder {
    const SynthGraphData& g;
    const LayerPlan& plan;
    std::vector<float>& values;
    std::vector<int> paramOfK;

    static constexpr int kMaxDepth = 8;

    ConstFolder(const SynthGraphData& gd, const LayerData& L, std::vector<float>& v)
        : g(gd), plan(L.shape->plan), values(v), paramOfK(L.shape->plan.kCount, -1)
    {
        for (const auto& [kIdx, param] : L.feeds) paramOfK[kIdx] = param;
    }

    float k(int kIdx) const { return paramOfK[kIdx] >= 0 ? values[paramOfK[kIdx]] : 0.0f; }

    // The slot's value (as the kernel computes it, in float) when constant.
    bool value(const SlotPlan& s, float& out, int depth = 0) const
    {
        if (!s.wired()) {
            if (paramOfK[s.k] < 0) return false;
            out = values[paramOfK[s.k]];
            return true;
        }
        if (depth >= kMaxDepth) return false;
        const NodePlan& nd = plan.nodes[s.node];
        float gain;
        if (!value(nd.gain(), gain, depth + 1)) return false;
        if (nd.kind == SynthKind::Mix) {
            float y = 0.0f;
            for (int q = 0; q < nd.count; ++q) {
                float x;
                if (!value(nd.slots[q], x, depth + 1)) return false;
                const float term = x * k(nd.kBase + q);
                y = q == 0 ? term : y + term;
            }
            out = y * gain;
            return true;
        }
        if (nd.kind == SynthKind::Mul) {
            float a, b;
            if (!value(nd.slots[0], a, depth + 1) || !value(nd.slots[1], b, depth + 1)) return false;
            out = a * b * gain;
            return true;
        }
        return false;
    }

    bool constant(const SlotPlan& s) const
    {
        float v;
        return value(s, v);
    }

    // Move the slot's value onto `target`; false when nothing can carry it.
    bool set(const SlotPlan& s, double target, int depth = 0)
    {
        if (!s.wired()) {
            const int p = paramOfK[s.k];
            if (p < 0) return false;
            values[p] = std::clamp(static_cast<float>(target), g.params[p].lo, g.params[p].hi);
            return true;
        }
        if (depth >= kMaxDepth) return false;
        const NodePlan& nd = plan.nodes[s.node];
        float gain, cur;
        if (!value(nd.gain(), gain, depth + 1) || !value(s, cur, depth) || gain == 0.0f) return false;
        if (nd.kind == SynthKind::Mix) {
            for (int q = 0; q < nd.count; ++q) {
                const float w = k(nd.kBase + q);
                float x;
                if (w == 0.0f || !value(nd.slots[q], x, depth + 1)) continue;
                if (set(nd.slots[q], x + (target - cur) / (static_cast<double>(gain) * w), depth + 1)) return true;
            }
            return false;
        }
        if (nd.kind == SynthKind::Mul) {
            float a, b;
            value(nd.slots[0], a, depth + 1);
            value(nd.slots[1], b, depth + 1);
            if (b != 0.0f && set(nd.slots[0], target / (static_cast<double>(b) * gain), depth + 1)) return true;
            return a != 0.0f && set(nd.slots[1], target / (static_cast<double>(a) * gain), depth + 1);
        }
        return false;
    }
};

} // namespace

// Whole cycles over the loop for every constant periodic rate: oscillator
// and FM carrier frequencies (the ratio following, so the modulator is whole
// too) and impulse rates, a number or a constant-folded mix / mul of
// numbers. At least one cycle; clamped into the range. Idempotent: snapping
// snapped values changes nothing (a folded rate already within 1e-6 of whole
// is left alone), so snapped values round-trip as overrides.
void SynthVoiceData::snap(const SynthGraphData& g, int64_t loopFrames)
{
    const double perCycle = static_cast<double>(fs) / static_cast<double>(loopFrames);   // Hz of one cycle
    auto cyclesOf = [&](double hz) { return std::max<double>(1.0, std::round(hz / perCycle)); };
    for (const LayerData& L : g.layers) {
        ConstFolder cf(g, L, values);
        // Snap one slot onto whole cycles of hz = f(slot); returns the value it lands on (0: not snapped).
        auto snapSlot = [&](const SlotPlan& s, double scale) -> double {
            float cur;
            if (!cf.value(s, cur) || !(cur > 0.0f)) return 0.0;
            const double hz = cur * scale;
            const double target = cyclesOf(hz) * perCycle / scale;
            if (!s.wired() || std::fabs(cur - target) > 1e-6 * target) cf.set(s, target);
            float now = 0.0f;
            cf.value(s, now);
            return now;
        };
        for (const NodePlan& nd : L.shape->plan.nodes) {
            if (nd.slots.empty()) continue;
            if (nd.kind == SynthKind::Osc || nd.kind == SynthKind::Impulses || nd.kind == SynthKind::Voice ||
                nd.kind == SynthKind::Partials) {
                snapSlot(nd.slots[0], 1.0);
            } else if (nd.kind == SynthKind::Fm) {
                const double fc = snapSlot(nd.slots[0], 1.0);
                if (fc > 0.0) snapSlot(nd.slots[1], fc);
            }
        }
    }
}

void SynthVoiceData::resolve(const SynthGraphData& g, int sampleRate, const SynthTrigger& t, int64_t snapFrames)
{
    SynthVoiceData& v = *this;
    v.fs = sampleRate > 0 ? sampleRate : 48000;

    // Parameters: declared value (or override), then jitter, then the range.
    v.values.resize(g.params.size());
    for (size_t i = 0; i < g.params.size(); ++i) v.values[i] = g.params[i].value;
    for (const auto& [idx, val] : t.overrides)
        if (idx >= 0 && idx < static_cast<int>(v.values.size())) v.values[idx] = val;
    for (size_t i = 0; i < g.params.size(); ++i) {
        const SynthParamInfo& p = g.params[i];
        float x = v.values[i];
        if (t.jitter) {
            const uint32_t id = static_cast<uint32_t>(i);
            if (p.jitter > 0.0f) x = x * (1.0f + p.jitter * unitNoise(t.seed, 2 * id));
            if (p.jitterAbs > 0.0f) x = x + p.jitterAbs * unitNoise(t.seed, 2 * id + 1);
        }
        v.values[i] = std::clamp(x, p.lo, p.hi);
    }
    if (snapFrames > 0) v.snap(g, snapFrames);
}

void SynthVoiceData::init(const SynthGraphData& g, int sampleRate, const SynthTrigger& t, int64_t snapFrames)
{
    SynthVoiceData& v = *this;
    v.resolve(g, sampleRate, t, snapFrames);
    v.baseSeed = t.seed;
    const double fs = v.fs;
    if (g.duration >= 0) v.duration = std::max<int64_t>(1, v.frames(g.duration));
    v.ampPending = g.ampEnvs;

    size_t maxK = 0;
    for (int c = 0; c < kSynthExciteChannels; ++c) v.continuousScale[c] = 1.0f;
    v.layers.resize(g.layers.size());
    for (size_t li = 0; li < g.layers.size(); ++li) {
        const LayerData& L = g.layers[li];
        SynthLayerRun& lr = v.layers[li];
        const LayerPlan& plan = L.shape->plan;
        lr.L = &L;
        lr.shape = L.shape;
        lr.k.assign(plan.kCount, 0.0f);
        if (lr.k.size() > maxK) maxK = lr.k.size();
        lr.ki.assign(std::max(1, plan.kiCount), 0);
        lr.words.assign(std::max(1, plan.words), 0u);
        computeLayerConstants(L, v.values, v.fs, lr.k);
        updateContinuousScaleFromLayer(L, lr.k, v.continuousScale);
        lr.offset = L.offset >= 0 ? v.frames(L.offset) : 0;

        lr.bufMem.resize(plan.bufCount);
        lr.bufs.assign(std::max(1, plan.bufCount), nullptr);
        for (const CombDef& c : L.combs) {
            const NodePlan& nd = plan.nodes[c.node];
            const double combFreq = std::max(1.0, static_cast<double>(v.values[c.freq]));
            const double D = std::clamp(fs / combFreq, 2.0, 262144.0);
            const int di = static_cast<int>(std::floor(D));
            int cap = 16;
            while (cap < di + 4) cap <<= 1;
            lr.bufMem[nd.buf].assign(cap, 0.0f);
            lr.bufs[nd.buf] = lr.bufMem[nd.buf].data();
            lr.ki[nd.kiBase] = di;
            lr.ki[nd.kiBase + 1] = cap - 1;
        }
        for (size_t q = 0; q < L.impulses.size(); ++q) {
            const ImpDef& d = L.impulses[q];
            const NodePlan& nd = plan.nodes[d.node];
            const uint32_t s = mix32(t.seed ^ mix32(0xA511E9B3u + static_cast<uint32_t>(li) * 977u +
                                                    static_cast<uint32_t>(q) * 131u));
            lr.words[nd.sBase] = s | 1u;
        }
        for (size_t q = 0; q < L.rngWords.size(); ++q) {
            const uint32_t s = mix32(t.seed ^ mix32(0x51ED270Bu + static_cast<uint32_t>(li) * 977u +
                                                    static_cast<uint32_t>(q) * 131u));
            lr.words[L.rngWords[q]] = s | 1u;
        }
        lr.envs.resize(L.envs.size());
        for (size_t q = 0; q < L.envs.size(); ++q) {
            const EnvDef& d = L.envs[q];
            SynthEnvRun& e = lr.envs[q];
            const NodePlan& nd = plan.nodes[d.node];
            e.def = &d;
            e.word = nd.sBase;
            e.kBase = nd.kBase;
            e.gateAt = d.gate >= 0 ? v.frames(d.gate) : -1;
            setWordF(lr.words.data(), e.word, v.level(d.start));
            v.enter(lr, e, 0, 0);
            v.advance(lr, e, 0);
        }
        initTableRuns(lr);
    }
    if (maxK > 0) v.reconfigStagingK.assign(maxK, 0.0f);
}

void SynthVoiceData::renderLayers(float* const* outs, int n, bool compiled)
{
    if (n <= 0) return;
    FpModeGuard fpMode;
    for (size_t l = 0; l < layers.size(); ++l) {
        std::fill(outs[l], outs[l] + n, 0.0f);
        runLayer(layers[l], outs[l], n, compiled);
    }
    pos += n;
}

void mixSynthLayers(const float* const* ins, int layers, float* out, int n)
{
    FpModeGuard fpMode;
    std::fill(out, out + n, 0.0f);
    for (int l = 0; l < layers; ++l)
        for (int i = 0; i < n; ++i) out[i] = out[i] + ins[l][i];
}

void SynthVoiceData::releaseAll()
{
    for (SynthLayerRun& lr : layers)
        for (SynthEnvRun& e : lr.envs) release(lr, e, lr.time);
}

std::unique_ptr<SynthVoiceData> SynthVoiceData::clone() const
{
    auto c = std::make_unique<SynthVoiceData>();
    c->fs = fs;
    c->values = values;
    c->layers = layers;
    c->pos = pos;
    c->end = end;
    c->duration = duration;
    c->done = done;
    c->endless = endless;
    c->persistent = persistent;
    c->ampPending = ampPending;
    c->ampDone = ampDone;
    c->ampDoneAt = ampDoneAt;
    c->winPeak = winPeak;
    c->winFill = winFill;
    for (int i = 0; i < kSynthExciteChannels; ++i) c->continuousLevel[i] = continuousLevel[i];
    for (SynthLayerRun& lr : c->layers)
        for (size_t b = 0; b < lr.bufMem.size(); ++b)
            if (!lr.bufMem[b].empty()) lr.bufs[b] = lr.bufMem[b].data();
    return c;
}

bool SynthVoiceData::pushExcitation(const SynthExcitation& ev) noexcept
{
    const uint32_t h = exciteHead.load(std::memory_order_relaxed);
    const uint32_t next = (h + 1u) & kExciteRingMask;
    if (next == exciteTail.load(std::memory_order_acquire)) return false;
    exciteRing[h] = ev;
    exciteHead.store(next, std::memory_order_release);
    return true;
}

void SynthVoiceData::publishReconfigure(const SynthGraphData& g, const SynthTrigger& t)
{
    resolve(g, fs, t, 0);
    publishConstants(g);
}

void SynthVoiceData::publishParams(const SynthGraphData& g, std::span<const std::pair<int, float>> changed)
{
    for (const auto& [idx, val] : changed)
        if (idx >= 0 && idx < static_cast<int>(values.size()))
            values[idx] = std::clamp(val, g.params[idx].lo, g.params[idx].hi);
    publishConstants(g);
}

void SynthVoiceData::publishConstants(const SynthGraphData& g)
{
    // Begin odd seq (writer active).
    const uint32_t s = reconfigSeq.load(std::memory_order_relaxed);
    reconfigSeq.store(s + 1u, std::memory_order_release);
    if (reconfigLayerK.size() != g.layers.size()) reconfigLayerK.resize(g.layers.size());
    for (int c = 0; c < kSynthExciteChannels; ++c) reconfigContScale[c] = 1.0f;
    for (size_t li = 0; li < g.layers.size(); ++li) {
        computeLayerConstants(g.layers[li], values, fs, reconfigLayerK[li]);
        updateContinuousScaleFromLayer(g.layers[li], reconfigLayerK[li], reconfigContScale);
    }
    // End even seq (publish).
    reconfigSeq.store(s + 2u, std::memory_order_release);
}

void SynthVoiceData::pollReconfigure()
{
    const uint32_t s1 = reconfigSeq.load(std::memory_order_acquire);
    if (s1 == reconfigAppliedSeq || (s1 & 1u) != 0) return;
    if (reconfigLayerK.size() != layers.size()) return;
    // Copy into scratch first, then validate seq didn't change mid-read.
    for (size_t li = 0; li < layers.size(); ++li) {
        if (reconfigLayerK[li].size() != layers[li].k.size()) return;
    }
    float stagedScale[kSynthExciteChannels];
    std::memcpy(stagedScale, reconfigContScale, sizeof(stagedScale));
    bool ok = true;
    for (size_t li = 0; li < layers.size(); ++li) {
        const size_t sz = layers[li].k.size();
        if (reconfigStagingK.size() < sz) reconfigStagingK.resize(sz);
        std::memcpy(reconfigStagingK.data(), reconfigLayerK[li].data(), sz * sizeof(float));
        if (reconfigSeq.load(std::memory_order_acquire) != s1) { ok = false; break; }
        // Preserve active Env segment (m, c) constants; update everything else.
        for (const SynthEnvRun& e : layers[li].envs) {
            reconfigStagingK[e.kBase] = layers[li].k[e.kBase];
            reconfigStagingK[e.kBase + 1] = layers[li].k[e.kBase + 1];
        }
        for (const SynthTableRun& t : layers[li].tables)
            for (int c = 0; c < t.def->columns; ++c) reconfigStagingK[t.slopeK + c] = layers[li].k[t.slopeK + c];
        std::memcpy(layers[li].k.data(), reconfigStagingK.data(), sz * sizeof(float));
    }
    if (ok) {
        std::memcpy(continuousScale, stagedScale, sizeof(continuousScale));
        reconfigAppliedSeq = s1;
        idleSilent.store(false, std::memory_order_relaxed);
        quietBlocks = 0;
    }
}

void SynthVoiceData::pollStateClear() noexcept
{
    const uint32_t req = stateClearReq.load(std::memory_order_acquire);
    if (req == stateClearSeen) return;
    stateClearSeen = req;
    for (size_t li = 0; li < layers.size(); ++li) {
        SynthLayerRun& lr = layers[li];
        std::fill(lr.words.begin(), lr.words.end(), 0u);
        for (auto& bm : lr.bufMem) std::fill(bm.begin(), bm.end(), 0.0f);
        for (SynthTableRun& t : lr.tables) t.written = SIZE_MAX;   // levels again at the next sub-block
        if (lr.L && lr.shape) {
            const LayerData& L = *lr.L;
            const LayerPlan& plan = lr.shape->plan;
            const uint32_t seed = baseSeed ^ (req * 0x9E3779B9u);
            for (size_t q = 0; q < L.impulses.size(); ++q) {
                const NodePlan& nd = plan.nodes[L.impulses[q].node];
                lr.words[nd.sBase] =
                    mix32(seed ^ mix32(0xA511E9B3u + static_cast<uint32_t>(li) * 977u +
                                       static_cast<uint32_t>(q) * 131u)) | 1u;
            }
            for (size_t q = 0; q < L.rngWords.size(); ++q) {
                lr.words[L.rngWords[q]] =
                    mix32(seed ^ mix32(0x51ED270Bu + static_cast<uint32_t>(li) * 977u +
                                       static_cast<uint32_t>(q) * 131u)) | 1u;
            }
        }
    }
    for (int c = 0; c < kSynthExciteChannels; ++c) continuousLevel[c] = 0.0f;
    winPeak = 0.0f;
    winFill = 0;
    quietBlocks = 0;
}

bool SynthVoiceData::render(float* out, int n, bool compiled)
{
    return renderAt(out, n, static_cast<uint64_t>(pos), compiled);
}

bool SynthVoiceData::renderAt(float* out, int n, uint64_t blockStartSample, bool compiled)
{
    if (n <= 0) return true;
    std::fill(out, out + n, 0.0f);
    SynthVoiceData& v = *this;
    if (v.done) return true;
    v.pollStateClear();
    v.pollReconfigure();

    // Check if persistent voice is idle-sleeping and nothing wakes it in this block.
    bool anyContinuous = false;
    for (int c = 0; c < kSynthExciteChannels; ++c) {
        if (std::fabs(v.continuousLevel[c]) > 1e-6f) { anyContinuous = true; break; }
    }
    const uint32_t qHead = v.exciteHead.load(std::memory_order_acquire);
    uint32_t qTail = v.exciteTail.load(std::memory_order_relaxed);
    bool hasDueEvent = false;
    if (qTail != qHead) {
        const uint64_t blockEnd = blockStartSample + static_cast<uint64_t>(n);
        uint32_t scan = qTail;
        while (scan != qHead) {
            const SynthExcitation& ev = v.exciteRing[scan];
            if (ev.engineSample == 0 || ev.engineSample < blockEnd) {
                hasDueEvent = true;
                break;
            }
            scan = (scan + 1u) & kExciteRingMask;
        }
    }
    if (v.persistent && v.idleSilent.load(std::memory_order_relaxed) && !anyContinuous && !hasDueEvent) {
        v.pos += n;
        return true;
    }

    FpModeGuard fpMode;
    bool allCompiled = true;
    int offset = 0;
    while (offset < n) {
        const int chunk = std::min(n - offset, kExciteChunk);
        const uint64_t cStart = blockStartSample + static_cast<uint64_t>(offset);
        const uint64_t cEnd = cStart + static_cast<uint64_t>(chunk);

        // Prefill excitation scratch channels with unity-DC-scaled continuous levels.
        bool chActive[kSynthExciteChannels] = {};
        for (int c = 0; c < kSynthExciteChannels; ++c) {
            const float lvl = v.continuousLevel[c];
            if (lvl != 0.0f) {
                std::fill(v.exScratch[c], v.exScratch[c] + chunk, lvl * v.continuousScale[c]);
                chActive[c] = true;
            }
        }

        // Drain due SPSC excitation events into this chunk.
        const uint32_t head = v.exciteHead.load(std::memory_order_acquire);
        uint32_t tail = v.exciteTail.load(std::memory_order_relaxed);
        // Events may arrive slightly out of timestamp order if multiple sources excite;
        // consume contiguous prefix that is due in [0, cEnd), leaving future events queued.
        while (tail != head) {
            const SynthExcitation& ev = v.exciteRing[tail];
            if (ev.engineSample >= cEnd) break;
            tail = (tail + 1u) & kExciteRingMask;
            const uint8_t ch = ev.channel < kSynthExciteChannels ? ev.channel : 0;
            const int localIdx = ev.engineSample > cStart
                                     ? static_cast<int>(ev.engineSample - cStart)
                                     : 0;
            if (ev.mode == SynthExciteMode::Impulse) {
                if (!chActive[ch]) {
                    std::fill(v.exScratch[ch], v.exScratch[ch] + chunk,
                              v.continuousLevel[ch] * v.continuousScale[ch]);
                    chActive[ch] = true;
                }
                v.exScratch[ch][localIdx] += ev.amplitude;
                if (std::fabs(ev.amplitude) > 1e-6f) {
                    v.idleSilent.store(false, std::memory_order_relaxed);
                    v.quietBlocks = 0;
                }
            } else if (ev.mode == SynthExciteMode::Continuous) {
                if (!chActive[ch]) {
                    std::fill(v.exScratch[ch], v.exScratch[ch] + chunk,
                              v.continuousLevel[ch] * v.continuousScale[ch]);
                    chActive[ch] = true;
                }
                v.continuousLevel[ch] = ev.amplitude;
                std::fill(v.exScratch[ch] + localIdx, v.exScratch[ch] + chunk,
                          ev.amplitude * v.continuousScale[ch]);
                if (std::fabs(ev.amplitude) > 1e-6f) {
                    v.idleSilent.store(false, std::memory_order_relaxed);
                    v.quietBlocks = 0;
                }
            } else if (ev.mode == SynthExciteMode::Seed) {
                if (std::fabs(ev.amplitude) > 1e-6f) {
                    for (SynthLayerRun& lr : v.layers) {
                        if (!lr.L) continue;
                        const LayerPlan& plan = lr.shape->plan;
                        for (const ExciteDef& ex : lr.L->excites) {
                            if (ex.channel == ch) {
                                const NodePlan& nd = plan.nodes[ex.node];
                                setWordF(lr.words.data(), nd.sBase, wordF(lr.words.data(), nd.sBase) + ev.amplitude);
                                setWordF(lr.words.data(), nd.sBase + 1,
                                         wordF(lr.words.data(), nd.sBase + 1) + ev.amplitude);
                            }
                        }
                    }
                    if (!chActive[ch]) {
                        std::fill(v.exScratch[ch], v.exScratch[ch] + chunk,
                                  v.continuousLevel[ch] * v.continuousScale[ch]);
                        chActive[ch] = true;
                    }
                    v.exScratch[ch][localIdx] += ev.amplitude;
                    v.idleSilent.store(false, std::memory_order_relaxed);
                    v.quietBlocks = 0;
                }
            }
        }
        v.exciteTail.store(tail, std::memory_order_release);

        const float* exPtrs[kSynthExciteChannels];
        for (int c = 0; c < kSynthExciteChannels; ++c) {
            exPtrs[c] = chActive[c] ? v.exScratch[c] : kZeroExcite;
        }
        for (SynthLayerRun& lr : v.layers) {
            allCompiled = v.runLayer(lr, out + offset, chunk, compiled, exPtrs, v.pos + offset) && allCompiled;
        }
        offset += chunk;
    }

    if (v.persistent) {
        float peak = 0.0f;
        for (int i = 0; i < n; ++i) peak = std::max(peak, std::fabs(out[i]));
        bool contNow = false;
        for (int c = 0; c < kSynthExciteChannels; ++c) {
            if (std::fabs(v.continuousLevel[c]) > 1e-6f) { contNow = true; break; }
        }
        if (peak < kTailFloor && !contNow) {
            if (++v.quietBlocks >= 4) v.idleSilent.store(true, std::memory_order_relaxed);
        } else {
            v.quietBlocks = 0;
            v.idleSilent.store(false, std::memory_order_relaxed);
        }
        v.pos += n;
        return allCompiled;
    }
    if (v.endless) {
        v.pos += n;
        return allCompiled;
    }

    // The end: a duration, or the amplitude envelopes done and a whole tail
    // window (aligned to voice time) under the floor.
    int live = n;
    if (v.duration >= 0 && v.pos + n >= v.duration) {
        live = static_cast<int>(v.duration - v.pos);
        v.done = true;
        v.end = v.duration;
    }
    for (int i = 0; i < live;) {
        const int take = std::min(live - i, kTailWindow - v.winFill);
        float peak = v.winPeak;
        for (int j = i; j < i + take; ++j) peak = std::max(peak, std::fabs(out[j]));
        v.winPeak = peak;
        v.winFill += take;
        i += take;
        if (v.winFill == kTailWindow) {
            const int64_t w = v.pos + i;
            if (v.ampDone && v.ampDoneAt <= w - kTailWindow && v.winPeak < kTailFloor) {
                live = i;
                v.done = true;
                v.end = w;
                break;
            }
            v.winPeak = 0.0f;
            v.winFill = 0;
        }
    }
    if (live < n) std::fill(out + live, out + n, 0.0f);
    v.pos += n;
    return allCompiled;
}

// --- SynthVoice ---------------------------------------------------------------

SynthVoice::SynthVoice(std::shared_ptr<const SynthGraph> graph, int sampleRate, const SynthTrigger& t,
                       bool persistent)
    : graph_(std::move(graph)), d_(std::make_unique<SynthVoiceData>())
{
    d_->persistent = persistent;
    if (persistent && graph_->data().hasExcite) d_->idleSilent.store(true, std::memory_order_relaxed);
    d_->init(graph_->data(), sampleRate, t, 0);
}

SynthVoice::SynthVoice(std::shared_ptr<const SynthGraph> graph, int sampleRate, const SynthTrigger& t,
                       const SynthLoopOptions& loop, bool compiled)
    : graph_(std::move(graph)), d_(std::make_unique<SynthVoiceData>())
{
    if (!loop.enabled()) {
        d_->init(graph_->data(), sampleRate, t, 0);
        return;
    }
    const int fs = sampleRate > 0 ? sampleRate : 48000;
    d_->init(graph_->data(), fs, t, loop.snap ? synthLoopFrames(loop, fs) : 0);
    loop_ = buildSynthLoop(*d_, graph_->data(), loop, compiled);
    // Only the values outlive the cut: the loop plays from memory.
    d_->layers.clear();
    d_->layers.shrink_to_fit();
}

SynthVoice::~SynthVoice() = default;

bool SynthVoice::render(float* out, int n, bool compiled)
{
    return renderAt(out, n, static_cast<uint64_t>(position()), compiled);
}

bool SynthVoice::renderAt(float* out, int n, uint64_t blockStartSample, bool compiled)
{
    if (loop_) return renderLoop(out, n);
    if (n > 0 && !d_->done && releaseRequested_.exchange(false, std::memory_order_relaxed)) {
        FpModeGuard fpMode;
        d_->releaseAll();
    }
    return d_->renderAt(out, n, blockStartSample, compiled);
}

bool SynthVoice::pushExcitation(const SynthExcitation& ev) noexcept
{
    return d_ && d_->pushExcitation(ev);
}

bool SynthVoice::seedEnergy(uint8_t channel, float energy) noexcept
{
    SynthExcitation ev;
    ev.engineSample = 0;
    ev.channel = channel;
    ev.mode = SynthExciteMode::Seed;
    ev.amplitude = energy;
    return pushExcitation(ev);
}

void SynthVoice::reconfigure(const SynthTrigger& trigger)
{
    if (d_ && graph_) d_->publishReconfigure(graph_->data(), trigger);
}

void SynthVoice::setParams(std::span<const std::pair<int, float>> changed)
{
    if (!loop_) d_->publishParams(graph_->data(), changed);
}

void SynthVoice::requestStateClear() noexcept
{
    if (d_) d_->stateClearReq.fetch_add(1u, std::memory_order_release);
}

bool SynthVoice::persistent() const noexcept { return d_ && d_->persistent; }
bool SynthVoice::idleSleeping() const noexcept { return d_ && d_->idleSilent.load(std::memory_order_relaxed); }

bool SynthVoice::renderLoop(float* out, int n)
{
    if (n <= 0) return true;
    SynthLoopData& L = *loop_;
    if (L.done) {
        std::fill(out, out + n, 0.0f);
        L.played += n;
        return true;
    }
    if (releaseRequested_.exchange(false, std::memory_order_relaxed) && L.rel < 0) {
        L.rel = 0;
        L.relFrom = L.pos;
    }
    const int64_t len = static_cast<int64_t>(L.loop.size());
    const int64_t fade = static_cast<int64_t>(L.fadeIn.size());
    const int64_t relEnd = std::max(fade, static_cast<int64_t>(L.tail.size()));
    int i = 0;
    for (; i < n; ++i) {
        if (L.rel < 0) {
            out[i] = L.loop[L.pos];
            if (++L.pos == len) L.pos = 0;
            continue;
        }
        if (L.rel >= relEnd) {
            L.done = true;
            L.end = L.played + i;
            break;
        }
        const int64_t k = L.rel++;
        float s = k < static_cast<int64_t>(L.tail.size()) ? L.tail[k] : 0.0f;
        if (k < fade) s = L.loop[(L.relFrom + k) % len] * L.fadeOut[k] + s * L.fadeIn[k];
        out[i] = s;
    }
    if (!L.done && L.rel >= relEnd) {
        L.done = true;
        L.end = L.played + i;
    }
    std::fill(out + i, out + n, 0.0f);
    L.played += n;
    return true;
}

bool SynthVoice::finished() const noexcept { return loop_ ? loop_->done : d_->done; }
int64_t SynthVoice::endSample() const noexcept { return loop_ ? loop_->end : d_->end; }
int64_t SynthVoice::position() const noexcept { return loop_ ? loop_->played : d_->pos; }
const std::vector<float>& SynthVoice::values() const noexcept { return d_->values; }

const std::vector<float>& SynthVoice::loopSamples() const noexcept
{
    static const std::vector<float> kEmpty;
    return loop_ ? loop_->loop : kEmpty;
}

const std::vector<float>& SynthVoice::releaseTail() const noexcept
{
    static const std::vector<float> kEmpty;
    return loop_ ? loop_->tail : kEmpty;
}

} // namespace broaudio
