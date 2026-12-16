// The output stage (output_stage.h): its config, the sound groups, and the
// whole-mix chain. Meters, spectra and loudness are in output_analysis.cpp,
// the equalizer in output_eq.cpp.

#include "output_impl.h"

#include "broaudio/engine_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace broaudio {

namespace {

constexpr const char* kGroupNames[kSoundGroups] = {"music", "effects", "voice", "ambience", "interface"};

using out::dbToLin;
using out::linToDb;

bool curveFlat(const EqCurve& c) { return !c.shapes(); }

// Night mode's static law, from its compress and lift amounts. Loud: above
// the reference by `above` dB it compresses at `ratio` through a 6 dB knee.
// Quiet: `below` dB under it, each further dB comes up by `lift` dB, to
// `maxLift`, fading out toward 50 dB under the reference (never near silence).
struct NightCurve {
    float above, ratio, below, lift, maxLift;
};

NightCurve nightCurve(const OutputConfig::Night& n)
{
    const float c = std::clamp(n.compress, 0.0f, 1.0f), l = std::clamp(n.lift, 0.0f, 1.0f);
    return {8.0f - 6.0f * c, 1.0f + 5.0f * c, 8.0f - 4.0f * l, 0.8f * l, 15.0f * l};
}

float nightGainAt(const NightCurve& nc, float lvl, float ref)
{
    constexpr float knee = 6.0f;
    const float over = lvl - (ref + nc.above);
    const float k = 1.0f - 1.0f / nc.ratio;
    float gr = 0.0f;
    if (over > knee * 0.5f) gr = -over * k;
    else if (over > -knee * 0.5f) {
        const float t = over + knee * 0.5f;
        gr = -k * t * t / (2.0f * knee);
    }
    // The lift fades out over the last 10 dB before 50 dB under the mix and
    // before -75 dBFS, so near silence stays and the law has no step.
    const float under = (ref - nc.below) - lvl;
    if (under > 0.0f) {
        const float fade = std::clamp((lvl - (ref - 50.0f)) / 10.0f, 0.0f, 1.0f) * std::clamp((lvl + 75.0f) / 10.0f, 0.0f, 1.0f);
        if (fade > 0.0f) gr = std::min(under * nc.lift, nc.maxLift) * fade;
    }
    return gr;
}

} // namespace

float OutputStage::nightGainDb(const OutputConfig::Night& night, float levelDb, float refDb)
{
    return nightGainAt(nightCurve(night), levelDb, refDb);
}

const char* soundGroupName(SoundGroup g) { return kGroupNames[static_cast<int>(g)]; }

bool parseSoundGroup(std::string_view name, SoundGroup& out)
{
    for (int i = 0; i < kSoundGroups; ++i)
        if (name == kGroupNames[i]) { out = static_cast<SoundGroup>(i); return true; }
    return false;
}

bool OutputConfig::groupsIdentity() const
{
    for (const auto& g : groups)
        if (g.volume != 1.0f || g.muted || !curveFlat(g.eq)) return false;
    return true;
}

OutputStage::OutputStage() : impl_(std::make_unique<Impl>()) {}
OutputStage::~OutputStage() = default;

void OutputStage::init(int sampleRate, int maxFrames, RcuDomain& rcu)
{
    Impl& m = *impl_;
    sampleRate_ = sampleRate;
    m.sr = sampleRate;
    m.maxFrames = maxFrames;
    m.published.setDomain(rcu);
    for (auto& b : m.groupBuf) b.assign(static_cast<size_t>(maxFrames) * 2, 0.0f);
    m.hearBuf.assign(static_cast<size_t>(maxFrames) * 2, 0.0f);
    m.glide = 1.0f - std::exp(-1.0f / (0.020f * static_cast<float>(sampleRate)));
    m.lpCoef = std::exp(-2.0f * std::numbers::pi_v<float> * 700.0f / static_cast<float>(sampleRate));
    m.dlen = std::clamp(static_cast<int>(std::lround(0.0003 * sampleRate)), 1, Impl::kDelayMax - 1);
    m.lookahead = std::make_unique<Limiter>(sampleRate, 2);
    m.lookahead->setLookAhead(5.0f);
    designKWeighting(sampleRate, m.levShelf, m.levHp);
    m.initAnalysis();
    m.seen = ~0ull;
    std::lock_guard<std::mutex> lock(m.mu);
    auto snap = std::make_shared<Impl::Snapshot>();
    snap->cfg = m.cfg;
    snap->version = ++m.version;
    m.published.store(std::move(snap));
}

void OutputStage::setConfig(const OutputConfig& cfg)
{
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.cfg = cfg;
    auto snap = std::make_shared<Impl::Snapshot>();
    snap->cfg = cfg;
    snap->version = ++m.version;
    m.published.store(std::move(snap));
}

void OutputStage::edit(const std::function<void(OutputConfig&)>& fn)
{
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    fn(m.cfg);
    auto snap = std::make_shared<Impl::Snapshot>();
    snap->cfg = m.cfg;
    snap->version = ++m.version;
    m.published.store(std::move(snap));
}

OutputConfig OutputStage::config() const
{
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cfg;
}

double OutputStage::lookaheadSeconds() const
{
    const Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return Impl::limModeOf(m.cfg.limiter) == Impl::LimLookahead ? m.lookahead->lookAheadSeconds() : 0.0;
}

int OutputStage::lookaheadFrames() const
{
    const Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return Impl::limModeOf(m.cfg.limiter) == Impl::LimLookahead ? m.lookahead->lookAheadFrames() : 0;
}

LimiterStats OutputStage::limiterStats() const
{
    const Impl& m = *impl_;
    LimiterStats s;
    s.totalFrames = m.lookahead->totalFrames() + m.instTotal.load(std::memory_order_relaxed);
    s.activeFrames = m.lookahead->activeFrames() + m.instActive.load(std::memory_order_relaxed);
    const float minG = std::max(std::min(m.lookahead->minGainObserved(), m.instMin.load(std::memory_order_relaxed)), 1e-6f);
    bool inst;
    {
        std::lock_guard<std::mutex> lock(m.mu);
        inst = Impl::limModeOf(m.cfg.limiter) == Impl::LimInstant;
    }
    const float lastG = std::max(inst ? m.instLast.load(std::memory_order_relaxed) : m.lookahead->lastGainObserved(), 1e-6f);
    s.peakReductionDb = std::min(0.0f, 20.0f * std::log10(minG));
    s.lastReductionDb = std::min(0.0f, 20.0f * std::log10(lastG));
    return s;
}

void OutputStage::resetLimiterStats()
{
    Impl& m = *impl_;
    m.lookahead->resetStats();
    m.instTotal.store(0, std::memory_order_relaxed);
    m.instActive.store(0, std::memory_order_relaxed);
    m.instMin.store(1.0f, std::memory_order_relaxed);
    m.instLast.store(1.0f, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Audio thread
// ---------------------------------------------------------------------------

void OutputStage::beginBlock(int n)
{
    Impl& m = *impl_;
    const auto snap = m.published.load();
    if (snap && snap->version != m.seen) {
        m.seen = snap->version;
        m.cur = snap->cfg;
        const OutputConfig& c = m.cur;
        m.groupsIdentity = c.groupsIdentity();
        for (int g = 0; g < kSoundGroups; ++g) m.groupEq[static_cast<size_t>(g)].set(c.groups[static_cast<size_t>(g)].eq, m.sr, n);
        m.correction.set(c.correction, m.sr, n);
        m.tone.set(c.tone, m.sr, n);
        m.hearing.set(hearingCurve(c.hearing), m.sr, n);
        m.lookahead->setThreshold(c.limiter.ceilingDb);
        m.lookahead->setRelease(std::clamp(c.limiter.releaseMs, 1.0f, 2000.0f));
        m.ceiling = dbToLin(std::clamp(c.limiter.ceilingDb, -30.0f, 0.0f));
        const int lim = Impl::limModeOf(c.limiter);
        if (lim != m.limMode) {
            // Into lookahead from elsewhere: its delay line starts empty.
            if (lim == Impl::LimLookahead) m.lookahead->reset();
            m.lookahead->setEnabled(lim == Impl::LimLookahead);
            m.instEnv = 1.0f;
            m.instHold = 0;
            m.limMode = lim;
        }
    }

    // Groups go through their sums while they change anything, while their
    // gains or equalizers are still settling back, or while watched.
    bool busy = !m.groupsIdentity || watchGroups_.load(std::memory_order_relaxed);
    for (int g = 0; g < kSoundGroups && !busy; ++g)
        busy = m.groupGain[static_cast<size_t>(g)] != 1.0f || !m.groupEq[static_cast<size_t>(g)].idle();
    routing_ = busy;
    m.mRouted.store(busy, std::memory_order_relaxed);
    if (routing_) {
        for (auto& b : m.groupBuf) std::memset(b.data(), 0, static_cast<size_t>(n) * 2 * sizeof(float));
    }
}

float* OutputStage::groupBuffer(int group)
{
    const int g = (group >= 0 && group < kSoundGroups) ? group : static_cast<int>(SoundGroup::Effects);
    return impl_->groupBuf[static_cast<size_t>(g)].data();
}

void OutputStage::mixGroups(float* master, int n)
{
    if (!routing_) return;
    Impl& m = *impl_;
    for (int g = 0; g < kSoundGroups; ++g) {
        const size_t gi = static_cast<size_t>(g);
        float* x = m.groupBuf[gi].data();
        m.groupEq[gi].process(x, n);
        const OutputGroup& grp = m.cur.groups[gi];
        const float target = grp.muted ? 0.0f : std::clamp(grp.volume, 0.0f, 4.0f);
        float gain = m.groupGain[gi];
        float peak = 0.0f;
        if (gain == target && gain == 1.0f) {
            for (int i = 0; i < 2 * n; ++i) {
                master[i] += x[i];
                peak = std::max(peak, std::fabs(x[i]));
            }
        } else {
            for (int i = 0; i < n; ++i) {
                gain += m.glide * (target - gain);
                const float l = x[2 * i] * gain, r = x[2 * i + 1] * gain;
                master[2 * i] += l;
                master[2 * i + 1] += r;
                peak = std::max(peak, std::max(std::fabs(l), std::fabs(r)));
            }
            if (std::fabs(gain - target) < 1e-5f) gain = target;
        }
        m.groupGain[gi] = gain;
        m.groupBlockPeak[gi] = peak;
    }
}

void OutputStage::process(float* x, int n)
{
    Impl& m = *impl_;
    const OutputConfig& c = m.cur;
    m.tapIn(x, n);

    m.correction.process(x, n);
    m.tone.process(x, n);
    m.processHearing(x, n, c.hearing);

    // --- Stereo: swap, width (mono), balance ---
    {
        const float wT = c.stereo.mono ? 0.0f : std::clamp(c.stereo.width, 0.0f, 2.0f);
        const float b = std::clamp(c.stereo.balance, -1.0f, 1.0f);
        const float lT = b > 0.0f ? 1.0f - b : 1.0f, rT = b < 0.0f ? 1.0f + b : 1.0f;
        const float sT = c.stereo.swap ? 1.0f : 0.0f;
        const bool settled = m.width == wT && m.balL == lT && m.balR == rT && m.swap == sT;
        if (!(settled && wT == 1.0f && lT == 1.0f && rT == 1.0f && sT == 0.0f)) {
            const float k = m.glide;
            for (int i = 0; i < n; ++i) {
                m.width += k * (wT - m.width);
                m.balL += k * (lT - m.balL);
                m.balR += k * (rT - m.balR);
                m.swap += k * (sT - m.swap);
                float l = x[2 * i], r = x[2 * i + 1];
                const float sl = l + m.swap * (r - l), sr = r + m.swap * (l - r);
                const float mid = 0.5f * (sl + sr), side = 0.5f * (sl - sr) * m.width;
                x[2 * i] = (mid + side) * m.balL;
                x[2 * i + 1] = (mid - side) * m.balR;
            }
            auto land = [](float& v, float t) { if (std::fabs(v - t) < 1e-5f) v = t; };
            land(m.width, wT); land(m.balL, lT); land(m.balR, rT); land(m.swap, sT);
        }
    }

    // --- Crossfeed ---
    {
        // The crossed lows sit 9.5 dB (slight) to 3 dB (strong) under the
        // direct ones, as bs2b's settings span.
        const float under = 9.5f - 6.5f * std::clamp(c.crossfeed.amount, 0.0f, 1.0f);
        const float target = c.crossfeed.on ? 1.0f / (1.0f + dbToLin(under)) : 0.0f;
        if (m.feed != 0.0f || target != 0.0f) {
            if (m.feed == 0.0f) {   // fresh: no stale low-passed history
                m.lpL = m.lpR = 0.0f;
                std::memset(m.dl, 0, sizeof(m.dl));
            }
            const float a = m.lpCoef;
            for (int i = 0; i < n; ++i) {
                m.feed += m.glide * (target - m.feed);
                const float l = x[2 * i], r = x[2 * i + 1];
                m.lpL += (1.0f - a) * (l - m.lpL);
                m.lpR += (1.0f - a) * (r - m.lpR);
                m.dl[0][m.dpos] = m.lpL;
                m.dl[1][m.dpos] = m.lpR;
                const int rd = (m.dpos - m.dlen + Impl::kDelayMax) % Impl::kDelayMax;
                const float dL = m.dl[0][rd], dR = m.dl[1][rd];
                m.dpos = (m.dpos + 1) % Impl::kDelayMax;
                // Each ear: its own side, less its own delayed lows, plus the
                // other side's delayed lows, by the feed. Centred sound (the
                // same both sides) comes out exactly as it went in, and the
                // direct sound itself is never delayed.
                const float f = m.feed;
                x[2 * i] = l + f * (dR - dL);
                x[2 * i + 1] = r + f * (dL - dR);
            }
            if (target == 0.0f && m.feed < 1e-4f) m.feed = 0.0f;
        }
    }

    // --- Leveller: K-weighted loudness over ~3 s, steered toward the target ---
    {
        const bool on = c.leveller.on;
        if (on || m.levGainDb != 0.0f) {
            if (!m.levPrimed) { m.levShelf.reset(); m.levHp.reset(); m.levMs = 0.0f; m.levPrimed = true; }
            const float coef = 1.0f - std::exp(-1.0f / (3.0f * static_cast<float>(m.sr)));
            for (int i = 0; i < n; ++i) {
                const float l = m.levHp.process(m.levShelf.process(x[2 * i], 0), 0);
                const float r = m.levHp.process(m.levShelf.process(x[2 * i + 1], 1), 1);
                m.levMs += coef * (l * l + r * r - m.levMs);
            }
            const float loud = -0.691f + 10.0f * std::log10(std::max(m.levMs, 1e-12f));
            float want = 0.0f;
            if (on) {
                want = m.levGainDb;   // held through silence (BS.1770's -70 LUFS gate)
                if (loud > -70.0f)
                    want = std::clamp(c.leveller.targetLufs - loud, -std::max(c.leveller.maxCutDb, 0.0f),
                                      std::max(c.leveller.maxBoostDb, 0.0f));
            }
            // At most 3 dB/s up, 8 dB/s down, times the speed.
            const float secs = static_cast<float>(n) / static_cast<float>(m.sr) * std::clamp(c.leveller.speed, 0.25f, 4.0f);
            const float from = m.levGainDb;
            const float to = std::clamp(want, from - 8.0f * secs, from + 3.0f * secs);
            const float g0 = dbToLin(from), g1 = dbToLin(to);
            const float step = (g1 - g0) / static_cast<float>(n);
            float g = g0;
            for (int i = 0; i < n; ++i) {
                g += step;
                x[2 * i] *= g;
                x[2 * i + 1] *= g;
            }
            m.levGainDb = (!on && std::fabs(to) < 0.01f) ? 0.0f : to;
            if (!on && m.levGainDb == 0.0f) m.levPrimed = false;
        }
    }

    // --- Night mode: compression about the mix's own running level ---
    // The moment's level (~10 ms) against the mix's (over the window,
    // averaged in dB so one bang does not drag it up): what stands well above
    // it comes down, what sits well below it comes up (never what is near
    // silence), so it works the same on a quiet app as on a loud one.
    m.nightBlockGr = 0.0f;
    {
        const float mixT = c.night.on ? 1.0f : 0.0f;
        if (m.nightMix != 0.0f || mixT != 0.0f) {
            const NightCurve nc = nightCurve(c.night);
            const float fs = static_cast<float>(m.sr);
            const float fast = 1.0f - std::exp(-1.0f / (0.010f * fs));
            const float slow = 1.0f - std::exp(-1.0f / (std::clamp(c.night.windowS, 0.5f, 20.0f) * fs));
            const float att = std::exp(-1.0f / (std::clamp(c.night.attackMs, 1.0f, 200.0f) * 0.001f * fs));
            const float rel = std::exp(-1.0f / (std::clamp(c.night.releaseMs, 20.0f, 3000.0f) * 0.001f * fs));
            // The reference takes the level's highest over the first 50 ms of
            // sound (the fast level still rising from silence), then averages.
            const int warmFrames = static_cast<int>(0.050f * fs);
            if (!m.nightPrimed) { m.nightMs = 0.0f; m.nightRef = -120.0f; m.nightWarm = 0; m.nightGrDb = 0.0f; m.nightPrimed = true; }
            float worst = 0.0f;
            for (int i = 0; i < n; ++i) {
                m.nightMix += m.glide * (mixT - m.nightMix);
                const float l = x[2 * i], r = x[2 * i + 1];
                m.nightMs += fast * (std::max(l * l, r * r) - m.nightMs);
                const float lvl = 10.0f * std::log10(m.nightMs + 1e-14f);
                if (lvl > -70.0f) {
                    if (m.nightWarm < warmFrames) { m.nightRef = m.nightWarm == 0 ? lvl : std::max(m.nightRef, lvl); ++m.nightWarm; }
                    else m.nightRef += slow * (lvl - m.nightRef);
                }
                if (m.nightWarm < warmFrames) {   // no judgement until the reference is known
                    const float g0 = dbToLin(m.nightMix * m.nightGrDb);
                    x[2 * i] *= g0;
                    x[2 * i + 1] *= g0;
                    continue;
                }
                const float gr = nightGainAt(nc, lvl, m.nightRef);
                m.nightGrDb = gr < m.nightGrDb ? att * m.nightGrDb + (1.0f - att) * gr
                                               : rel * m.nightGrDb + (1.0f - rel) * gr;
                const float g = dbToLin(m.nightMix * m.nightGrDb);
                x[2 * i] *= g;
                x[2 * i + 1] *= g;
                worst = std::min(worst, m.nightMix * m.nightGrDb);
                m.nightLevel = lvl;
            }
            m.nightBlockGr = worst;
            if (mixT == 0.0f && m.nightMix < 1e-4f) { m.nightMix = 0.0f; m.nightPrimed = false; }
        }
    }

    // --- Output gain ---
    {
        const float target = dbToLin(std::clamp(c.outputGainDb, -30.0f, 18.0f));
        if (m.outGain != 1.0f || target != 1.0f) {
            for (int i = 0; i < n; ++i) {
                m.outGain += m.glide * (target - m.outGain);
                x[2 * i] *= m.outGain;
                x[2 * i + 1] *= m.outGain;
            }
            if (std::fabs(m.outGain - target) < 1e-6f) m.outGain = target;
        }
    }

    m.processTestTone(x, n);

    // --- Limiter ---
    m.limBlockMin = 1.0f;
    if (m.limMode == Impl::LimLookahead) {
        m.lookahead->process(x, static_cast<size_t>(n));
        m.limBlockMin = m.lookahead->lastGainObserved();
    } else if (m.limMode == Impl::LimInstant) {
        // No lookahead: the gain drops on the sample that needs it (so
        // nothing passes the ceiling), holds 2 ms, and releases.
        const float c0 = m.ceiling;
        const float rel = std::exp(-1.0f / (std::clamp(c.limiter.releaseMs, 1.0f, 2000.0f) * 0.001f * static_cast<float>(m.sr)));
        const int hold = std::max(1, m.sr / 500);
        uint64_t active = 0;
        float minG = 1.0f;
        for (int i = 0; i < n; ++i) {
            const float pk = std::max(std::fabs(x[2 * i]), std::fabs(x[2 * i + 1]));
            const float need = pk > c0 ? c0 / pk : 1.0f;
            if (need < m.instEnv) { m.instEnv = need; m.instHold = hold; }
            else if (m.instHold > 0) --m.instHold;
            else m.instEnv = std::min(need, 1.0f + (m.instEnv - 1.0f) * rel);
            x[2 * i] *= m.instEnv;
            x[2 * i + 1] *= m.instEnv;
            if (m.instEnv < 0.999f) ++active;
            minG = std::min(minG, m.instEnv);
        }
        m.instTotal.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        if (active) m.instActive.fetch_add(active, std::memory_order_relaxed);
        m.instLast.store(m.instEnv, std::memory_order_relaxed);
        float prev = m.instMin.load(std::memory_order_relaxed);
        while (minG < prev && !m.instMin.compare_exchange_weak(prev, minG, std::memory_order_relaxed)) {}
        m.limBlockMin = minG;
    }

    m.tapOut(x, n);
}

} // namespace broaudio
