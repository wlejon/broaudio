// The output stage's analysis (output_stage.h): meters in and out, the
// momentary loudness, group activity, and the spectra the settings panel
// draws behind its curves. The audio thread writes rings and per-window
// atomics; any thread reads them.

#include "output_impl.h"

#include "broaudio/dsp/fft.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace broaudio {

void designKWeighting(int sampleRate, BiquadFilter& shelf, BiquadFilter& hp)
{
    EqBand s;
    s.type = EqBandType::HighShelf;
    s.freq = 1681.97f;
    s.gainDb = 4.0f;
    s.q = 0.7072f;
    out::Coeffs c[out::kSections];
    out::designBand(s, sampleRate, c);
    shelf.b0t = c[0].b0; shelf.b1t = c[0].b1; shelf.b2t = c[0].b2; shelf.a1t = c[0].a1; shelf.a2t = c[0].a2;
    shelf.snapToTarget();
    shelf.reset();
    EqBand h;
    h.type = EqBandType::LowCut;
    h.freq = 38.135f;
    h.q = 0.5003f;
    h.slope = 12;
    out::designBand(h, sampleRate, c);
    hp.b0t = c[0].b0; hp.b1t = c[0].b1; hp.b2t = c[0].b2; hp.a1t = c[0].a1; hp.a2t = c[0].a2;
    hp.snapToTarget();
    hp.reset();
}

void OutputStage::Impl::initAnalysis()
{
    designKWeighting(sr, meterShelf, meterHp);
    designKWeighting(sr, meterInShelf, meterInHp);
    meterInMs = 0.0f;
    winLen = std::max(64, sr / 20);
    winFrames = 0;
    meterMs = 0.0f;
}

namespace {

void accumulate(const float* x, int n, float (&peak)[2], float (&sq)[2])
{
    for (int i = 0; i < n; ++i) {
        const float l = x[2 * i], r = x[2 * i + 1];
        peak[0] = std::max(peak[0], std::fabs(l));
        peak[1] = std::max(peak[1], std::fabs(r));
        sq[0] += l * l;
        sq[1] += r * r;
    }
}

void writeRing(float* ring, std::atomic<uint32_t>& pos, const float* x, int n, int size)
{
    uint32_t p = pos.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        ring[p % static_cast<uint32_t>(size)] = 0.5f * (x[2 * i] + x[2 * i + 1]);
        ++p;
    }
    pos.store(p, std::memory_order_release);
}

} // namespace

void OutputStage::Impl::tapIn(const float* x, int n)
{
    accumulate(x, n, accPeak[0], accSq[0]);
    writeRing(ring[0], ringPos[0], x, n, kRing);
    const float coef = 1.0f - std::exp(-1.0f / (0.4f * static_cast<float>(sr)));
    for (int i = 0; i < n; ++i) {
        const float l = meterInHp.process(meterInShelf.process(x[2 * i], 0), 0);
        const float r = meterInHp.process(meterInShelf.process(x[2 * i + 1], 1), 1);
        meterInMs += coef * (l * l + r * r - meterInMs);
    }
}

void OutputStage::Impl::tapOut(const float* x, int n)
{
    accumulate(x, n, accPeak[1], accSq[1]);
    writeRing(ring[1], ringPos[1], x, n, kRing);
    if (ringPos[1].load(std::memory_order_relaxed) >= static_cast<uint32_t>(kRing))
        ringFilled.store(true, std::memory_order_relaxed);

    // Momentary loudness: K-weighted mean square over ~400 ms.
    const float coef = 1.0f - std::exp(-1.0f / (0.4f * static_cast<float>(sr)));
    for (int i = 0; i < n; ++i) {
        const float l = meterHp.process(meterShelf.process(x[2 * i], 0), 0);
        const float r = meterHp.process(meterShelf.process(x[2 * i + 1], 1), 1);
        meterMs += coef * (l * l + r * r - meterMs);
    }
    for (int g = 0; g < kSoundGroups; ++g) accGroup[g] = std::max(accGroup[g], groupBlockPeak[static_cast<size_t>(g)]);
    std::fill(groupBlockPeak.begin(), groupBlockPeak.end(), 0.0f);
    accLim = std::min(accLim, limBlockMin);
    accNight = std::min(accNight, nightBlockGr);
    accHearMix = std::min(accHearMix, hearBlockMix);

    winFrames += n;
    if (winFrames < winLen) return;
    const float inv = 1.0f / static_cast<float>(winFrames);
    for (int c = 0; c < 2; ++c) {
        mInPeak[c].store(accPeak[0][c], std::memory_order_relaxed);
        mInRms[c].store(std::sqrt(accSq[0][c] * inv), std::memory_order_relaxed);
        mOutPeak[c].store(accPeak[1][c], std::memory_order_relaxed);
        mOutRms[c].store(std::sqrt(accSq[1][c] * inv), std::memory_order_relaxed);
    }
    for (int g = 0; g < kSoundGroups; ++g) {
        mGroup[g].store(accGroup[g], std::memory_order_relaxed);
        accGroup[g] = 0.0f;
    }
    mNight.store(accNight, std::memory_order_relaxed);
    mLimiter.store(std::min(0.0f, out::linToDb(accLim)), std::memory_order_relaxed);
    mLeveller.store(levGainDb, std::memory_order_relaxed);
    mLoudness.store(std::max(-120.0f, -0.691f + 10.0f * std::log10(std::max(meterMs, 1e-14f))), std::memory_order_relaxed);
    mLoudnessIn.store(std::max(-120.0f, -0.691f + 10.0f * std::log10(std::max(meterInMs, 1e-14f))), std::memory_order_relaxed);
    const bool nightLive = nightMix > 0.0f && nightPrimed;
    mNightLevel.store(nightLive ? std::max(-120.0f, nightLevel) : -120.0f, std::memory_order_relaxed);
    mNightRef.store(nightLive ? std::max(-120.0f, nightRef) : -120.0f, std::memory_order_relaxed);
    mNightGain.store(nightMix * nightGrDb, std::memory_order_relaxed);
    mHearMix.store(accHearMix, std::memory_order_relaxed);
    accHearMix = 1.0f;
    winFrames = 0;
    for (auto& p : accPeak) p[0] = p[1] = 0.0f;
    for (auto& s : accSq) s[0] = s[1] = 0.0f;
    accLim = 1.0f;
    accNight = 0.0f;
}

OutputMeters OutputStage::meters() const
{
    const Impl& m = *impl_;
    OutputMeters o;
    for (int c = 0; c < 2; ++c) {
        o.inPeak[c] = m.mInPeak[c].load(std::memory_order_relaxed);
        o.inRms[c] = m.mInRms[c].load(std::memory_order_relaxed);
        o.outPeak[c] = m.mOutPeak[c].load(std::memory_order_relaxed);
        o.outRms[c] = m.mOutRms[c].load(std::memory_order_relaxed);
    }
    o.nightReductionDb = m.mNight.load(std::memory_order_relaxed);
    o.limiterReductionDb = m.mLimiter.load(std::memory_order_relaxed);
    o.levellerGainDb = m.mLeveller.load(std::memory_order_relaxed);
    o.loudnessLufs = m.mLoudness.load(std::memory_order_relaxed);
    o.loudnessInLufs = m.mLoudnessIn.load(std::memory_order_relaxed);
    o.nightLevelDb = m.mNightLevel.load(std::memory_order_relaxed);
    o.nightRefDb = m.mNightRef.load(std::memory_order_relaxed);
    o.nightGainDb = m.mNightGain.load(std::memory_order_relaxed);
    o.hearingMix = m.mHearMix.load(std::memory_order_relaxed);
    for (int g = 0; g < kSoundGroups; ++g) o.groupPeak[g] = m.mGroup[g].load(std::memory_order_relaxed);
    o.groupsRouted = m.mRouted.load(std::memory_order_relaxed);
    return o;
}

bool OutputStage::spectrum(bool post, float* outDb, int bins, float minHz, float maxHz) const
{
    if (bins <= 0 || !outDb) return false;
    const Impl& m = *impl_;
    const int side = post ? 1 : 0;
    const uint32_t end = m.ringPos[side].load(std::memory_order_acquire);
    constexpr int N = 4096;
    if (end < static_cast<uint32_t>(N)) {
        std::fill(outDb, outDb + bins, -120.0f);
        return false;
    }
    std::vector<float> re(N), im(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        const uint32_t idx = (end - static_cast<uint32_t>(N) + static_cast<uint32_t>(i)) % static_cast<uint32_t>(Impl::kRing);
        const float w = 0.5f - 0.5f * std::cos(2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / static_cast<float>(N - 1));
        re[static_cast<size_t>(i)] = m.ring[side][idx] * w;
    }
    fft(re.data(), im.data(), N);
    // A full-scale sine through the Hann window peaks at N/4.
    const float norm = 4.0f / static_cast<float>(N);
    const float binHz = static_cast<float>(m.sr) / static_cast<float>(N);
    minHz = std::max(minHz, binHz);
    maxHz = std::min(std::max(maxHz, minHz * 1.01f), 0.5f * static_cast<float>(m.sr));
    const float lr = std::log(maxHz / minHz);
    for (int b = 0; b < bins; ++b) {
        const float f0 = minHz * std::exp(lr * static_cast<float>(b) / static_cast<float>(bins));
        const float f1 = minHz * std::exp(lr * static_cast<float>(b + 1) / static_cast<float>(bins));
        int k0 = static_cast<int>(std::floor(f0 / binHz)), k1 = static_cast<int>(std::ceil(f1 / binHz));
        k0 = std::clamp(k0, 1, N / 2 - 1);
        k1 = std::clamp(k1, k0 + 1, N / 2);
        float best = 0.0f;
        for (int k = k0; k < k1; ++k) {
            const float mag = std::hypot(re[static_cast<size_t>(k)], im[static_cast<size_t>(k)]);
            best = std::max(best, mag);
        }
        outDb[b] = std::max(-120.0f, out::linToDb(best * norm));
    }
    return true;
}

} // namespace broaudio
