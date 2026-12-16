#pragma once

// OutputStage's state (output_stage.h), shared by output_stage.cpp (the
// config, the groups and the chain) and output_analysis.cpp (meters,
// spectra, loudness).

#include "broaudio/mix/output_stage.h"
#include "output_eq.h"

#include <array>
#include <atomic>
#include <mutex>
#include <vector>

namespace broaudio {

struct OutputStage::Impl {
    struct Snapshot {
        OutputConfig cfg;
        uint64_t version = 0;
    };

    int sr = 48000;
    int maxFrames = 0;

    // --- Control side ---
    mutable std::mutex mu;
    OutputConfig cfg;
    uint64_t version = 0;
    AtomicSharedPtr<const Snapshot> published;

    // --- Audio thread ---
    uint64_t seen = ~0ull;
    OutputConfig cur;
    bool groupsIdentity = true;

    std::array<std::vector<float>, kSoundGroups> groupBuf;
    std::array<out::Eq, kSoundGroups> groupEq;
    std::array<float, kSoundGroups> groupGain{1, 1, 1, 1, 1};
    std::array<float, kSoundGroups> groupBlockPeak{};

    out::Eq correction, tone, hearing;

    // Hearing compensation's level-dependent share: the lifted copy and the
    // level that sets how much of it the mix gets.
    std::vector<float> hearBuf;
    float hearMs = 0.0f;
    float hearMix = 1.0f;
    float hearBlockMix = 1.0f;

    // Test tone (setTestTone): written by the control thread, read per block.
    std::atomic<bool> toneOn{false};
    // Each ear's peak amplitude, the correction curve's gain at the tone
    // included (0 for an ear the tone is not for).
    std::atomic<float> toneHz{1000.0f}, toneAmpL{0.0f}, toneAmpR{0.0f};
    std::atomic<bool> tonePulsed{true};
    double tonePhase = 0.0;
    int toneClock = 0;              // samples into the pulse cycle
    float toneEnv = 0.0f;           // the tone's ramp, 0..1
    float programGain = 1.0f;       // the program, ducked while a tone plays

    // Stereo: the current values, glided toward the config's.
    float width = 1.0f, balL = 1.0f, balR = 1.0f, swap = 0.0f;
    float glide = 0.0f;             // one-pole coefficient per sample (~20 ms)

    // Crossfeed.
    float feed = 0.0f;
    float lpCoef = 0.0f, lpL = 0.0f, lpR = 0.0f;
    static constexpr int kDelayMax = 64;
    float dl[2][kDelayMax] = {};
    int dpos = 0, dlen = 1;

    // Night mode.
    float nightMix = 0.0f;
    float nightMs = 0.0f;           // ~10 ms mean square, the moment's level
    float nightRef = -120.0f;       // the mix's running level, dB (~3 s)
    bool nightPrimed = false;
    int nightWarm = 0;              // samples of sound the reference has seen, to 50 ms
    float nightGrDb = 0.0f;
    float nightBlockGr = 0.0f;
    float nightLevel = -120.0f;     // the last sample's moment level, dB

    // Leveller.
    BiquadFilter levShelf, levHp;
    float levMs = 0.0f;
    float levGainDb = 0.0f;
    bool levPrimed = false;

    float outGain = 1.0f;

    // Limiter.
    // What the limiter does now: 0 off, 1 instant, 2 lookahead.
    enum { LimOff, LimInstant, LimLookahead };
    int limMode = LimLookahead;
    static int limModeOf(const OutputConfig::Limit& l) {
        return !l.on ? LimOff : l.mode == LimiterMode::Instant ? LimInstant : LimLookahead;
    }
    std::unique_ptr<Limiter> lookahead = std::make_unique<Limiter>(48000, 2);
    float ceiling = 0.5012f;
    float instEnv = 1.0f;
    int instHold = 0;
    float limBlockMin = 1.0f;
    std::atomic<uint64_t> instTotal{0}, instActive{0};
    std::atomic<float> instMin{1.0f}, instLast{1.0f};

    // --- Analysis (output_analysis.cpp) ---
    static constexpr int kRing = 8192;
    float ring[2][kRing] = {};
    std::atomic<uint32_t> ringPos[2] = {};
    std::atomic<bool> ringFilled{false};

    // Window accumulation (audio thread), published at each window's end.
    int winFrames = 0, winLen = 2400;
    float accPeak[2][2] = {}, accSq[2][2] = {};
    float accGroup[kSoundGroups] = {};
    float accLim = 1.0f, accNight = 0.0f;
    BiquadFilter meterShelf, meterHp, meterInShelf, meterInHp;
    float meterMs = 0.0f, meterInMs = 0.0f;

    std::atomic<float> mInPeak[2] = {}, mInRms[2] = {}, mOutPeak[2] = {}, mOutRms[2] = {};
    std::atomic<float> mNight{0.0f}, mLimiter{0.0f}, mLeveller{0.0f}, mLoudness{-120.0f}, mLoudnessIn{-120.0f};
    std::atomic<float> mNightLevel{-120.0f}, mNightRef{-120.0f}, mNightGain{0.0f}, mHearMix{1.0f};
    float accHearMix = 1.0f;
    std::atomic<float> mGroup[kSoundGroups] = {};
    std::atomic<bool> mRouted{false};

    void initAnalysis();
    // Into the stage: ring 0 and the input meters.
    void tapIn(const float* x, int n);
    // Out of it: ring 1, the output meters and the loudness; publishes the
    // window once it is full.
    void tapOut(const float* x, int n);

    // The hearing lift on a block, as much of it as the level allows.
    void processHearing(float* x, int n, const OutputConfig::Hearing& h);
    // The test tone, if one plays: ducks the program and adds the tone.
    void processTestTone(float* x, int n);
};

// K-weighting (ITU-R BS.1770): a +4 dB shelf above ~1.7 kHz and a high pass
// at ~38 Hz, as two biquads.
void designKWeighting(int sampleRate, BiquadFilter& shelf, BiquadFilter& hp);

} // namespace broaudio
