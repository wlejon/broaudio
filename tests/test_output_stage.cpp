// The output stage (mix/output_stage.h): measured through the engine's
// stereo recording of what goes to the device.

#include "test_harness.h"
#include "broaudio/engine.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace broaudio;

namespace {

constexpr float kSr = 44100.0f;

struct Rig {
    Engine e;
    int voice = -1;
    Rig(float freq, float gain = 0.5f, float pan = 0.0f) {
        e.initHeadless();
        e.setMasterGain(1.0f);
        e.setLimiterEnabled(false);
        voice = e.createVoice();
        e.setWaveform(voice, Waveform::Sine);
        e.setFrequency(voice, freq);
        e.setGain(voice, gain);
        e.setVoicePan(voice, pan);
        e.startVoice(voice, 0.0);
        e.renderBlock(4800);
    }
    // Interleaved stereo of the next `seconds`, after `settle` seconds.
    std::vector<float> take(float seconds, float settle = 0.25f) {
        e.renderBlock(static_cast<int>(settle * kSr));
        e.startRecording(2, seconds + 1.0);
        e.renderBlock(static_cast<int>(seconds * kSr));
        e.stopRecording();
        return e.getRecordBuffer();
    }
};

float rmsDb(const std::vector<float>& x, int ch) {
    double s = 0.0;
    size_t n = 0;
    for (size_t i = static_cast<size_t>(ch); i < x.size(); i += 2) { s += double(x[i]) * x[i]; ++n; }
    return n ? static_cast<float>(10.0 * std::log10(std::max(s / double(n), 1e-20))) : -200.0f;
}

float peakAbs(const std::vector<float>& x) {
    float p = 0.0f;
    for (float v : x) p = std::max(p, std::fabs(v));
    return p;
}

EqBand band(EqBandType t, float f, float g = 0.0f, float q = 0.707f, int slope = 12, EqChannel ch = EqChannel::Both) {
    EqBand b;
    b.type = t; b.freq = f; b.gainDb = g; b.q = q; b.slope = slope; b.channel = ch;
    return b;
}

} // namespace

TEST(default_config_leaves_groups_unrouted) {
    Rig r(440.0f);
    r.take(0.1f);
    ASSERT_FALSE(r.e.output().meters().groupsRouted);
    PASS();
}

TEST(identity_config_is_bit_exact) {
    Rig a(440.0f), b(440.0f);
    b.e.output().setConfig([] { OutputConfig c; c.limiter.on = false; return c; }());
    const auto x = a.take(0.2f), y = b.take(0.2f);
    ASSERT_EQ(x.size(), y.size());
    for (size_t i = 0; i < x.size(); ++i) ASSERT_TRUE(x[i] == y[i]);
    PASS();
}

TEST(group_volume_scales_its_sounds_only) {
    Rig r(440.0f);
    const float before = rmsDb(r.take(0.2f), 0);
    r.e.setVoiceGroup(r.voice, SoundGroup::Music);
    r.e.output().edit([](OutputConfig& c) { c.groups[0].volume = 0.5f; });
    ASSERT_NEAR(rmsDb(r.take(0.2f), 0) - before, -6.02f, 0.1f);
    // An effect (the voice's default) is untouched by music's volume.
    r.e.setVoiceGroup(r.voice, SoundGroup::Effects);
    ASSERT_NEAR(rmsDb(r.take(0.2f), 0) - before, 0.0f, 0.05f);
    PASS();
}

TEST(group_mute_silences) {
    Rig r(440.0f);
    r.e.output().edit([](OutputConfig& c) { c.groups[1].muted = true; });
    ASSERT_LT(peakAbs(r.take(0.2f)), 1e-4f);
    PASS();
}

TEST(bus_group_applies_where_it_feeds_master) {
    Rig r(440.0f);
    const float before = rmsDb(r.take(0.2f), 0);
    const int bus = r.e.createBus();
    r.e.setVoiceBus(r.voice, bus);
    r.e.setBusGroup(bus, SoundGroup::Voice);
    r.e.output().edit([](OutputConfig& c) { c.groups[2].volume = 0.25f; });
    ASSERT_NEAR(rmsDb(r.take(0.2f), 0) - before, -12.04f, 0.15f);
    PASS();
}

TEST(group_eq_low_cut) {
    Rig r(100.0f);
    const float before = rmsDb(r.take(0.2f), 0);
    r.e.output().edit([](OutputConfig& c) {
        c.groups[1].eq.on = true;
        c.groups[1].eq.add(band(EqBandType::LowCut, 1000.0f, 0, 0.707f, 24));
    });
    // Two octaves and more below a 24 dB/oct cut: well over 60 dB down.
    ASSERT_LT(rmsDb(r.take(0.3f), 0) - before, -60.0f);
    PASS();
}

TEST(tone_bell_matches_response) {
    Rig r(1000.0f);
    const float before = rmsDb(r.take(0.2f), 0);
    EqCurve tone;
    tone.on = true;
    tone.add(band(EqBandType::Bell, 1000.0f, 6.0f, 1.0f));
    tone.add(band(EqBandType::HighShelf, 4000.0f, -3.0f));
    r.e.output().edit([&](OutputConfig& c) { c.tone = tone; });
    const float measured = rmsDb(r.take(0.3f), 0) - before;
    const float f = 1000.0f;
    float l = 0, rr = 0;
    OutputStage::response(tone, 48000, &f, 1, &l, &rr);
    ASSERT_NEAR(measured, l, 0.1f);
    ASSERT_NEAR(l, 6.0f, 0.3f);
    PASS();
}

TEST(steep_cut_response_slopes) {
    EqCurve c;
    c.on = true;
    c.add(band(EqBandType::HighCut, 1000.0f, 0, 0.707f, 48));
    const float f[2] = {1000.0f, 2000.0f};
    float l[2], r[2];
    OutputStage::response(c, 48000, f, 2, l, r);
    ASSERT_NEAR(l[0], -3.01f, 0.2f);          // Butterworth: -3 dB at the corner
    ASSERT_NEAR(l[1] - l[0], -45.0f, 4.0f);    // ~48 dB an octave on
    PASS();
}

TEST(hearing_left_ear_only) {
    Rig r(1000.0f);
    const auto x0 = r.take(0.2f);
    r.e.output().edit([](OutputConfig& c) { c.hearing.on = true; c.hearing.left[3] = 12.0f; });   // 1 kHz
    const auto x1 = r.take(0.3f);
    ASSERT_NEAR(rmsDb(x1, 0) - rmsDb(x0, 0), 12.0f, 0.4f);
    ASSERT_NEAR(rmsDb(x1, 1) - rmsDb(x0, 1), 0.0f, 0.05f);
    r.e.output().edit([](OutputConfig& c) { c.hearing.strength = 0.5f; });
    ASSERT_NEAR(rmsDb(r.take(0.3f), 0) - rmsDb(x0, 0), 6.0f, 0.4f);
    PASS();
}

TEST(hearing_half_octave_bands) {
    // 3 and 6 kHz sit between 2, 4 and 8 kHz: a lift at 3 kHz is there at
    // 3 kHz and mostly gone an octave away.
    Rig at(3000.0f), away(1500.0f);
    const float a0 = rmsDb(at.take(0.2f), 0), b0 = rmsDb(away.take(0.2f), 0);
    auto lift = [](OutputConfig& c) { c.hearing.on = true; c.hearing.left[5] = c.hearing.right[5] = 12.0f; };
    at.e.output().edit(lift);
    away.e.output().edit(lift);
    ASSERT_NEAR(rmsDb(at.take(0.3f), 0) - a0, 12.0f, 0.5f);
    ASSERT_LT(rmsDb(away.take(0.3f), 0) - b0, 3.0f);
    PASS();
}

TEST(hearing_compress_spares_loud_moments) {
    // compress 1: a quiet sound gets the whole lift, a loud one almost none.
    auto lifted = [](float gain) {
        Rig r(1000.0f, gain);
        // A voice at 0.05 plays near -32 dBFS: master 2 and the group at 4
        // (+18 dB) bring it near -14 dBFS rms.
        r.e.setMasterGain(2.0f);
        r.e.output().edit([](OutputConfig& c) { c.groups[static_cast<int>(SoundGroup::Effects)].volume = 4.0f; });
        const float before = rmsDb(r.take(0.2f), 0);
        r.e.output().edit([](OutputConfig& c) {
            c.hearing.on = true; c.hearing.compress = 1.0f;
            c.hearing.left[3] = c.hearing.right[3] = 12.0f;
        });
        return rmsDb(r.take(0.3f, 0.5f), 0) - before;
    };
    ASSERT_NEAR(lifted(0.0001f), 12.0f, 0.5f);   // near -68 dBFS
    ASSERT_LT(lifted(0.05f), 1.5f);               // near -14 dBFS
    PASS();
}

TEST(test_tone_in_one_ear_over_silence) {
    Rig r(440.0f);
    const float program = rmsDb(r.take(0.2f), 0);
    OutputStage::TestTone t;
    t.on = true; t.freq = 2000.0f; t.levelDb = -30.0f; t.ear = 1; t.pulsed = false;
    r.e.output().setTestTone(t);
    const auto x = r.take(0.3f, 0.2f);
    ASSERT_LT(rmsDb(x, 0), -80.0f);                   // the program is silent, the left ear too
    ASSERT_NEAR(rmsDb(x, 1), -30.0f - 3.01f, 0.3f);    // a -30 dBFS peak sine in the right
    t.on = false;
    r.e.output().setTestTone(t);
    const auto y = r.take(0.3f, 0.2f);
    ASSERT_NEAR(rmsDb(y, 0), program, 0.05f);         // the program is back, the tone gone
    ASSERT_NEAR(rmsDb(y, 1), program, 0.05f);
    PASS();
}

TEST(night_law_follows_its_amounts) {
    OutputConfig::Night n;
    n.compress = 0.0f; n.lift = 0.0f;
    ASSERT_NEAR(OutputStage::nightGainDb(n, -10.0f, -30.0f), 0.0f, 1e-4f);
    ASSERT_NEAR(OutputStage::nightGainDb(n, -50.0f, -30.0f), 0.0f, 1e-4f);
    n.compress = 1.0f; n.lift = 1.0f;
    ASSERT_LT(OutputStage::nightGainDb(n, -10.0f, -30.0f), -10.0f);   // 20 dB over: down
    ASSERT_GT(OutputStage::nightGainDb(n, -50.0f, -30.0f), 5.0f);     // 20 dB under: up
    ASSERT_NEAR(OutputStage::nightGainDb(n, -30.0f, -30.0f), 0.0f, 0.1f);   // at the reference: the knee's edge
    ASSERT_NEAR(OutputStage::nightGainDb(n, -80.0f, -30.0f), 0.0f, 1e-4f);   // near silence stays
    // No step anywhere: 0.1 dB of level never moves the gain by more than
    // 0.5 dB (the old cut-off at 40 dB under jumped 15).
    float prev = OutputStage::nightGainDb(n, -100.0f, -30.0f), worst = 0.0f;
    for (float lv = -99.9f; lv <= 0.0f; lv += 0.1f) {
        const float g = OutputStage::nightGainDb(n, lv, -30.0f);
        worst = std::max(worst, std::fabs(g - prev));
        prev = g;
    }
    ASSERT_LT(worst, 0.5f);
    PASS();
}

TEST(mono_and_balance) {
    Rig r(440.0f, 0.5f, -1.0f);   // hard left
    const auto x0 = r.take(0.2f);
    ASSERT_LT(rmsDb(x0, 1), rmsDb(x0, 0) - 30.0f);
    r.e.output().edit([](OutputConfig& c) { c.stereo.mono = true; });
    const auto x1 = r.take(0.3f);
    ASSERT_NEAR(rmsDb(x1, 0), rmsDb(x1, 1), 0.01f);
    r.e.output().edit([](OutputConfig& c) { c.stereo.balance = 0.5f; });
    const auto x2 = r.take(0.3f);
    ASSERT_NEAR(rmsDb(x2, 0) - rmsDb(x2, 1), -6.02f, 0.1f);
    PASS();
}

TEST(crossfeed_keeps_centre_feeds_sides) {
    Rig centre(300.0f);
    const float c0 = rmsDb(centre.take(0.2f), 0);
    centre.e.output().edit([](OutputConfig& c) { c.crossfeed.on = true; c.crossfeed.amount = 1.0f; });
    ASSERT_NEAR(rmsDb(centre.take(0.3f), 0) - c0, 0.0f, 0.3f);

    Rig side(300.0f, 0.5f, -1.0f);
    side.e.output().edit([](OutputConfig& c) { c.crossfeed.on = true; c.crossfeed.amount = 1.0f; });
    const auto x = side.take(0.3f);
    // The right ear now hears the left side, low and some dB down.
    ASSERT_GT(rmsDb(x, 1), rmsDb(x, 0) - 12.0f);
    PASS();
}

TEST(instant_limiter_holds_ceiling_without_delay) {
    Rig r(200.0f, 1.0f);
    r.e.setMasterGain(2.0f);
    ASSERT_GT(peakAbs(r.take(0.1f)), 0.12f);
    r.e.setLimiterEnabled(true);
    r.e.setLimiterThreshold(-20.0f);
    r.e.output().edit([](OutputConfig& c) { c.limiter.mode = LimiterMode::Instant; });
    ASSERT_EQ(r.e.limiterLookaheadFrames(), 0);
    const auto x = r.take(0.3f);
    ASSERT_LT(peakAbs(x), 0.1f + 1e-5f);
    ASSERT_LT(r.e.limiterStats().peakReductionDb, -1.0f);
    PASS();
}

TEST(lookahead_limiter_reports_its_delay) {
    Rig r(200.0f);
    r.e.setLimiterEnabled(true);
    r.take(0.05f);
    ASSERT_EQ(r.e.limiterLookaheadFrames(), static_cast<int>(0.005f * static_cast<float>(r.e.sampleRate())));
    PASS();
}

// One stream alternating loud and quiet stretches, 30 dB apart: the gap
// between them, measured over the last pair.
static float loudQuietGap(Rig& r) {
    float loud = 0, quiet = 0;
    for (int k = 0; k < 8; ++k) {
        r.e.setGain(r.voice, 0.9f);
        loud = rmsDb(r.take(0.4f, 0.2f), 0);
        r.e.setGain(r.voice, 0.9f * 0.0316f);
        quiet = rmsDb(r.take(0.4f, 0.2f), 0);
    }
    return loud - quiet;
}

TEST(night_mode_narrows_the_range) {
    Rig plain(440.0f), night(440.0f);
    night.e.output().edit([](OutputConfig& c) { c.night.on = true; c.night.compress = c.night.lift = 0.8f; });
    const float gap0 = loudQuietGap(plain), gap1 = loudQuietGap(night);
    ASSERT_NEAR(gap0, 30.0f, 0.5f);
    ASSERT_LT(gap1, gap0 - 10.0f);
    PASS();
}

TEST(night_mode_leaves_a_steady_mix_alone) {
    Rig r(440.0f, 0.03f);
    const float before = rmsDb(r.take(0.2f), 0);
    r.e.output().edit([](OutputConfig& c) { c.night.on = true; c.night.compress = c.night.lift = 1.0f; });
    // Its own level is its reference: a steady tone, quiet or loud, stays.
    ASSERT_NEAR(rmsDb(r.take(0.5f, 6.0f), 0) - before, 0.0f, 1.0f);
    PASS();
}

TEST(night_mode_does_not_duck_a_sound_starting) {
    // Night mode on before anything plays: a steady tone's first second is
    // its own level, not a loud moment against the silence before it.
    Rig r(440.0f, 0.0f);
    r.e.output().edit([](OutputConfig& c) { c.night.on = true; c.night.compress = c.night.lift = 1.0f; });
    r.e.renderBlock(4800);
    const float off = rmsDb(r.take(0.1f, 0.0f), 0);   // silence
    ASSERT_TRUE(off < -100.0f);
    r.e.setGain(r.voice, 0.5f);
    const float first = rmsDb(r.take(0.6f, 0.05f), 0);
    const float later = rmsDb(r.take(0.5f, 4.0f), 0);
    ASSERT_NEAR(first - later, 0.0f, 1.0f);
    ASSERT_TRUE(r.e.output().meters().nightReductionDb > -1.0f);
    PASS();
}

TEST(leveller_lifts_a_quiet_mix) {
    Rig r(1000.0f, 0.02f);
    const float before = rmsDb(r.take(0.2f), 0);
    r.e.output().edit([](OutputConfig& c) { c.leveller.on = true; c.leveller.targetLufs = -20.0f; c.leveller.maxBoostDb = 12.0f; });
    const float after = rmsDb(r.take(0.5f, 8.0f), 0);
    ASSERT_NEAR(after - before, 12.0f, 0.5f);   // boosted to its limit
    const OutputMeters m = r.e.output().meters();
    ASSERT_NEAR(m.levellerGainDb, 12.0f, 0.5f);
    ASSERT_NEAR(m.loudnessLufs - m.loudnessInLufs, 12.0f, 0.5f);   // loudness in and out
    PASS();
}

TEST(spectrum_finds_the_tone) {
    Rig r(1000.0f);
    r.take(0.2f);
    std::vector<float> db(64);
    ASSERT_TRUE(r.e.output().spectrum(true, db.data(), 64, 20.0f, 20000.0f));
    const int peak = static_cast<int>(std::max_element(db.begin(), db.end()) - db.begin());
    const float f0 = 20.0f * std::pow(1000.0f, static_cast<float>(peak) / 64.0f);
    const float f1 = 20.0f * std::pow(1000.0f, static_cast<float>(peak + 1) / 64.0f);
    ASSERT_TRUE(f0 <= 1000.0f && 1000.0f <= f1);
    PASS();
}

TEST(watched_groups_meter_at_identity) {
    Rig r(440.0f);
    r.e.output().watchGroups(true);
    r.e.setVoiceGroup(r.voice, SoundGroup::Ambience);
    r.take(0.2f);
    const OutputMeters m = r.e.output().meters();
    ASSERT_TRUE(m.groupsRouted);
    ASSERT_GT(m.groupPeak[3], 0.01f);
    ASSERT_LT(m.groupPeak[0], 1e-6f);
    PASS();
}

int main() { return runAllTests(); }
