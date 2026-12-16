#pragma once

// The output stage: everything between the mix and the device that belongs
// to the listener rather than to the app. Sound groups (music, effects,
// voice, ambience, interface) each with a volume and an equalizer, then on
// the whole mix a correction curve for the headphones or speakers, a tone
// equalizer, hearing compensation per ear, stereo controls, headphone
// crossfeed, night mode, a loudness leveller, an output gain and the final
// limiter, with meters and spectra of what goes in and what comes out.
//
// Every stage is a minimum-phase IIR or a sample-by-sample gain, so none
// adds delay; only the limiter's lookahead mode does (5 ms), and it reports
// it. The default OutputConfig is the identity: the stage passes the mix
// through untouched (bit for bit while the groups are at unity) apart from
// the limiter, which keeps broaudio's long-standing lookahead behaviour.
//
// Threading: setConfig()/config()/meters()/spectrum() on any control thread;
// beginBlock()/groupBuffer()/mixGroups()/process() on the audio thread only,
// inside the engine's RCU read scope.

#include "broaudio/atomic_shared_ptr.h"
#include "broaudio/dsp/biquad.h"
#include "broaudio/dsp/limiter.h"
#include "broaudio/rcu.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace broaudio {

struct LimiterStats;

// Where a sound belongs for the listener's volume and equalizer. A sound or
// bus never tagged is an effect.
enum class SoundGroup : uint8_t { Music, Effects, Voice, Ambience, Interface };
inline constexpr int kSoundGroups = 5;
const char* soundGroupName(SoundGroup g);
bool parseSoundGroup(std::string_view name, SoundGroup& out);

enum class EqBandType : uint8_t { Bell, LowShelf, HighShelf, LowCut, HighCut, Notch, BandPass };
enum class EqChannel : uint8_t { Both, Left, Right, Mid, Side };
const char* eqBandTypeName(EqBandType t);
bool parseEqBandType(std::string_view name, EqBandType& out);
const char* eqChannelName(EqChannel c);
bool parseEqChannel(std::string_view name, EqChannel& out);

struct EqBand {
    bool on = true;
    EqBandType type = EqBandType::Bell;
    EqChannel channel = EqChannel::Both;
    float freq = 1000.0f;   // Hz
    float gainDb = 0.0f;    // bell and shelves
    // Bell, notch and band pass: width; shelves: the steepness of the step;
    // a 12 dB/oct cut: its resonance (0.707 is flat). Steeper cuts are
    // Butterworth and ignore it.
    float q = 0.707f;
    int slope = 12;         // cuts: 6, 12, 18, 24, 36 or 48 dB/oct
};

struct EqCurve {
    static constexpr int kMaxBands = 24;
    bool on = false;
    float preampDb = 0.0f;
    int count = 0;
    std::array<EqBand, kMaxBands> bands{};

    bool add(const EqBand& b) {
        if (count >= kMaxBands) return false;
        bands[static_cast<size_t>(count++)] = b;
        return true;
    }
    // Does it change anything: on, with a preamp or a band that does.
    bool shapes() const;
};

struct OutputGroup {
    float volume = 1.0f;
    bool muted = false;
    EqCurve eq;
};

// How the limiter works: Instant adds no delay (its gain drops on the sample
// that needs it); Lookahead delays the output 5 ms to ramp the gain down
// ahead of each peak, which is cleaner under heavy overload.
enum class LimiterMode : uint8_t { Instant, Lookahead };

struct OutputConfig {
    // Audiogram frequencies of the hearing compensation, one band each.
    static constexpr int kHearingBands = 9;
    static constexpr float kHearingHz[kHearingBands] = {125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f,
                                                        3000.0f, 4000.0f, 6000.0f, 8000.0f};

    std::array<OutputGroup, kSoundGroups> groups{};
    EqCurve correction;   // the headphones' or speakers' correction
    EqCurve tone;         // the listener's taste

    // Hearing compensation: a lift per ear at each audiogram frequency, each
    // band as wide as the gaps to its neighbours.
    struct Hearing {
        bool on = false;
        float left[kHearingBands] = {};    // dB at kHearingHz, -12..+24
        float right[kHearingBands] = {};
        float strength = 1.0f;             // 0..1, scales every band
        // 0..1: how much less of the lift loud moments get. A loss raises the
        // quietest sound heard more than a loud one's loudness, so the lift
        // matters most to quiet sound; at 1 a moment at -10 dBFS gets none.
        float compress = 0.0f;
    } hearing;

    struct Stereo {
        float balance = 0.0f;   // -1 all left .. +1 all right
        float width = 1.0f;     // 0 mono .. 1 as mixed .. 2 wider
        bool mono = false;
        bool swap = false;
    } stereo;

    // Headphone crossfeed: some of each side, low-passed and delayed as the
    // head would, fed to the other ear, so hard-panned sound stops sitting
    // inside one ear. Centred sound is unchanged.
    struct Crossfeed {
        bool on = false;
        float amount = 0.5f;    // 0 slight .. 1 strong
    } crossfeed;

    // Night mode: loud moments brought down and quiet ones up, judged
    // against the mix's own running level, so it works the same on a quiet
    // app as on a loud one.
    struct Night {
        bool on = false;
        float compress = 0.5f;  // 0 none .. 1 strong: how far loud moments come down
        float lift = 0.5f;      // 0 none .. 1 strong: how far quiet ones come up
        float attackMs = 10.0f; // how fast it acts on a loud moment (1..200)
        float releaseMs = 300.0f; // how fast it lets go (20..3000)
        float windowS = 3.0f;   // how long it listens to judge the mix's level (0.5..20)
    } night;

    // Loudness leveller: slowly steers the mix toward a loudness, so one app
    // or scene is not much louder than the next.
    struct Leveller {
        bool on = false;
        float targetLufs = -20.0f;
        float maxBoostDb = 12.0f;
        float maxCutDb = 12.0f;
        float speed = 1.0f;     // 0.25..4: 1 moves at most 3 dB/s up, 8 dB/s down
    } leveller;

    float outputGainDb = 0.0f;

    // Whether it limits, and where, is the app's (Engine::setLimiter*); how
    // is the listener's.
    struct Limit {
        bool on = true;
        LimiterMode mode = LimiterMode::Lookahead;
        float ceilingDb = -6.0f;
        float releaseMs = 50.0f;
    } limiter;

    // Are the groups the identity (unity, unmuted, no equalizer)? Then sounds
    // go straight to the master bus as they always have.
    bool groupsIdentity() const;
};

// The hearing compensation as an EqCurve: one bell per ear at each audiogram
// frequency, as wide as the gaps to its neighbours, scaled by strength (the
// curve the stage applies to quiet sound; compress gives loud sound less).
EqCurve hearingCurve(const OutputConfig::Hearing& h);

struct OutputMeters {
    // Linear, over the last ~50 ms: into the stage (the master bus after the
    // master gain) and out of it (what the device gets).
    float inPeak[2] = {}, inRms[2] = {};
    float outPeak[2] = {}, outRms[2] = {};
    float nightReductionDb = 0.0f;     // <= 0
    float limiterReductionDb = 0.0f;   // <= 0
    float levellerGainDb = 0.0f;
    float loudnessLufs = -120.0f;      // momentary (400 ms), out
    float loudnessInLufs = -120.0f;    // momentary, in
    // Night mode's view, while it runs: the moment's level and the mix's
    // running level it judges against, dBFS (-120 before any sound).
    float nightLevelDb = -120.0f;
    float nightRefDb = -120.0f;
    float nightGainDb = 0.0f;          // what it does now: down negative, up positive
    // The hearing lift's share now, 0..1 (below 1 while compress turns a
    // loud moment's down).
    float hearingMix = 1.0f;
    // Each group's peak over the last ~50 ms, while groups are routed.
    float groupPeak[kSoundGroups] = {};
    bool groupsRouted = false;
};

class OutputStage {
public:
    OutputStage();
    ~OutputStage();
    OutputStage(const OutputStage&) = delete;
    OutputStage& operator=(const OutputStage&) = delete;

    // Control thread, before the device starts.
    void init(int sampleRate, int maxFrames, RcuDomain& rcu);

    // --- Control thread ---
    void setConfig(const OutputConfig& cfg);
    OutputConfig config() const;
    // Change part of the config in place (no other edit lands between the
    // read and the write).
    void edit(const std::function<void(OutputConfig&)>& fn);
    // Route the groups through their sums even at identity, so their meters
    // read (the settings panel asks while it is open).
    void watchGroups(bool on) { watchGroups_.store(on, std::memory_order_relaxed); }

    OutputMeters meters() const;
    LimiterStats limiterStats() const;
    void resetLimiterStats();
    double lookaheadSeconds() const;
    int lookaheadFrames() const;
    // The spectrum of the last ~85 ms going in (post = false) or out, in dB
    // (0 dB = a full-scale sine), into `bins` log-spaced bands from minHz to
    // maxHz. False before any audio.
    bool spectrum(bool post, float* outDb, int bins, float minHz, float maxHz) const;
    int sampleRate() const { return sampleRate_; }

    // A test tone for a hearing test, mixed in after the listener's chain
    // and before the limiter, while the program goes silent. It is shaped
    // only by the correction curve (so it reaches the ear as the headphones
    // were measured), never by the tone, hearing or stereo settings.
    struct TestTone {
        bool on = false;
        float freq = 1000.0f;   // Hz
        float levelDb = -40.0f; // dBFS, peak
        int ear = 0;            // -1 left, 0 both, 1 right
        bool pulsed = true;     // 200 ms on, 200 ms off, which is easier to hear near threshold
    };
    void setTestTone(const TestTone& t);

    // Night mode's gain, in dB, for a moment at levelDb when the mix's
    // running level is refDb (the law it applies before attack and release
    // smooth it): negative brings it down, positive brings it up.
    static float nightGainDb(const OutputConfig::Night& night, float levelDb, float refDb);

    // The magnitude response of a curve, preamp included, at each frequency:
    // what the left and the right channel get (they differ only by bands on
    // one side). An off curve is flat.
    static void response(const EqCurve& curve, int sampleRate, const float* freqs, int n,
                         float* leftDb, float* rightDb);

    // --- Audio thread ---
    // Takes up the current config; clears the group sums when routed.
    void beginBlock(int numFrames);
    bool routing() const { return routing_; }
    // The sum a group's sound goes to instead of the master bus (routing()).
    float* groupBuffer(int group);
    // Each group's sum through its equalizer and volume into the master bus.
    void mixGroups(float* master, int numFrames);
    // The whole-mix chain on the device's stereo block, in place.
    void process(float* stereo, int numFrames);

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
    int sampleRate_ = 48000;
    bool routing_ = false;
    std::atomic<bool> watchGroups_{false};
};

} // namespace broaudio
