#pragma once

// Hearing models: perceptual measurements on standardised scales, and a
// picture of a sound shaped like hearing.
//
//   loudness()     Zwicker loudness per ISO 532-1:2017, both methods: the
//                  stationary method (total loudness N in sone, loudness
//                  level LN in phon, specific loudness N'(z) over 0.1 ..
//                  24 Bark) and the time-varying method (the loudness
//                  envelope N(t), Nmax, N5, and each event's peak), with
//                  sharpness per DIN 45692 (acum) from the specific loudness.
//   cochleagram()  an RGBA image of one or more clips' time-varying specific
//                  loudness N'(z, t): critical-band rate (Bark, labelled in
//                  Hz) against time, colour in sone/Bark, the loudness
//                  envelope N(t) drawn under each clip.
//
// The loudness model is a port of the ISO 532-1:2017 Annex A.4 program
// (third-octave filter bank, core loudness, upper slopes, the nonlinear
// temporal decay and the temporal weighting of total loudness), run at
// 48 kHz: a clip at another rate is resampled first (ear.h resampled()).
//
// Level. The model needs sound pressure, and a clip's samples are numbers.
// LoudnessOptions::fullScaleDbSpl declares what they mean: the sound
// pressure level a sample RMS of 1.0 stands for. The default, 94, treats
// samples as pascals (1.0 = 1 Pa; 94 dB is the sound-calibrator convention
// for 1 Pa, exactly 93.98 dB re 20 uPa), so a sine of amplitude 1 is about
// 91 dB SPL. Game or synth output whose scale has no SPL meaning is
// measured under whatever playback level is declared here; loudness in sone
// depends on that level non-linearly, so state it alongside the numbers.
//
// Pure computation on the calling thread, deterministic, allocating; see
// ear.h. "No value" is NaN.

#include "broaudio/ear/ear.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace broaudio::ear {

// Specific loudness is sampled every 0.1 Bark: bin i holds N'(z) at
// z = (i + 1) * 0.1 Bark, i = 0 .. 239.
inline constexpr int kBarkBins = 240;
inline constexpr double kBarkStep = 0.1;
// ISO 532-1's third-octave bands, 25 Hz .. 12.5 kHz: centre frequency of
// band b is 1000 * 10^((b - 16) / 10) Hz (nominally 25, 31.5, 40, ...).
inline constexpr int kThirdOctaveBands = 28;
// The time-varying method's output step (ISO 532-1 Annex A.4 writes N(t)
// and N'(z, t) at 500 Hz).
inline constexpr double kLoudnessStep = 0.002;

enum class SoundField : uint8_t { Free, Diffuse };

struct LoudnessOptions {
    double fullScaleDbSpl = 94.0;      // SPL of a sample RMS of 1.0 (see above)
    SoundField field = SoundField::Free;
    // Stationary method: seconds at the start left out of the third-octave
    // levels (the Annex A.4 program's "time skip", e.g. 0.2 s to skip a
    // filter's settling on a steady sound). 0 = the whole clip; one
    // that leaves nothing makes the stationary fields NaN.
    double timeSkip = 0.0;
    // Find events (transcribe()'s onsets) and report each one's peak.
    bool events = true;
};

// One event's loudness: an event is transcribe()'s (its onset to the next
// onset, or the clip's end), with the default TranscriptOptions.
struct LoudnessEvent {
    double onsetTime = 0;   // transcribe()'s onset, s
    double endTime = 0;     // the next onset or the clip's end, s
    double peakTime = 0;    // where N(t) peaks within the span
    double nMax = 0;        // that peak, sone
    double lnMax = 0;       // its loudness level, phon
    double sharpness = NAN; // DIN 45692 sharpness of N'(z) at peakTime, acum
    // How the loudness moves, in half-loudness terms (half of nMax is
    // 10 phon down). Times are linear between 2 ms steps; NaN when the
    // level is not reached within the span. The model's own temporal
    // weighting (a 3.5 ms and a 70 ms low-pass on total loudness) puts a
    // floor under each, so read them against the floors noted.
    //   riseTime   N(t) from 10% to 50% of nMax on the way up: about 6 ms
    //              for a tone switched on dead, over 0.1 s for a swell.
    //   fallTime   from the peak down to 50%: about 30 ms when the sound
    //              stops dead, longer the longer it rings (0.39 s for a
    //              tone decaying with a 0.3 s time constant).
    //   decayTime  from the peak down to 10%: about 0.13 s for a sustained
    //              sound stopped dead (the 70 ms weighting; a click too
    //              short to charge it reads less, ~70 ms for a ball hitting
    //              concrete), and well above that for a ring.
    double riseTime = NAN;
    double fallTime = NAN;
    double decayTime = NAN;
};

struct LoudnessReport {
    double fullScaleDbSpl = 94.0;
    SoundField field = SoundField::Free;
    double duration = 0;   // of the clip, s

    // Stationary method (ISO 532-1 section 5), from the clip's mean square
    // per third-octave band after timeSkip. Meant for steady sounds; for a
    // single impact it reads the impact's energy spread over the clip's
    // whole length (trailing silence lowers it), so use Nmax there.
    double n = NAN;          // total loudness N, sone
    double ln = NAN;         // loudness level LN, phon
    double sharpness = NAN;  // DIN 45692, acum
    std::array<double, kThirdOctaveBands> thirdOctaveDb{};  // the band levels it used, dB SPL
    std::vector<float> specific;  // N'(z), sone/Bark, kBarkBins values

    // Time-varying method (ISO 532-1 section 6). N(t) every kLoudnessStep
    // seconds; frame k is time k * kLoudnessStep.
    std::vector<float> envelope;  // N(t), sone
    double nMax = NAN;            // the largest N(t), sone
    double nMaxTime = NAN;        // where, s
    double lnMax = NAN;           // its loudness level, phon
    // N5: the loudness exceeded 5% of the time, over every frame of the
    // clip, as the Annex A.4 program computes it (the mean of the two
    // sorted values around the 95% rank). Silence around the sound counts,
    // so it reads lower the more of the clip is silent.
    double n5 = NAN;
    double ln5 = NAN;
    double sharpnessAtMax = NAN;     // of N'(z) at nMaxTime, acum
    std::vector<float> specificAtMax;  // N'(z) at nMaxTime, kBarkBins values
    // N'(z, t): frames x kBarkBins, frame-major, the same frames as
    // envelope. N'(z, t) is the model's specific loudness after its
    // nonlinear temporal decay; the 3.5 ms / 70 ms temporal weighting
    // applies to total loudness only, so the Bark integral of a frame is
    // not exactly envelope[k].
    std::vector<float> specificTime;
    int frames = 0;

    std::vector<LoudnessEvent> events;

    // A summary, one line for the clip (on one line; "-" for no value) and
    // one per event:
    //   loudness free field, 1.0 = 94 dB SPL: N <sone> sone (<phon> phon), S <acum> acum;
    //   Nmax <sone> sone (<phon> phon) at <t>s, N5 <sone> sone, S(Nmax) <acum> acum
    //   event t=<onset>s Nmax <sone> sone (<phon> phon) at <t>s rise <ms|s> fall <ms|s> decay <ms|s> S <acum> acum
    std::string text;
};

LoudnessReport loudness(const Clip& clip, const LoudnessOptions& opts = LoudnessOptions{});

// The stationary method from given third-octave band levels (dB SPL,
// 25 Hz .. 12.5 kHz), as Annex A.4 accepts them: N, LN, N'(z) and
// sharpness; the time-varying fields stay empty.
LoudnessReport loudnessFromThirdOctaveLevels(const std::array<double, kThirdOctaveBands>& levelsDb,
                                             SoundField field = SoundField::Free);

// Loudness level in phon of a loudness in sone, as Annex A.4 converts it:
// 40 + 10 log2(N) from 1 sone, 40 (N + 0.0005)^0.35 below (at least 3).
double soneToPhon(double sone);

// DIN 45692 sharpness, acum, of a specific loudness pattern (kBarkBins
// values, sone/Bark): S = 0.11 * sum(N'(z) g(z) z dz) / sum(N'(z) dz) over
// the 0.1 Bark bins, g(z) = 1 up to 15.8 Bark and
// 0.15 e^(0.42 (z - 15.8)) + 0.85 above. NaN when the pattern's total
// (the denominator) is under 0.1 sone.
double sharpnessDin45692(const float* specific);

// Critical-band rate and frequency on the model's own axis: the upper edges
// of its 20 critical bands (Annex A.4's ZUP, 0.9 .. 23.6 Bark) against the
// upper edges of the third-octave bands that feed them (90 Hz .. 14.1 kHz),
// log-interpolated in between, from 0 Bark at the 25 Hz band's lower edge
// (22.4 Hz). This is the axis the cochleagram labels in Hz.
double barkToHz(double bark);
double hzToBark(double hz);

enum class TimeScale : uint8_t { Linear, Log };

struct CochleagramOptions {
    int width = 800;          // plot area of each panel, pixels
    int height = 240;         // Bark axis (240 = one row per 0.1 Bark bin)
    int envelopeHeight = 72;  // the N(t) strip under each panel (0 = none)
    bool stacked = true;      // clips one above another (false: side by side)
    TimeScale timeScale = TimeScale::Linear;
    double logStart = 0.005;  // a Log axis's left edge, s
    // NaN: each clip's time runs from its start. A number: each clip is cut to
    // start this many seconds before its first event's onset (transcribe()), so
    // clips whose hits land at different times line up, and a Log axis reads
    // time since the hit.
    double fromOnset = NAN;
    // Top of the colour scale, sone/Bark; NaN = the largest N'(z, t) of all
    // clips. Linear in sone/Bark from 0 (silence) up.
    double maxSpecific = NAN;
    double maxLoudness = NAN; // top of the N(t) strips, sone; NaN = the largest N(t)
    int fontScale = 2;
    LoudnessOptions loudness;  // calibration and sound field (events unused)
};

struct CochleagramPanel {
    std::string label;
    int x = 0, y = 0, width = 0, height = 0;  // the N'(z, t) plot area
    int envelopeY = 0, envelopeHeight = 0;    // the N(t) strip (same x and width)
    double duration = 0;
    double nMax = NAN, nMaxTime = NAN, n5 = NAN, lnMax = NAN, sharpnessAtMax = NAN;
};

struct CochleagramImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;  // width * height * 4, row-major, top row first
    double duration = 0;        // the shared time axis spans 0 (logStart on a Log axis) .. duration
    double maxSpecific = 0;     // the colour scale's top, sone/Bark
    double maxLoudness = 0;     // the N(t) strips' top, sone
    std::vector<CochleagramPanel> panels;
};

// All clips share one time axis (the longest clip's duration; a shorter
// clip's panel is hatched after its end), the Bark axis and one colour
// scale, so panels compare directly. `labels` (optional, may be shorter)
// title each panel, followed by its Nmax, N5 and sharpness.
CochleagramImage cochleagram(const std::vector<const Clip*>& clips, const std::vector<std::string>& labels,
                             const CochleagramOptions& opts = CochleagramOptions{});

} // namespace broaudio::ear
