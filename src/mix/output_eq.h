#pragma once

// The output stage's equalizer (output_stage.h): any EqCurve on a stereo
// block, its changes glided over one block so a drag never clicks.

#include "broaudio/mix/output_stage.h"

#include <algorithm>
#include <cmath>

namespace broaudio::out {

struct Coeffs {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    bool identity() const { return b0 == 1.0f && b1 == 0.0f && b2 == 0.0f && a1 == 0.0f && a2 == 0.0f; }
};

// A band as up to kSections biquad sections (a 48 dB/oct cut is four); the
// rest identity. An off band is all identity.
inline constexpr int kSections = 4;
void designBand(const EqBand& band, int sampleRate, Coeffs (&out)[kSections]);

// |H| in dB of a section at frequency f.
float sectionDb(const Coeffs& c, int sampleRate, float f);

inline float dbToLin(float db) { return std::pow(10.0f, db * 0.05f); }
inline float linToDb(float lin) { return 20.0f * std::log10(std::max(lin, 1e-12f)); }

class Eq {
public:
    // Take up a curve; an off one goes flat. Glided across the next
    // process() (numFrames frames), then exact.
    void set(const EqCurve& curve, int sampleRate, int numFrames);
    // Flat and settled: process() would change nothing.
    bool idle() const { return idle_; }
    void process(float* stereo, int numFrames);
    void reset();

private:
    struct Section {
        BiquadFilter f;
        EqChannel ch = EqChannel::Both;
        bool live = false;      // not identity, or gliding
    };
    static constexpr int kMax = EqCurve::kMaxBands * kSections;
    Section s_[kMax];
    int used_ = 0;              // sections [0, used_) may be live
    float preamp_ = 1.0f, preampTarget_ = 1.0f;
    bool gliding_ = false;
    bool idle_ = true;
};

} // namespace broaudio::out
