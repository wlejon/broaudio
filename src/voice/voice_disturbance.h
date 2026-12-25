#pragma once

// What is neither the voice nor steady noise, each told by what it is like:
// a key's click by its suddenness, feedback by a lone tone that stays, wind by
// a rumble far over the voice's own bass, a room by how slowly sound dies in
// it. VoiceFilter (voice_filter.h) takes them out with the one gain it has.
//
// All of them see the power spectrum of each block, windowed over it and the
// block before. None allocates.

#include "real_fft.h"

#include <cstdint>

namespace broaudio::voice {

// Power per bin of a sound at -110 dBFS.
inline constexpr float kTiny = kFft * 1e-11f;

// Keys, mouse buttons, a pen on the table: the whole spectrum at once, out of
// nothing, for some 20 ms. A consonant is like that too, so while somebody
// speaks less is taken and nothing of the voice's lower half; and what goes on
// for longer is let through.
class Clicks {
public:
    void reset() { *this = {}; }
    // `in` is the new block as sound. True while there is one: then gain().
    bool update(const float* in, const float* power, const float* noise, bool speech);
    float gain(int k) const { return gain_[k]; }

private:
    static constexpr int kParts = 8;            // of a block: 0.7 ms each
    static constexpr int kBefore = 2 * kParts;
    static constexpr int kLasts = 5;            // blocks

    float before_[kBefore] = {};                // energy of the parts before
    int at_ = 0;
    float was_ = 0.0f;                          // the last sample
    float usual_[kBins] = {};
    float gain_[kBins] = {};
    int left_ = 0;
};

// Acoustic feedback: one bin far over all others, without harmonics, for more
// than a quarter of a second. Taken out for two seconds, then let back slowly.
class Howl {
public:
    Howl() { reset(); }
    void reset();
    void update(const float* power);
    float gain(int k) const { return gain_[k]; }
    bool found() const { return found_; }

private:
    float gain_[kBins];
    int16_t seen_[kBins], next_[kBins], hold_[kBins];
    bool found_ = false;
};

// Wind on the microphone: how much of the lowest bins is it, and what that
// leaves in those above them, falling steeply. An "oo" or a hum with closed
// lips has the same spectrum, but a period; wind has none.
class Wind {
public:
    void reset() { *this = {}; }
    // `in` is the new block as sound.
    void update(const float* in, const float* power);
    float power(int k) const { return k < kReach ? wind_[k] : 0.0f; }

private:
    float voiced(const float* in);

    static constexpr int kReach = 17;           // 1.5 kHz
    static constexpr int kDecimate = 16;        // to 3 kHz
    static constexpr int kLeastLag = 12, kMostLag = 50, kCompared = 150;
    static constexpr int kSound = kMostLag + kCompared;
    float sound_[kSound] = {};
    float low_ = 0.0f, middle_ = 0.0f, voiced_ = 0.0f, strength_ = 0.0f;
    float wind_[kReach] = {};
};

// The late sound of a room: a share of what was there 48 ms ago. No sound falls
// faster in a room than the room lets it, so the fastest fall of the last
// seconds is the share; a dry voice falls at once and loses nothing.
//
// What is steady it tells by itself, by the least a band had. The noise that
// VoiceFilter follows will not do: among sound that dies away slowly it stands
// near what is left at the end of each pause, and a fall that far is rare.
class LateSound {
public:
    void reset() { *this = {}; }
    void update(const float* power);
    float power(int k) const { return late_[k]; }
    // Takes just that power out, by bands: 1 where there is none. For after update().
    float gain(int k) const { return gain_[k]; }

private:
    static constexpr int kLate = 9;             // blocks
    static constexpr int kBands = 10;
    static constexpr int kWindow = 560;         // blocks: 3 s

    float smooth_[kBins] = {};
    float past_[kLate][kBins] = {};
    int at_ = 0, blocks_ = 0;
    float least_[kBands] = {}, leastWas_[kBands] = {};
    int heard_[kBands] = {}, heardWas_[kBands] = {};
    float lowest_[kBands] = {}, lowestWas_[kBands] = {};    // a band's power, of this window and the last
    bool first_ = true;                                     // window
    float late_[kBins] = {}, gain_[kBins] = {};
};

} // namespace broaudio::voice
