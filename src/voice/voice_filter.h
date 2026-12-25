#pragma once

// What is left after the echo canceller: the echo it did not take, noise, and
// what voice_disturbance.h tells of (clicks, feedback, wind, the late sound of
// the room). They are put into one gain per frequency and block.
//
// Remaining echo is told by its coupling: how much of the far sound's power
// (EchoCanceller::echoablePower) is found in the error at best. That follows a
// fall at once and a rise slowly, so somebody speaking here is not taken for
// echo. Noise is what stays the same: its power is followed by the chance that
// a bin holds speech. The gain is the log-spectral amplitude estimator's,
// weighed against a floor by how likely speech is there, by the bins around it
// and the block before (Cohen's OM-LSA): so the noise that stays is even, and a
// room is not taken away altogether, which sounds broken. Under echo
// the floor is far lower and the room's noise is put back in its place.

#include "real_fft.h"
#include "voice_disturbance.h"

#include <cstdint>

namespace broaudio::voice {

class VoiceFilter {
public:
    VoiceFilter();
    void reset();

    struct Echo {
        const float* echoable = nullptr;    // kBins; null: no far sound
        bool changed = false;               // what is known of the remainder is out of date
    };
    // One block; `out` is `in` a block later. `mic` is the sound before the
    // canceller, aligned with `in`.
    void process(const float* in, const float* mic, const Echo& echo, bool takeEcho, bool takeNoise, float* out);

    // Of the last block: mean square of the noise as it comes out; whether
    // someone here is speaking; and how much of what came in was echo, 0..1.
    float noiseOut() const { return noiseOut_; }
    bool speech() const { return speech_; }
    float echoShare() const { return echoShare_; }
    bool howling() const { return howl_.found(); }

private:
    void followNoise(const float* echoPower, bool roomKnown);
    void findAbsent();
    float noiseGain(int k, float unwanted, float floor, bool weigh);
    float random();

    RealFft fft_;
    float window_[kFft] = {};
    float inWas_[kBlock] = {}, micWas_[kBlock] = {}, tail_[kBlock] = {};
    float time_[kFft] = {};
    float re_[kBins] = {}, im_[kBins] = {}, micRe_[kBins] = {}, micIm_[kBins] = {};
    float power_[kBins] = {};
    float errorSmooth_[kBins] = {}, micSmooth_[kBins] = {}, farSmooth_[kBins] = {};
    float coupling_[kBins] = {}, couplingMic_[kBins] = {};
    float echo_[kBins] = {};
    float noise_[kBins] = {}, present_[kBins] = {};
    float clean_[kBins] = {};               // the last block's estimate, over its noise
    float gain_[kBins] = {};
    float over_[kBins] = {};                // the prior ratio, over some blocks
    float absent_[kBins] = {};              // how likely no speech is, before looking
    Clicks clicks_;
    Howl howl_;
    Wind wind_;
    LateSound room_;
    int heard_ = 0;
    int speechHold_ = 0;
    uint32_t seed_ = 1;
    float noiseOut_ = 0.0f, echoShare_ = 0.0f;
    bool speech_ = false;
};

} // namespace broaudio::voice
