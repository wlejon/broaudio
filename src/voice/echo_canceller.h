#pragma once

// Takes the sound of the speakers out of the microphone's.
//
// The way from speaker to microphone (delay, the speaker, the room) is learnt
// as a filter over the 213 ms after a bulk delay, in 40 partitions of one
// block, and what the filter makes of the far sound is subtracted. The filter
// is a Kalman filter per frequency: each partition carries how unsure it is of
// itself, and each step is as large as that is against what is in the error
// besides echo. So it needs no double-talk detector: somebody speaking here
// raises the error, and the steps get small by themselves.
//
// What it cannot find by itself it watches for: a delay past its reach
// (EchoDelay), a way that changed (the remainder looks like the estimate: a
// moved microphone, a turned volume knob), and an estimate that adds more than
// it takes away.

#include "real_fft.h"

#include <cstdint>
#include <vector>

namespace broaudio::voice {

// How many blocks the microphone hears the far sound late, from how the
// loudness of 16 bands goes up and down in both.
class EchoDelay {
public:
    static constexpr int kLags = 100;           // 533 ms

    EchoDelay();
    // Power spectra of one block. True when lag() changed.
    bool update(const float* micPower, const float* farPower, bool farActive);
    int lag() const { return lag_; }            // -1: not known yet
    float confidence() const { return confidence_; }
    void reset();

private:
    static constexpr int kBands = 16;
    struct Bands { float v[kBands] = {}; float energy = 0.0f; };
    void features(const float* power, float* mean, bool first, Bands* out) const;

    int edge_[kBands + 1] = {};
    float micMean_[kBands] = {}, farMean_[kBands] = {};
    Bands far_[kLags];
    int head_ = 0;
    int quiet_ = kLags;                          // blocks since the far side was heard
    uint32_t heard_ = 0;
    float cross_[kLags] = {}, farEnergy_[kLags] = {}, micEnergy_ = 0.0f;
    int candidate_ = -1, stable_ = 0;
    int lag_ = -1;
    float confidence_ = 0.0f;
    bool first_ = true;
};

class EchoCanceller {
public:
    static constexpr int kPartitions = 40;

    EchoCanceller();

    // One block of each: `far` as it was played, `mic` as it was heard, on one
    // clock and `far` not later than the echo of it. `out` may be `mic`.
    void process(const float* mic, const float* far, float* out);
    void reset();

    // Of the last block: the far sound's power that can still be echoing, per
    // bin; whether there is any; and whether the filter was found wrong, so
    // that what was learnt about its remainder no longer holds.
    const float* echoablePower() const { return echoable_.data(); }
    bool farActive() const { return farActive_; }
    bool pathChanged() const { return pathChanged_; }

    // How much the filter alone takes off; and the echo's delay, 0 while it is
    // not known: by likeness at first, from the filter once that has it. Not
    // while process() runs.
    float erleDb() const { return erleDb_; }
    double delaySeconds() const;

private:
    static constexpr int kHistory = EchoDelay::kLags + kPartitions + 1;
    // Partitions whose tails are cut each block: all of them every fourth.
    static constexpr int kConstrained = 10;

    float* hRe(int p) { return &hRe_[static_cast<size_t>(p) * kBins]; }
    float* hIm(int p) { return &hIm_[static_cast<size_t>(p) * kBins]; }
    float* unsure(int p) { return &unsure_[static_cast<size_t>(p) * kBins]; }
    int slot(int p) const { return (head_ - offset_ - p + 2 * kHistory) % kHistory; }
    const float* xRe(int s) const { return &xRe_[static_cast<size_t>(s) * kBins]; }
    const float* xIm(int s) const { return &xIm_[static_cast<size_t>(s) * kBins]; }
    const float* xPower(int s) const { return &xPower_[static_cast<size_t>(s) * kBins]; }

    void startAt(int offset);
    void adapt();
    void constrain();
    void watch(float micEnergy, float errorEnergy, float echoEnergy, float cross);
    void doubt(float share);

    RealFft fft_;
    EchoDelay delay_;
    std::vector<float> xRe_, xIm_, xPower_;     // kHistory blocks of the far spectrum
    std::vector<float> energy_;                 // and each block's energy
    std::vector<float> hRe_, hIm_, unsure_;     // kPartitions each
    std::vector<float> partPower_;              // |H|^2 of each partition, all bins
    std::vector<float> echoable_;
    int head_ = 0;
    int offset_ = 0;
    int nextConstrained_ = 0;
    float farWas_[kBlock] = {}, micWas_[kBlock] = {};
    float time_[kFft] = {}, echo_[kFft] = {};
    float re_[kBins] = {}, im_[kBins] = {};
    float eRe_[kBins] = {}, eIm_[kBins] = {};
    float near_[kBins] = {}, denom_[kBins] = {}, micPower_[kBins] = {};
    bool farActive_ = false, pathChanged_ = false;
    float erleDb_ = 0.0f;
    float micSmooth_ = 0.0f, errorSmooth_ = 0.0f, echoSmooth_ = 0.0f, crossSmooth_ = 0.0f;
    float micLong_ = 0.0f, errorLong_ = 0.0f;
    int alike_ = 0, worse_ = 0, rest_ = 0;
};

} // namespace broaudio::voice
