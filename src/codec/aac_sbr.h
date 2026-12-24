#pragma once

#include "aac_bits.h"

#include <memory>

namespace broaudio::aac {

/// Spectral band replication: the top octave of a channel or a pair, made from
/// what is under it and a few numbers a frame, at twice the rate. With
/// parametric stereo in the data, a channel becomes two.
class Sbr {
public:
    /// `coreRate`: of the sound that goes in, and with `halved` of what comes out.
    Sbr(int coreRate, bool pair, bool halved);
    ~Sbr();

    /// A fill element's SBR payload, from after its type; `size` in bits.
    void read(Bits& in, size_t size, bool checksum);
    /// A frame of 1024 samples a channel into 2048, or 1024 when
    /// halved. `core`: at 16 bit scale. With nothing read the sound is only
    /// put at the new rate, as late as the others.
    /// `right` may be null for a single channel without stereo.
    void apply(const float* const core[2], float* left, float* right);
    /// What comes next is from elsewhere. The last header stays: it is seldom
    /// sent, and seldom another.
    void reset();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace broaudio::aac
