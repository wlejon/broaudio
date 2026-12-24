#pragma once

#include "aac_bits.h"
#include "aac_qmf.h"

#include <cstdint>
#include <memory>

namespace broaudio::aac {

/// Parametric stereo: two channels out of one, by how much louder, how alike
/// and how far apart in phase they are in some bands (ISO/IEC 14496-3 8.6.4).
class ParametricStereo {
public:
    ParametricStereo();
    ~ParametricStereo();
    ParametricStereo& operator=(ParametricStereo&&) noexcept;

    /// Takes the last header of another, which is seldom sent.
    void startLike(const ParametricStereo& other);
    /// The data of a frame, up to bit `end`. False when it is damaged.
    bool read(Bits& in, size_t end);
    /// 32 slots of `left`, which come as one channel and leave as the left
    /// one, and `right`. The lowest five bands of `left` go on for six slots
    /// more. Nothing is in the bands from `top` up.
    void apply(Complex (*left)[64], Complex (*right)[64], int top);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace broaudio::aac
