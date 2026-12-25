#pragma once

#include "aac_tables.h"

#include <vector>

namespace broaudio::aac {

/// What the ear lets pass, for one way of cutting the spectrum: how loud noise
/// may be in each scalefactor band beside what sounds there and near it.
class Hearing {
public:
    /// `lines` 1024 or 128, at `rate` samples a second.
    Hearing(const Bands& bands, int lines, int rate);

    /// From each band's energy to the most noise in it that is not heard.
    void allow(const float* energy, float* noise) const;

private:
    int count_;
    std::vector<float> up_, down_;   // of a band's masking, what is left one band further up, one down
    std::vector<float> quiet_;       // what is not heard in silence
};

} // namespace broaudio::aac
