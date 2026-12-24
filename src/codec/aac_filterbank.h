#pragma once

#include <vector>

namespace broaudio::aac {

enum WindowSequence { kLong, kLongStart, kEightShort, kLongStop };

/// The inverse of AAC's lapped transform: 1024 numbers a frame, or eight times
/// 128, to 1024 samples. One a channel.
class Filterbank {
public:
    Filterbank();
    /// `shape`: 0 a sine, 1 Kaiser-Bessel. Eight short ones lie after one another.
    void synthesize(const float* spectrum, WindowSequence sequence, int shape, float* out);
    void reset();

private:
    std::vector<float> overlap_;
    int shape_ = 0;   // the last frame's
};

} // namespace broaudio::aac
