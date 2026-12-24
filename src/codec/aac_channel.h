#pragma once

#include "aac_bits.h"
#include "aac_filterbank.h"

#include <algorithm>
#include <cstdint>

namespace broaudio::aac {

/// How a frame is cut in time and frequency (ics_info).
struct Layout {
    WindowSequence sequence = kLong;
    int shape = 0;
    int maxBand = 0;
    int windows = 1, groups = 1;
    int groupLength[8] = {1};       // windows of each group
    const Bands* bands = &kLongBands[3];

    bool parse(Bits& in, int rateIndex);
};

/// Which code book a band is in, where it is not one of the spectrum's.
enum BandKind : uint8_t { kZero = 0, kEscape = 11, kNoise = 13, kIntensityOut = 14, kIntensityIn = 15 };

/// One channel's frame, from its bits to its spectrum, and the filter bank
/// that makes it sound.
struct Channel {
    Layout layout;
    float spectrum[1024];
    uint8_t kind[8][64];
    float gain[8][64];              // a step's size; noise's and intensity's level
    Filterbank filterbank;

    /// individual_channel_stream. `common`: the layout has been read already.
    bool parse(Bits& in, int rateIndex, bool common);
    /// Bands that stand for noise are given some.
    void fillNoise(uint32_t& seed);
    /// Temporal noise shaping.
    void shape();
    void clearShaping() { std::fill(shapings_, shapings_ + 8, 0); }
    void synthesize(float* out) { filterbank.synthesize(spectrum, layout.sequence, layout.shape, out); }

private:
    struct Shaping {
        int length = 0, order = 0;
        bool down = false;
        float predictor[21];
    };
    Shaping shaping_[8][4];
    int shapings_[8] = {};

    bool sections(Bits& in);
    bool gains(Bits& in, int global);
    bool shapings(Bits& in);
    bool numbers(Bits& in, int* quantized);
};

/// What the two channels of a pair share is parted: middle and side where
/// `mask` says, then the bands the second channel has only a level for.
/// Before noise is put in; `mask` is one flag a band of each group, `all`: every one.
void part(Channel& left, Channel& right, const bool mask[8][64], bool all, uint32_t& seed);

} // namespace broaudio::aac
