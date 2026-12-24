#pragma once

#include <cstdint>

namespace broaudio::aac {

/// A code book whose symbols are 0..count-1: code << 5 | length for each.
struct Book {
    const uint32_t* codes;
    int count;
};
/// The scalefactors', then the spectrum's 1 to 11.
extern const Book kBooks[12];

/// A code book as (symbol, length) pairs whose codes count up; `offset` is
/// added to a symbol to have its value.
struct Listed {
    const uint8_t* pairs;
    int count;
    int offset;
};
enum SbrBook { kEnvTime15, kEnvFreq15, kBalTime15, kBalFreq15, kEnvTime30, kEnvFreq30, kBalTime30, kBalFreq30, kNoiseTime, kNoiseBalTime };
extern const Listed kSbrBooks[10];
enum PsBook { kIidFreqFine, kIidTimeFine, kIidFreq, kIidTime, kIccFreq, kIccTime, kIpdFreq, kIpdTime, kOpdFreq, kOpdTime };
extern const Listed kPsBooks[10];

/// Scalefactor bands by the index of the sample rate.
struct Bands {
    const uint16_t* edge;   // count + 1 of them
    int count;
    int tns;                // noise shaping reaches no further than this one
};
extern const Bands kLongBands[13], kShortBands[13];

/// The prototype of the band replication's filter bank to its middle, 320, about
/// which it is symmetric but for the signs of 384 and 512.
extern const float kQmfHalf[321];

/// Its noise: pairs of real and imaginary.
extern const float kSbrNoise[1024];

/// Which parameter band each hybrid band belongs to, with 20 of them and 34.
extern const int8_t kPsBand20[71], kPsBand34[91];

} // namespace broaudio::aac
