#pragma once

// Mains hum: 50 or 60 Hz and what is above it, up to 1 kHz. The filter's bins
// are 94 Hz wide, so a gain there would take the voice along; these are notches
// 3 Hz wide, each in place only while its line is there.
//
// A line is told by its phase. What a tenth of a second holds of it adds up
// from one to the next; what a voice passing by holds does not.

#include "real_fft.h"

namespace broaudio::voice {

class HumRemover {
public:
    HumRemover();
    void reset();
    // A block in place, without delay.
    void process(float* x);
    // 50 or 60 while there is one, else 0.
    int hz() const { return hz_; }

private:
    static constexpr int kDecimate = 8;
    static constexpr int kWindow = 48000 / kDecimate / 10;  // a tenth of a second: whole cycles of all lines
    static constexpr int kOf50 = 20, kOf60 = 16;
    static constexpr int kLines = kOf50 + kOf60;

    struct Line {
        float turnRe, turnIm;               // per decimated sample
        double twoCos;                      // of a sample
        float re, im;                       // the phase now
        float sumRe, sumIm;
        float meanRe, meanIm, power;        // over a second or so
        float level;                        // of the line when it was last sure
        int sure;
        bool there;
        float mix;
        double x1, x2, y1, y2;
    };
    void judge();

    Line lines_[kLines];
    float held_ = 0.0f;
    int inHeld_ = 0, inWindow_ = 0;
    int hz_ = 0;
};

} // namespace broaudio::voice
