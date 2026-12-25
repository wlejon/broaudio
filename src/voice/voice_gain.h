#pragma once

// Brings a voice to the loudness of a voice, however far the mouth is from the
// microphone, and keeps it from clipping.
//
// Only speech moves the gain, so it neither lifts the room in a pause nor
// follows music, and it is held where the noise would become a sound of its
// own. The limiter after it looks one block ahead: a shout after a whisper
// comes down before it is heard.

#include "real_fft.h"

namespace broaudio::voice {

class VoiceGain {
public:
    void reset();
    // One block in place, `on` or passed with the limiter only; a block later
    // than it came in. `noise` is the mean square of the noise in it.
    void process(float* x, bool on, bool speech, float noise);
    float gainDb() const { return gainDb_; }

private:
    float gainDb_ = 0.0f;
    float level_ = 0.0f;            // mean square of the speech, over a second or so
    float applied_ = 1.0f;          // the linear gain the last block ended with
    float limit_ = 1.0f;            // the limiter's
    float held_[kBlock] = {};       // the block that waits for its successor's peak
};

} // namespace broaudio::voice
