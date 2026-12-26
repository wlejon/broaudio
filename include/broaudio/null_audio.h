#pragma once

// The devices of AudioApi::Null: what a test plugs in and out without a sound.
//
// It has one silent output and one silent input until setNullDevices() says
// otherwise. An input can hum, hiss, and hear what an output plays, after a
// delay, as a microphone in a room with speakers does; an output can be asked
// how loud it was, and listened to (StreamInput::From::System).

#include "broaudio/audio_system.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace broaudio {

struct NullDevice {
    // id, name, flow and isDefault; sampleRate and channels where they are not
    // 0, else the stream's own.
    DeviceInfo info;

    // An input's sound.
    double toneHz = 0.0;
    float  toneGain = 0.25f;
    float  noiseGain = 0.0f;            // white, this at most
    std::string hears;                  // the id of an output
    float  hearsGain = 0.0f;
    double hearsDelaySeconds = 0.02;
    // A chirp (nullChirp) that begins whenever nullClock() is a multiple of
    // this, for the way from an input to an output to be timed. 0: none.
    double chirpEverySeconds = 0.0;

    bool operator==(const NullDevice&) const;
};

// The devices from now on, for every null system there is and will be; nullopt
// for the first two. One that is not in the list any more, or changed, is lost
// to the streams that are on it. From any thread but an audio one.
void setNullDevices(std::optional<std::vector<NullDevice>> devices);

// The largest sample the output played since it was last asked; 0 for one that
// is not there.
float nullOutputPeak(const std::string& id);

// The clock the null devices run by, in seconds: the machine's steady one, the
// same in every process.
double nullClock();
// The chirp `seconds` after its beginning: 40 ms from 300 to 3000 Hz, half the
// full scale; 0 before and after.
constexpr double kNullChirpSeconds = 0.04;
float nullChirp(double seconds);
// What the output played from `from` on by that clock, mixed to one channel;
// 0 where nothing played, and where it is over a second ago.
void nullOutputSound(const std::string& id, double from, int sampleRate, float* out, int frames);

} // namespace broaudio
