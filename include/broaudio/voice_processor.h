#pragma once

// Makes a microphone fit for a call: takes out the echo of the speakers and
// the noise of the room, and brings the voice to one loudness.
//
// It is given the microphone's sound and the far sound (what the speakers
// play), in blocks of 256 frames at 48 kHz, one channel, cut on one clock:
// a frame of both is the same moment. The echo may come up to half a second
// after the far sound, found by itself, plus 200 ms of room; it must not come
// more than 16 ms before it. VoiceCapture (voice_capture.h) does all of that for a device.
//
// process() is for one thread at a time and neither locks nor allocates. A
// block costs some 0.1 ms of the 5.3 it lasts.

#include <atomic>
#include <memory>

namespace broaudio {

struct VoiceSettings {
    bool echo = true;       // take out what the speakers play
    bool noise = true;      // take the room's noise down by 20 dB; also hum, wind, clicks, feedback and late reverb
    bool gain = true;       // bring speech to -21 dBFS

    bool any() const { return echo || noise || gain; }
    bool operator==(const VoiceSettings&) const = default;
};

struct VoiceStats {
    bool   echoFound = false;       // the echo's delay is known:
    double echoDelaySeconds = 0.0;  // from the far sound to its echo: to a block once echoLossDb is over 6, a guess before
    float  echoLossDb = 0.0f;       // what the filter alone takes off the echo
    float  gainDb = 0.0f;
    bool   farActive = false;       // the far side can be heard now
    bool   speech = false;          // somebody speaks here now
    bool   howling = false;         // feedback is being taken out
    int    humHz = 0;               // and mains hum: 50 or 60, 0 for none
};

class VoiceProcessor {
public:
    static constexpr int kSampleRate = 48000;
    static constexpr int kBlockFrames = 256;

    explicit VoiceProcessor(const VoiceSettings& settings = {});
    ~VoiceProcessor();
    VoiceProcessor(const VoiceProcessor&) = delete;
    VoiceProcessor& operator=(const VoiceProcessor&) = delete;

    // From any thread; taken up by the next block without a click.
    void setSettings(const VoiceSettings& settings);
    VoiceSettings settings() const;

    // kBlockFrames each. `far` is null for silence; `out` may be `mic`.
    void process(const float* mic, const float* far, float* out);
    // Forgets the room. Not while process() runs.
    void reset();

    // From any thread.
    VoiceStats stats() const;
    // How much later than `mic` the sound comes out: 27 ms with echo, 11 without.
    double latencySeconds() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace broaudio
