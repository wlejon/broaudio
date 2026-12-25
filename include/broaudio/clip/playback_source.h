#pragma once

namespace broaudio {

// A playback whose samples a program makes itself (Engine::playSource): an
// instrument player, an emulator, a tracker. It is the source stage of the
// playback's chain, so gain, pan, bus, sends and position apply to it as to a
// clip. Its clock is its own: render() is called for each block that is mixed,
// and not while the playback is paused.
class PlaybackSource {
public:
    virtual ~PlaybackSource() = default;

    // The next `frames` frames, overwriting both channels. On the audio thread:
    // no allocation, no lock. False once nothing more will come, which ends the
    // playback after this block. The object is freed on a control thread.
    virtual bool render(float* left, float* right, int frames) noexcept = 0;
};

} // namespace broaudio
