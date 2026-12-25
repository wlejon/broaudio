#pragma once

#include <cstdint>

namespace broaudio {

/// Sound that something else makes, a Web Audio graph, as a source of the
/// engine's own mix (Engine::addGraphSource): it joins what is bound for the
/// master bus after the child buses, so a bus's tap already has this block's
/// frames when it is asked.
class GraphSource {
public:
    virtual ~GraphSource() = default;
    /// Adds `frames` stereo frames to `stereo`, the first of them the engine
    /// clock's frame `start`. On the audio thread, or renderBlock()'s: no
    /// locks, no allocation.
    virtual void render(float* stereo, int frames, uint64_t start) = 0;
};

} // namespace broaudio
