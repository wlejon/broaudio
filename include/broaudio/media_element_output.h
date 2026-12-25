#pragma once

namespace broaudio {

/// How loud, and where between left and right, a Web Audio graph has a media
/// element's sound (createMediaElementSource): the element multiplies its own
/// volume by it. The element owns it, and the graph writes it. JS thread only.
struct MediaElementOutput {
    float gain = 1.0f;
    float pan = 0.0f;
    int bus = 0;          // the engine bus its stream plays into (an AudioWorklet's tap, else master)
    bool taken = false;   // a graph has the element
};

} // namespace broaudio
