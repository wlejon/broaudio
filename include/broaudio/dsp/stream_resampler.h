#pragma once

// Streaming F32 rate converter that keeps filter state across chunks (devices,
// file streams, mic taps, loopback capture, ClockBridge).
//
// A Kaiser-windowed sinc evaluated at each output frame's exact position in
// the input, so the ratio need not be rational and can be trimmed while it
// runs. Output frame 0 is input frame 0: the filter's reach shows up as input
// it holds back (latencyFrames()), not as a shift. At equal rates and no trim
// the output is the input, bit for bit.
//
// One thread at a time. put / get / skip / clear do not allocate while the
// buffered input stays within the capacity given to create(), so they are safe
// on a realtime thread; past it, put() grows the buffer.

#include <memory>
#include <vector>

namespace broaudio {

class StreamResampler {
public:
    static constexpr int kDefaultCapacity = 8192;

    // Null when an argument is not positive.
    static std::unique_ptr<StreamResampler> create(int channels, int srcRate, int dstRate,
                                                   int capacityFrames = kDefaultCapacity);

    // Interleaved frames in at srcRate.
    bool put(const float* frames, int numFrames);
    // Frames ready at dstRate.
    int available() const;
    // Up to maxFrames out; returns frames written (0 when none).
    int get(float* out, int maxFrames);
    // End of input: the held-back tail becomes available, up to the last
    // input frame. Follow with clear() before new, unrelated input.
    void flush();
    // Drop everything buffered (seek).
    void clear();

    // Runs the input `trim` times faster than the nominal ratio (1 = exactly
    // it). For corrections of a fraction of a percent: the filter is not
    // retuned.
    void setTrim(double trim) { step_ = nominalStep_ * trim; }
    // Input frames consumed per output frame.
    double step() const { return step_; }
    // Input frames put and not yet passed, the held-back ones included.
    double buffered() const { return count_ - pos_; }
    // Input frames after the current one the filter needs.
    int latencyFrames() const { return half_; }
    // Passes over input frames without playing them (at most buffered()).
    void skip(double frames);

private:
    StreamResampler() = default;
    void compact();

    int channels_ = 1;
    int half_ = 0;                   // taps either side of the output position
    int stride_ = 0;                 // frames per channel in buf_
    int count_ = 0;                  // frames in buf_
    double pos_ = 0.0;               // of the next output frame, in buf_
    double nominalStep_ = 1.0;
    double step_ = 1.0;
    std::vector<float> table_;       // (kPhases + 1) rows of 2 * half_ taps
    std::vector<float> taps_;        // the current output frame's row
    std::vector<float> buf_;         // planar: channels_ runs of stride_
};

} // namespace broaudio
