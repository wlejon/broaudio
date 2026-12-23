#pragma once

// Carries audio from one clock to another with as little delay as is safe.
//
// A microphone and a pair of speakers, a network sender and this machine's
// output, or two devices each run on their own crystal: nominally the same
// rate, really some parts per million apart, and each moves audio in blocks
// of its own size at its own moments. A ClockBridge sits between the two:
// the producer pushes blocks as they arrive, the consumer pulls blocks as it
// needs them, and the bridge keeps a small reserve between them, playing very
// slightly fast or slow (at most 0.3 %, 5 cents) to hold it.
//
// What it holds is the *margin*: the least audio left over after any recent
// pull. Block sizes and uneven arrival show up in the margin by themselves,
// so any pair of periods, or a jittery network, settles at the shortest delay
// that never ran dry. An underrun grows the margin asked for (it then shrinks
// again over a minute or so); excess is trimmed by rate where it is small and
// skipped over with a crossfade where it is large.
//
// Threads: one producer (push), one consumer (pull), stats() from anywhere.
// Neither side locks, allocates or blocks.

#include <cstdint>
#include <memory>

namespace broaudio {

struct ClockBridgeConfig {
    int channels = 1;
    int inputRate = 48000;       // nominal rate of what is pushed
    int outputRate = 48000;      // nominal rate of what is pulled
    // The least margin asked for. About a scheduler's lateness for two local
    // devices.
    double cushionSeconds = 0.0015;
    // How long the margin is observed before acting on it. Longer rides out
    // rarer lateness (a network: a few seconds) and corrects more slowly.
    double windowSeconds = 0.5;
    // Both sides run on one clock (one device, or one graph), so their blocks
    // keep their places and the delay can take advantage of it. Otherwise it
    // allows for blocks sliding past each other over time.
    bool sharedClock = false;
    // Never queue more than this: a burst after a stall is skipped at once.
    double maxDelaySeconds = 0.1;
    // The clock pushes and pulls are timed by; null is the steady clock.
    int64_t (*nowNs)() = nullptr;
};

struct ClockBridgeStats {
    bool     playing = false;        // false while filling: before the first audio, or after an underrun
    uint64_t underruns = 0;          // times the consumer found too little
    uint64_t skippedFrames = 0;      // input frames skipped to shorten the delay
    uint64_t overflowFrames = 0;     // input frames refused: the consumer is not pulling
    double   queuedSeconds = 0.0;    // held at the last pull
    double   marginSeconds = 0.0;    // the least left after a pull, over the last window
    double   cushionSeconds = 0.0;   // the margin it is steering to
    double   driftPpm = 0.0;         // how much faster the producer's clock runs than the consumer's
    // From capture to being heard, for the frame last pulled; 0 until both
    // sides gave times. Meaningful where both times are on one clock.
    double   latencySeconds = 0.0;
};

class ClockBridge {
public:
    explicit ClockBridge(const ClockBridgeConfig& config);
    ~ClockBridge();
    ClockBridge(const ClockBridge&) = delete;
    ClockBridge& operator=(const ClockBridge&) = delete;

    // Producer. Interleaved frames; `timeNs` is when the first was captured
    // (0: not known).
    void push(const float* frames, int numFrames, int64_t timeNs = 0);

    // Consumer. Always fills `out`: with silence while there is nothing to
    // play. `timeNs` is when the first frame will be heard (0: not known).
    // Returns the frames that carried audio.
    int pull(float* out, int numFrames, int64_t timeNs = 0);

    ClockBridgeStats stats() const;
    const ClockBridgeConfig& config() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace broaudio
