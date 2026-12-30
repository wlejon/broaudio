#pragma once

// A live AudioContext's graph on its way to the engine.
//
// The renderer works in quanta of 128 frames, numbered by the engine's clock;
// the audio callback asks for blocks of any size. Between them is a ring, and
// who fills it is one thread at a time:
//
//   the callback      just in time: the quanta the block needs, no more.
//   a worklet thread  once the context has an AudioWorkletNode, the whole
//                     graph, kWorkletLead frames ahead of the callback, which
//                     only empties the ring. Processors run on a realm's own
//                     thread, which the callback must never wait for.
//   renderBlock()     where no device calls back, with worklets: the JS thread
//                     has the worklet's render just the quanta it needs, and
//                     waits; exact, like an offline context.
//
// A context made with a sampleRate of its own renders at that; what it makes is
// brought to the engine's rate on its way into the ring, whose frames are the
// engine's always.
//
// Going over to the worklet, the callback fills the ring up to the lead itself
// and then lets go, so nothing is heard of it.

#include "host_audio_internal.h"

#include <broaudio/dsp/stream_resampler.h>
#include <broaudio/graph_source.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace broaudio::api {

class WorkletRealm;
class WorkletScope;

// Frames kept rendered ahead of the callback (42.7 ms at 48 kHz); grown by an
// underrun up to kWorkletMaxLead.
inline constexpr int kWorkletLead = 2048;        // 42.7 ms at 48 kHz
inline constexpr int kWorkletHandoffLead = 4096; // 85.3 ms one-time handoff cushion
inline constexpr int kWorkletMaxLead = 8192;     // 170.7 ms adaptive cap after underrun

class LiveOutput final : public broaudio::GraphSource {
public:
    LiveOutput(const broaudio::Engine& engine, std::shared_ptr<Renderer> renderer);

    void render(float* stereo, int frames, uint64_t start) override;

    // JS thread. The context's clock, which stands still while it is paused, and
    // is the engine's less what it stood still for.
    double now();
    void pause(bool paused);
    bool paused() const { return paused_.load(std::memory_order_relaxed); }

    // JS thread. The worklet's thread renders from now on; where no device
    // calls back, `inlineScope`'s does when asked.
    void handOver();
    void renderInline(std::weak_ptr<WorkletScope> scope);
    // Back to the callback, once that thread renders no more.
    void takeBack();

    // Worklet thread.
    bool ahead() const { return driver_.load(std::memory_order_acquire) >= kHandingOver; }
    void renderAhead(WorkletRealm& realm, bool applyPublished = true);

private:
    enum Driver : int { kCallback, kHandingOver, kWorklet };

    int64_t queued() const { return static_cast<int64_t>(ring_.availableRead() / 2); }
    void renderQuantum(WorkletRealm* realm, int64_t inputWaiting, bool applyPublished = true);
    void fill(const float* pairs);  // a quantum's, or silence when null
    void queue(const float* pairs, int64_t frames);
    void startAt(int64_t first);
    void discard(int64_t frames);

    const broaudio::Engine& engine_;
    const std::shared_ptr<Renderer> renderer_;
    SampleRing ring_{size_t{32768}};
    // The filling thread's.
    const double ratio_;  // graph frames in one of the engine's
    const std::unique_ptr<StreamResampler> rate_;  // null at equal rates
    int64_t made_ = 0;     // the engine frame after the last one filled in
    double skip_ = 0.0;    // graph frames of the next quantum before the start
    int64_t drop_ = 0;     // engine frames to leave out, their time being past
    std::atomic<bool> paused_{false};
    std::atomic<int64_t> lag_{0};  // frames not rendered for that
    double seen_ = 0.0;            // now() never goes back
    std::atomic<int> driver_{kCallback};
    std::weak_ptr<WorkletScope> inline_;  // renderBlock()'s thread is the JS thread
    // Frames the callback went without; how many of them renderAhead() has
    // moved the graph past.
    std::atomic<int64_t> missed_{0};
    int64_t caughtUp_ = 0;
    int lead_ = kWorkletLead;
};

struct LiveContext {
    std::unique_ptr<AudioGraph> graph;
    std::shared_ptr<LiveOutput> output;
    void pause(bool paused);
};

// An AudioContext's; null for anything else.
LiveContextRef liveContextOf(Value context);

}  // namespace broaudio::api
