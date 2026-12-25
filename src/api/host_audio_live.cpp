// The live graphs (host_audio_live.h): how one reaches the engine, and what
// the JS thread does for all of them each tick.

#include "host_audio_live.h"
#include "host_audio_worklet.h"

#include <algorithm>
#include <utility>

namespace broaudio::api {

namespace {

// Frames of outside sound a graph rendered ahead keeps waiting, so that a
// callback that has taken its output but not yet given its input never leaves
// it short.
constexpr int64_t kAheadInput = 1024;

int64_t quantumUp(int64_t frames) { return (frames + kRenderQuantum - 1) / kRenderQuantum * kRenderQuantum; }

struct PlayingHold {
    GraphNodeRef node;
    ev::Persistent object;
};

struct MicFeed {
    std::weak_ptr<GraphNode> node;
    broaudio::MicTapId tap = broaudio::kInvalidMicTapId;
};

struct LiveRegistry {
    std::vector<std::weak_ptr<LiveContext>> contexts;
    std::vector<PlayingHold> playing;
    std::vector<MicFeed> mics;
    std::vector<std::pair<ev::Persistent, std::string>> queuedEvents;
    std::vector<ev::Persistent> starting;
};

// Per thread, like every JS value the holds root. Deliberately leaked: a
// thread_local destructor would release Persistents after the runtime's own
// thread-local slot registry may already be gone.
LiveRegistry& registry() {
    static thread_local LiveRegistry* r = new LiveRegistry();
    return *r;
}

template <typename Fn>
void forEachContext(Fn&& fn) {
    auto& contexts = registry().contexts;
    for (size_t i = 0; i < contexts.size();) {
        const LiveContextRef c = contexts[i].lock();
        if (!c || c->graph->closed) {
            contexts.erase(contexts.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        fn(*c);
        ++i;
    }
}

}  // namespace

// ---- LiveOutput -----------------------------------------------------------------

LiveOutput::LiveOutput(const broaudio::Engine& engine, std::shared_ptr<Renderer> renderer)
    : engine_(engine), renderer_(std::move(renderer)) {}

void LiveOutput::renderQuantum(WorkletRealm* realm, int64_t inputWaiting) {
    const broaudio::Listener& l = engine_.listener();
    const bromath::Vec3 pos = l.position(), forward = l.forward(), up = l.up();
    const ListenerState listener{{pos.x, pos.y, pos.z}, {forward.x, forward.y, forward.z}, {up.x, up.y, up.z}};
    renderer_->applyPublished();
    const AudioBus* bus = renderer_->renderQuantum(listener, realm, inputWaiting);
    float pairs[kRenderQuantum * 2] = {};
    if (bus) {
        const float* left = bus->channel(0);
        const float* right = bus->channel(bus->channels > 1 ? 1 : 0);
        for (int i = 0; i < kRenderQuantum; ++i) {
            pairs[i * 2] = left[i];
            pairs[i * 2 + 1] = right[i];
        }
    }
    ring_.push(pairs, static_cast<size_t>(kRenderQuantum) * 2);
}

void LiveOutput::discard(int64_t frames) {
    float pairs[kRenderQuantum * 2];
    while (frames > 0) {
        const size_t n = static_cast<size_t>(std::min<int64_t>(frames, kRenderQuantum));
        if (ring_.pop(pairs, n * 2) == 0) return;
        frames -= static_cast<int64_t>(n);
    }
}

void LiveOutput::render(float* stereo, int frames, uint64_t start) {
    const int driver = driver_.load(std::memory_order_acquire);
    if (driver != kWorklet) {
        const int64_t first = static_cast<int64_t>(start), end = first + frames;
        if (renderer_->frame - queued() != first) {
            // The beginning, or time the graph was not asked for: its clock is
            // the engine's.
            discard(queued());
            renderer_->frame = first / kRenderQuantum * kRenderQuantum;
            const int64_t skip = first - renderer_->frame;
            if (skip > 0) {
                renderQuantum(nullptr, end - renderer_->frame + 2 * kRenderQuantum);
                discard(skip);
            }
        }
        // What came in for this block is there; what a quantum reads past the
        // block's end is not, so inputs run two quanta late: one for that,
        // and one more behind it, by which the graph knows they go on.
        const auto inputWaiting = [&] { return end - renderer_->frame + 2 * kRenderQuantum; };
        if (const auto scope = inline_.lock(); scope && queued() < frames) {
            scope->runSync([&](WorkletRealm& realm) {
                while (queued() < frames) {
                    renderQuantum(&realm, inputWaiting());
                    realm.endQuantum(renderer_->frame);
                }
            });
        }
        const int64_t want = driver == kHandingOver ? frames + kWorkletLead : frames;
        while (queued() < want) renderQuantum(nullptr, inputWaiting());
    }

    float pairs[kRenderQuantum * 2];
    int left = frames;
    while (left > 0) {
        const size_t want = static_cast<size_t>(std::min(left, kRenderQuantum)) * 2;
        const size_t got = ring_.pop(pairs, want);
        for (size_t i = 0; i < got; ++i) stereo[i] += pairs[i];
        stereo += got;
        left -= static_cast<int>(got / 2);
        if (got < want) break;
    }
    if (left > 0) missed_.fetch_add(left, std::memory_order_release);
    if (driver == kHandingOver) driver_.store(kWorklet, std::memory_order_release);
}

void LiveOutput::handOver() {
    int callback = kCallback;
    driver_.compare_exchange_strong(callback, kHandingOver, std::memory_order_acq_rel);
}

void LiveOutput::renderInline(std::weak_ptr<WorkletScope> scope) { inline_ = std::move(scope); }

void LiveOutput::takeBack() {
    inline_.reset();
    driver_.store(kCallback, std::memory_order_release);
}

void LiveOutput::renderAhead(WorkletRealm& realm) {
    if (driver_.load(std::memory_order_acquire) != kWorklet) return;
    const int64_t missed = missed_.load(std::memory_order_acquire) - caughtUp_;
    if (missed > 0) {
        // The engine's clock went on without the graph: go on from the clock,
        // with more in hand.
        caughtUp_ += missed;
        const int64_t past = quantumUp(missed);
        const float silence[kRenderQuantum * 2] = {};
        ring_.push(silence, static_cast<size_t>(past - missed) * 2);
        renderer_->frame += past;
        lead_ = std::min(lead_ + 512, kWorkletMaxLead);
    }
    while (queued() < lead_) {
        renderQuantum(&realm, kAheadInput);
        realm.endQuantum(renderer_->frame);
    }
}

// ---- Contexts -------------------------------------------------------------------

AudioGraph* contextGraph(Value context) {
    if (const LiveContextRef live = liveContextOf(context)) return live->graph.get();
    return offlineContextGraph(context);
}

AudioGraph& requireGraph(Value context, const char* who) {
    AudioGraph* g = contextGraph(context);
    if (!g) ev::throwTypeError(std::string(who) + ": the first argument must be a BaseAudioContext");
    return *g;
}

int contextSampleRate(Value context) {
    if (const AudioGraph* g = contextGraph(context)) return static_cast<int>(g->sampleRate());
    auto* e = getAudioEngine();
    return e ? e->sampleRate() : 48000;
}

LiveContextRef liveContextOf(Value context) {
    const HostAudioContext* c = hostAudioContextOf(context);
    return c ? c->live : nullptr;
}

bool otherLiveContexts(const LiveContextRef& than) {
    bool any = false;
    forEachContext([&](LiveContext& c) { any = any || &c != than.get(); });
    return any;
}

LiveContextRef openLiveContext() {
    auto c = std::make_shared<LiveContext>();
    auto* e = getAudioEngine();
    c->graph = std::make_unique<AudioGraph>(e ? e->sampleRate() : 48000, nullptr);
    c->graph->destination()->edit().channelCountMode = NodeSettings::kModeExplicit;  // stereo
    if (e) {
        c->output = std::make_shared<LiveOutput>(*e, c->graph->renderer());
        e->addGraphSource(c->output);
    }
    registry().contexts.push_back(c);
    return c;
}

void closeLiveContext(const LiveContextRef& live) {
    if (!live || live->graph->closed) return;
    live->graph->closed = true;
    if (auto* e = existingAudioEngine(); e && live->output) e->removeGraphSource(live->output.get());
}

void holdPlayingSource(const GraphNodeRef& node, Value object) {
    node->playing = true;
    if (!node->graph) return;
    if (node->graph->live()) registry().playing.push_back(PlayingHold{node, ev::Persistent(object)});
    else holdOfflineSource(object);
}

void feedFromMic(const GraphNodeRef& node) {
    auto* e = getAudioEngine();
    if (!e) return;
    MicFeed feed;
    feed.node = node;
    feed.tap = e->addMicTap(broaudio::MicTapConfig{}, [ring = node->render->input->ring](const float* samples, int count) {
        const size_t n = static_cast<size_t>(std::max(count, 0));
        if (ring->availableWrite() >= n) ring->push(samples, n);
    });
    if (feed.tap != broaudio::kInvalidMicTapId) registry().mics.push_back(std::move(feed));
}

void flushLiveGraphs() {
    forEachContext([](LiveContext& c) { c.graph->flush(/*now=*/true); });
}

void tickLiveParams() {
    auto& r = registry();
    forEachContext([](LiveContext& c) { c.graph->tick(); });
    tickMediaElementSources();
    tickScriptProcessors();
    std::erase_if(r.mics, [](const MicFeed& m) {
        const GraphNodeRef node = m.node.lock();
        if (node && node->graph && !node->graph->closed) return false;
        if (auto* e = existingAudioEngine()) e->removeMicTap(m.tap);
        return true;
    });

    for (const ev::Persistent& context : std::exchange(r.starting, {})) {
        HostAudioContext* c = hostAudioContextOf(context.get());
        if (!c || !c->starting || c->state != "suspended") continue;
        c->starting = false;
        c->state = "running";
        queueTargetEvent(context.get(), "statechange");
    }

    // Handlers run JS, which may start another source or queue another event:
    // take what there is out first.
    auto queued = std::exchange(r.queuedEvents, {});
    for (auto& [target, type] : queued) dispatchTargetEvent(target.get(), type.c_str(), ev::undefined());

    std::vector<ev::Persistent> ended;
    std::erase_if(r.playing, [&](PlayingHold& h) {
        if (!h.node->graph || h.node->graph->closed) return true;
        if (!h.node->render->ended.load(std::memory_order_acquire)) return false;
        h.node->playing = false;
        ended.push_back(std::move(h.object));
        return true;
    });
    for (auto& node : ended) dispatchTargetEvent(node.get(), "ended", ev::undefined());
}

void startOnNextTick(Value context) { registry().starting.emplace_back(context); }

void queueTargetEvent(Value target, const char* type) {
    registry().queuedEvents.emplace_back(ev::Persistent(target), type);
}

void shutdownLiveGraphs() {
    auto& r = registry();
    r.playing.clear();
    r.queuedEvents.clear();
    r.starting.clear();
    shutdownScriptProcessors();
    if (auto* e = existingAudioEngine()) {
        for (const MicFeed& m : r.mics) e->removeMicTap(m.tap);
        for (const auto& w : r.contexts)
            if (const LiveContextRef c = w.lock()) closeLiveContext(c);
    }
    r.mics.clear();
    r.contexts.clear();
}

}  // namespace broaudio::api
