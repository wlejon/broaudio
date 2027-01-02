// The live graphs (host_audio_live.h): how one reaches the engine, and what
// the JS thread does for all of them each tick.

#include "host_audio_live.h"
#include "host_audio_worklet.h"

#include <algorithm>
#include <cmath>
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

struct StateStep {
    ev::Persistent context, promise;
    std::string state;
};

struct LiveRegistry {
    std::vector<std::weak_ptr<LiveContext>> contexts;
    std::vector<PlayingHold> playing;
    std::vector<MicFeed> mics;
    std::vector<std::pair<ev::Persistent, std::string>> queuedEvents;
    std::vector<StateStep> steps;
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
    : engine_(engine),
      renderer_(std::move(renderer)),
      ratio_(renderer_->sampleRate() / engine.sampleRate()),
      rate_(ratio_ == 1.0 ? nullptr
                          : StreamResampler::create(2, static_cast<int>(renderer_->sampleRate()), engine.sampleRate())) {}

void LiveOutput::renderQuantum(WorkletRealm* realm, int64_t inputWaiting, bool applyPublished) {
    const broaudio::Listener& l = engine_.listener();
    const bromath::Vec3 pos = l.position(), forward = l.forward(), up = l.up();
    const ListenerState listener{{pos.x, pos.y, pos.z}, {forward.x, forward.y, forward.z}, {up.x, up.y, up.z}};
    if (applyPublished) renderer_->applyPublished();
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
    fill(pairs);
}

void LiveOutput::fill(const float* pairs) {
    if (rate_) {
        rate_->put(pairs, kRenderQuantum);
        rate_->skip(std::exchange(skip_, 0.0));
        float out[kRenderQuantum * 2];
        while (const int n = rate_->get(out, kRenderQuantum)) queue(out, n);
        return;
    }
    const float silence[kRenderQuantum * 2] = {};
    const int64_t skip = static_cast<int64_t>(std::exchange(skip_, 0.0));
    queue((pairs ? pairs : silence) + skip * 2, kRenderQuantum - skip);
}

void LiveOutput::queue(const float* pairs, int64_t frames) {
    made_ += frames;
    const int64_t past = std::min(drop_, frames);
    drop_ -= past;
    ring_.push(pairs + past * 2, static_cast<size_t>(frames - past) * 2);
}

// The next frame filled in is the engine's `first`, and the graph's clock is
// the engine's.
void LiveOutput::startAt(int64_t first) {
    discard(queued());
    if (rate_) rate_->clear();
    const double at = static_cast<double>(first) * ratio_;
    renderer_->frame = static_cast<int64_t>(at) / kRenderQuantum * kRenderQuantum;
    skip_ = at - static_cast<double>(renderer_->frame);
    made_ = first;
    drop_ = 0;
}

void LiveOutput::discard(int64_t frames) {
    float pairs[kRenderQuantum * 2];
    while (frames > 0) {
        const size_t n = static_cast<size_t>(std::min<int64_t>(frames, kRenderQuantum));
        if (ring_.pop(pairs, n * 2) == 0) return;
        frames -= static_cast<int64_t>(n);
    }
}

double LiveOutput::now() {
    if (!paused()) {
        const double lag = static_cast<double>(lag_.load(std::memory_order_acquire)) / engine_.sampleRate();
        seen_ = std::max(seen_, engine_.currentTime() - lag);
    }
    return seen_;
}

void LiveOutput::pause(bool paused) {
    now();
    paused_.store(paused, std::memory_order_release);
}

void LiveOutput::render(float* stereo, int frames, uint64_t start) {
    const int64_t lag = lag_.load(std::memory_order_relaxed);
    if (paused_.load(std::memory_order_acquire)) return lag_.store(lag + frames, std::memory_order_release);
    const int driver = driver_.load(std::memory_order_acquire);
    if (driver != kWorklet) {
        const int64_t first = static_cast<int64_t>(start) - lag;
        // The beginning, or time the graph was not asked for.
        if (made_ - queued() != first) startAt(first);
        // What came in for this block is there; what a quantum reads past the
        // block's end is not, so inputs run two quanta late: one for that,
        // and one more behind it, by which the graph knows they go on. A
        // resampler reads further still.
        const int64_t end = static_cast<int64_t>(std::ceil(static_cast<double>(first + frames) * ratio_));
        const int64_t reach = 2 * kRenderQuantum + (rate_ ? rate_->latencyFrames() + 2 : 0);
        const auto inputWaiting = [&] { return end - renderer_->frame + reach; };
        if (const auto scope = inline_.lock(); scope && queued() < frames) {
            scope->runSync([&](WorkletRealm& realm) {
                while (queued() < frames) {
                    renderQuantum(&realm, inputWaiting());
                    realm.endQuantum(renderer_->frame);
                }
            });
        }
        const int64_t want = driver == kHandingOver ? frames + kWorkletHandoffLead : frames;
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
    if (driver == kHandingOver) {
        int expected = kHandingOver;
        driver_.compare_exchange_strong(expected, kWorklet, std::memory_order_acq_rel);
    }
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

void LiveOutput::renderAhead(WorkletRealm& realm, bool applyPublished) {
    if (driver_.load(std::memory_order_acquire) != kWorklet) return;
    const int64_t missed = missed_.load(std::memory_order_acquire) - caughtUp_;
    if (missed > 0) {
        // The engine's clock went on without the graph: go on from the clock,
        // with more in hand.
        caughtUp_ += missed;
        drop_ += missed;
        const int64_t past = quantumUp(static_cast<int64_t>(std::ceil(static_cast<double>(missed) * ratio_)));
        for (int64_t f = 0; f < past; f += kRenderQuantum) fill(nullptr);
        renderer_->frame += past;
        lead_ = std::min(lead_ + 512, kWorkletMaxLead);
    }
    while (queued() < lead_) {
        renderQuantum(&realm, static_cast<int64_t>(kAheadInput * std::max(1.0, ratio_)), applyPublished);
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

bool anyLiveContext() {
    bool any = false;
    forEachContext([&](LiveContext&) { any = true; });
    return any;
}

void LiveContext::pause(bool paused) {
    if (graph->closed) return;  // its engine may be gone
    if (output) output->pause(paused);
    // The engine is every context's: it rests when none of them runs.
    bool running = false;
    forEachContext([&](LiveContext& c) { running = running || (c.output && !c.output->paused()); });
    if (auto* e = getAudioEngine()) e->setMasterPaused(!running);
}

std::shared_ptr<GraphInput> makeGraphInput(Value context, int stride) {
    auto* e = getAudioEngine();
    const int rate = contextSampleRate(context);
    return std::make_shared<GraphInput>(stride, e ? e->sampleRate() : rate, rate);
}

LiveContextRef openLiveContext(int sampleRate) {
    auto c = std::make_shared<LiveContext>();
    auto* e = getAudioEngine();
    if (sampleRate == 0) sampleRate = e ? e->sampleRate() : 48000;
    c->graph = std::make_unique<AudioGraph>(sampleRate, true, [live = c.get()] {
        return live->output ? live->output->now() : 0.0;
    });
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
    if (live->output) live->output->pause(true);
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

    // Handlers run JS, which may start another source or queue another event:
    // take what there is out first.
    auto queued = std::exchange(r.queuedEvents, {});
    for (auto& [target, type] : queued) dispatchTargetEvent(target.get(), type.c_str(), ev::undefined());

    // One a tick for each context, so that a program sees every state it goes
    // through; its event is the next tick's, after the promise's handlers.
    std::vector<const HostAudioContext*> changed;
    std::vector<StateStep> later;
    for (StateStep& s : std::exchange(r.steps, {})) {
        HostAudioContext* c = hostAudioContextOf(s.context.get());
        if (std::find(changed.begin(), changed.end(), c) != changed.end()) {
            later.push_back(std::move(s));
            continue;
        }
        changed.push_back(c);
        if (!c || c->state == "closed") {
            ev::Persistent error(hostMakeDomError("InvalidStateError", "the context was closed"));
            if (ev::isObject(s.promise.get())) ev::rejectPromise(s.promise.get(), error.get());
            continue;
        }
        if (std::exchange(c->state, s.state) != s.state) queueTargetEvent(s.context.get(), "statechange");
        if (ev::isObject(s.promise.get())) ev::resolvePromise(s.promise.get(), ev::undefined());
    }
    r.steps = std::move(later);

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

void changeStateOnTick(Value context, const char* state, Value promise) {
    registry().steps.push_back(StateStep{ev::Persistent(context), ev::Persistent(promise), state});
}

void queueTargetEvent(Value target, const char* type) {
    registry().queuedEvents.emplace_back(ev::Persistent(target), type);
}

void shutdownLiveGraphs() {
    auto& r = registry();
    r.playing.clear();
    r.queuedEvents.clear();
    r.steps.clear();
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
