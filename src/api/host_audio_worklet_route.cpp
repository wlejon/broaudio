// The live graph of a context's worklets, read from the JS graph on the JS
// thread whenever an edge or a source changes, and handed whole to the
// worklet thread.
//
// An engine source (an oscillator's voice, a buffer source's playback, a media
// element's stream) that leads to a worklet is taken off the master bus and
// given a tap bus, whose mix the audio callback puts into a lock-free ring.
// From there on all of its connections, the ones to the destination too, are
// edges of this graph, so what it sounds like dry and through a worklet stay
// in time with each other. It keeps its tap until it ends. The microphone
// arrives by a mic tap, at its captured level.
//
// GainNodes and StereoPannerNodes on an edge are applied by the worklet
// thread, a PannerNode on the way to the destination by an engine stream of
// its own, and any other effect is the master bus's, as for every live source.

#include "host_audio_worklet.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <utility>

namespace broaudio::api {

namespace {

constexpr size_t kMaxPaths = 256;
constexpr size_t kIdleTaps = 2;

struct TrackedSource {
    std::weak_ptr<LiveSource> live;
    WeakObject node;
    ev::Persistent pin;                    // while a worklet hears it
    const WorkletScope* scope = nullptr;   // whose tap it plays into
    int bus = -1;
};

struct FeedEntry {
    std::weak_ptr<HostAudioParam> param;
    std::weak_ptr<ParamFeed> feed;
};

struct RouteState {
    std::vector<TrackedSource> sources;
    std::vector<WeakObject> mics;  // connected MediaStreamAudioSourceNodes
    std::unordered_map<const HostAudioParam*, FeedEntry> feeds;
    bool routing = false;
};

// Per thread and never freed, for the reason LiveRegistry is.
RouteState& state() {
    static thread_local auto* s = new RouteState();
    return *s;
}

// One way from a node to the destination, to a worklet's input or to a
// MediaStreamAudioDestinationNode.
struct Path {
    int output = 0;
    std::vector<ParamRef> gains, pans;
    HostPannerNode* panner = nullptr;
    HostAudioWorkletNode* worklet = nullptr;
    HostMediaStreamDestinationNode* recorder = nullptr;  // neither: the destination
    int input = 0;
};

void walk(Value from, const Path& so_far, std::vector<HostAudioNode*>& stack, broaudio::Engine& eng, double now,
          std::vector<Path>& out) {
    HostAudioNode* node = hostAudioNodeOf(from);
    if (!node) return;
    stack.push_back(node);
    std::vector<ev::Persistent> targets = connectTargetsOf(from);
    for (size_t i = 0; i < targets.size() && out.size() < kMaxPaths; ++i) {
        HostAudioNode* to = hostAudioNodeOf(targets[i].get());
        // A way back to where it came from is no way out (and a worklet
        // feeding itself hears silence there).
        if (!to || std::find(stack.begin(), stack.end(), to) != stack.end()) continue;
        const uint32_t port = i < node->targetPorts.size() ? node->targetPorts[i] : 0;
        Path p = so_far;
        if (stack.size() == 1) p.output = static_cast<int>(port >> 16);
        switch (to->nodeType) {
        case AudioNodeType::Destination:
            out.push_back(std::move(p));
            continue;
        case AudioNodeType::AudioWorklet:
            p.worklet = reinterpret_cast<HostAudioWorkletNode*>(to);
            p.input = static_cast<int>(port & 0xffff);
            out.push_back(std::move(p));
            continue;
        case AudioNodeType::MediaStreamDestination:
            p.recorder = reinterpret_cast<HostMediaStreamDestinationNode*>(to);
            out.push_back(std::move(p));
            continue;
        case AudioNodeType::Gain:
            if (auto& g = reinterpret_cast<HostGainNode*>(to)->gainParam) p.gains.push_back(g);
            break;
        case AudioNodeType::StereoPanner:
            if (auto& g = reinterpret_cast<HostStereoPannerNode*>(to)->panParam) p.pans.push_back(g);
            break;
        case AudioNodeType::Panner:
            p.panner = reinterpret_cast<HostPannerNode*>(to);
            break;
        default:
            engageMasterEffect(eng, to, now);
            break;
        }
        walk(targets[i].get(), p, stack, eng, now, out);
    }
    stack.pop_back();
}

std::vector<Path> pathsFrom(Value node, broaudio::Engine& eng) {
    std::vector<Path> out;
    std::vector<HostAudioNode*> stack;
    walk(node, Path{}, stack, eng, eng.currentTime(), out);
    return out;
}

FeedRef feedFor(const ParamRef& param) {
    FeedEntry& e = state().feeds[param.get()];
    if (e.param.lock() == param)
        if (FeedRef feed = e.feed.lock()) return feed;
    auto feed = std::make_shared<ParamFeed>();
    feed->publish(*param);
    e.param = param;
    e.feed = feed;
    return feed;
}

std::vector<FeedRef> feedsFor(const std::vector<ParamRef>& params) {
    std::vector<FeedRef> out;
    out.reserve(params.size());
    for (const ParamRef& p : params) out.push_back(feedFor(p));
    return out;
}

int tapFor(WorkletRoute& r, const void* owner, int channels, broaudio::Engine& eng) {
    auto it = std::find_if(r.taps.begin(), r.taps.end(), [&](const auto& t) { return t.owner == owner; });
    if (it == r.taps.end())
        it = std::find_if(r.taps.begin(), r.taps.end(), [](const auto& t) { return t.owner == nullptr; });
    if (it == r.taps.end()) {
        WorkletRoute::Tap t;
        t.ring = std::make_shared<TapRing>(static_cast<size_t>(kWorkletStreamRing) * 2);
        t.bus = eng.createBus(t.ring);
        r.taps.push_back(std::move(t));
        it = r.taps.end() - 1;
    }
    it->owner = owner;
    it->channels = channels;
    return static_cast<int>(it - r.taps.begin());
}

// Off the master bus and onto `bus`, with nothing of its path left on it.
void playInto(TrackedSource& s, LiveSource& live, const WorkletScope* scope, int bus, broaudio::Engine& eng) {
    if (s.scope == scope && s.bus == bus) return;
    s.scope = scope;
    s.bus = bus;
    live.pathGains.clear();
    live.pathPan = nullptr;
    for (ParamRef& p : live.position) p = nullptr;
    live.lastGain = -1.0f;
    live.lastPan = -2.0f;
    if (live.kind == LiveSource::Kind::Voice) {
        eng.setVoiceSpatialEnabled(live.id, false);
        eng.setVoiceBus(live.id, bus);
    } else {
        eng.setPlaybackSpatialEnabled(live.id, false);
        eng.setPlaybackPan(live.id, 0.0f);
        eng.setPlaybackBus(live.id, bus);
    }
}

int channelsOf(const LiveSource& s) {
    if (!s.mono) return 2;
    const bool panned = s.ownPan && (s.ownPan->value != 0.0f || !s.ownPan->timeline.empty());
    return panned ? 2 : 1;
}

int sinkFor(WorkletRoute& r, LiveGraph& g, HostPannerNode* panner, broaudio::Engine& eng) {
    if (!panner) return 0;
    auto it = std::find_if(r.panners.begin(), r.panners.end(), [&](const auto& s) { return s.panner == panner; });
    if (it == r.panners.end()) {
        WorkletRoute::PannerSink s;
        s.panner = panner;
        s.stream = eng.createStream(2, kWorkletStreamRing);
        if (s.stream < 0) return 0;
        s.live = std::make_shared<LiveSource>();
        s.live->kind = LiveSource::Kind::Playback;
        s.live->id = s.stream;
        s.live->mono = false;
        for (int i = 0; i < 3; ++i) s.live->position[i] = panner->positionParams[i];
        registerLiveSource(s.live);
        r.panners.push_back(std::move(s));
        it = r.panners.end() - 1;
    }
    if (!it->used) {
        it->used = true;
        g.sinks.push_back(it->stream);
        eng.setPlaybackSpatialEnabled(it->stream, true);
        eng.setPlaybackSpatialRefDistance(it->stream, panner->refDistance);
        eng.setPlaybackSpatialMaxDistance(it->stream, panner->maxDistance);
        eng.setPlaybackSpatialRolloff(it->stream, panner->rolloffFactor);
        eng.setPlaybackSpatialDistanceModel(it->stream, parseDistanceModel(panner->distanceModel));
    }
    return static_cast<int>(std::find(g.sinks.begin(), g.sinks.end(), it->stream) - g.sinks.begin());
}

// Processing order: a node after what feeds it. An edge that closes a cycle is
// dropped, so a loop of worklets is silent where it closes.
void orderNodes(LiveGraph& g) {
    const size_t n = g.nodes.size();
    std::vector<int> mark(n, 0), order;
    std::vector<uint8_t> dropped(g.edges.size(), 0);
    std::function<void(int)> visit = [&](int node) {
        mark[static_cast<size_t>(node)] = 1;
        for (size_t e = 0; e < g.edges.size(); ++e) {
            const LiveEdge& edge = g.edges[e];
            if (edge.fromTap || edge.toSink || edge.dst != node) continue;
            const int m = mark[static_cast<size_t>(edge.src)];
            if (m == 1) dropped[e] = 1;
            else if (m == 0) visit(edge.src);
        }
        mark[static_cast<size_t>(node)] = 2;
        order.push_back(node);
    };
    for (size_t i = 0; i < n; ++i)
        if (mark[i] == 0) visit(static_cast<int>(i));

    std::vector<int> position(n, 0);
    std::vector<LiveNode> nodes;
    for (int old : order) {
        position[static_cast<size_t>(old)] = static_cast<int>(nodes.size());
        nodes.push_back(std::move(g.nodes[static_cast<size_t>(old)]));
    }
    g.nodes = std::move(nodes);
    std::vector<LiveEdge> edges;
    for (size_t e = 0; e < g.edges.size(); ++e) {
        if (dropped[e]) continue;
        LiveEdge edge = std::move(g.edges[e]);
        if (!edge.fromTap) edge.src = position[static_cast<size_t>(edge.src)];
        if (!edge.toSink) edge.dst = position[static_cast<size_t>(edge.dst)];
        edges.push_back(std::move(edge));
    }
    g.edges = std::move(edges);
}

void pruneSources() {
    auto& s = state();
    std::erase_if(s.sources, [](const TrackedSource& t) {
        const auto live = t.live.lock();
        return !live || live->ended;
    });
    std::erase_if(s.mics, [](const WeakObject& m) { return !ev::isObject(m.get()); });
    std::erase_if(s.feeds, [](const auto& f) { return f.second.feed.expired(); });
}

bool hearsSources(const WorkletScope* scope) {
    const auto& sources = state().sources;
    return std::any_of(sources.begin(), sources.end(), [&](const TrackedSource& s) { return s.scope == scope; });
}

WorkletRoute::Mixing mixingOf(const HostAudioNode& n) { return {n.channelCount, n.channelCountMode, n.discrete}; }

// The mic's captured frames into the route's ring, while something wants them.
bool micInto(WorkletRoute& r, bool wanted, broaudio::Engine& eng) {
    if (!wanted) {
        if (r.mic != broaudio::kInvalidMicTapId) eng.removeMicTap(r.mic);
        r.mic = broaudio::kInvalidMicTapId;
        r.micRing = nullptr;
        return false;
    }
    if (r.mic == broaudio::kInvalidMicTapId) {
        r.micRing = std::make_shared<TapRing>(static_cast<size_t>(kWorkletStreamRing));
        r.mic = eng.addMicTap(broaudio::MicTapConfig{}, [ring = r.micRing](const float* samples, int count) {
            const size_t n = static_cast<size_t>(std::max(count, 0));
            if (ring->availableWrite() >= n) ring->push(samples, n);
        });
        if (r.mic == broaudio::kInvalidMicTapId) r.micRing = nullptr;
    }
    return r.micRing != nullptr;
}

// Headless: the engine is about to render `frames` on this thread.
void renderHook(int frames) {
    for (const WorkletContextRef& c : workletContexts()) {
        if (c->dead || c->route.stream < 0) continue;
        c->scope->runSync([frames](WorkletRealm& realm, WorkletMixer& mixer) { mixer.renderAhead(realm, frames); });
    }
}

void routeContext(WorkletContext& ctx, broaudio::Engine& eng) {
    WorkletRoute& r = ctx.route;
    const WorkletScope* scope = ctx.scope.get();
    if (ctx.nodes.empty() && ctx.records.empty() && !hearsSources(scope)) {
        releaseWorkletRoute(ctx);
        return;
    }
    if (r.stream < 0) {
        r.stream = eng.createStream(2, kWorkletStreamRing);
        if (r.stream < 0) return;
        // Only where no device calls back: there the JS thread renders the
        // engine, and may wait for the worklet's.
        if (std::strcmp(eng.audioBackendName(), "none") == 0) eng.setRenderBlockHook(&renderHook);
    }
    auto graph = std::make_shared<LiveGraph>();
    LiveGraph& g = *graph;
    g.engine = &eng;
    g.selfPaced = std::strcmp(eng.audioBackendName(), "none") != 0;
    g.sinks.push_back(r.stream);
    g.records = ctx.records;
    for (auto& p : r.panners) p.used = false;
    r.connected.clear();
    r.mixing.clear();

    std::vector<ev::Persistent> objects;
    std::unordered_map<const WorkletNodeShared*, int> index;
    for (const WorkletNodeEntry& entry : ctx.nodes) {
        const Value object = ev::isObject(entry.pin.get()) ? entry.pin.get() : entry.node.get();
        HostAudioWorkletNode* host = workletNodeOf(object);
        if (!host) continue;
        index[entry.shared.get()] = static_cast<int>(g.nodes.size());
        objects.emplace_back(object);
        LiveNode n;
        n.node = entry.shared;
        n.channelCount = host->base.channelCount;
        n.channelCountMode = host->base.channelCountMode;
        n.discrete = host->base.discrete;
        n.params = feedsFor(host->params);
        r.mixing[entry.shared->id] = mixingOf(host->base);
        g.nodes.push_back(std::move(n));
    }

    auto targetOf = [&](const Path& p) {
        const auto it = p.worklet ? index.find(p.worklet->shared.get()) : index.end();
        return it != index.end() && static_cast<uint32_t>(p.input) < p.worklet->shared->inputs ? it->second : -1;
    };
    auto recorded = [&](const Path& p) { return p.recorder && p.recorder->scope.get() == scope; };
    auto addEdges = [&](const std::vector<Path>& paths, bool fromTap, int src, bool toDestination) {
        for (const Path& p : paths) {
            LiveEdge e;
            e.fromTap = fromTap;
            e.src = src;
            e.output = p.output;
            e.toSink = p.worklet == nullptr;
            if (p.recorder) {
                const auto at = std::find(g.records.begin(), g.records.end(), p.recorder->record);
                if (at == g.records.end()) continue;  // another context's
                e.dst = recordTarget(static_cast<size_t>(at - g.records.begin()));
            } else if (e.toSink) {
                if (!toDestination) continue;
                e.dst = sinkFor(r, g, p.panner, eng);
            } else {
                e.dst = targetOf(p);
                if (e.dst < 0) continue;
                e.input = p.input;
                r.connected[p.worklet->shared->id] = true;
            }
            e.gains = feedsFor(p.gains);
            e.pans = feedsFor(p.pans);
            g.edges.push_back(std::move(e));
        }
    };
    auto reaches = [&](const std::vector<Path>& paths) {
        return std::any_of(paths.begin(), paths.end(), [&](const Path& p) { return targetOf(p) >= 0 || recorded(p); });
    };

    for (size_t i = 0; i < objects.size(); ++i)
        addEdges(pathsFrom(objects[i].get(), eng), false, static_cast<int>(i), true);

    std::unordered_set<const void*> heard;
    for (TrackedSource& s : state().sources) {
        const auto live = s.live.lock();
        const Value object = s.node.get();
        if (!live || live->id < 0 || !ev::isObject(object) || (s.scope && s.scope != scope)) continue;
        const std::vector<Path> paths = pathsFrom(object, eng);
        if (!s.scope && !reaches(paths)) continue;
        const int tap = tapFor(r, live.get(), channelsOf(*live), eng);
        heard.insert(live.get());
        playInto(s, *live, scope, r.taps[static_cast<size_t>(tap)].bus, eng);
        HostOscillatorNode* osc = oscOf(object);
        s.pin.set(osc && osc->stopped ? ev::undefined() : object);
        addEdges(paths, true, tap, true);
    }
    for (const MediaElementRoute& m : mediaElementRoutes()) {
        const std::vector<Path> paths = pathsFrom(m.node.get(), eng);
        const auto mine = std::find_if(r.taps.begin(), r.taps.end(),
                                       [&](const auto& t) { return t.owner == m.output.get(); });
        if (mine == r.taps.end() && (m.output->bus != 0 || !reaches(paths))) continue;
        const int tap = tapFor(r, m.output.get(), 2, eng);
        heard.insert(m.output.get());
        m.output->bus = r.taps[static_cast<size_t>(tap)].bus;
        addEdges(paths, true, tap, true);
    }
    for (auto& t : r.taps)
        if (t.owner && !heard.count(t.owner)) t.owner = nullptr;
    // A tap bus costs a bus's effects each block: two wait for the next sources.
    size_t idle = 0;
    for (size_t i = r.taps.size(); i-- > 0;) {
        // Edges hold tap indices, so only a tail of idle taps can go.
        if (r.taps[i].owner) break;
        if (++idle <= kIdleTaps) continue;
        eng.deleteBus(r.taps[i].bus);
        r.taps.erase(r.taps.begin() + static_cast<std::ptrdiff_t>(i));
    }
    for (const auto& t : r.taps) g.taps.push_back(LiveTap{t.ring, 2, t.channels});

    bool micHeard = false;
    std::vector<std::vector<Path>> micPaths;
    for (const WeakObject& m : state().mics) {
        const Value object = m.get();
        if (!ev::isObject(object)) continue;
        micPaths.push_back(pathsFrom(object, eng));
        micHeard = micHeard || reaches(micPaths.back());
    }
    if (micInto(r, micHeard, eng)) {
        const int tap = static_cast<int>(g.taps.size());
        g.taps.push_back(LiveTap{r.micRing, 1, 1});
        // What the user hears of the microphone directly is ctx.micMuted's.
        for (const auto& paths : micPaths) addEdges(paths, true, tap, false);
    }

    std::erase_if(r.panners, [&](const auto& p) {
        if (!p.used) eng.closeStream(p.stream);
        return !p.used;
    });
    orderNodes(g);
    ctx.scope->post([graph](WorkletRealm&, WorkletMixer& mixer) { mixer.setGraph(graph); });
    const double now = eng.currentTime();
    refreshMediaElementSources(now);
}

}  // namespace

void rerouteWorklets() {
    auto& s = state();
    if (s.routing) return;
    const std::vector<WorkletContextRef> contexts = workletContexts();
    const bool any = std::any_of(contexts.begin(), contexts.end(), [](const WorkletContextRef& c) {
        return c->scope->live() && !c->dead && (!c->nodes.empty() || !c->records.empty() || c->route.stream >= 0);
    });
    if (!any) return;
    auto* eng = getAudioEngine();
    if (!eng) return;
    struct Routing {
        bool& flag;
        explicit Routing(bool& f) : flag(f) { flag = true; }
        ~Routing() { flag = false; }
    } routing(s.routing);
    pruneSources();
    for (const WorkletContextRef& c : contexts)
        if (c->scope->live() && !c->dead) routeContext(*c, *eng);
}

void workletSourceStarted(Value node, const std::shared_ptr<LiveSource>& live) {
    TrackedSource t;
    t.live = live;
    t.node.set(node);
    pruneSources();
    state().sources.push_back(std::move(t));
    rerouteWorklets();
}

void workletGraphChanged(Value source) {
    if (HostAudioNode* n = hostAudioNodeOf(source); n && n->nodeType == AudioNodeType::MediaStreamSource) {
        auto& mics = state().mics;
        const bool known = std::any_of(mics.begin(), mics.end(),
                                       [&](const WeakObject& m) { return hostAudioNodeOf(m.get()) == n; });
        if (!known) {
            mics.emplace_back();
            mics.back().set(source);
        }
    }
    rerouteWorklets();
}

void workletParamChanged(const HostAudioParam* param) {
    auto& feeds = state().feeds;
    if (feeds.empty()) return;
    const auto it = feeds.find(param);
    if (it == feeds.end() || it->second.param.lock().get() != param) return;
    if (const FeedRef feed = it->second.feed.lock()) feed->publish(*param);
}

void tickWorkletRoutes() {
    bool stale = false;
    for (TrackedSource& s : state().sources) {
        if (!s.scope) continue;
        const auto live = s.live.lock();
        stale = stale || !live || live->ended;
        if (HostOscillatorNode* osc = oscOf(s.pin.get()); osc && osc->stopped) s.pin.set(ev::undefined());
    }
    for (const WorkletContextRef& c : workletContexts()) {
        if (!c->scope->live() || c->dead) continue;
        for (WorkletNodeEntry& n : c->nodes) {
            const Value object = ev::isObject(n.pin.get()) ? n.pin.get() : n.node.get();
            const auto connected = c->route.connected.find(n.shared->id);
            const bool sounds = n.shared->active.load(std::memory_order_acquire) ||
                                (connected != c->route.connected.end() && connected->second);
            n.pin.set(sounds ? object : ev::undefined());
            if (HostAudioWorkletNode* host = workletNodeOf(object)) {
                const auto was = c->route.mixing.find(n.shared->id);
                stale = stale || was == c->route.mixing.end() || !(was->second == mixingOf(host->base));
            }
        }
    }
    if (stale) rerouteWorklets();
}

void releaseWorkletRoute(WorkletContext& ctx) {
    WorkletRoute& r = ctx.route;
    auto* eng = existingAudioEngine();
    if (r.stream >= 0 && eng) {
        for (TrackedSource& s : state().sources) {
            if (s.scope != ctx.scope.get()) continue;
            // Nothing is left to hear it.
            if (const auto live = s.live.lock()) {
                if (live->kind == LiveSource::Kind::Voice) eng->stopVoice(live->id, 0.0);
                else eng->stopPlayback(live->id);
            }
            s.scope = nullptr;
            s.bus = -1;
            s.pin.set(ev::undefined());
        }
        for (const MediaElementRoute& m : mediaElementRoutes()) {
            const bool mine = std::any_of(r.taps.begin(), r.taps.end(),
                                          [&](const auto& t) { return t.owner == m.output.get(); });
            if (mine) m.output->bus = 0;
        }
        refreshMediaElementSources(eng->currentTime());
        micInto(r, false, *eng);
        for (const auto& p : r.panners) eng->closeStream(p.stream);
        eng->closeStream(r.stream);
        for (const auto& t : r.taps) eng->deleteBus(t.bus);
        auto silent = std::make_shared<LiveGraph>();
        silent->engine = eng;
        ctx.scope->post([silent](WorkletRealm&, WorkletMixer& mixer) { mixer.setGraph(silent); });
    }
    r = WorkletRoute{};
}

void releaseAllWorkletRouting() {
    auto& s = state();
    s.sources.clear();
    s.mics.clear();
    s.feeds.clear();
}

}  // namespace broaudio::api
