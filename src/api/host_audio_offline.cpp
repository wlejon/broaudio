// OfflineAudioContext: a context that renders its node graph as fast as it
// can into an AudioBuffer instead of playing it (Web Audio, "The
// OfflineAudioContext Interface"). Its graph is an AudioContext's
// (host_audio_graph.h) with a clock of its own, rendered by the same renderer.
// Rendering starts after the script that called startRendering() (a promise
// job), stops at each suspend(time) until resume(), and ends with the promise
// resolved with the buffer, then `complete` (OfflineAudioCompletionEvent) and
// `statechange`.

#include "host_audio_worklet.h"

#include <cmath>
#include <functional>
#include <utility>

namespace broaudio::api {

HostClass g_offlineAudioContextClass;

namespace {

HostClass g_offlineCompletionEventClass;

inline constexpr uint32_t kHostOfflineContextTag = 0x4F414358u;  // 'OACX'

struct HostOfflineContext {
    uint32_t tag = kHostOfflineContextTag;
    std::string state = "suspended";
    bool started = false;
    int channels = 1;
    int64_t length = 0;
    int64_t frame = 0;  // frames rendered so far
    std::shared_ptr<double> clock = std::make_shared<double>(0.0);
    std::unique_ptr<AudioGraph> graph;
    std::vector<std::vector<float>> output;  // [channel][length]
    std::vector<int64_t> suspendFrames;      // pending suspend(time)s, by frame

    double sampleRate() const { return graph->sampleRate(); }
};

struct HostCompletionEvent {
    uint32_t tag = 0x4F414345u;  // 'OACE'
};

HostOfflineContext* offlineContextOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* p = static_cast<HostOfflineContext*>(g_offlineAudioContextClass.unwrap(v));
    return p && p->tag == kHostOfflineContextTag ? p : nullptr;
}

// Run `fn` as a promise job: after the script running now, before the next
// task.
void queueJob(std::function<void()> fn) {
    ev::Persistent p(ev::createPromise());
    ev::resolvePromise(p.get(), ev::undefined());
    auto shared = std::make_shared<std::function<void()>>(std::move(fn));
    ev::Persistent cb(ev::makeFunction([shared](Value, std::span<const Value>) -> Value {
        (*shared)();
        return ev::undefined();
    }, 1));
    ev::Persistent then(ev::getProperty(p.get(), "then"));
    const Value arg = cb.get();
    ev::call(then.get(), p.get(), std::span<const Value>(&arg, 1));
}

void setState(const ev::Persistent& ctx, HostOfflineContext* c, const char* state) {
    if (c->state == state) return;
    c->state = state;
    ev::Persistent target(ctx.get());
    queueJob([target]() { dispatchTargetEvent(target.get(), "statechange", ev::undefined()); });
}

// The pending promise of suspend() at `frame`, kept on the context object as
// `_suspends["f<frame>"]` (traced, like `_targets`).
std::string suspendKey(int64_t frame) { return "f" + std::to_string(frame); }

void renderQuanta(HostOfflineContext& c, int64_t end, WorkletRealm* realm) {
    Renderer& r = *c.graph->renderer();
    r.applyPublished();
    while (c.frame < end) {
        r.frame = c.frame;
        const AudioBus* bus = r.renderQuantum(c.graph->listenerAt(*c.clock), realm, 0);
        const size_t at = static_cast<size_t>(c.frame);
        const size_t n = static_cast<size_t>(std::min<int64_t>(kRenderQuantum, c.length - c.frame));
        for (int ch = 0; bus && ch < std::min(c.channels, bus->channels); ++ch)
            std::copy_n(bus->channel(ch), n, c.output[static_cast<size_t>(ch)].begin() + static_cast<std::ptrdiff_t>(at));
        if (realm) realm->endQuantum(r.frame);
        c.frame += kRenderQuantum;
        *c.clock = static_cast<double>(c.frame) / r.sampleRate();
    }
}

void renderStep(const ev::Persistent& ctx);

void scheduleRender(const ev::Persistent& ctx) {
    ev::Persistent target(ctx.get());
    queueJob([target]() { renderStep(target); });
}

// `ended` for the sources that have played to their end, each as a job of its own.
void fireEnded(const ev::Persistent& ctx) {
    ev::Persistent playing(ev::getProperty(ctx.get(), "_playing"));
    if (!ev::isObject(playing.get())) return;
    const uint32_t count = saturateU32(ev::toDouble(ev::getProperty(playing.get(), "length")));
    ev::Persistent on(ev::makeArray());
    uint32_t kept = 0;
    for (uint32_t i = 0; i < count; ++i) {
        ev::Persistent source(ev::getElement(playing.get(), i));
        const HostAudioNode* n = hostAudioNodeOf(source.get());
        if (!n) continue;
        if (!n->node->render->ended.load(std::memory_order_acquire)) {
            ev::setElement(on.get(), kept++, source.get());
            continue;
        }
        n->node->playing = false;
        queueJob([source]() { dispatchTargetEvent(source.get(), "ended", ev::undefined()); });
    }
    ev::setProperty(ctx.get(), "_playing", on.get());
}

void renderStep(const ev::Persistent& ctx) {
    HostOfflineContext* c = offlineContextOf(ctx.get());
    if (!c || c->state != "running") return;
    int64_t end = c->length;
    for (int64_t f : c->suspendFrames)
        if (f >= c->frame && f < end) end = f;
    c->graph->flush(/*now=*/true);
    // With worklets, on their thread, this one waiting: process() runs in graph
    // order, at the frame it renders. If their program was ended the rest is
    // rendered here, their nodes silent.
    const auto scope = offlineWorkletScope(ctx.get());
    while (c->frame < end) {
        // Up to where a script processor has a block for the script.
        const int64_t next = std::min(end, nextScriptFrame(*c->graph, c->frame));
        if (scope) scope->runSync([&](WorkletRealm& realm) { renderQuanta(*c, next, &realm); });
        renderQuanta(*c, next, nullptr);
        tickScriptProcessors(c->graph.get());
        c = offlineContextOf(ctx.get());
        c->graph->flush(/*now=*/true);
    }
    c->graph->tick();
    fireEnded(ctx);
    c = offlineContextOf(ctx.get());
    if (c->frame < c->length) {
        // At a suspend(time): suspended until resume(), its promise resolved.
        const int64_t frame = c->frame;
        c->suspendFrames.erase(std::remove(c->suspendFrames.begin(), c->suspendFrames.end(), frame),
                               c->suspendFrames.end());
        setState(ctx, c, "suspended");
        ev::Persistent map(ev::getProperty(ctx.get(), "_suspends"));
        if (ev::isObject(map.get())) {
            ev::Persistent promise(ev::getProperty(map.get(), suspendKey(frame)));
            ev::deleteProperty(map.get(), suspendKey(frame));
            if (ev::isObject(promise.get())) ev::resolvePromise(promise.get(), ev::undefined());
        }
        return;
    }
    // Done: the buffer, the promise, then `complete`.
    ev::Persistent buffer(makeAudioBufferValue(c->channels, static_cast<int>(c->length), static_cast<int>(c->sampleRate())));
    if (HostAudioBuffer* hb = hostAudioBufferOf(buffer.get())) hb->channels = std::move(c->output);
    c->output.clear();
    setState(ctx, c, "closed");
    ev::Persistent promise(ev::getProperty(ctx.get(), "_renderPromise"));
    if (ev::isObject(promise.get())) ev::resolvePromise(promise.get(), buffer.get());
    ev::Persistent target(ctx.get());
    queueJob([target, buffer]() {
        ev::Persistent evt(g_offlineCompletionEventClass.make(new HostCompletionEvent(), [](void* p) {
            delete static_cast<HostCompletionEvent*>(p);
        }));
        {
            ev::Persistent typeStr(ev::fromUtf8("complete"));
            ev::setProperty(evt.get(), "type", typeStr.get());
        }
        ev::setProperty(evt.get(), "renderedBuffer", buffer.get());
        ev::setProperty(evt.get(), "target", target.get());
        ev::setProperty(evt.get(), "currentTarget", target.get());
        dispatchTargetEvent(target.get(), "complete", evt.get());
    });
}

Value rejected(const char* name, const std::string& message) {
    ev::Persistent p(ev::createPromise());
    ev::Persistent err(hostMakeDomError(name, message));
    ev::rejectPromise(p.get(), err.get());
    return p.get();
}

// ---- OfflineAudioContext ----------------------------------------------------------

Value constructOfflineContext(std::span<const Value> a) {
    // (numberOfChannels, length, sampleRate) or ({numberOfChannels, length, sampleRate}).
    double channels = 1, length = 0, rate = 0;
    if (!a.empty() && ev::isObject(a[0])) {
        ev::Persistent opts(a[0]);
        Value v = ev::getProperty(opts.get(), "numberOfChannels");
        if (!ev::isUndefined(v)) channels = ev::toDouble(v);
        v = ev::getProperty(opts.get(), "length");
        if (ev::isUndefined(v)) return ev::throwTypeError("OfflineAudioContext: options.length is required");
        length = ev::toDouble(v);
        v = ev::getProperty(opts.get(), "sampleRate");
        if (ev::isUndefined(v)) return ev::throwTypeError("OfflineAudioContext: options.sampleRate is required");
        rate = ev::toDouble(v);
    } else {
        if (a.size() < 3) return ev::throwTypeError("OfflineAudioContext: 3 arguments required");
        channels = numAt(a, 0);
        length = numAt(a, 1);
        rate = numAt(a, 2);
    }
    if (!(channels >= 1 && channels <= 32))
        return throwNotSupportedError("OfflineAudioContext: numberOfChannels must be in 1..32");
    if (!(length >= 1 && length <= (1 << 28) / channels))
        return throwNotSupportedError("OfflineAudioContext: length must be positive");
    if (!(rate >= 3000 && rate <= 768000))
        return throwNotSupportedError("OfflineAudioContext: sampleRate must be in 3000..768000");

    auto* c = new HostOfflineContext();
    c->channels = static_cast<int>(channels);
    c->length = static_cast<int64_t>(length);
    c->graph = std::make_unique<AudioGraph>(std::floor(rate), false, [clock = c->clock] { return *clock; });
    NodeSettings& heard = c->graph->destination()->edit();
    heard.channelCount = static_cast<uint32_t>(channels);
    heard.channelCountMode = NodeSettings::kModeExplicit;
    ev::Persistent ctx(g_offlineAudioContextClass.make(c, [](void* p) { delete static_cast<HostOfflineContext*>(p); }));
    {
        ev::Persistent suspends(ev::createObject());
        ev::setProperty(ctx.get(), "_suspends", suspends.get());
    }
    {
        ev::Persistent destination(makeDestinationNodeValue(ctx.get()));
        ev::setProperty(ctx.get(), "destination", destination.get());
        ev::Persistent listener(makeListenerValue(*c->graph));
        ev::setProperty(ctx.get(), "listener", listener.get());
    }
    ev::setProperty(ctx.get(), "oncomplete", ev::null());
    ev::setProperty(ctx.get(), "onstatechange", ev::null());
    return ctx.get();
}

void decorateOfflineContextProto(ObjectBuilder& b) {
    b.accessor("length", [](Value self_, std::span<const Value>) {
        HostOfflineContext* c = offlineContextOf(self_);
        return ev::fromDouble(c ? static_cast<double>(c->length) : 0.0);
    }, nullptr);
    b.accessor("sampleRate", [](Value self_, std::span<const Value>) {
        HostOfflineContext* c = offlineContextOf(self_);
        return ev::fromDouble(c ? c->sampleRate() : 0.0);
    }, nullptr);
    b.accessor("currentTime", [](Value self_, std::span<const Value>) {
        HostOfflineContext* c = offlineContextOf(self_);
        return ev::fromDouble(c ? *c->clock : 0.0);
    }, nullptr);
    b.accessor("state", [](Value self_, std::span<const Value>) {
        HostOfflineContext* c = offlineContextOf(self_);
        return ev::fromUtf8(c ? c->state : "closed");
    }, nullptr);

    decorateBaseAudioContextMembers(b);
    decorateEventTargetMembers(b);

    b.def("startRendering", 0, [](Value self_, std::span<const Value>) -> Value {
        ev::Persistent ctx(self_);
        HostOfflineContext* c = offlineContextOf(ctx.get());
        if (!c) return ev::throwTypeError("startRendering: not an OfflineAudioContext");
        if (c->started) return rejected("InvalidStateError", "startRendering: already started");
        c->started = true;
        c->output.assign(static_cast<size_t>(c->channels),
                                std::vector<float>(static_cast<size_t>(c->length), 0.0f));
        ev::Persistent promise(ev::createPromise());
        ev::setProperty(ctx.get(), "_renderPromise", promise.get());
        c = offlineContextOf(ctx.get());
        setState(ctx, c, "running");
        scheduleRender(ctx);
        return promise.get();
    });

    // suspend(suspendTime): rendering stops at that time (rounded up to a
    // render quantum) and the promise resolves; resume() goes on.
    b.def("suspend", 1, [](Value self_, std::span<const Value> a) -> Value {
        ev::Persistent ctx(self_);
        HostOfflineContext* c = offlineContextOf(ctx.get());
        if (!c) return ev::throwTypeError("suspend: not an OfflineAudioContext");
        if (!hasArg(a, 0)) return rejected("TypeError", "suspend: 1 argument required");
        const double t = numAt(a, 0);
        if (c->state == "closed") return rejected("InvalidStateError", "suspend: the context is closed");
        if (!(t >= 0.0)) return rejected("InvalidStateError", "suspend: negative suspend time");
        int64_t frame = static_cast<int64_t>(std::ceil(t * c->sampleRate() / kRenderQuantum)) * kRenderQuantum;
        if (frame >= c->length || frame < c->frame || (c->started && frame == c->frame))
            return rejected("InvalidStateError", "suspend: the time is outside what is left to render");
        for (int64_t f : c->suspendFrames)
            if (f == frame) return rejected("InvalidStateError", "suspend: a suspend is already scheduled at that time");
        c->suspendFrames.push_back(frame);
        ev::Persistent promise(ev::createPromise());
        ev::Persistent map(ev::getProperty(ctx.get(), "_suspends"));
        if (ev::isObject(map.get())) ev::setProperty(map.get(), suspendKey(frame), promise.get());
        return promise.get();
    });

    b.def("resume", 0, [](Value self_, std::span<const Value>) -> Value {
        ev::Persistent ctx(self_);
        HostOfflineContext* c = offlineContextOf(ctx.get());
        if (!c) return ev::throwTypeError("resume: not an OfflineAudioContext");
        if (!c->started) return rejected("InvalidStateError", "resume: rendering has not started");
        if (c->state == "closed") return rejected("InvalidStateError", "resume: the context is closed");
        ev::Persistent promise(ev::createPromise());
        if (c->state == "suspended") {
            setState(ctx, c, "running");
            scheduleRender(ctx);
        }
        ev::resolvePromise(promise.get(), ev::undefined());
        return promise.get();
    });
}

}  // namespace

// Held by its context, in a list the collector sees: one that is never rendered
// keeps nothing alive but itself.
static void addToList(const ev::Persistent& context, const char* name, const ev::Persistent& object) {
    ev::Persistent list(ev::getProperty(context.get(), name));
    if (!ev::isObject(list.get())) {
        list.set(ev::makeArray());
        ev::setProperty(context.get(), name, list.get());
    }
    const uint32_t count = saturateU32(ev::toDouble(ev::getProperty(list.get(), "length")));
    ev::setElement(list.get(), count, object.get());
}

void holdOfflineSource(Value object) {
    ev::Persistent source(object), context(ev::getProperty(source.get(), "context"));
    if (offlineContextOf(context.get())) addToList(context, "_playing", source);
}

void keepWithContext(Value contextValue, Value object) {
    addToList(ev::Persistent(contextValue), "_kept", ev::Persistent(object));
}

AudioGraph* offlineContextGraph(Value context) {
    const HostOfflineContext* c = offlineContextOf(context);
    return c ? c->graph.get() : nullptr;
}

void installOfflineAudioGlobals() {
    g_offlineAudioContextClass.install(
        "OfflineAudioContext", 3, [](Value, std::span<const Value> a) { return constructOfflineContext(a); },
        decorateOfflineContextProto);
    inheritEventTarget(g_offlineAudioContextClass);
    g_offlineCompletionEventClass.install(
        "OfflineAudioCompletionEvent", 2,
        [](Value, std::span<const Value> a) -> Value {
            ev::Persistent type(a.empty() ? ev::fromUtf8("") : a[0]);
            ev::Persistent buffer(a.size() >= 2 && ev::isObject(a[1]) ? ev::getProperty(a[1], "renderedBuffer") : ev::undefined());
            if (!hostAudioBufferOf(buffer.get()))
                return ev::throwTypeError("OfflineAudioCompletionEvent: renderedBuffer must be an AudioBuffer");
            ev::Persistent evt(g_offlineCompletionEventClass.make(new HostCompletionEvent(), [](void* p) {
                delete static_cast<HostCompletionEvent*>(p);
            }));
            ev::Persistent typeStr(ev::fromUtf8(ev::toUtf8(type.get())));
            ev::setProperty(evt.get(), "type", typeStr.get());
            ev::setProperty(evt.get(), "renderedBuffer", buffer.get());
            return evt.get();
        },
        nullptr);
}

}  // namespace broaudio::api
