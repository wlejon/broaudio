// AudioWorklet and AudioWorkletNode, and what the JS thread does for them each
// tick: settles addModule(), delivers the processors' messages and errors,
// lets go of nodes that are done. host_audio_worklet.h describes the whole.

#include "host_audio_worklet.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <regex>
#include <string_view>
#include <utility>

namespace broaudio::api {

namespace {

HostClass g_audioWorkletClass;
HostClass g_audioWorkletNodeClass;

struct HostAudioWorklet {
    std::shared_ptr<WorkletScope> scope;  // from the first addModule()
};

std::shared_ptr<AudioWorkletHost>& hostSlot() {
    static std::shared_ptr<AudioWorkletHost> host;
    return host;
}

HostAudioWorklet* workletOf(Value v) {
    return ev::isObject(v) ? static_cast<HostAudioWorklet*>(g_audioWorkletClass.unwrap(v)) : nullptr;
}

bool isOfflineContext(Value v) { return ev::isObject(v) && g_offlineAudioContextClass.unwrap(v) != nullptr; }

WorkletNodeEntry* nodeEntry(WorkletContext& ctx, int id) {
    for (WorkletNodeEntry& n : ctx.nodes)
        if (n.shared->id == id) return &n;
    return nullptr;
}

void rejectWith(const ev::Persistent& promise, const std::string& name, const std::string& message) {
    ev::Persistent error(hostMakeDomError(name.c_str(), message));
    ev::rejectPromise(promise.get(), error.get());
}

// ---- AudioWorklet -----------------------------------------------------------

// Runs `job` on the worklet's thread, where currentFrame is the context's next
// one by then. Until it has, and its answer is delivered, the offline context or
// the live node `id` is kept.
void postAtFrame(WorkletScope& scope, WorkletScope::Job job, int id = 0) {
    int64_t frame = 0;
    if (const WorkletContextRef c = workletContextFor(&scope)) {
        ++c->posts;
        const Value worklet = c->worklet.get();
        const ev::Persistent context(ev::isObject(worklet) ? ev::getProperty(worklet, "_context") : ev::undefined());
        const AudioGraph* g = ev::isObject(context.get()) ? contextGraph(context.get()) : nullptr;
        if (g) frame = std::llround(g->now() * g->sampleRate());
        if (!scope.live()) c->hold.set(context.get());
        else if (WorkletNodeEntry* n = nodeEntry(*c, id)) n->pin.set(n->node.get());
    }
    scope.post([frame, job = std::move(job)](WorkletRealm& realm) {
        realm.reach(frame);
        job(realm);
    });
}

WorkletContextRef openScope(HostAudioWorklet& w, Value self, Value context) {
    auto host = audioWorkletHost();
    auto ctx = std::make_shared<WorkletContext>();
    const bool offline = isOfflineContext(context);
    ctx->scope = std::make_shared<WorkletScope>(host, contextSampleRate(context), !offline);
    ctx->worklet.set(self);
    ctx->realm = ev::currentRealm();
    ctx->live = liveContextOf(context);
    w.scope = ctx->scope;
    ev::Persistent worklet(self);
    workletContexts().push_back(ctx);
    ev::Persistent port(makeWorkletPort(host, [scope = ctx->scope](std::shared_ptr<WorkletMessage> m) {
        postAtFrame(*scope, [m](WorkletRealm& realm) { realm.postMessage(0, m); });
    }, ctx->port));
    ev::setProperty(port.get(), "_owner", worklet.get());
    ev::setProperty(worklet.get(), "_port", port.get());
    return ctx;
}

// addModule(url): the file is read here, compiled and run on the worklet's
// thread, and the promise settles on a later tick. A module already added to
// this context is not run again.
Value addModule(Value self_, std::span<const Value> a) {
    ev::Persistent self(self_);
    HostAudioWorklet* w = workletOf(self.get());
    if (!w) return ev::throwTypeError("addModule: not an AudioWorklet");
    if (a.empty()) return ev::throwTypeError("addModule: 1 argument required");
    const std::string url = ev::toUtf8(a[0]);
    ev::Persistent promise(ev::createPromise());
    auto host = audioWorkletHost();
    if (!host) {
        rejectWith(promise, "NotSupportedError", "addModule: this program runs no AudioWorklets");
        return promise.get();
    }
    ev::Persistent context(ev::getProperty(self.get(), "_context"));
    if (HostAudioContext* live = hostAudioContextOf(context.get()); live && live->state == "closed") {
        rejectWith(promise, "InvalidStateError", "addModule: the context is closed");
        return promise.get();
    }

    WorkletModule module;
    std::string error;
    bool loaded = false;
    const ev::CallResult r = ev::catchThrow([&]() -> Value {
        loaded = host->load(url, module, error);
        return ev::undefined();
    });
    if (r.thrown) {
        ev::rejectPromise(promise.get(), r.value);
        return promise.get();
    }
    if (!loaded) {
        rejectWith(promise, "AbortError", "addModule: cannot load '" + url + "': " + error);
        return promise.get();
    }

    WorkletContextRef ctx = w->scope ? workletContextFor(w->scope.get()) : openScope(*w, self.get(), context.get());
    if (!ctx || ctx->dead) {
        rejectWith(promise, "InvalidStateError", "addModule: the AudioWorklet has ended");
        return promise.get();
    }
    const std::string key = module.inlineSource ? url : module.path;
    WorkletModuleEntry& entry = ctx->modules[key];
    if (entry.loaded) {
        ev::resolvePromise(promise.get(), ev::undefined());
        return promise.get();
    }
    entry.waiting.push_back(promise);
    if (entry.id == 0) {
        entry.id = ctx->nextId++;
        postAtFrame(*ctx->scope, [id = entry.id, module = std::move(module)](WorkletRealm& realm) {
            realm.addModule(id, module);
        });
    }
    return promise.get();
}

// ---- AudioWorkletNode -------------------------------------------------------

// The node's `parameters`: a Map of name to AudioParam.
Value makeParamMap(const WorkletProcessorInfo& info, const std::vector<ParamRef>& params) {
    const ev::CallResult made = ev::construct(ev::globalValue("Map").value, {});
    if (made.thrown) return ev::throwValue(made.value);
    ObjectBuilder map(made.value);
    ev::Persistent set(ev::getProperty(map.get(), "set"));
    for (size_t i = 0; i < params.size(); ++i) {
        ev::Persistent param(makeAudioParamValue(params[i]));
        ev::Persistent name(ev::fromUtf8(info.params[i].name));
        const Value args[2] = {name.get(), param.get()};
        const ev::CallResult r = ev::call(set.get(), map.get(), std::span<const Value>(args, 2));
        if (r.thrown) return ev::throwValue(r.value);
    }
    return map.get();
}

struct NodeOptions {
    uint32_t inputs = 1, outputs = 1;
    std::vector<uint32_t> outputChannels;
    ev::Persistent parameterData, processorOptions;
};

uint32_t countOption(const ev::Persistent& options, const char* name, uint32_t fallback) {
    const Value v = ev::getProperty(options.get(), name);
    return ev::isUndefined(v) ? fallback : saturateU32(ev::toDouble(v));
}

void readOptions(const ev::Persistent& options, NodeOptions& out) {
    if (ev::isObject(options.get())) {
        out.inputs = countOption(options, "numberOfInputs", 1);
        out.outputs = countOption(options, "numberOfOutputs", 1);
        out.parameterData.set(ev::getProperty(options.get(), "parameterData"));
        out.processorOptions.set(ev::getProperty(options.get(), "processorOptions"));
        ev::Persistent list(ev::getProperty(options.get(), "outputChannelCount"));
        if (ev::isObject(list.get())) {
            const uint32_t n = countOption(list, "length", 0);
            if (n != out.outputs) {
                throwDomException("IndexSizeError",
                                  "AudioWorkletNode: outputChannelCount must have one entry per output");
            }
            for (uint32_t i = 0; i < n && i <= 0xffff; ++i) {
                const uint32_t c = saturateU32(ev::toDouble(ev::getElement(list.get(), i)));
                if (c < 1 || c > 32) {
                    throwNotSupportedError("AudioWorkletNode: outputChannelCount must be in 1..32");
                }
                out.outputChannels.push_back(c);
            }
        }
    }
    if (out.inputs == 0 && out.outputs == 0) {
        throwNotSupportedError("AudioWorkletNode: a node needs an input or an output");
    }
    if (out.inputs > 1024 || out.outputs > 1024) {
        throwNotSupportedError("AudioWorkletNode: too many inputs or outputs");
    }
}

// The options as the processor's constructor receives them, cloned.
std::shared_ptr<WorkletMessage> cloneOptions(const NodeOptions& o) {
    ObjectBuilder b;
    b.set("numberOfInputs", o.inputs);
    b.set("numberOfOutputs", o.outputs);
    if (!o.outputChannels.empty()) {
        ev::ArrayBuilder counts;
        for (uint32_t c : o.outputChannels) counts.push(c);
        b.set("outputChannelCount", counts.get());
    }
    if (ev::isObject(o.parameterData.get())) b.set("parameterData", o.parameterData.get());
    if (!ev::isUndefined(o.processorOptions.get())) b.set("processorOptions", o.processorOptions.get());
    return audioWorkletHost()->serialize(b.get(), {});
}

// The context's graph is rendered on the worklet's thread from now on.
void renderOnWorklet(LiveContext& live, const std::shared_ptr<WorkletScope>& scope) {
    auto* e = existingAudioEngine();
    if (!live.output || !e) return;
    if (std::string_view(e->audioBackendName()) == "none") {
        live.output->renderInline(scope);
    } else {
        live.output->handOver();
        scope->drive(live.output);
    }
}

// Back to the audio callback, that thread rendering no more.
void takeBack(WorkletContext& ctx) {
    if (const LiveContextRef live = ctx.live.lock(); live && live->output) live->output->takeBack();
}

Value constructNode(Value self_, std::span<const Value> a) {
    ev::Persistent self(self_);
    if (a.size() < 2) return ev::throwTypeError("AudioWorkletNode: 2 arguments required");
    ev::Persistent context(a[0]);
    AudioGraph& graph = requireGraph(context.get(), "AudioWorkletNode");
    const std::string name = ev::toUtf8(a[1]);
    ev::Persistent options(a.size() > 2 ? a[2] : ev::undefined());
    HostAudioWorklet* w = workletOf(ev::getProperty(context.get(), "_audioWorklet"));
    WorkletContextRef ctx = w && w->scope ? workletContextFor(w->scope.get()) : nullptr;
    if (!ctx || ctx->dead || !ctx->processors.count(name)) {
        return throwInvalidStateError("AudioWorkletNode: no processor named '" + name +
                                      "' is registered in this context's AudioWorklet");
    }
    const WorkletProcessorInfo info = ctx->processors.at(name);
    NodeOptions o;
    readOptions(options, o);
    const std::shared_ptr<WorkletMessage> cloned = cloneOptions(o);
    if (!cloned) return throwDomException("DataCloneError", "AudioWorkletNode: the options cannot be cloned");

    auto ref = std::make_shared<WorkletNodeShared>();
    ref->id = ctx->nextId++;
    ref->processor = name;
    ref->inputs = o.inputs;
    ref->outputs = o.outputs;
    ref->outputChannels = o.outputChannels;
    std::vector<ParamRef> params;
    for (const WorkletParamInfo& p : info.params) {
        ref->paramNames.push_back(p.name);
        params.push_back(makeAudioParam(p.defaultValue, p.minValue, p.maxValue));
        params.back()->kRate = p.kRate;
    }
    auto render = std::make_shared<RenderNode>(AudioNodeType::AudioWorklet, static_cast<int>(o.inputs),
                                               static_cast<int>(o.outputs));
    render->worklet = ref;
    auto host = std::make_unique<HostAudioWorkletNode>();
    host->scope = ctx->scope;
    host->node = joinGraph(graph, std::move(render), params);
    ObjectBuilder b(g_audioWorkletNodeClass.make(static_cast<HostAudioNode*>(host.release()), hostAudioNodeDtor));
    b.obj.set(asSubclass(self.get(), g_audioWorkletNodeClass, b.get()));
    if (ev::isObject(o.parameterData.get())) {
        for (size_t i = 0; i < params.size(); ++i) {
            const Value v = ev::getProperty(o.parameterData.get(), info.params[i].name);
            if (!ev::isUndefined(v)) setAudioParamValue(params[i], static_cast<float>(ev::toDouble(v)));
        }
    }
    b.set("context", context.get());
    b.set("parameters", makeParamMap(info, params));
    b.set("onprocessorerror", ev::null());

    WorkletNodeEntry entry;
    entry.shared = ref;
    const ev::Persistent port(makeWorkletPort(audioWorkletHost(),
        [scope = ctx->scope, id = ref->id](std::shared_ptr<WorkletMessage> m) {
            postAtFrame(*scope, [m, id](WorkletRealm& realm) { realm.postMessage(id, m); }, id);
        }, entry.port));
    // Messages come through the node, which is there as long as its port.
    ev::setProperty(port.get(), "_owner", b.get());
    b.set("port", port.get());
    applyNodeOptions(b.get(), options.get(), {});

    postAtFrame(*ctx->scope, [ref, cloned](WorkletRealm& realm) { realm.createProcessor(ref, *cloned); });
    entry.node.set(b.get());
    if (const LiveContextRef live = ctx->live.lock()) {
        entry.pin.set(b.get());
        renderOnWorklet(*live, ctx->scope);
    } else {
        // An offline context keeps its nodes for the rendering.
        ev::Persistent kept(ev::getProperty(context.get(), "_worklets"));
        if (!ev::isObject(kept.get())) kept.set(ev::makeArray(0));
        const uint32_t n = saturateU32(ev::toDouble(ev::getProperty(kept.get(), "length")));
        kept.set(ev::setElement(kept.get(), n, b.get()));
        ev::setProperty(context.get(), "_worklets", kept.get());
    }
    ctx->nodes.push_back(std::move(entry));
    return b.get();
}

// ---- events -----------------------------------------------------------------

// The innermost place in a stack: the first "path:line:column" of its lines.
void firstPlace(const std::string& stack, std::string& file, int& line, int& column) {
    static const std::regex place(R"((?:at |\()([^()\n]+?):(\d+):(\d+)\)?(?:\n|$))");
    std::smatch m;
    if (!std::regex_search(stack, m, place)) return;
    file = m[1];
    line = std::atoi(m[2].str().c_str());
    column = std::atoi(m[3].str().c_str());
    if (const size_t open = file.rfind(" ("); open != std::string::npos) file.erase(0, open + 2);
}

void dispatchProcessorError(Value node, const WorkletEvent& e) {
    if (!ev::isObject(node)) return;
    ev::Persistent target(node);
    std::string file;
    int line = 0, column = 0;
    firstPlace(e.stack, file, line, column);
    ObjectBuilder init;
    init.set("message", e.name + ": " + e.text);
    init.set("filename", file);
    init.set("lineno", ev::fromDouble(line));
    init.set("colno", ev::fromDouble(column));
    init.set("error", hostMakeDomError(e.name.c_str(), e.text));
    ev::Persistent type(ev::fromUtf8("processorerror"));
    const Value args[2] = {type.get(), init.get()};
    const ev::GlobalValue cls = ev::globalValue("ErrorEvent");
    const ev::CallResult made = cls.found ? ev::construct(cls.value, std::span<const Value>(args, 2)) : ev::CallResult{};
    dispatchTargetEvent(target.get(), "processorerror", ev::isObject(made.value) && !made.thrown ? made.value : init.get());
}

void settleModule(WorkletContext& ctx, const WorkletEvent& e) {
    for (auto it = ctx.modules.begin(); it != ctx.modules.end(); ++it) {
        if (it->second.id != e.id || it->second.loaded) continue;
        const std::vector<ev::Persistent> waiting = std::move(it->second.waiting);
        // One that failed may be added again.
        if (e.ok) {
            it->second.waiting.clear();
            it->second.loaded = true;
        } else {
            ctx.modules.erase(it);
        }
        for (const ev::Persistent& p : waiting) {
            if (e.ok) ev::resolvePromise(p.get(), ev::undefined());
            else rejectWith(p, e.name, e.text);
        }
        return;
    }
}

// The realm was ended (it ran out of memory, or its stack): nothing in it runs
// again.
void endContext(WorkletContext& ctx, const std::string& reason) {
    ctx.dead = true;
    auto modules = std::move(ctx.modules);
    ctx.modules.clear();
    for (auto& [key, m] : modules)
        for (const ev::Persistent& p : m.waiting) rejectWith(p, "AbortError", "the AudioWorklet ended: " + reason);
    std::vector<ev::Persistent> nodes;
    for (WorkletNodeEntry& n : ctx.nodes) {
        n.shared->active.store(false, std::memory_order_release);
        nodes.emplace_back(n.node.get());
        n.pin.set(ev::undefined());
    }
    takeBack(ctx);
    WorkletEvent e;
    e.name = "Error";
    e.text = "the AudioWorklet ended: " + reason;
    for (const ev::Persistent& n : nodes) dispatchProcessorError(n.get(), e);
}

// The messages of a node's port, or of the AudioWorklet's own.
void flushPort(WorkletContext& ctx, const WorkletNodeEntry* n) {
    const WorkletPortRef state = n ? n->port : ctx.port;
    if (!state || state->waiting.empty()) return;
    const Value owner = n ? n->node.get() : ctx.worklet.get();
    if (!ev::isObject(owner)) return;
    const std::shared_ptr<WorkletScope> scope = ctx.scope;
    flushWorkletPort(scope->host(), ev::getProperty(owner, n ? "port" : "_port"), state);
}

void handleEvent(WorkletContext& ctx, const WorkletEvent& e) {
    switch (e.kind) {
    case WorkletEvent::Kind::Registered:
        ctx.processors[e.processor.name] = e.processor;
        break;
    case WorkletEvent::Kind::ModuleDone:
        settleModule(ctx, e);
        break;
    case WorkletEvent::Kind::Message: {
        const WorkletNodeEntry* n = e.id != 0 ? nodeEntry(ctx, e.id) : nullptr;
        if (e.id != 0 && !n) break;
        const WorkletPortRef port = n ? n->port : ctx.port;
        if (!port->closed) port->waiting.push_back(e.message);
        flushPort(ctx, n);
        break;
    }
    case WorkletEvent::Kind::ProcessorError:
        if (WorkletNodeEntry* n = nodeEntry(ctx, e.id)) dispatchProcessorError(n->node.get(), e);
        break;
    case WorkletEvent::Kind::Dead:
        endContext(ctx, e.text);
        break;
    }
}

// Ends a context's worklets and joins their thread.
void closeContext(const WorkletContextRef& ctx) {
    ctx->dead = true;
    ctx->scope->stop();
    takeBack(*ctx);
    for (const WorkletNodeEntry& n : ctx->nodes) n.port->keep.set(ev::undefined());
    if (ctx->port) ctx->port->keep.set(ev::undefined());
    ctx->nodes.clear();
    ctx->modules.clear();
    ctx->hold.set(ev::undefined());
    std::erase(workletContexts(), ctx);
}

}  // namespace

// ---- shared state -----------------------------------------------------------

void setAudioWorkletHost(std::shared_ptr<AudioWorkletHost> host) { hostSlot() = std::move(host); }
std::shared_ptr<AudioWorkletHost> audioWorkletHost() { return hostSlot(); }

// Per thread and never freed, for the reason LiveRegistry is.
std::vector<WorkletContextRef>& workletContexts() {
    static thread_local auto* list = new std::vector<WorkletContextRef>();
    return *list;
}

WorkletContextRef workletContextFor(const WorkletScope* scope) {
    for (const WorkletContextRef& c : workletContexts())
        if (c->scope.get() == scope) return c;
    return nullptr;
}

std::shared_ptr<WorkletScope> offlineWorkletScope(Value contextValue) {
    ev::Persistent context(contextValue);
    const HostAudioWorklet* w = workletOf(ev::getProperty(context.get(), "_audioWorklet"));
    const WorkletContextRef c = w && w->scope ? workletContextFor(w->scope.get()) : nullptr;
    if (!c || c->dead || c->nodes.empty()) return nullptr;
    c->hold.set(context.get());
    return c->scope;
}

void WeakObject::set(Value v) {
    if (!ev::isObject(v)) {
        ref_.set(ev::undefined());
        return;
    }
    const ev::Persistent target(v);
    const Value arg = target.get();
    const ev::CallResult r = ev::construct(ev::globalValue("WeakRef").value, std::span<const Value>(&arg, 1));
    ref_.set(r.thrown ? ev::undefined() : r.value);
}

Value WeakObject::get() const {
    if (!ev::isObject(ref_.get())) return ev::undefined();
    const Value deref = ev::getProperty(ref_.get(), "deref");
    const ev::CallResult r = ev::call(deref, ref_.get(), {});
    return r.thrown ? ev::undefined() : r.value;
}

Value audioWorkletOf(Value contextValue) {
    ev::Persistent context(contextValue);
    if (!contextGraph(context.get())) return ev::undefined();
    const Value have = ev::getProperty(context.get(), "_audioWorklet");
    if (workletOf(have)) return have;
    ObjectBuilder b(g_audioWorkletClass.make(new HostAudioWorklet(),
                                             [](void* p) { delete static_cast<HostAudioWorklet*>(p); }));
    b.set("_context", context.get());
    ev::setProperty(context.get(), "_audioWorklet", b.get());
    return b.get();
}

void closeAudioWorklet(Value context) {
    const HostAudioWorklet* w = workletOf(ev::getProperty(context, "_audioWorklet"));
    if (!w || !w->scope) return;
    if (const WorkletContextRef c = workletContextFor(w->scope.get())) closeContext(c);
}

void tickAudioWorklets() {
    if (workletContexts().empty()) return;
    // Handlers run JS, which may add contexts and nodes: work on a copy, and
    // look nodes up again for each event.
    const std::vector<WorkletContextRef> contexts = workletContexts();
    for (const WorkletContextRef& c : contexts) {
        // (In this order: once settled, all it said is among the events.)
        const uint64_t posts = c->posts;
        const bool settled = c->scope->settled();
        const std::vector<WorkletEvent> events = c->scope->takeEvents();
        for (const WorkletEvent& e : events)
            if (!c->dead) handleEvent(*c, e);
        // Ports started since their messages came.
        std::vector<int> late;
        for (const WorkletNodeEntry& n : c->nodes)
            if (!n.port->waiting.empty()) late.push_back(n.shared->id);
        for (const int id : late)
            if (const WorkletNodeEntry* n = nodeEntry(*c, id)) flushPort(*c, n);
        flushPort(*c, nullptr);
        const bool answered = settled && c->posts == posts;
        if (answered) c->hold.set(ev::undefined());

        std::erase_if(c->nodes, [&](const WorkletNodeEntry& n) {
            if (!n.shared->released.load(std::memory_order_acquire)) return false;
            c->scope->post([id = n.shared->id](WorkletRealm& realm) { realm.destroyProcessor(id); });
            return true;
        });
        // A live node is kept while its processor has more to say, has not
        // answered yet, or something is connected to it.
        if (!c->live.lock()) continue;
        for (WorkletNodeEntry& n : c->nodes) {
            const Value object = ev::isObject(n.pin.get()) ? n.pin.get() : n.node.get();
            const HostAudioWorkletNode* host = workletNodeOf(object);
            const bool sounds = host && (n.shared->active.load(std::memory_order_acquire) ||
                                         (host->graph() && host->graph()->hears(*host->node)));
            n.pin.set(sounds || !answered ? object : ev::undefined());
        }
    }
    for (const WorkletContextRef& c : contexts) {
        // Only this list still has it: neither the AudioWorklet nor a node nor
        // a port is left.
        const bool waiting = std::any_of(c->modules.begin(), c->modules.end(),
                                         [](const auto& m) { return !m.second.waiting.empty(); });
        if (!waiting && c->nodes.empty() && c->scope.use_count() == 1) closeContext(c);
    }
}

void stopAudioWorklets() {
    const std::vector<WorkletContextRef> contexts = workletContexts();
    for (const WorkletContextRef& c : contexts) closeContext(c);
}

void installAudioWorkletGlobals() {
    g_audioWorkletClass.install("AudioWorklet", 0, nullptr,
                                [](ObjectBuilder& b) {
        b.def("addModule", 1, addModule);
        // The global scope's; there is a scope from the first use on.
        b.accessor("port", [](Value self_, std::span<const Value>) -> Value {
            ev::Persistent self(self_);
            HostAudioWorklet* w = workletOf(self.get());
            if (!w) return ev::undefined();
            if (!w->scope && audioWorkletHost()) openScope(*w, self.get(), ev::getProperty(self.get(), "_context"));
            return ev::getProperty(self.get(), "_port");
        }, nullptr);
    });
    g_audioWorkletNodeClass.install("AudioWorkletNode", 2, constructNode, nullptr);
    g_audioWorkletNodeClass.inherit(g_audioNodeClass);
    ev::addRealmDestroyHook([](ev::Realm* realm) {
        const std::vector<WorkletContextRef> contexts = workletContexts();
        for (const WorkletContextRef& c : contexts)
            if (c->realm == realm) closeContext(c);
    });
}

}  // namespace broaudio::api
