// AudioWorklet and AudioWorkletNode, and what the JS thread does for them each
// tick: settles addModule(), delivers the processors' messages and errors,
// lets go of nodes that are done. host_audio_worklet.h describes the whole.

#include "host_audio_worklet.h"

#include <algorithm>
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

WorkletContextRef openScope(HostAudioWorklet& w, Value self, Value context) {
    auto host = audioWorkletHost();
    auto ctx = std::make_shared<WorkletContext>();
    const bool offline = isOfflineContext(context);
    ctx->scope = std::make_shared<WorkletScope>(host, contextSampleRate(context), !offline);
    ctx->worklet.set(self);
    ctx->realm = ev::currentRealm();
    w.scope = ctx->scope;
    ev::Persistent port(makeWorkletPort(host, [scope = ctx->scope](std::shared_ptr<WorkletMessage> m) {
        scope->post([m](WorkletRealm& realm, WorkletMixer&) { realm.postMessage(0, *m); });
    }, ctx->portClosed));
    ev::setProperty(self, "port", port.get());
    workletContexts().push_back(ctx);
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
        ctx->scope->post([id = entry.id, module = std::move(module)](WorkletRealm& realm, WorkletMixer&) {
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
        ObjectBuilder param(makeAudioParamValue(params[i]));
        const ParamRef ref = params[i];
        param.accessor("automationRate",
            [ref](Value, std::span<const Value>) { return ev::fromUtf8(ref->kRate ? "k-rate" : "a-rate"); },
            [ref](Value, std::span<const Value> a) -> Value {
                const std::string rate = a.empty() ? std::string() : ev::toUtf8(a[0]);
                if (rate == "a-rate" || rate == "k-rate") {
                    ref->kRate = rate == "k-rate";
                    workletParamChanged(ref.get());
                }
                return ev::undefined();
            });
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

Value constructNode(Value self_, std::span<const Value> a) {
    ev::Persistent self(self_);
    if (a.size() < 2) return ev::throwTypeError("AudioWorkletNode: 2 arguments required");
    ev::Persistent context(a[0]);
    if (!hostAudioContextOf(context.get()) && !isOfflineContext(context.get())) {
        return ev::throwTypeError("AudioWorkletNode: the first argument must be a BaseAudioContext");
    }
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

    OfflineNodeScope scope(context.get());
    auto* node = new HostAudioWorkletNode();
    node->base.nodeType = AudioNodeType::AudioWorklet;
    node->scope = ctx->scope;
    node->shared = std::make_shared<WorkletNodeShared>();
    WorkletNodeShared& shared = *node->shared;
    shared.id = ctx->nextId++;
    shared.processor = name;
    shared.inputs = o.inputs;
    shared.outputs = o.outputs;
    shared.outputChannels = o.outputChannels;
    for (const WorkletParamInfo& p : info.params) {
        shared.paramNames.push_back(p.name);
        ParamRef ref = makeAudioParam(AudioParamTarget::Generic, -1, p.defaultValue, p.minValue, p.maxValue,
                                      p.defaultValue);
        ref->kRate = p.kRate;
        node->params.push_back(std::move(ref));
    }
    const std::shared_ptr<WorkletNodeShared> ref = node->shared;
    const std::vector<ParamRef> params = node->params;
    ObjectBuilder b(g_audioWorkletNodeClass.make(node, [](void* p) {
        auto* n = static_cast<HostAudioWorkletNode*>(p);
        n->shared->released.store(true, std::memory_order_release);
        delete n;
    }));
    // `class MyNode extends AudioWorkletNode`: the instance is a MyNode.
    if (ev::isObject(self.get())) {
        const Value proto = ev::getPrototype(self.get());
        if (ev::isObject(proto) && ev::toBits(proto) != ev::toBits(g_audioWorkletNodeClass.prototype())) {
            b.obj.set(ev::setPrototype(b.get(), proto));
        }
    }
    if (ev::isObject(o.parameterData.get())) {
        for (size_t i = 0; i < params.size(); ++i) {
            const Value v = ev::getProperty(o.parameterData.get(), info.params[i].name);
            if (!ev::isUndefined(v)) syncAudioParamValue(params[i].get(), static_cast<float>(ev::toDouble(v)));
        }
    }
    b.set("context", context.get());
    b.set("parameters", makeParamMap(info, params));
    b.set("onprocessorerror", ev::null());

    WorkletNodeEntry entry;
    entry.shared = ref;
    b.set("port", makeWorkletPort(audioWorkletHost(),
        [scope = ctx->scope, id = ref->id](std::shared_ptr<WorkletMessage> m) {
            scope->post([m, id](WorkletRealm& realm, WorkletMixer&) { realm.postMessage(id, *m); });
        }, entry.portClosed));
    scope.finish(b.get());
    if (ev::isObject(options.get())) {
        for (const char* key : {"channelCount", "channelCountMode", "channelInterpretation"}) {
            const ev::Persistent v(ev::getProperty(options.get(), key));
            if (ev::isUndefined(v.get())) continue;
            if (std::string_view(key) == "channelCount" && !(ev::toDouble(v.get()) >= 1 && ev::toDouble(v.get()) <= 32)) {
                return throwNotSupportedError("AudioWorkletNode: channelCount must be in 1..32");
            }
            const std::string text = ev::isString(v.get()) ? ev::toUtf8(v.get()) : std::string();
            HostAudioNode& h = workletNodeOf(b.get())->base;
            if (std::string_view(key) == "channelCount") {
                h.channelCount = static_cast<uint32_t>(ev::toDouble(v.get()));
            } else if (std::string_view(key) == "channelCountMode") {
                h.channelCountMode = text == "explicit" ? HostAudioNode::kModeExplicit
                                     : text == "clamped-max" ? HostAudioNode::kModeClampedMax
                                                             : HostAudioNode::kModeMax;
            } else {
                h.discrete = text == "discrete";
            }
        }
    }

    ctx->scope->post([ref, cloned](WorkletRealm& realm, WorkletMixer&) { realm.createProcessor(ref, *cloned); });
    entry.node.set(b.get());
    if (ctx->scope->live()) entry.pin.set(b.get());
    ctx->nodes.push_back(std::move(entry));
    rerouteWorklets();
    return b.get();
}

// ---- events -----------------------------------------------------------------

void dispatchProcessorError(Value node, const std::string& name, const std::string& text) {
    if (!ev::isObject(node)) return;
    ev::Persistent target(node);
    ObjectBuilder e;
    e.set("type", "processorerror");
    e.set("message", name + ": " + text);
    ev::Persistent error(hostMakeDomError(name.c_str(), text));
    e.set("error", error.get());
    e.set("target", target.get());
    e.set("currentTarget", target.get());
    dispatchTargetEvent(target.get(), "processorerror", e.get());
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
    releaseWorkletRoute(ctx);
    for (const ev::Persistent& n : nodes) dispatchProcessorError(n.get(), "Error", "the AudioWorklet ended: " + reason);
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
        std::shared_ptr<bool> closed = ctx.portClosed;
        ev::Persistent owner(ctx.worklet.get());
        if (e.id != 0) {
            const WorkletNodeEntry* n = nodeEntry(ctx, e.id);
            if (!n) break;
            closed = n->portClosed;
            owner.set(n->node.get());
        }
        if (!ev::isObject(owner.get())) break;
        const std::shared_ptr<WorkletScope> scope = ctx.scope;
        deliverToWorkletPort(scope->host(), ev::getProperty(owner.get(), "port"), closed, *e.message);
        break;
    }
    case WorkletEvent::Kind::ProcessorError:
        if (WorkletNodeEntry* n = nodeEntry(ctx, e.id)) dispatchProcessorError(n->node.get(), e.name, e.text);
        break;
    case WorkletEvent::Kind::Dead:
        endContext(ctx, e.text);
        break;
    }
}

// Ends a context's worklets and joins their thread.
void closeContext(const WorkletContextRef& ctx) {
    releaseWorkletRoute(*ctx);
    ctx->dead = true;
    ctx->scope->stop();
    ctx->nodes.clear();
    ctx->records.clear();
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

WorkletContextRef openWorkletContext(Value contextValue) {
    ev::Persistent context(contextValue);
    if (!audioWorkletHost()) return nullptr;
    ev::Persistent object(audioWorkletOf(context.get()));
    HostAudioWorklet* w = workletOf(object.get());
    if (!w) return nullptr;
    WorkletContextRef ctx = w->scope ? workletContextFor(w->scope.get()) : openScope(*w, object.get(), context.get());
    return ctx && !ctx->dead ? ctx : nullptr;
}

void holdWorkletContext(const WorkletScope* scope, Value context) {
    if (const WorkletContextRef c = workletContextFor(scope)) c->hold.set(context);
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

bool workletPorts(const HostAudioNode* node, uint32_t& inputs, uint32_t& outputs) {
    if (!node || node->nodeType != AudioNodeType::AudioWorklet) return false;
    const auto& shared = *reinterpret_cast<const HostAudioWorkletNode*>(node)->shared;
    inputs = shared.inputs;
    outputs = shared.outputs;
    return true;
}

Value audioWorkletOf(Value contextValue) {
    ev::Persistent context(contextValue);
    if (!hostAudioContextOf(context.get()) && !isOfflineContext(context.get())) return ev::undefined();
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
    size_t gone = 0;
    for (const WorkletContextRef& c : contexts) {
        const std::vector<WorkletEvent> events = c->scope->takeEvents();
        for (const WorkletEvent& e : events)
            if (!c->dead) handleEvent(*c, e);
        c->hold.set(ev::undefined());

        gone += std::erase_if(c->nodes, [&](const WorkletNodeEntry& n) {
            if (!n.shared->released.load(std::memory_order_acquire)) return false;
            c->scope->post([id = n.shared->id](WorkletRealm& realm, WorkletMixer&) { realm.destroyProcessor(id); });
            return true;
        });
        gone += std::erase_if(c->records, [](const auto& r) { return r->released.load(std::memory_order_acquire); });
    }
    if (gone > 0) rerouteWorklets();
    tickWorkletRoutes();
    for (const WorkletContextRef& c : contexts) {
        // Only this list still has it: neither the AudioWorklet nor a node nor
        // a port is left.
        const bool waiting = std::any_of(c->modules.begin(), c->modules.end(),
                                         [](const auto& m) { return !m.second.waiting.empty(); });
        if (!waiting && c->nodes.empty() && c->route.stream < 0 && c->scope.use_count() == 1) closeContext(c);
    }
}

void stopAudioWorklets() {
    const std::vector<WorkletContextRef> contexts = workletContexts();
    for (const WorkletContextRef& c : contexts) closeContext(c);
    releaseAllWorkletRouting();
}

void installAudioWorkletGlobals() {
    g_audioWorkletClass.install("AudioWorklet", 0, nullptr,
                                [](ObjectBuilder& b) { b.def("addModule", 1, addModule); });
    g_audioWorkletNodeClass.install("AudioWorkletNode", 2, constructNode, nullptr);
    g_audioWorkletNodeClass.inherit(g_audioNodeClass);
    ev::addRealmDestroyHook([](ev::Realm* realm) {
        const std::vector<WorkletContextRef> contexts = workletContexts();
        for (const WorkletContextRef& c : contexts)
            if (c->realm == realm) closeContext(c);
    });
}

}  // namespace broaudio::api
