// AudioNode: what every node has (connect, disconnect, the channel mixing of
// its inputs, the EventTarget members), how one is made and joins its
// context's graph (host_audio_graph.h), and GainNode, which has nothing more.

#include "host_audio_worklet.h"

#include <cmath>
#include <cstdio>
#include <string_view>
#include <utility>

namespace broaudio::api {

HostClass g_audioNodeClass;

namespace {

HostClass g_gainNodeClass;

}  // namespace

broaudio::BiquadFilter::Type parseFilterType(const std::string& str) {
    if (str == "highpass") return broaudio::BiquadFilter::Type::Highpass;
    if (str == "bandpass") return broaudio::BiquadFilter::Type::Bandpass;
    if (str == "notch") return broaudio::BiquadFilter::Type::Notch;
    if (str == "allpass") return broaudio::BiquadFilter::Type::Allpass;
    if (str == "peaking") return broaudio::BiquadFilter::Type::Peaking;
    if (str == "lowshelf") return broaudio::BiquadFilter::Type::Lowshelf;
    if (str == "highshelf") return broaudio::BiquadFilter::Type::Highshelf;
    return broaudio::BiquadFilter::Type::Lowpass;
}

const char* filterTypeToString(broaudio::BiquadFilter::Type type) {
    switch (type) {
        case broaudio::BiquadFilter::Type::Highpass: return "highpass";
        case broaudio::BiquadFilter::Type::Bandpass: return "bandpass";
        case broaudio::BiquadFilter::Type::Notch: return "notch";
        case broaudio::BiquadFilter::Type::Allpass: return "allpass";
        case broaudio::BiquadFilter::Type::Peaking: return "peaking";
        case broaudio::BiquadFilter::Type::Lowshelf: return "lowshelf";
        case broaudio::BiquadFilter::Type::Highshelf: return "highshelf";
        case broaudio::BiquadFilter::Type::Lowpass:
        default:
            return "lowpass";
    }
}

broaudio::Waveform parseWaveform(const std::string& str) {
    if (str == "square") return broaudio::Waveform::Square;
    if (str == "sawtooth") return broaudio::Waveform::Sawtooth;
    if (str == "triangle") return broaudio::Waveform::Triangle;
    if (str == "wavetable" || str == "custom") return broaudio::Waveform::Wavetable;
    if (str == "whitenoise") return broaudio::Waveform::WhiteNoise;
    if (str == "pinknoise") return broaudio::Waveform::PinkNoise;
    if (str == "brownnoise") return broaudio::Waveform::BrownNoise;
    return broaudio::Waveform::Sine;
}

const char* waveformToString(broaudio::Waveform wf) {
    switch (wf) {
        case broaudio::Waveform::Square: return "square";
        case broaudio::Waveform::Sawtooth: return "sawtooth";
        case broaudio::Waveform::Triangle: return "triangle";
        case broaudio::Waveform::Wavetable: return "custom";
        case broaudio::Waveform::WhiteNoise: return "whitenoise";
        case broaudio::Waveform::PinkNoise: return "pinknoise";
        case broaudio::Waveform::BrownNoise: return "brownnoise";
        case broaudio::Waveform::Sine:
        default:
            return "sine";
    }
}

HostAudioNode::~HostAudioNode() {
    if (node && node->graph) node->graph->orphaned(*node);
}

void hostAudioNodeDtor(void* p) { delete static_cast<HostAudioNode*>(p); }

HostAudioNode* hostAudioNodeOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    // Every node class inherit()s g_audioNodeClass, so this answers for any
    // node's payload (each is a HostAudioNode) and nothing else.
    auto* p = static_cast<HostAudioNode*>(g_audioNodeClass.unwrap(v));
    return p && p->tag == kHostAudioNodeTag ? p : nullptr;
}

// ---- EventTarget subset ------------------------------------------------------
// addEventListener / removeEventListener keep their listeners on the node
// object itself, `_listeners = { <type>: [ {listener, once}, ... ] }`, so the
// collector sees them as edges (as `_targets`), and a listener closing over
// its own node is collectable with it. Every read below may allocate, so the
// node, the map, the array and each entry are held in Persistents.

static void readListenerEntries(const ev::Persistent& self, const std::string& type,
                                std::vector<ev::Persistent>& out) {
    ev::Persistent map(ev::getProperty(self.get(), "_listeners"));
    if (!ev::isObject(map.get())) return;
    ev::Persistent arr(ev::getProperty(map.get(), type));
    if (!ev::isObject(arr.get())) return;
    Value lenV = ev::getProperty(arr.get(), "length");
    // The array is a script-visible property; a length no listener list
    // reaches is a tampered one, read as empty rather than walked.
    uint32_t n = ev::isNumber(lenV) ? saturateU32(ev::toDouble(lenV)) : 0;
    if (n > kMaxEdgeList) n = 0;
    for (uint32_t i = 0; i < n; ++i) out.emplace_back(ev::getElement(arr.get(), i));
}

static void writeListenerEntries(const ev::Persistent& self, const std::string& type,
                                 const std::vector<ev::Persistent>& entries) {
    ev::Persistent map(ev::getProperty(self.get(), "_listeners"));
    if (!ev::isObject(map.get())) {
        map.set(ev::createObject());
        ev::setProperty(self.get(), "_listeners", map.get());
    }
    ev::Persistent arr(ev::makeArray(0));
    for (size_t i = 0; i < entries.size(); ++i) {
        arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), entries[i].get()));
    }
    ev::setProperty(map.get(), type, arr.get());
}

// Same function object? `fn` is read from its rooted slot only AFTER the
// (allocating) property read, so both values are post-collection addresses.
static bool sameListener(const ev::Persistent& entry, const Value& fnSlot) {
    Value l = ev::getProperty(entry.get(), "listener");
    return ev::toBits(l) == ev::toBits(fnSlot);
}

// Calls a listener. What it throws nobody is there to catch: it is reported, as
// a browser does, and the next one still runs.
static void callListener(const ev::Persistent& listener, const ev::Persistent& target, const char* type, Value event) {
    const ev::CallResult r = ev::call(listener.get(), target.get(), std::span<const Value>(&event, 1));
    if (!r.thrown) return;
    if (const auto host = audioWorkletHost()) return host->report(r.value, type);
    std::fprintf(stderr, "[%s] uncaught %s\n", type, ev::isSymbol(r.value) ? "symbol" : ev::toUtf8(r.value).c_str());
}

void dispatchTargetEvent(Value nodeValue, const char* type, Value eventValue) {
    ev::Persistent node(nodeValue);
    ev::Persistent evt(eventValue);
    if (!ev::isObject(evt.get())) {
        ObjectBuilder made;
        made.set("type", type);
        made.set("target", node.get());
        made.set("currentTarget", node.get());
        evt.set(made.get());
    }

    // The `on<type>` handler property first, then the listeners in the
    // order they were added. The listener list is snapshotted before any is
    // called, and `once` listeners are removed before they run.
    ev::Persistent handler(ev::getProperty(node.get(), std::string("on") + type));
    if (ev::isFunction(handler.get())) callListener(handler, node, type, evt.get());

    std::vector<ev::Persistent> entries;
    readListenerEntries(node, type, entries);
    if (entries.empty()) return;
    std::vector<ev::Persistent> fns, kept;
    bool anyOnce = false;
    for (auto& en : entries) {
        fns.emplace_back(ev::getProperty(en.get(), "listener"));
        if (ev::toBool(ev::getProperty(en.get(), "once"))) anyOnce = true;
        else kept.push_back(en);
    }
    if (anyOnce) writeListenerEntries(node, type, kept);
    for (auto& fn : fns) {
        if (ev::isFunction(fn.get())) callListener(fn, node, type, evt.get());
    }
}

// `instanceof EventTarget`, where the realm has one. The members are the class's
// own (decorateEventTargetMembers).
void inheritEventTarget(HostClass& cls) {
    const ev::GlobalValue base = ev::globalValue("EventTarget");
    if (!base.found || !ev::isObject(base.value)) return;
    ev::Persistent proto(ev::getProperty(base.value, "prototype"));
    if (ev::isObject(proto.get())) ev::setPrototype(cls.prototype(), proto.get());
}

void decorateEventTargetMembers(ObjectBuilder& b) {
    // addEventListener(type, listener, options?): a function listener,
    // added once per (type, listener) pair; `options.once` removes it after
    // its first call. The events fired are a buffer source's 'ended' and a
    // context's 'statechange'. Non-string types and non-function listeners
    // are ignored.
    b.def("addEventListener", 3, [](Value self_, std::span<const Value> a) -> Value {
        ev::Persistent self(self_);
        if (!ev::isObject(self.get()) || a.size() < 2 || !ev::isString(a[0]) || !ev::isFunction(a[1])) {
            return ev::undefined();
        }
        const std::string type = ev::toUtf8(a[0]);
        bool once = false;
        if (a.size() >= 3 && ev::isObject(a[2])) once = ev::toBool(ev::getProperty(a[2], "once"));
        std::vector<ev::Persistent> entries;
        readListenerEntries(self, type, entries);
        for (const auto& en : entries) {
            if (sameListener(en, a[1])) return ev::undefined();
        }
        ObjectBuilder entry;
        entry.set("listener", a[1]);
        entry.set("once", once);
        entries.emplace_back(entry.get());
        writeListenerEntries(self, type, entries);
        return ev::undefined();
    });

    b.def("removeEventListener", 3, [](Value self_, std::span<const Value> a) -> Value {
        ev::Persistent self(self_);
        if (!ev::isObject(self.get()) || a.size() < 2 || !ev::isString(a[0])) return ev::undefined();
        const std::string type = ev::toUtf8(a[0]);
        std::vector<ev::Persistent> entries, kept;
        readListenerEntries(self, type, entries);
        bool removed = false;
        for (auto& en : entries) {
            if (sameListener(en, a[1])) removed = true;
            else kept.push_back(std::move(en));
        }
        if (removed) writeListenerEntries(self, type, kept);
        return ev::undefined();
    });

    // dispatchEvent(event): `on<type>`, then the listeners, each called with
    // the event; answers !event.defaultPrevented.
    b.def("dispatchEvent", 1, [](Value self_, std::span<const Value> a) -> Value {
        ev::Persistent self(self_);
        if (!hasArg(a, 0) || !ev::isObject(a[0])) {
            return ev::throwTypeError("dispatchEvent: the argument is not an Event");
        }
        ev::Persistent evt(a[0]);
        ev::Persistent typeV(ev::getProperty(evt.get(), "type"));
        if (!ev::isString(typeV.get())) return ev::fromBool(true);
        dispatchTargetEvent(self.get(), ev::toUtf8(typeV.get()).c_str(), evt.get());
        return ev::fromBool(!ev::toBool(ev::getProperty(evt.get(), "defaultPrevented")));
    });
}

// ---- connect and disconnect ---------------------------------------------------

namespace {

// connect()'s and disconnect()'s port arguments, checked against `count`.
int portArg(std::span<const Value> a, size_t i, int count, const char* what) {
    const uint32_t port = hasArg(a, i) ? saturateU32(numAt(a, i)) : 0;
    if (port >= static_cast<uint32_t>(count)) {
        throwDomException("IndexSizeError", std::string("AudioNode.") + what + " " + std::to_string(port) +
                                                " is out of range: there are " + std::to_string(count));
    }
    return static_cast<int>(port);
}

// connect(destination, output = 0, input = 0), connect(param, output = 0).
Value connectNode(Value self, std::span<const Value> a) {
    HostAudioNode* from = hostAudioNodeOf(self);
    if (!from) return ev::throwTypeError("AudioNode.connect: not an AudioNode");
    if (a.empty()) return ev::throwTypeError("AudioNode.connect: destination argument required");
    if (const ParamRef param = hostAudioParamRef(a[0])) {
        if (param->graph != from->graph()) {
            return throwDomException("InvalidAccessError", "AudioNode.connect: the param is of another context");
        }
        const int output = portArg(a, 1, from->node->render->outputs, "connect: output");
        const GraphNodeRef owner = param->node.lock();
        if (owner && from->graph()) from->graph()->connect(*from->node, output, *owner, 0, param->index);
        return ev::undefined();
    }
    HostAudioNode* to = hostAudioNodeOf(a[0]);
    if (!to) return ev::throwTypeError("AudioNode.connect: destination must be an AudioNode or AudioParam");
    if (to->graph() != from->graph()) {
        return throwDomException("InvalidAccessError", "AudioNode.connect: the destination is of another context");
    }
    const int output = portArg(a, 1, from->node->render->outputs, "connect: output");
    const int input = portArg(a, 2, to->node->render->inputs, "connect: input");
    if (from->graph()) from->graph()->connect(*from->node, output, *to->node, input);
    return a[0];
}

// disconnect(), disconnect(output), disconnect(destination, output, input),
// disconnect(param, output).
Value disconnectNode(Value self, std::span<const Value> a) {
    HostAudioNode* from = hostAudioNodeOf(self);
    if (!from) return ev::throwTypeError("AudioNode.disconnect: not an AudioNode");
    if (!from->graph()) return ev::undefined();
    AudioGraph& graph = *from->graph();
    const int outputs = from->node->render->outputs;
    if (a.empty() || ev::isUndefined(a[0])) {
        graph.disconnect(*from->node, [](const GraphEdge&) { return true; });
        return ev::undefined();
    }
    const ParamRef param = hostAudioParamRef(a[0]);
    HostAudioNode* to = hostAudioNodeOf(a[0]);
    if (!param && !to) {
        if (ev::isObject(a[0])) {
            return ev::throwTypeError("AudioNode.disconnect: destination must be an AudioNode or AudioParam");
        }
        const int output = portArg(a, 0, outputs, "disconnect: output");
        graph.disconnect(*from->node, [&](const GraphEdge& e) { return e.output == output; });
        return ev::undefined();
    }
    const int output = hasArg(a, 1) ? portArg(a, 1, outputs, "disconnect: output") : -1;
    const int input = to && hasArg(a, 2) ? portArg(a, 2, to->node->render->inputs, "disconnect: input") : -1;
    const GraphNodeRef owner = param ? param->node.lock() : to->node;
    const int cut = graph.disconnect(*from->node, [&](const GraphEdge& e) {
        return e.to == owner.get() && (param ? e.param == param->index : e.param < 0) &&
               (output < 0 || e.output == output) && (input < 0 || e.input == input);
    });
    if (cut == 0) return throwDomException("InvalidAccessError", "AudioNode.disconnect: that is not connected");
    return ev::undefined();
}

// ---- Channel mixing -------------------------------------------------------------

const char* modeName(uint8_t mode) {
    return mode == NodeSettings::kModeExplicit ? "explicit" : mode == NodeSettings::kModeClampedMax ? "clamped-max" : "max";
}

// The channel mixing Web Audio gives each kind of node.
void setChannelDefaults(GraphNode& n) {
    const auto set = [&](uint32_t count, uint8_t mode, bool discrete = false) {
        NodeSettings& s = n.edit();
        s.channelCount = count;
        s.channelCountMode = mode;
        s.discrete = discrete;
    };
    switch (n.render->kind) {
    case AudioNodeType::StereoPanner:
    case AudioNodeType::Panner:
    case AudioNodeType::Convolver:
    case AudioNodeType::DynamicsCompressor: return set(2, NodeSettings::kModeClampedMax);
    case AudioNodeType::ChannelSplitter:
        return set(static_cast<uint32_t>(n.render->outputs), NodeSettings::kModeExplicit, true);
    case AudioNodeType::ChannelMerger: return set(1, NodeSettings::kModeExplicit);
    case AudioNodeType::ScriptProcessor:
        return set(static_cast<uint32_t>(std::max(n.render->script->inputs, 1)), NodeSettings::kModeExplicit);
    case AudioNodeType::MediaStreamDestination: return set(2, NodeSettings::kModeExplicit);
    default: return;
    }
}

// Whether a script may give `n` this channel mixing; throws when not.
void checkMixing(const HostAudioNode& n, double count, uint8_t mode, bool discrete) {
    const NodeSettings& s = n.node->settings();
    if (!(count >= 1.0 && count <= kMaxChannels)) throwNotSupportedError("AudioNode.channelCount: must be in 1..32");
    switch (n.kind()) {
    case AudioNodeType::StereoPanner:
    case AudioNodeType::Panner:
    case AudioNodeType::Convolver:
    case AudioNodeType::DynamicsCompressor:
        if (count > 2.0) throwNotSupportedError("AudioNode.channelCount: this node takes at most 2");
        if (mode == NodeSettings::kModeMax) {
            throwNotSupportedError("AudioNode.channelCountMode: this node's cannot be 'max'");
        }
        break;
    case AudioNodeType::ChannelSplitter:
    case AudioNodeType::ChannelMerger:
        if (count != s.channelCount) throwInvalidStateError("AudioNode.channelCount: this node's cannot be changed");
        if (mode != s.channelCountMode) {
            throwInvalidStateError("AudioNode.channelCountMode: this node's cannot be changed");
        }
        if (n.kind() == AudioNodeType::ChannelSplitter && discrete != s.discrete) {
            throwInvalidStateError("AudioNode.channelInterpretation: this node's cannot be changed");
        }
        break;
    case AudioNodeType::ScriptProcessor:
        if (count != s.channelCount) throwNotSupportedError("AudioNode.channelCount: a ScriptProcessorNode's cannot be changed");
        if (mode != s.channelCountMode) {
            throwNotSupportedError("AudioNode.channelCountMode: a ScriptProcessorNode's cannot be changed");
        }
        break;
    case AudioNodeType::Destination:
        if (n.graph() && n.graph()->live()) {
            if (count > 2.0) throwDomException("IndexSizeError", "AudioDestinationNode.channelCount: over maxChannelCount");
        } else if (count != s.channelCount || mode != s.channelCountMode) {
            throwInvalidStateError("AudioDestinationNode: an OfflineAudioContext's channels cannot be changed");
        }
        break;
    default:
        break;
    }
}

}  // namespace

void decorateAudioNodeProto(ObjectBuilder& b) {
    b.def("connect", 3, connectNode);
    b.def("disconnect", 3, disconnectNode);
    decorateEventTargetMembers(b);

    b.accessor("numberOfInputs", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        return n ? ev::fromDouble(n->node->render->inputs) : ev::undefined();
    }, nullptr);
    b.accessor("numberOfOutputs", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        if (!n) return ev::undefined();
        return ev::fromDouble(n->kind() == AudioNodeType::Destination ? 1 : n->node->render->outputs);
    }, nullptr);

    b.accessor("channelCount", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        return n ? ev::fromDouble(n->node->settings().channelCount) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        if (!n) return ev::undefined();
        const double count = std::trunc(numAt(a, 0));
        checkMixing(*n, count, n->node->settings().channelCountMode, n->node->settings().discrete);
        n->node->edit().channelCount = static_cast<uint32_t>(count);
        return ev::undefined();
    });
    b.accessor("channelCountMode", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        return n ? ev::fromUtf8(modeName(n->node->settings().channelCountMode)) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string name = ev::toUtf8(a[0]);
        for (const uint8_t mode : {NodeSettings::kModeMax, NodeSettings::kModeClampedMax, NodeSettings::kModeExplicit}) {
            if (name != modeName(mode)) continue;
            checkMixing(*n, n->node->settings().channelCount, mode, n->node->settings().discrete);
            n->node->edit().channelCountMode = mode;
        }
        return ev::undefined();
    });
    b.accessor("channelInterpretation", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        return n ? ev::fromUtf8(n->node->settings().discrete ? "discrete" : "speakers") : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = hostAudioNodeOf(self);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string name = ev::toUtf8(a[0]);
        if (name != "discrete" && name != "speakers") return ev::undefined();
        checkMixing(*n, n->node->settings().channelCount, n->node->settings().channelCountMode, name == "discrete");
        n->node->edit().discrete = name == "discrete";
        return ev::undefined();
    });
}

// ---- Making one -----------------------------------------------------------------

GraphNodeRef joinGraph(AudioGraph& graph, std::shared_ptr<RenderNode> render, std::vector<ParamRef> params) {
    GraphNodeRef n = graph.add(std::move(render), std::move(params));
    setChannelDefaults(*n);
    return n;
}

Value makeAudioNode(Value contextValue, HostClass& cls, std::unique_ptr<HostAudioNode> host,
                    std::shared_ptr<RenderNode> render, std::span<const ParamSpec> specs) {
    ev::Persistent context(contextValue);
    std::vector<ParamRef> params;
    for (const ParamSpec& s : specs) {
        params.push_back(makeAudioParam(s.value, s.minValue, s.maxValue));
        params.back()->kRate = params.back()->alwaysKRate = s.alwaysKRate;
    }
    host->node = joinGraph(*contextGraph(context.get()), std::move(render), params);
    ObjectBuilder b(cls.make(host.release(), hostAudioNodeDtor));
    b.set("context", context.get());
    // Read through the class's accessors (installNodeClass).
    for (size_t i = 0; i < specs.size(); ++i) b.set("_" + std::string(specs[i].name), makeAudioParamValue(params[i]));
    return b.get();
}

Value asSubclass(Value instance, HostClass& cls, Value nodeValue) {
    if (!ev::isObject(instance)) return nodeValue;
    ev::Persistent node(nodeValue);
    const Value proto = ev::getPrototype(instance);
    if (!ev::isObject(proto) || ev::toBits(proto) == ev::toBits(cls.prototype())) return node.get();
    return ev::setPrototype(node.get(), proto);
}

void applyNodeOptions(Value nodeValue, Value optionsValue, const std::vector<const char*>& members) {
    if (!ev::isObject(optionsValue)) return;
    static constexpr std::string_view kEnumerations[] = {"type",          "oversample",       "panningModel",
                                                         "distanceModel", "channelCountMode", "channelInterpretation"};
    ev::Persistent node(nodeValue), options(optionsValue);
    const auto apply = [&](const char* name) {
        ev::Persistent v(ev::getProperty(options.get(), name));
        if (ev::isUndefined(v.get())) return;
        if (const ParamRef p = hostAudioParamRef(ev::getProperty(node.get(), name))) {
            const Value number = v.get();
            setAudioParamValue(p, floatAt(std::span<const Value>(&number, 1), 0, name));
            return;
        }
        if (const ev::CallResult r = ev::assignProperty(node.get(), name, v.get()); r.thrown) ev::throwValue(r.value);
        // An attribute passes over a name that is none of its enumeration's; an option may not.
        if (std::ranges::find(kEnumerations, std::string_view(name)) != std::end(kEnumerations) &&
            ev::toUtf8(ev::getProperty(node.get(), name)) != ev::toUtf8(v.get())) {
            ev::throwTypeError(std::string("AudioNode options: ") + name + " cannot be '" + ev::toUtf8(v.get()) + "'");
        }
    };
    for (const char* name : members) apply(name);
    for (const char* name : {"channelCount", "channelCountMode", "channelInterpretation"}) apply(name);
}

double integerOption(Value options, const char* name, double fallback) {
    if (!ev::isObject(options)) return fallback;
    const Value v = ev::getProperty(options, name);
    if (ev::isUndefined(v)) return fallback;
    const double d = ev::toDouble(v);
    return std::isfinite(d) ? std::trunc(d) : 0.0;
}

double numberOption(Value options, const char* name, double fallback) {
    if (!ev::isObject(options)) return fallback;
    const Value v = ev::getProperty(options, name);
    return ev::isUndefined(v) ? fallback : finiteAt(std::span<const Value>(&v, 1), 0, name);
}

void installNodeClass(HostClass& cls, const char* name, Value (*make)(Value context, Value options),
                      std::function<void(ObjectBuilder&)> decorate, std::vector<const char*> members,
                      std::vector<const char*> params) {
    cls.install(name, 1, [&cls, name, make, members = std::move(members)](Value self, std::span<const Value> a) -> Value {
        ev::Persistent instance(self);
        requireGraph(a.empty() ? ev::undefined() : a[0], name);
        if (hasArg(a, 1) && !ev::isNull(a[1]) && !ev::isObject(a[1])) {
            return ev::throwTypeError(std::string(name) + ": the options must be an object");
        }
        ev::Persistent node(make(a[0], a.size() > 1 ? a[1] : ev::undefined()));
        node.set(asSubclass(instance.get(), cls, node.get()));
        applyNodeOptions(node.get(), a.size() > 1 ? a[1] : ev::undefined(), members);
        return node.get();
    }, [decorate = std::move(decorate), params = std::move(params)](ObjectBuilder& b) {
        for (const char* param : params)
            b.accessor(param, [key = "_" + std::string(param)](Value self, std::span<const Value>) {
                return ev::isObject(self) ? ev::getProperty(self, key) : ev::undefined();
            }, nullptr);
        if (decorate) decorate(b);
    });
    cls.inherit(g_audioNodeClass);
}

// ---- GainNode -------------------------------------------------------------------

Value makeGainNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"gain", 1.0f}};
    return makeAudioNode(context, g_gainNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::Gain, 1, 1), kParams);
}

void installAudioNodeGlobals() {
    g_audioNodeClass.install("AudioNode", 0, nullptr, decorateAudioNodeProto);
    inheritEventTarget(g_audioNodeClass);
    installNodeClass(g_gainNodeClass, "GainNode", makeGainNodeValue, nullptr, {"gain"}, {"gain"});
}

} // namespace broaudio::api
