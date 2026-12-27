// The AudioWorkletGlobalScope and the processors in it, on the worklet's own
// thread; and the MessagePorts, which both threads make here.
//
// What process() is given lives outside the moving heap: each Float32Array is
// a view of a block the processor owns, reused from quantum to quantum while
// the channel counts stay the same, as Web Audio allows. A block a script
// transferred away is made again.

#include "host_audio_worklet.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace broaudio::api {

namespace {

// AudioWorkletProcessor is a class of the program's kind, so that a subclass
// is constructed as one.
constexpr const char* kPrelude = R"JS(
__workletProcessorClass(class AudioWorkletProcessor {
    constructor() {
        Object.defineProperty(this, 'port', { value: __workletTakePort(), enumerable: true, configurable: true });
    }
});
)JS";

std::vector<ev::Persistent> transferList(std::span<const Value> a) {
    std::vector<ev::Persistent> out;
    if (a.size() < 2 || !ev::isObject(a[1])) return out;
    ev::Persistent list(a[1]);
    if (!ev::isArray(list.get())) list.set(ev::getProperty(list.get(), "transfer"));
    if (!ev::isObject(list.get())) return out;
    const Value lenV = ev::getProperty(list.get(), "length");
    const uint32_t len = ev::isNumber(lenV) ? std::min<uint32_t>(saturateU32(ev::toDouble(lenV)), 4096) : 0;
    for (uint32_t i = 0; i < len; ++i) {
        out.emplace_back(ev::getElement(list.get(), i));
        if (!ev::isObject(out.back().get())) ev::throwTypeError("postMessage: only objects can be transferred");
        if (ev::isArray(out.back().get())) throwDomException("DataCloneError", "postMessage: an array cannot be transferred");
    }
    return out;
}

float finiteOr(Value v, float fallback) {
    if (ev::isUndefined(v) || ev::isObject(v)) return fallback;
    const double d = ev::toDouble(v);
    return std::isfinite(d) ? static_cast<float>(std::clamp(d, -3.402823466e+38, 3.402823466e+38)) : fallback;
}

}  // namespace

// ---- ports ------------------------------------------------------------------

Value makeWorkletPort(std::shared_ptr<AudioWorkletHost> host, WorkletSend send, WorkletPortRef& state) {
    state = std::make_shared<WorkletPort>();
    const ev::CallResult channel = ev::construct(ev::globalValue("MessageChannel").value, {});
    if (channel.thrown) return ev::throwValue(channel.value);
    ObjectBuilder b(ev::getProperty(channel.value, "port1"));
    b.def("postMessage", 1, [host, send, state](Value, std::span<const Value> a) -> Value {
        const std::vector<ev::Persistent> transfers = transferList(a);
        std::vector<Value> values;
        for (const auto& t : transfers) values.push_back(t.get());
        std::shared_ptr<WorkletMessage> m = host->serialize(a.empty() ? ev::undefined() : a[0], values);
        if (m && !state->closed) send(std::move(m));
        return ev::undefined();
    });
    // Started with messages waiting, it is kept until they are delivered: the
    // script that waits for them may be held by its listener alone.
    b.def("start", 0, [state](Value self, std::span<const Value>) -> Value {
        state->started = true;
        if (!state->waiting.empty()) state->keep.set(self);
        return ev::undefined();
    });
    const ev::Persistent proto(ev::getProperty(ev::globalValue("MessagePort").value, "prototype"));
    const ev::Persistent name(ev::fromUtf8("onmessage"));
    const Value of[2] = {proto.get(), name.get()};
    const ev::CallResult own = ev::call(ev::getProperty(ev::globalValue("Object").value, "getOwnPropertyDescriptor"),
                                        ev::undefined(), std::span<const Value>(of, 2));
    if (own.thrown) return ev::throwValue(own.value);
    const ev::Persistent accessor(own.value);
    b.accessor("onmessage",
        [get = ev::Persistent(ev::getProperty(accessor.get(), "get"))](Value self, std::span<const Value>) -> Value {
            const ev::CallResult r = ev::call(get.get(), self, {});
            return r.thrown ? ev::throwValue(r.value) : r.value;
        },
        [state, set = ev::Persistent(ev::getProperty(accessor.get(), "set"))](Value self_, std::span<const Value> a) -> Value {
            const ev::Persistent self(self_);
            const ev::CallResult r = ev::call(set.get(), self.get(), a);
            if (r.thrown) return ev::throwValue(r.value);
            if (!state->waiting.empty() && ev::isFunction(ev::getProperty(self.get(), "onmessage"))) state->keep.set(self.get());
            return ev::undefined();
        });
    b.def("close", 0, [state](Value, std::span<const Value>) -> Value {
        state->closed = true;
        state->waiting.clear();
        state->keep.set(ev::undefined());
        return ev::undefined();
    });
    return b.get();
}

void flushWorkletPort(AudioWorkletHost& host, Value portValue, const WorkletPortRef& state) {
    if (!state || state->waiting.empty() || !ev::isObject(portValue)) return;
    ev::Persistent port(portValue);
    if (!state->started && !ev::isFunction(ev::getProperty(port.get(), "onmessage"))) return;
    state->started = true;
    state->keep.set(ev::undefined());
    // (A handler may close the port.)
    while (!state->waiting.empty()) {
        const std::shared_ptr<WorkletMessage> message = std::move(state->waiting.front());
        state->waiting.pop_front();
        const ev::CallResult r = ev::catchThrow([&]() -> Value {
            ObjectBuilder init;
            init.set("data", host.deserialize(*message));
            ev::Persistent type(ev::fromUtf8("message"));
            const Value args[2] = {type.get(), init.get()};
            const ev::CallResult event =
                ev::construct(ev::globalValue("MessageEvent").value, std::span<const Value>(args, 2));
            if (event.thrown) return ev::throwValue(event.value);
            ev::Persistent e(event.value);
            const Value dispatch = ev::getProperty(port.get(), "dispatchEvent");
            const Value arg = e.get();
            const ev::CallResult sent = ev::call(dispatch, port.get(), std::span<const Value>(&arg, 1));
            return sent.thrown ? ev::throwValue(sent.value) : ev::undefined();
        });
        if (r.thrown) host.report(r.value, "AudioWorklet message");
    }
}

void describeThrown(Value thrown, WorkletEvent& e) {
    e.name = "Error";
    if (!ev::isObject(thrown)) {
        e.text = ev::isSymbol(thrown) ? "a symbol was thrown" : ev::toUtf8(thrown);
        return;
    }
    ev::Persistent error(thrown);
    const auto text = [&](const char* name, std::string& out) {
        const Value v = ev::getProperty(error.get(), name);
        if (ev::isString(v)) out = ev::toUtf8(v);
    };
    e.text = "an object was thrown";
    text("name", e.name);
    text("message", e.text);
    text("stack", e.stack);
}

// ---- processors -------------------------------------------------------------

struct WorkletRealm::Block {
    std::shared_ptr<std::vector<float>> store;
    ev::Persistent view;

    void make(uint32_t length) {
        store = std::make_shared<std::vector<float>>(length, 0.0f);
        ev::Persistent buffer(ev::createExternalArrayBuffer(
            reinterpret_cast<uint8_t*>(store->data()), length * static_cast<uint32_t>(sizeof(float)),
            [](void* user, uint8_t*) { delete static_cast<std::shared_ptr<std::vector<float>>*>(user); },
            new std::shared_ptr<std::vector<float>>(store)));
        view.set(ev::createTypedArrayView(ev::elements::Float32, buffer.get(), 0, length));
    }
    float* data() const { return store->data(); }
    // The script still sees this block.
    bool whole() const {
        return store && ev::typedArrayInfo(view.get()).data == reinterpret_cast<const uint8_t*>(store->data());
    }
};

struct WorkletRealm::Processor {
    using Channels = std::vector<Block>;
    std::shared_ptr<WorkletNodeShared> node;
    ev::Persistent object, port;
    WorkletPortRef portState;
    std::vector<Channels> inputs, outputs;
    ev::Persistent inputArray, outputArray;
    std::vector<Block> params;  // each 1 or kRenderQuantum long
    ev::Persistent paramObject;
    bool failed = false;

    static bool sameShape(const std::vector<Channels>& have, const std::vector<AudioBus>& want) {
        if (have.size() != want.size()) return false;
        for (size_t i = 0; i < have.size(); ++i) {
            if (have[i].size() != static_cast<size_t>(want[i].channels)) return false;
            for (const Block& b : have[i])
                if (!b.whole()) return false;
        }
        return true;
    }

    // `[[Float32Array, ...], ...]`: a channel list per input or output.
    static void build(std::vector<Channels>& blocks, ev::Persistent& array, const std::vector<AudioBus>& want) {
        blocks.clear();
        blocks.resize(want.size());
        ev::ArrayBuilder outer(want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            blocks[i].resize(static_cast<size_t>(want[i].channels));
            ev::ArrayBuilder inner(blocks[i].size());
            for (size_t c = 0; c < blocks[i].size(); ++c) {
                blocks[i][c].make(kRenderQuantum);
                inner.set(static_cast<uint32_t>(c), blocks[i][c].view.get());
            }
            outer.set(static_cast<uint32_t>(i), ev::freeze(inner.get()));
        }
        array.set(ev::freeze(outer.get()));
    }
};

WorkletRealm::WorkletRealm(WorkletScope& scope) : scope_(scope) {}
WorkletRealm::~WorkletRealm() = default;

void WorkletRealm::install() {
    ev::Persistent frame(ev::makeFunction(
        [this](Value, std::span<const Value>) { return ev::fromDouble(static_cast<double>(frame_)); }, 0,
        "get currentFrame"));
    ev::registerGlobalAccessor("currentFrame", frame.get(), ev::undefined());
    ev::Persistent time(ev::makeFunction(
        [this](Value, std::span<const Value>) {
            return ev::fromDouble(static_cast<double>(frame_) / scope_.sampleRate());
        },
        0, "get currentTime"));
    ev::registerGlobalAccessor("currentTime", time.get(), ev::undefined());
    ev::registerGlobal("sampleRate", ev::fromDouble(scope_.sampleRate()), ev::GlobalKind::Readonly);

    ev::setGlobalFunction("registerProcessor", 2,
                          [this](Value, std::span<const Value> a) -> Value { return registerProcessor(a); });
    port_.set(makeWorkletPort(audioWorkletHost(), [this](std::shared_ptr<WorkletMessage> m) {
        WorkletEvent e;
        e.message = std::move(m);
        scope_.emit(std::move(e));
    }, portState_));
    ev::setGlobalValue("port", port_.get());

    ev::setGlobalFunction("__workletTakePort", 0, [this](Value, std::span<const Value>) -> Value {
        if (!ev::isObject(pendingPort_.get())) return ev::throwTypeError("Illegal constructor");
        const Value port = pendingPort_.get();
        pendingPort_.set(ev::undefined());
        return port;
    });
    ev::setGlobalFunction("__workletProcessorClass", 1, [](Value, std::span<const Value> a) -> Value {
        if (!a.empty()) ev::setGlobalValue("AudioWorkletProcessor", a[0]);
        return ev::undefined();
    });
    WorkletModule prelude;
    prelude.path = "audio-worklet-prelude.js";
    prelude.code = kPrelude;
    prelude.inlineSource = true;
    const ev::CallResult r = scope_.host().run(prelude);
    if (r.thrown) scope_.host().report(r.value, "AudioWorklet");
}

Value WorkletRealm::registerProcessor(std::span<const Value> a) {
    if (a.size() < 2) return ev::throwTypeError("registerProcessor: 2 arguments required");
    WorkletEvent e;
    e.kind = WorkletEvent::Kind::Registered;
    e.processor.name = ev::toUtf8(a[0]);
    const std::string& name = e.processor.name;
    if (name.empty()) return throwNotSupportedError("registerProcessor: the name is empty");
    if (classes_.count(name)) {
        return throwNotSupportedError("registerProcessor: '" + name + "' is already registered");
    }
    if (!ev::isFunction(a[1])) return ev::throwTypeError("registerProcessor: the processor must be a class");
    ev::Persistent ctor(a[1]);
    if (!ev::isObject(ev::getProperty(ctor.get(), "prototype"))) {
        return ev::throwTypeError("registerProcessor: the processor's prototype must be an object");
    }
    ev::Persistent list(ev::getProperty(ctor.get(), "parameterDescriptors"));
    if (!ev::isUndefined(list.get())) {
        // Any iterable.
        ev::Persistent array(ev::globalValue("Array").value);
        const Value given = list.get();
        const ev::CallResult made =
            ev::call(ev::getProperty(array.get(), "from"), array.get(), std::span<const Value>(&given, 1));
        if (made.thrown) return ev::throwValue(made.value);
        list.set(made.value);
        const Value lenV = ev::getProperty(list.get(), "length");
        const uint32_t len = ev::isNumber(lenV) ? std::min<uint32_t>(saturateU32(ev::toDouble(lenV)), 4096) : 0;
        for (uint32_t i = 0; i < len; ++i) {
            ev::Persistent d(ev::getElement(list.get(), i));
            if (!ev::isObject(d.get())) return ev::throwTypeError("parameterDescriptors: each must be an object");
            WorkletParamInfo p;
            const Value paramName = ev::getProperty(d.get(), "name");
            if (ev::isUndefined(paramName)) return ev::throwTypeError("parameterDescriptors: a descriptor needs a name");
            p.name = ev::toUtf8(paramName);
            for (const WorkletParamInfo& other : e.processor.params) {
                if (other.name == p.name) {
                    return throwNotSupportedError("parameterDescriptors: '" + p.name + "' is given twice");
                }
            }
            p.defaultValue = finiteOr(ev::getProperty(d.get(), "defaultValue"), p.defaultValue);
            p.minValue = finiteOr(ev::getProperty(d.get(), "minValue"), p.minValue);
            p.maxValue = finiteOr(ev::getProperty(d.get(), "maxValue"), p.maxValue);
            if (!(p.minValue <= p.defaultValue && p.defaultValue <= p.maxValue)) {
                return throwInvalidStateError("parameterDescriptors: the default of '" + p.name +
                                              "' is outside its range");
            }
            const Value rate = ev::getProperty(d.get(), "automationRate");
            if (ev::isString(rate)) {
                const std::string r = ev::toUtf8(rate);
                if (r != "a-rate" && r != "k-rate") {
                    return ev::throwTypeError("parameterDescriptors: automationRate must be 'a-rate' or 'k-rate'");
                }
                p.kRate = r == "k-rate";
            }
            e.processor.params.push_back(std::move(p));
        }
    }
    classes_[name].set(ctor.get());
    scope_.emit(std::move(e));
    return ev::undefined();
}

void WorkletRealm::addModule(int id, const WorkletModule& module) {
    const ev::CallResult r = scope_.host().run(module);
    ev::drainMicrotasks();
    WorkletEvent e;
    e.kind = WorkletEvent::Kind::ModuleDone;
    e.id = id;
    e.ok = !r.thrown;
    if (r.thrown) describeThrown(r.value, e);
    scope_.emit(std::move(e));
}

void WorkletRealm::createProcessor(const std::shared_ptr<WorkletNodeShared>& node, const WorkletMessage& options) {
    auto owned = std::make_unique<Processor>();
    Processor& p = *owned;
    p.node = node;
    const int id = node->id;
    p.port.set(makeWorkletPort(audioWorkletHost(), [this, id](std::shared_ptr<WorkletMessage> m) {
        WorkletEvent e;
        e.id = id;
        e.message = std::move(m);
        scope_.emit(std::move(e));
    }, p.portState));
    processors_[id] = std::move(owned);

    const auto cls = classes_.find(node->processor);
    if (cls == classes_.end()) return;
    const ev::CallResult arg = ev::catchThrow([&] { return scope_.host().deserialize(options); });
    if (arg.thrown) return fail(p, arg.value);
    pendingPort_.set(p.port.get());
    const ev::CallResult made = ev::construct(cls->second.get(), std::span<const Value>(&arg.value, 1));
    pendingPort_.set(ev::undefined());
    if (made.thrown) return fail(p, made.value);
    p.object.set(made.value);
}

void WorkletRealm::destroyProcessor(int id) { processors_.erase(id); }

void WorkletRealm::postMessage(int id, std::shared_ptr<WorkletMessage> message) {
    const auto it = processors_.find(id);
    if (id != 0 && it == processors_.end()) return;
    WorkletPort& port = id == 0 ? *portState_ : *it->second->portState;
    if (!port.closed) port.waiting.push_back(std::move(message));
}

void WorkletRealm::flushPorts() {
    flushWorkletPort(scope_.host(), port_.get(), portState_);
    for (const auto& [id, p] : processors_) flushWorkletPort(scope_.host(), p->port.get(), p->portState);
}

// A processor that threw makes silence from then on.
void WorkletRealm::fail(Processor& p, Value thrown) {
    p.failed = true;
    p.node->active.store(false, std::memory_order_release);
    WorkletEvent e;
    e.kind = WorkletEvent::Kind::ProcessorError;
    e.id = p.node->id;
    describeThrown(thrown, e);
    scope_.emit(std::move(e));
}

void WorkletRealm::syncInputs(Processor& p, const WorkletIo& io) {
    if (!ev::isObject(p.inputArray.get()) || !Processor::sameShape(p.inputs, io.inputs)) {
        Processor::build(p.inputs, p.inputArray, io.inputs);
    }
    for (size_t i = 0; i < io.inputs.size(); ++i)
        for (int c = 0; c < io.inputs[i].channels; ++c)
            std::copy_n(io.inputs[i].channel(c), kRenderQuantum, p.inputs[i][static_cast<size_t>(c)].data());
}

void WorkletRealm::syncOutputs(Processor& p, const WorkletIo& io) {
    if (!ev::isObject(p.outputArray.get()) || !Processor::sameShape(p.outputs, io.outputs)) {
        Processor::build(p.outputs, p.outputArray, io.outputs);
        return;
    }
    for (auto& channels : p.outputs)
        for (Block& b : channels) std::fill_n(b.data(), kRenderQuantum, 0.0f);
}

void WorkletRealm::syncParams(Processor& p, const WorkletIo& io) {
    bool remake = !ev::isObject(p.paramObject.get()) || p.params.size() != io.params.size();
    for (size_t i = 0; !remake && i < io.params.size(); ++i)
        remake = p.params[i].store->size() != (io.constant[i] ? 1u : static_cast<size_t>(kRenderQuantum)) ||
                 !p.params[i].whole();
    if (remake) {
        p.params.clear();
        p.params.resize(io.params.size());
        ObjectBuilder b;
        for (size_t i = 0; i < io.params.size(); ++i) {
            p.params[i].make(io.constant[i] ? 1u : static_cast<uint32_t>(kRenderQuantum));
            b.set(p.node->paramNames[i], p.params[i].view.get());
        }
        p.paramObject.set(b.get());
    }
    for (size_t i = 0; i < io.params.size(); ++i)
        std::copy_n(io.params[i].data(), p.params[i].store->size(), p.params[i].data());
}

uint32_t workletOutputChannels(const WorkletNodeShared& node, uint32_t output, const WorkletIo& io) {
    if (output < node.outputChannels.size()) return node.outputChannels[output];
    if (node.inputs == 1 && node.outputs == 1 && !io.inputs.empty() && io.inputs[0].channels > 0) {
        return static_cast<uint32_t>(io.inputs[0].channels);
    }
    return 1;
}

// `process` came out as no function: it is none, or its getter threw, which
// Reflect.get lets through.
static Value withoutProcess(Value object) {
    ev::Persistent target(object), name(ev::fromUtf8("process")), reflect(ev::globalValue("Reflect").value);
    const Value args[2] = {target.get(), name.get()};
    const ev::CallResult r =
        ev::call(ev::getProperty(reflect.get(), "get"), reflect.get(), std::span<const Value>(args, 2));
    if (r.thrown) return ev::throwValue(r.value);
    return ev::throwTypeError("AudioWorkletProcessor: process is not a function");
}

void WorkletRealm::process(WorkletNodeShared& node, WorkletIo& io, int64_t frame) {
    io.outputs.resize(node.outputs);
    for (uint32_t o = 0; o < node.outputs; ++o)
        io.outputs[o].setSilent(static_cast<int>(workletOutputChannels(node, o, io)));
    frame_ = frame;
    const auto it = processors_.find(node.id);
    if (it == processors_.end()) return;
    Processor& p = *it->second;
    if (p.failed || !ev::isObject(p.object.get())) return;

    syncInputs(p, io);
    syncOutputs(p, io);
    syncParams(p, io);
    const Value fn = ev::getProperty(p.object.get(), "process");
    const Value args[3] = {p.inputArray.get(), p.outputArray.get(), p.paramObject.get()};
    const ev::CallResult r = ev::isFunction(fn) ? ev::call(fn, p.object.get(), std::span<const Value>(args, 3))
                                                : ev::catchThrow([&] { return withoutProcess(p.object.get()); });
    if (r.thrown) return fail(p, r.value);
    node.active.store(ev::toBool(r.value), std::memory_order_release);
    for (size_t o = 0; o < p.outputs.size(); ++o)
        for (size_t c = 0; c < p.outputs[o].size(); ++c)
            std::copy_n(p.outputs[o][c].data(), kRenderQuantum, io.outputs[o].channel(static_cast<int>(c)));
}

void WorkletRealm::endQuantum(int64_t next) {
    frame_ = next;
    if (ev::microtasksPending()) ev::drainMicrotasks();
    flushPorts();
}

}  // namespace broaudio::api
