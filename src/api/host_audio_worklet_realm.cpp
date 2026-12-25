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
    for (uint32_t i = 0; i < len; ++i) out.emplace_back(ev::getElement(list.get(), i));
    return out;
}

float finiteOr(Value v, float fallback) {
    if (ev::isUndefined(v) || ev::isObject(v)) return fallback;
    const double d = ev::toDouble(v);
    return std::isfinite(d) ? static_cast<float>(std::clamp(d, -3.402823466e+38, 3.402823466e+38)) : fallback;
}

}  // namespace

// ---- ports ------------------------------------------------------------------

Value makeWorkletPort(std::shared_ptr<AudioWorkletHost> host, WorkletSend send, std::shared_ptr<bool>& closed) {
    closed = std::make_shared<bool>(false);
    ev::Persistent port;
    const ev::GlobalValue ctor = ev::globalValue("MessagePort");
    if (ctor.found && ev::isFunction(ctor.value)) {
        const ev::CallResult r = ev::construct(ctor.value, {});
        if (!r.thrown && ev::isObject(r.value)) port.set(r.value);
    }
    if (!ev::isObject(port.get())) {
        port.set(ev::createObject());
        ev::setProperty(port.get(), "onmessage", ev::null());
    }
    ObjectBuilder b(port.get());
    b.def("postMessage", 1, [host, send, closed](Value, std::span<const Value> a) -> Value {
        const std::vector<ev::Persistent> transfers = transferList(a);
        std::vector<Value> values;
        for (const auto& t : transfers) values.push_back(t.get());
        std::shared_ptr<WorkletMessage> m = host->serialize(a.empty() ? ev::undefined() : a[0], values);
        if (m && !*closed) send(std::move(m));
        return ev::undefined();
    });
    b.def("close", 0, [closed](Value self, std::span<const Value>) -> Value {
        *closed = true;
        // MessagePort.prototype's own.
        const Value proto = ev::isObject(self) ? ev::getPrototype(self) : ev::undefined();
        const Value close = ev::isObject(proto) ? ev::getProperty(proto, "close") : ev::undefined();
        if (ev::isFunction(close)) ev::call(close, self, {});
        return ev::undefined();
    });
    return b.get();
}

void deliverToWorkletPort(AudioWorkletHost& host, Value portValue, const std::shared_ptr<bool>& closed,
                          const WorkletMessage& message) {
    if (!ev::isObject(portValue) || (closed && *closed)) return;
    ev::Persistent port(portValue);
    const ev::CallResult data = ev::catchThrow([&] { return host.deserialize(message); });
    if (data.thrown) {
        host.report(data.value, "AudioWorklet message");
        return;
    }
    ObjectBuilder init;
    init.set("data", data.value);
    init.set("ports", ev::makeArray(0));

    // A port not started keeps its messages, and start() runs them.
    ev::Persistent queue(ev::getProperty(port.get(), "_queue"));
    if (ev::isArray(queue.get()) && !ev::toBool(ev::getProperty(port.get(), "_started"))) {
        const uint32_t n = saturateU32(ev::toDouble(ev::getProperty(queue.get(), "length")));
        ev::setElement(queue.get(), n, init.get());
        return;
    }

    ev::Persistent event;
    const ev::GlobalValue ctor = ev::globalValue("MessageEvent");
    if (ctor.found && ev::isFunction(ctor.value)) {
        ev::Persistent type(ev::fromUtf8("message"));
        const Value args[2] = {type.get(), init.get()};
        const ev::CallResult r = ev::construct(ctor.value, std::span<const Value>(args, 2));
        if (!r.thrown) event.set(r.value);
    }
    if (!ev::isObject(event.get())) {
        init.set("type", "message");
        event.set(init.get());
    }
    const Value arg = event.get();
    for (const char* handler : {"onmessage", "dispatchEvent"}) {
        const Value fn = ev::getProperty(port.get(), handler);
        if (!ev::isFunction(fn)) continue;
        const ev::CallResult r = ev::call(fn, port.get(), std::span<const Value>(&arg, 1));
        if (r.thrown) host.report(r.value, "AudioWorklet message handler");
    }
}

void describeThrown(Value thrown, std::string& name, std::string& message) {
    name = "Error";
    if (!ev::isObject(thrown)) {
        message = ev::isSymbol(thrown) ? "a symbol was thrown" : ev::toUtf8(thrown);
        return;
    }
    ev::Persistent e(thrown);
    const Value n = ev::getProperty(e.get(), "name");
    if (ev::isString(n)) name = ev::toUtf8(n);
    const Value m = ev::getProperty(e.get(), "message");
    message = ev::isString(m) ? ev::toUtf8(m) : "an object was thrown";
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
    std::shared_ptr<bool> portClosed;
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
            outer.set(static_cast<uint32_t>(i), inner.get());
        }
        array.set(outer.get());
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
    }, portClosed_));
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
    if (ev::isObject(list.get())) {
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
    if (r.thrown) describeThrown(r.value, e.name, e.text);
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
    }, p.portClosed));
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

void WorkletRealm::postMessage(int id, const WorkletMessage& message) {
    if (id == 0) return deliverToWorkletPort(scope_.host(), port_.get(), portClosed_, message);
    const auto it = processors_.find(id);
    if (it == processors_.end()) return;
    deliverToWorkletPort(scope_.host(), it->second->port.get(), it->second->portClosed, message);
}

// A processor that threw makes silence from then on.
void WorkletRealm::fail(Processor& p, Value thrown) {
    p.failed = true;
    p.node->active.store(false, std::memory_order_release);
    WorkletEvent e;
    e.kind = WorkletEvent::Kind::ProcessorError;
    e.id = p.node->id;
    describeThrown(thrown, e.name, e.text);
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
    const ev::CallResult r =
        ev::isFunction(fn)
            ? ev::call(fn, p.object.get(), std::span<const Value>(args, 3))
            : ev::catchThrow([] { return ev::throwTypeError("AudioWorkletProcessor: process is not a function"); });
    if (r.thrown) return fail(p, r.value);
    node.active.store(ev::toBool(r.value), std::memory_order_release);
    for (size_t o = 0; o < p.outputs.size(); ++o)
        for (size_t c = 0; c < p.outputs[o].size(); ++c)
            std::copy_n(p.outputs[o][c].data(), kRenderQuantum, io.outputs[o].channel(static_cast<int>(c)));
}

void WorkletRealm::endQuantum() {
    if (ev::microtasksPending()) ev::drainMicrotasks();
}

}  // namespace broaudio::api
