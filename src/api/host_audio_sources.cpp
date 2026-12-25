// The scheduled sources: OscillatorNode with its PeriodicWave,
// AudioBufferSourceNode and ConstantSourceNode. start() and stop() are settings
// of the graph's node, which the renderer keeps to the frame; a live one is
// held until it has sounded to its end and then fires `ended`
// (host_audio_live.cpp).

#include "host_audio_internal.h"

#include <utility>

namespace broaudio::api {

HostClass g_periodicWaveClass;

namespace {

HostClass g_oscillatorNodeClass;
HostClass g_audioBufferSourceNodeClass;
HostClass g_constantSourceNodeClass;

constexpr float kMostDetune = 153600.0f;  // an oscillator's: where 2^(detune / 1200) leaves a float

double timeArg(std::span<const Value> a, size_t i, const char* what) { return hasArg(a, i) ? timeAt(a, i, what) : 0.0; }

HostAudioNode* scheduledOf(Value v) {
    HostAudioNode* n = hostAudioNodeOf(v);
    if (!n) return nullptr;
    const AudioNodeType k = n->kind();
    const bool source = k == AudioNodeType::Oscillator || k == AudioNodeType::BufferSource || k == AudioNodeType::ConstantSource;
    return source ? n : nullptr;
}

bool started(const HostAudioNode& n) { return n.node->settings().startTime >= 0.0; }

double nowOf(const HostAudioNode& n) { return n.graph() ? n.graph()->now() : 0.0; }

// start(when = 0): a time that is past is now.
NodeSettings& begin(Value self, HostAudioNode& n, double when) {
    if (started(n)) throwInvalidStateError("start: a source cannot be started more than once");
    NodeSettings& s = n.node->edit();
    s.startTime = std::max(when, nowOf(n));
    holdPlayingSource(n.node, self);
    return s;
}

void decorateScheduledSource(ObjectBuilder& b) {
    b.def("start", 1, [](Value self, std::span<const Value> a) -> Value {
        HostAudioNode* n = scheduledOf(self);
        if (n) begin(self, *n, timeArg(a, 0, "start: when"));
        return ev::undefined();
    });
    // stop(when = 0). Again before it has come moves it.
    b.def("stop", 1, [](Value self, std::span<const Value> a) -> Value {
        HostAudioNode* n = scheduledOf(self);
        if (!n) return ev::undefined();
        if (!started(*n)) return throwInvalidStateError("stop: the source has not been started");
        const double when = timeArg(a, 0, "stop: when");
        n->node->edit().stopTime = std::max(when, nowOf(*n));
        return ev::undefined();
    });
}

// ---- OscillatorNode ---------------------------------------------------------------

Value setPeriodicWave(Value self, std::span<const Value> a) {
    HostOscillatorNode* osc = oscOf(self);
    if (!osc) return ev::undefined();
    const HostPeriodicWave* wave = a.empty() ? nullptr : hostPeriodicWaveOf(a[0]);
    if (!wave) return ev::throwTypeError("setPeriodicWave: expected PeriodicWave");
    osc->type = "custom";
    if (osc->graph()) {
        osc->node->edit().tables =
            customWaveTables(wave->real, wave->imag, !wave->disableNormalization, osc->graph()->sampleRate());
    }
    return ev::undefined();
}

void decorateOscillator(ObjectBuilder& b) {
    decorateScheduledSource(b);
    b.def("setPeriodicWave", 1, setPeriodicWave);
    b.accessor("type", [](Value self, std::span<const Value>) {
        const HostOscillatorNode* osc = oscOf(self);
        return osc ? ev::fromUtf8(osc->type) : ev::undefined();
    }, [](Value self, std::span<const Value> a) -> Value {
        HostOscillatorNode* osc = oscOf(self);
        if (!osc || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string t = ev::toUtf8(a[0]);
        if (t == "custom" && osc->type != "custom") {
            return throwInvalidStateError("OscillatorNode.type: 'custom' is set by setPeriodicWave");
        }
        if (t != "sine" && t != "square" && t != "sawtooth" && t != "triangle") return ev::undefined();
        osc->type = t;
        if (osc->graph()) osc->node->edit().tables = builtinWaveTables(t, osc->graph()->sampleRate());
        return ev::undefined();
    });
}

// ---- AudioBufferSourceNode ----------------------------------------------------------

HostAudioNode* bufferSourceOf(Value v) { return nodeOfKind(v, AudioNodeType::BufferSource); }

// The buffer's contents are taken at start(). A source started without one ends as
// soon as the graph comes to it; until then it may still be given.
Value setSourceBuffer(Value self, std::span<const Value> a) {
    HostAudioNode* n = bufferSourceOf(self);
    if (!n) return ev::undefined();
    const bool clear = a.empty() || ev::isNull(a[0]) || ev::isUndefined(a[0]);
    if (!clear && !hostAudioBufferOf(a[0])) {
        return ev::throwTypeError("AudioBufferSourceNode.buffer must be an AudioBuffer or null");
    }
    ev::Persistent source(self);
    if (!clear && n->hadBuffer) {
        return throwInvalidStateError("AudioBufferSourceNode.buffer: a source is given its buffer once");
    }
    n->hadBuffer = n->hadBuffer || !clear;
    ev::setProperty(source.get(), "_buffer", clear ? ev::null() : a[0]);
    // Started already, and by the same turn of the program: its contents now.
    if (!clear && started(*n)) n->node->edit().pcm = bufferPcm(a[0]);
    return ev::undefined();
}

// start(when = 0, offset = 0, duration): `offset` into the buffer, `duration`
// of its content to play, loops included, before the source ends.
Value startBufferSource(Value selfValue, std::span<const Value> a) {
    HostAudioNode* n = bufferSourceOf(selfValue);
    if (!n) return ev::undefined();
    ev::Persistent self(selfValue);
    const double when = timeArg(a, 0, "start: when");
    const double offset = timeArg(a, 1, "start: offset");
    const double duration = hasArg(a, 2) ? timeArg(a, 2, "start: duration") : -1.0;
    NodeSettings& s = begin(self.get(), *n, when);
    s.startOffset = offset;
    s.startDuration = duration;
    s.pcm = bufferPcm(ev::getProperty(self.get(), "_buffer"));
    return ev::undefined();
}

template <double NodeSettings::* Member>
void numberSetting(ObjectBuilder& b, const char* name) {
    b.accessor(name, [](Value self, std::span<const Value>) {
        const HostAudioNode* n = bufferSourceOf(self);
        return n ? ev::fromDouble(n->node->settings().*Member) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = bufferSourceOf(self);
        const double v = numAt(a, 0);
        if (n && std::isfinite(v)) n->node->edit().*Member = v;
        return ev::undefined();
    });
}

void decorateBufferSource(ObjectBuilder& b) {
    decorateScheduledSource(b);
    b.def("start", 3, startBufferSource);
    b.accessor("buffer", [](Value self, std::span<const Value>) {
        const Value v = ev::getProperty(self, "_buffer");
        return ev::isUndefined(v) ? ev::null() : v;
    }, setSourceBuffer);
    b.accessor("loop", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = bufferSourceOf(self);
        return n ? ev::fromBool(n->node->settings().loop) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        if (const HostAudioNode* n = bufferSourceOf(self)) n->node->edit().loop = boolAt(a, 0);
        return ev::undefined();
    });
    numberSetting<&NodeSettings::loopStart>(b, "loopStart");
    numberSetting<&NodeSettings::loopEnd>(b, "loopEnd");
}

// ---- PeriodicWave ---------------------------------------------------------------------

// One of a wave's halves.
std::vector<float> readHalf(Value v, const char* what) {
    const std::vector<double> d = finiteNumbers(v, what);
    return std::vector<float>(d.begin(), d.end());
}

}  // namespace

Value makeOscillatorNodeValue(Value context, Value options) {
    ev::Persistent opts(options);
    const double rate = contextGraph(context)->sampleRate();
    const float nyquist = static_cast<float>(rate / 2.0);
    const ParamSpec params[] = {{"frequency", 440.0f, -nyquist, nyquist}, {"detune", 0.0f, -kMostDetune, kMostDetune}};
    ev::Persistent node(makeAudioNode(context, g_oscillatorNodeClass, std::make_unique<HostOscillatorNode>(),
                                      std::make_shared<RenderNode>(AudioNodeType::Oscillator, 0, 1), params));
    oscOf(node.get())->node->edit().tables = builtinWaveTables("sine", rate);
    ev::setProperty(node.get(), "onended", ev::null());
    if (ev::isObject(opts.get())) {
        ev::Persistent wave(ev::getProperty(opts.get(), "periodicWave"));
        ev::Persistent type(ev::getProperty(opts.get(), "type"));
        if (!ev::isUndefined(wave.get())) {
            const Value arg = wave.get();
            setPeriodicWave(node.get(), std::span<const Value>(&arg, 1));
        } else if (ev::isString(type.get())) {
            if (const ev::CallResult r = ev::assignProperty(node.get(), "type", type.get()); r.thrown) ev::throwValue(r.value);
        }
    }
    return node.get();
}

Value makeAudioBufferSourceNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"playbackRate", 1.0f, -kMostFloat, kMostFloat, true},
                                            {"detune", 0.0f, -kMostFloat, kMostFloat, true}};
    ev::Persistent node(makeAudioNode(context, g_audioBufferSourceNodeClass, std::make_unique<HostAudioNode>(),
                                      std::make_shared<RenderNode>(AudioNodeType::BufferSource, 0, 1), kParams));
    ev::setProperty(node.get(), "onended", ev::null());
    return node.get();
}

Value makeConstantSourceNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"offset", 1.0f}};
    ev::Persistent node(makeAudioNode(context, g_constantSourceNodeClass, std::make_unique<HostAudioNode>(),
                                      std::make_shared<RenderNode>(AudioNodeType::ConstantSource, 0, 1), kParams));
    ev::setProperty(node.get(), "onended", ev::null());
    return node.get();
}

void hostPeriodicWaveDtor(void* p) { delete static_cast<HostPeriodicWave*>(p); }

HostPeriodicWave* hostPeriodicWaveOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* p = static_cast<HostPeriodicWave*>(g_periodicWaveClass.unwrap(v));
    return p && p->tag == kHostPeriodicWaveTag ? p : nullptr;
}

Value makePeriodicWaveValue(std::vector<float> real, std::vector<float> imag, bool disableNorm) {
    auto* wave = new HostPeriodicWave();
    wave->real = std::move(real);
    wave->imag = std::move(imag);
    wave->disableNormalization = disableNorm;
    return g_periodicWaveClass.make(wave, hostPeriodicWaveDtor);
}

// Of two halves equally long, either of which may be missing: then it is zeros.
Value periodicWaveOf(Value realValue, Value imagValue, bool disableNorm) {
    ev::Persistent imagV(imagValue);
    const bool hasReal = !ev::isUndefined(realValue), hasImag = !ev::isUndefined(imagValue);
    std::vector<float> real, imag;
    if (hasReal) real = readHalf(realValue, "PeriodicWave: real");
    if (hasImag) imag = readHalf(imagV.get(), "PeriodicWave: imag");
    if (!hasReal && !hasImag) real = {0.0f, 0.0f}, imag = {0.0f, 1.0f};
    else if (!hasReal) real.assign(imag.size(), 0.0f);
    else if (!hasImag) imag.assign(real.size(), 0.0f);
    if (real.size() != imag.size()) return throwDomException("IndexSizeError", "PeriodicWave: real and imag differ in length");
    if (real.size() < 2) return throwDomException("IndexSizeError", "PeriodicWave: needs 2 coefficients or more");
    return makePeriodicWaveValue(std::move(real), std::move(imag), disableNorm);
}

static void installPeriodicWaveClass() {
    g_periodicWaveClass.install("PeriodicWave", 1, [](Value, std::span<const Value> a) -> Value {
        // new PeriodicWave(context, { real, imag, disableNormalization }).
        requireGraph(a.empty() ? ev::undefined() : a[0], "PeriodicWave");
        ev::Persistent options(a.size() > 1 ? a[1] : ev::undefined());
        if (!ev::isObject(options.get())) return makePeriodicWaveValue({0.0f, 0.0f}, {0.0f, 1.0f}, false);
        ev::Persistent re(ev::getProperty(options.get(), "real")), im(ev::getProperty(options.get(), "imag"));
        const bool disable = ev::toBool(ev::getProperty(options.get(), "disableNormalization"));
        return periodicWaveOf(re.get(), im.get(), disable);
    }, nullptr);
}

void installAudioSourceGlobals() {
    installPeriodicWaveClass();
    installNodeClass(g_oscillatorNodeClass, "OscillatorNode", makeOscillatorNodeValue, decorateOscillator,
                     {"frequency", "detune"}, {"frequency", "detune"});
    installNodeClass(g_audioBufferSourceNodeClass, "AudioBufferSourceNode", makeAudioBufferSourceNodeValue,
                     decorateBufferSource, {"buffer", "detune", "loop", "loopEnd", "loopStart", "playbackRate"},
                     {"playbackRate", "detune"});
    installNodeClass(g_constantSourceNodeClass, "ConstantSourceNode", makeConstantSourceNodeValue,
                     decorateScheduledSource, {"offset"}, {"offset"});
}

}  // namespace broaudio::api
