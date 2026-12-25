// PannerNode, StereoPannerNode, AudioDestinationNode and the AudioListener.

#include "host_audio_internal.h"

#include <utility>

namespace broaudio::api {

HostClass g_audioDestinationNodeClass;

namespace {

HostClass g_pannerNodeClass;
HostClass g_stereoPannerNodeClass;
HostClass g_audioListenerClass;

constexpr const char* kListenerParams[9] = {"positionX", "positionY", "positionZ", "forwardX", "forwardY",
                                            "forwardZ",  "upX",       "upY",       "upZ"};

struct HostAudioListener {
    AudioGraph::ListenerParams params;
};

// setPosition / setOrientation: `count` numbers into the params from `first` on.
Value setListener(Value self, std::span<const Value> a, size_t first, size_t count) {
    const auto* l = ev::isObject(self) ? static_cast<const HostAudioListener*>(g_audioListenerClass.unwrap(self)) : nullptr;
    if (!l) return ev::throwTypeError("AudioListener: not an AudioListener");
    if (a.size() < count) return ev::throwTypeError("AudioListener: " + std::to_string(count) + " arguments required");
    float v[6];
    for (size_t i = 0; i < count; ++i) v[i] = floatAt(a, i, "AudioListener: the value");
    for (size_t i = 0; i < count; ++i) setAudioParamValue(l->params[first + i], v[i]);
    return ev::undefined();
}

constexpr std::pair<const char*, PannerDistance> kDistanceModels[] = {
    {"linear", PannerDistance::Linear},
    {"inverse", PannerDistance::Inverse},
    {"exponential", PannerDistance::Exponential},
};

HostAudioNode* pannerOf(Value v) { return nodeOfKind(v, AudioNodeType::Panner); }

// A number of a panner's; `check` throws for a value it may not have.
template <double NodeSettings::* Member>
void pannerNumber(ObjectBuilder& b, const char* name, void (*check)(double)) {
    b.accessor(name, [](Value self, std::span<const Value>) {
        const HostAudioNode* n = pannerOf(self);
        return n ? ev::fromDouble(n->node->settings().*Member) : ev::undefined();
    }, [check](Value self, std::span<const Value> a) -> Value {
        const HostAudioNode* n = pannerOf(self);
        const double v = numAt(a, 0);
        if (!n) return ev::undefined();
        if (!std::isfinite(v)) return ev::throwTypeError("PannerNode: the value must be a finite number");
        if (check) check(v);
        n->node->edit().*Member = v;
        return ev::undefined();
    });
}

// setPosition / setOrientation: `count` numbers into the params from `first` on.
Value setPannerParams(Value self, std::span<const Value> a, size_t first) {
    const HostAudioNode* n = pannerOf(self);
    if (!n) return ev::undefined();
    if (a.size() < 3) return ev::throwTypeError("PannerNode: 3 arguments required");
    float v[3];
    for (size_t i = 0; i < 3; ++i) v[i] = floatAt(a, i, "PannerNode: the value");
    for (size_t i = 0; i < 3; ++i) setAudioParamValue(n->param(first + i), v[i]);
    return ev::undefined();
}

void decoratePanner(ObjectBuilder& b) {
    b.accessor("panningModel", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = pannerOf(self);
        return n ? ev::fromUtf8(n->node->settings().hrtf ? "HRTF" : "equalpower") : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = pannerOf(self);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string m = ev::toUtf8(a[0]);
        if (m == "equalpower" || m == "HRTF") n->node->edit().hrtf = m == "HRTF";
        return ev::undefined();
    });
    b.accessor("distanceModel", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = pannerOf(self);
        if (n)
            for (const auto& [name, model] : kDistanceModels)
                if (model == n->node->settings().distance) return ev::fromUtf8(name);
        return ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = pannerOf(self);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string m = ev::toUtf8(a[0]);
        for (const auto& [name, model] : kDistanceModels)
            if (m == name) n->node->edit().distance = model;
        return ev::undefined();
    });
    pannerNumber<&NodeSettings::refDistance>(b, "refDistance", [](double v) {
        if (v < 0.0) ev::throwRangeError("PannerNode.refDistance: must not be negative");
    });
    pannerNumber<&NodeSettings::maxDistance>(b, "maxDistance", [](double v) {
        if (v <= 0.0) ev::throwRangeError("PannerNode.maxDistance: must be over 0");
    });
    pannerNumber<&NodeSettings::rolloffFactor>(b, "rolloffFactor", [](double v) {
        if (v < 0.0) ev::throwRangeError("PannerNode.rolloffFactor: must not be negative");
    });
    pannerNumber<&NodeSettings::coneInnerAngle>(b, "coneInnerAngle", nullptr);
    pannerNumber<&NodeSettings::coneOuterAngle>(b, "coneOuterAngle", nullptr);
    pannerNumber<&NodeSettings::coneOuterGain>(b, "coneOuterGain", [](double v) {
        if (v < 0.0 || v > 1.0) throwInvalidStateError("PannerNode.coneOuterGain: must be in 0..1");
    });
    b.def("setPosition", 3, [](Value self, std::span<const Value> a) { return setPannerParams(self, a, 0); });
    b.def("setOrientation", 3, [](Value self, std::span<const Value> a) { return setPannerParams(self, a, 3); });
}

}  // namespace

Value makePannerNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"positionX", 0.0f},    {"positionY", 0.0f},    {"positionZ", 0.0f},
                                            {"orientationX", 1.0f}, {"orientationY", 0.0f}, {"orientationZ", 0.0f}};
    return makeAudioNode(context, g_pannerNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::Panner, 1, 1), kParams);
}

Value makeStereoPannerNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"pan", 0.0f, -1.0f, 1.0f}};
    return makeAudioNode(context, g_stereoPannerNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::StereoPanner, 1, 1), kParams);
}

Value makeDestinationNodeValue(Value contextValue) {
    ev::Persistent context(contextValue);
    auto* n = new HostAudioNode();
    n->node = contextGraph(context.get())->destination();
    ObjectBuilder b(g_audioDestinationNodeClass.make(n, hostAudioNodeDtor));
    b.set("context", context.get());
    return b.get();
}

Value makeListenerValue(AudioGraph& graph) {
    auto* l = new HostAudioListener{graph.listener()};
    const AudioGraph::ListenerParams params = l->params;
    ObjectBuilder b(g_audioListenerClass.make(l, [](void* p) { delete static_cast<HostAudioListener*>(p); }));
    for (size_t i = 0; i < params.size(); ++i) b.set("_" + std::string(kListenerParams[i]), makeAudioParamValue(params[i]));
    return b.get();
}

void installAudioSpatialGlobals() {
    installNodeClass(g_pannerNodeClass, "PannerNode", makePannerNodeValue, decoratePanner,
                     {"panningModel", "distanceModel", "positionX", "positionY", "positionZ", "orientationX",
                      "orientationY", "orientationZ", "refDistance", "maxDistance", "rolloffFactor", "coneInnerAngle",
                      "coneOuterAngle", "coneOuterGain"},
                     {"positionX", "positionY", "positionZ", "orientationX", "orientationY", "orientationZ"});
    installNodeClass(g_stereoPannerNodeClass, "StereoPannerNode", makeStereoPannerNodeValue, nullptr, {"pan"}, {"pan"});
    // Neither is constructible: a context has the one.
    g_audioListenerClass.install("AudioListener", 0, nullptr, [](ObjectBuilder& b) {
        for (const char* param : kListenerParams)
            b.accessor(param, [key = "_" + std::string(param)](Value self, std::span<const Value>) {
                return ev::isObject(self) ? ev::getProperty(self, key) : ev::undefined();
            }, nullptr);
        b.def("setPosition", 3, [](Value self, std::span<const Value> a) { return setListener(self, a, 0, 3); });
        b.def("setOrientation", 6, [](Value self, std::span<const Value> a) { return setListener(self, a, 3, 6); });
    });
    g_audioDestinationNodeClass.install("AudioDestinationNode", 0, nullptr, [](ObjectBuilder& b) {
        b.accessor("maxChannelCount", [](Value self, std::span<const Value>) {
            const HostAudioNode* n = nodeOfKind(self, AudioNodeType::Destination);
            if (!n) return ev::undefined();
            return ev::fromDouble(n->graph() && !n->graph()->live() ? n->node->settings().channelCount : 2.0);
        }, nullptr);
    });
    g_audioDestinationNodeClass.inherit(g_audioNodeClass);
}

}  // namespace broaudio::api
