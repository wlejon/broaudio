// DelayNode, DynamicsCompressorNode, WaveShaperNode, ConvolverNode,
// ChannelSplitterNode and ChannelMergerNode.

#include "host_audio_internal.h"

#include <utility>

namespace broaudio::api {

namespace {

HostClass g_delayNodeClass;
HostClass g_dynamicsCompressorNodeClass;
HostClass g_waveShaperNodeClass;
HostClass g_convolverNodeClass;
HostClass g_channelSplitterNodeClass;
HostClass g_channelMergerNodeClass;

// ---- WaveShaperNode -------------------------------------------------------------

void decorateWaveShaper(ObjectBuilder& b) {
    b.accessor("curve", [](Value self, std::span<const Value>) -> Value {
        const HostWaveShaperNode* n = waveShaperOf(self);
        if (!n || !n->node->settings().curve) return ev::null();
        return makeFloat32Array(*n->node->settings().curve);
    }, [](Value self, std::span<const Value> a) -> Value {
        const HostWaveShaperNode* n = waveShaperOf(self);
        if (!n || a.empty()) return ev::undefined();
        if (ev::isNull(a[0]) || ev::isUndefined(a[0])) {
            n->node->edit().curve = nullptr;
            return ev::undefined();
        }
        std::vector<float> curve;
        if (!readFloatArrayArg(a[0], FloatArrayArg::Float32OrPlain, "WaveShaperNode.curve", curve)) {
            return ev::undefined();
        }
        if (curve.size() < 2) return throwInvalidStateError("WaveShaperNode.curve: needs 2 values or more");
        n->node->edit().curve = std::make_shared<const std::vector<float>>(std::move(curve));
        return ev::undefined();
    });
    b.accessor("oversample", [](Value self, std::span<const Value>) {
        const HostWaveShaperNode* n = waveShaperOf(self);
        return n ? ev::fromUtf8(n->oversample) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        HostWaveShaperNode* n = waveShaperOf(self);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string o = ev::toUtf8(a[0]);
        if (o == "none" || o == "2x" || o == "4x") n->oversample = o;
        return ev::undefined();
    });
}

// ---- ConvolverNode --------------------------------------------------------------

void decorateConvolver(ObjectBuilder& b) {
    b.accessor("buffer", [](Value self, std::span<const Value>) {
        const Value v = ev::getProperty(self, "_buffer");
        return ev::isUndefined(v) ? ev::null() : v;
    }, [](Value self, std::span<const Value> a) -> Value {
        const HostConvolverNode* n = convolverOf(self);
        if (!n) return ev::undefined();
        if (a.empty() || ev::isNull(a[0]) || ev::isUndefined(a[0])) {
            n->node->edit().convolver = nullptr;
            ev::setProperty(self, "_buffer", ev::null());
            return ev::undefined();
        }
        const std::shared_ptr<const PcmData> pcm = bufferPcm(a[0]);
        if (!pcm) return ev::throwTypeError("ConvolverNode.buffer must be an AudioBuffer or null");
        if (const size_t c = pcm->channels.size(); c != 1 && c != 2 && c != 4) {
            return throwNotSupportedError("ConvolverNode.buffer: must have 1, 2 or 4 channels");
        }
        if (n->graph() && pcm->rate != n->graph()->sampleRate()) {
            return throwNotSupportedError("ConvolverNode.buffer: its sample rate is not the context's");
        }
        n->node->edit().convolver = makeNodeConvolver(*pcm, n->normalize);
        ev::setProperty(self, "_buffer", a[0]);
        return ev::undefined();
    });
    // Of the buffers set from now on.
    b.accessor("normalize", [](Value self, std::span<const Value>) {
        const HostConvolverNode* n = convolverOf(self);
        return n ? ev::fromBool(n->normalize) : ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        if (HostConvolverNode* n = convolverOf(self)) n->normalize = boolAt(a, 0);
        return ev::undefined();
    });
}

int portCount(double n, const char* what) {
    if (!(n >= 1.0 && n <= kMaxChannels)) {
        throwDomException("IndexSizeError", std::string(what) + ": must be in 1..32");
    }
    return static_cast<int>(n);
}

}  // namespace

Value makeDelayNodeValue(Value context, double maxDelayTime) {
    if (!(maxDelayTime > 0.0 && maxDelayTime < 180.0)) {
        return throwNotSupportedError("DelayNode: maxDelayTime must be over 0 and under 180 seconds");
    }
    const ParamSpec params[] = {{"delayTime", 0.0f, 0.0f, static_cast<float>(maxDelayTime)}};
    auto host = std::make_unique<HostAudioNode>();
    HostAudioNode* n = host.get();
    ev::Persistent node(makeAudioNode(context, g_delayNodeClass, std::move(host),
                                      std::make_shared<RenderNode>(AudioNodeType::Delay, 1, 1), params));
    n->node->edit().maxDelayTime = maxDelayTime;
    return node.get();
}

Value makeDynamicsCompressorNodeValue(Value context, Value) {
    static constexpr ParamSpec kParams[] = {{"threshold", -24.0f, -100.0f, 0.0f, true},
                                            {"knee", 30.0f, 0.0f, 40.0f, true},
                                            {"ratio", 12.0f, 1.0f, 20.0f, true},
                                            {"attack", 0.003f, 0.0f, 1.0f, true},
                                            {"release", 0.25f, 0.0f, 1.0f, true}};
    return makeAudioNode(context, g_dynamicsCompressorNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::DynamicsCompressor, 1, 1), kParams);
}

Value makeWaveShaperNodeValue(Value context, Value) {
    return makeAudioNode(context, g_waveShaperNodeClass, std::make_unique<HostWaveShaperNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::WaveShaper, 1, 1));
}

Value makeConvolverNodeValue(Value context, Value options) {
    ev::Persistent opts(options);
    ev::Persistent node(makeAudioNode(context, g_convolverNodeClass, std::make_unique<HostConvolverNode>(),
                                      std::make_shared<RenderNode>(AudioNodeType::Convolver, 1, 1)));
    // Before `buffer`, which it is about.
    if (ev::isObject(opts.get())) {
        convolverOf(node.get())->normalize = !ev::toBool(ev::getProperty(opts.get(), "disableNormalization"));
    }
    return node.get();
}

Value makeChannelSplitterNodeValue(Value context, double numberOfOutputs) {
    const int n = portCount(numberOfOutputs, "ChannelSplitterNode: numberOfOutputs");
    return makeAudioNode(context, g_channelSplitterNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::ChannelSplitter, 1, n));
}

Value makeChannelMergerNodeValue(Value context, double numberOfInputs) {
    const int n = portCount(numberOfInputs, "ChannelMergerNode: numberOfInputs");
    return makeAudioNode(context, g_channelMergerNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::ChannelMerger, n, 1));
}

void installAudioEffectGlobals() {
    // An option read before the node is made may move the context: rooted.
    installNodeClass(g_delayNodeClass, "DelayNode", [](Value context, Value options) {
        ev::Persistent ctx(context);
        const double longest = numberOption(options, "maxDelayTime", 1.0);
        return makeDelayNodeValue(ctx.get(), longest);
    }, nullptr, {"delayTime"}, {"delayTime"});
    installNodeClass(g_dynamicsCompressorNodeClass, "DynamicsCompressorNode", makeDynamicsCompressorNodeValue,
                     [](ObjectBuilder& b) {
        b.accessor("reduction", [](Value self, std::span<const Value>) {
            const HostAudioNode* n = nodeOfKind(self, AudioNodeType::DynamicsCompressor);
            return n ? ev::fromDouble(n->node->render->reduction.load(std::memory_order_relaxed)) : ev::undefined();
        }, nullptr);
    }, {"attack", "knee", "ratio", "release", "threshold"},
                     {"threshold", "knee", "ratio", "attack", "release"});
    installNodeClass(g_waveShaperNodeClass, "WaveShaperNode", makeWaveShaperNodeValue, decorateWaveShaper,
                     {"curve", "oversample"});
    installNodeClass(g_convolverNodeClass, "ConvolverNode", makeConvolverNodeValue, decorateConvolver, {"buffer"});
    installNodeClass(g_channelSplitterNodeClass, "ChannelSplitterNode", [](Value context, Value options) {
        ev::Persistent ctx(context);
        const double n = integerOption(options, "numberOfOutputs", 6.0);
        return makeChannelSplitterNodeValue(ctx.get(), n);
    }, nullptr, {});
    installNodeClass(g_channelMergerNodeClass, "ChannelMergerNode", [](Value context, Value options) {
        ev::Persistent ctx(context);
        const double n = integerOption(options, "numberOfInputs", 6.0);
        return makeChannelMergerNodeValue(ctx.get(), n);
    }, nullptr, {});
}

}  // namespace broaudio::api
