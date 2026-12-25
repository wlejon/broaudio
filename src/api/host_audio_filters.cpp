// BiquadFilterNode and IIRFilterNode.

#include "host_audio_internal.h"

#include <complex>
#include <limits>
#include <utility>

namespace broaudio::api {

namespace {

HostClass g_biquadFilterNodeClass;
HostClass g_iirFilterNodeClass;

constexpr std::pair<const char*, BiquadType> kBiquadTypes[] = {
    {"lowpass", BiquadType::Lowpass},     {"highpass", BiquadType::Highpass}, {"bandpass", BiquadType::Bandpass},
    {"lowshelf", BiquadType::Lowshelf},   {"highshelf", BiquadType::Highshelf}, {"peaking", BiquadType::Peaking},
    {"notch", BiquadType::Notch},         {"allpass", BiquadType::Allpass},
};

// getFrequencyResponse(frequencyHz, magResponse, phaseResponse) of the filter
// with these coefficients: NaN for a frequency outside 0..Nyquist.
Value frequencyResponse(std::span<const Value> a, std::span<const double> forward, std::span<const double> back,
                        double sampleRate) {
    if (a.size() < 3) return ev::throwTypeError("getFrequencyResponse: 3 arguments required");
    std::vector<float> freqs;
    if (!readFloatArrayArg(a[0], FloatArrayArg::Float32OrPlain, "getFrequencyResponse: frequencyHz", freqs) ||
        !outArrayArg(a[1], ev::elements::Float32, "getFrequencyResponse: magResponse", "a Float32Array") ||
        !outArrayArg(a[2], ev::elements::Float32, "getFrequencyResponse: phaseResponse", "a Float32Array")) {
        return ev::undefined();
    }
    const ev::TypedArrayInfo magnitude = ev::typedArrayInfo(a[1]), phase = ev::typedArrayInfo(a[2]);
    if (magnitude.elementCount < freqs.size() || phase.elementCount < freqs.size()) {
        return throwDomException("InvalidAccessError", "getFrequencyResponse: the arrays differ in length");
    }
    auto* m = reinterpret_cast<float*>(magnitude.data);
    auto* p = reinterpret_cast<float*>(phase.data);
    for (size_t i = 0; i < freqs.size(); ++i) {
        const double w = 2.0 * M_PI * freqs[i] / sampleRate;
        std::complex<double> num, den;
        for (size_t k = 0; k < forward.size(); ++k) num += forward[k] * std::polar(1.0, -w * static_cast<double>(k));
        for (size_t k = 0; k < back.size(); ++k) den += back[k] * std::polar(1.0, -w * static_cast<double>(k));
        const std::complex<double> h = num / den;
        const bool valid = freqs[i] >= 0.0f && freqs[i] <= sampleRate / 2.0;
        m[i] = valid ? static_cast<float>(std::abs(h)) : std::numeric_limits<float>::quiet_NaN();
        p[i] = valid ? static_cast<float>(std::arg(h)) : std::numeric_limits<float>::quiet_NaN();
    }
    return ev::undefined();
}

void decorateBiquad(ObjectBuilder& b) {
    b.accessor("type", [](Value self, std::span<const Value>) {
        const HostAudioNode* n = nodeOfKind(self, AudioNodeType::BiquadFilter);
        if (n)
            for (const auto& [name, type] : kBiquadTypes)
                if (type == n->node->settings().biquad) return ev::fromUtf8(name);
        return ev::undefined();
    }, [](Value self, std::span<const Value> a) {
        const HostAudioNode* n = nodeOfKind(self, AudioNodeType::BiquadFilter);
        if (!n || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string t = ev::toUtf8(a[0]);
        for (const auto& [name, type] : kBiquadTypes)
            if (t == name) n->node->edit().biquad = type;
        return ev::undefined();
    });
    // Of the params as they are now, automation included.
    b.def("getFrequencyResponse", 3, [](Value self, std::span<const Value> a) -> Value {
        const HostAudioNode* n = nodeOfKind(self, AudioNodeType::BiquadFilter);
        if (!n || !n->graph()) return ev::undefined();
        const double t = n->graph()->now(), rate = n->graph()->sampleRate();
        const double f = n->param(0)->evaluate(t) * std::pow(2.0, n->param(1)->evaluate(t) / 1200.0);
        const BiquadCoefs c =
            biquadCoefs(n->node->settings().biquad, f, n->param(2)->evaluate(t), n->param(3)->evaluate(t), rate);
        const double forward[3] = {c.b0, c.b1, c.b2}, back[3] = {1.0, c.a1, c.a2};
        return frequencyResponse(a, forward, back, rate);
    });
}

void decorateIIR(ObjectBuilder& b) {
    b.def("getFrequencyResponse", 3, [](Value self, std::span<const Value> a) -> Value {
        const HostAudioNode* n = nodeOfKind(self, AudioNodeType::IIRFilter);
        if (!n || !n->graph()) return ev::undefined();
        const NodeSettings& s = n->node->settings();
        return frequencyResponse(a, *s.feedforward, *s.feedback, n->graph()->sampleRate());
    });
}

std::shared_ptr<const std::vector<double>> readCoefficients(Value v, const char* what) {
    if (ev::isUndefined(v)) ev::throwTypeError(std::string(what) + " is required");
    std::vector<float> f;
    if (!readFloatArrayArg(v, FloatArrayArg::Float32OrPlain, what, f)) return nullptr;
    if (f.empty() || f.size() > 20) throwNotSupportedError(std::string(what) + ": 1 to 20 coefficients");
    return std::make_shared<const std::vector<double>>(f.begin(), f.end());
}

}  // namespace

Value makeBiquadFilterNodeValue(Value context, Value) {
    const float nyquist = static_cast<float>(contextGraph(context)->sampleRate() / 2.0);
    const ParamSpec params[] = {{"frequency", 350.0f, 0.0f, nyquist},
                                {"detune", 0.0f, -153600.0f, 153600.0f},
                                {"Q", 1.0f},
                                {"gain", 0.0f, -kMostFloat, 1541.0f}};
    return makeAudioNode(context, g_biquadFilterNodeClass, std::make_unique<HostAudioNode>(),
                         std::make_shared<RenderNode>(AudioNodeType::BiquadFilter, 1, 1), params);
}

Value makeIIRFilterNodeValue(Value contextValue, Value feedforward, Value feedback) {
    ev::Persistent context(contextValue), back(feedback);
    const auto forward = readCoefficients(feedforward, "IIRFilterNode: feedforward");
    const auto recursive = readCoefficients(back.get(), "IIRFilterNode: feedback");
    if (!forward || !recursive) return ev::undefined();
    if ((*recursive)[0] == 0.0) return throwInvalidStateError("IIRFilterNode: feedback[0] is 0");
    if (std::all_of(forward->begin(), forward->end(), [](double v) { return v == 0.0; })) {
        return throwInvalidStateError("IIRFilterNode: feedforward is all zeros");
    }
    auto host = std::make_unique<HostAudioNode>();
    HostAudioNode* n = host.get();
    ev::Persistent node(makeAudioNode(context.get(), g_iirFilterNodeClass, std::move(host),
                                      std::make_shared<RenderNode>(AudioNodeType::IIRFilter, 1, 1)));
    NodeSettings& s = n->node->edit();
    s.feedforward = forward;
    s.feedback = recursive;
    return node.get();
}

void installAudioFilterGlobals() {
    installNodeClass(g_biquadFilterNodeClass, "BiquadFilterNode", makeBiquadFilterNodeValue, decorateBiquad,
                     {"type", "Q", "detune", "frequency", "gain"});
    installNodeClass(g_iirFilterNodeClass, "IIRFilterNode", [](Value context, Value options) -> Value {
        if (!ev::isObject(options)) return ev::throwTypeError("IIRFilterNode: options are required");
        ev::Persistent ctx(context), opts(options);
        ev::Persistent forward(ev::getProperty(opts.get(), "feedforward"));
        ev::Persistent back(ev::getProperty(opts.get(), "feedback"));
        return makeIIRFilterNodeValue(ctx.get(), forward.get(), back.get());
    }, decorateIIR, {});
}

}  // namespace broaudio::api
