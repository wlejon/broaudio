// AnalyserNode: the graph's thread keeps the latest samples of what it hears,
// and the spectrum is made here when a script asks.

#include "host_audio_internal.h"

#include <numbers>

namespace broaudio::api {

namespace {

HostClass g_analyserNodeClass;

constexpr int kMostFft = 32768;

// The latest `n` samples of what the analyser reads (its `source`: 0 what is
// connected, 1 the microphone, 2 both).
void readAnalyserSource(const HostAnalyserNode* analyser, float* dst, int n) {
    const AudioGraph* graph = analyser->graph();
    auto* e = existingAudioEngine();
    if (graph && (!graph->live() || graph->hears(*analyser->node))) {
        if (analyser->source != 1) analyser->node->render->analysis->readLatest(dst, n);
    } else if (e && analyser->source != 1) {
        // Nothing is connected: the engine's whole output.
        e->outputBuffer().readLatest(dst, n);
    }
    if (!e || analyser->source == 0 || (analyser->source == 2 && e->isMicMuted())) return;
    std::vector<float> mic(static_cast<size_t>(n), 0.0f);
    e->micBuffer().readLatest(mic.data(), n);
    for (int i = 0; i < n; ++i) dst[i] += mic[static_cast<size_t>(i)];
}

// Web Audio's smoothed spectrum of the latest fftSize samples: fftSize / 2
// magnitudes, made once for each time the clock shows.
const std::vector<float>& spectrumOf(HostAnalyserNode& analyser) {
    const int n = analyser.fftSize;
    const size_t half = static_cast<size_t>(n) / 2;
    std::vector<float>& mags = analyser.smoothedMagnitudes;
    const double now = analyser.graph() ? analyser.graph()->now() : 0.0;
    if (mags.size() != half) mags.assign(half, 0.0f);
    // (The microphone's sound comes in without the clock.)
    else if (analyser.source == 0 && now == analyser.analysedAt) return mags;
    analyser.analysedAt = now;

    std::vector<float> real(static_cast<size_t>(n), 0.0f), imag(static_cast<size_t>(n), 0.0f);
    readAnalyserSource(&analyser, real.data(), n);
    for (int i = 0; i < n; ++i) {
        const double at = 2.0 * std::numbers::pi * i / n;
        real[static_cast<size_t>(i)] *= static_cast<float>(0.42 - 0.5 * std::cos(at) + 0.08 * std::cos(2.0 * at));
    }
    broaudio::fft(real.data(), imag.data(), n);
    const float keep = static_cast<float>(analyser.smoothingTimeConstant);
    for (size_t k = 0; k < half; ++k)
        mags[k] = keep * mags[k] + (1.0f - keep) * std::hypot(real[k], imag[k]) / static_cast<float>(n);
    return mags;
}

float toDecibels(float magnitude) { return 20.0f * std::log10(magnitude); }

void decorateAnalyserNodeProto(ObjectBuilder& b) {
    b.accessor("source",
               [](Value self_, std::span<const Value>) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   return ev::fromDouble(analyser->source);
               },
               [](Value self_, std::span<const Value> a) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   int v = i32At(a, 0);
                   analyser->source = (v == 2) ? 2 : (v == 1) ? 1 : 0;
                   return ev::undefined();
               });

    b.accessor("fftSize",
               [](Value self_, std::span<const Value>) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   return ev::fromDouble(analyser->fftSize);
               },
               [](Value self_, std::span<const Value> a) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   int sz = i32At(a, 0);
                   if (sz >= 32 && sz <= 32768 && (sz & (sz - 1)) == 0) {
                       analyser->fftSize = sz;
                   } else {
                       throwDomException("IndexSizeError", "AnalyserNode.fftSize must be a power of 2 between 32 and 32768");
                   }
                   return ev::undefined();
               });

    b.accessor("frequencyBinCount", [](Value self_, std::span<const Value>) {
        HostAnalyserNode* analyser = analyserOf(self_);
        return ev::fromDouble(analyser ? analyser->fftSize / 2 : 1024);
    }, nullptr);

    b.accessor("minDecibels",
               [](Value self_, std::span<const Value>) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   return ev::fromDouble(analyser->minDecibels);
               },
               [](Value self_, std::span<const Value> a) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   const double v = finiteAt(a, 0, "AnalyserNode: the value");
                   if (!(v < analyser->maxDecibels)) throwDomException("IndexSizeError", "AnalyserNode.minDecibels must be under maxDecibels");
                   analyser->minDecibels = v;
                   return ev::undefined();
               });

    b.accessor("maxDecibels",
               [](Value self_, std::span<const Value>) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   return ev::fromDouble(analyser->maxDecibels);
               },
               [](Value self_, std::span<const Value> a) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   const double v = finiteAt(a, 0, "AnalyserNode: the value");
                   if (!(v > analyser->minDecibels)) throwDomException("IndexSizeError", "AnalyserNode.maxDecibels must be over minDecibels");
                   analyser->maxDecibels = v;
                   return ev::undefined();
               });

    b.accessor("smoothingTimeConstant",
               [](Value self_, std::span<const Value>) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   return ev::fromDouble(analyser->smoothingTimeConstant);
               },
               [](Value self_, std::span<const Value> a) {
                   HostAnalyserNode* analyser = analyserOf(self_);
                   if (!analyser) return ev::undefined();
                   const double v = finiteAt(a, 0, "AnalyserNode.smoothingTimeConstant");
                   if (!(v >= 0.0 && v <= 1.0)) throwDomException("IndexSizeError", "AnalyserNode.smoothingTimeConstant must be in 0..1");
                   analyser->smoothingTimeConstant = v;
                   return ev::undefined();
               });

    b.def("getFloatFrequencyData", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostAnalyserNode* analyser = analyserOf(self_);
        if (!analyser) return ev::undefined();
        ev::TypedArrayInfo info = outArrayArg(a.empty() ? ev::undefined() : a[0], ev::elements::Float32,
                                              "AnalyserNode.getFloatFrequencyData: array", "a Float32Array");
        if (!info) return ev::undefined();
        const std::vector<float>& mags = spectrumOf(*analyser);
        const size_t count = std::min(static_cast<size_t>(info.elementCount), mags.size());
        auto* out = reinterpret_cast<float*>(info.data);
        for (size_t k = 0; k < count; ++k) out[k] = toDecibels(mags[k]);
        return ev::undefined();
    });

    b.def("getByteFrequencyData", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostAnalyserNode* analyser = analyserOf(self_);
        if (!analyser) return ev::undefined();
        ev::TypedArrayInfo info = outArrayArg(a.empty() ? ev::undefined() : a[0], ev::elements::Uint8,
                                              "AnalyserNode.getByteFrequencyData: array", "a Uint8Array");
        if (!info) return ev::undefined();
        const std::vector<float>& mags = spectrumOf(*analyser);
        const size_t count = std::min(static_cast<size_t>(info.elementCount), mags.size());
        const float least = static_cast<float>(analyser->minDecibels);
        const float range = static_cast<float>(analyser->maxDecibels - analyser->minDecibels);
        auto* out = reinterpret_cast<uint8_t*>(info.data);
        for (size_t k = 0; k < count; ++k)
            out[k] = static_cast<uint8_t>(std::clamp(255.0f / range * (toDecibels(mags[k]) - least), 0.0f, 255.0f));
        return ev::undefined();
    });

    b.def("getFloatTimeDomainData", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostAnalyserNode* analyser = analyserOf(self_);
        if (!analyser) return ev::undefined();
        ev::TypedArrayInfo info = outArrayArg(a.empty() ? ev::undefined() : a[0], ev::elements::Float32,
                                              "AnalyserNode.getFloatTimeDomainData: array", "a Float32Array");
        if (!info) return ev::undefined();

        int n = analyser->fftSize;
        std::vector<float> real(n, 0.0f);
        readAnalyserSource(analyser, real.data(), n);

        size_t count = std::min(static_cast<size_t>(info.elementCount), static_cast<size_t>(n));
        std::memcpy(info.data, real.data(), count * sizeof(float));
        return ev::undefined();
    });

    b.def("getByteTimeDomainData", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostAnalyserNode* analyser = analyserOf(self_);
        if (!analyser) return ev::undefined();
        ev::TypedArrayInfo info = outArrayArg(a.empty() ? ev::undefined() : a[0], ev::elements::Uint8,
                                              "AnalyserNode.getByteTimeDomainData: array", "a Uint8Array");
        if (!info) return ev::undefined();

        int n = analyser->fftSize;
        std::vector<float> real(n, 0.0f);
        readAnalyserSource(analyser, real.data(), n);

        std::vector<uint8_t> outData(n);
        for (int i = 0; i < n; i++) {
            outData[i] = static_cast<uint8_t>(std::clamp(128.0f * (1.0f + real[i]), 0.0f, 255.0f));
        }

        size_t count = std::min(static_cast<size_t>(info.elementCount), static_cast<size_t>(n));
        std::memcpy(info.data, outData.data(), count);
        return ev::undefined();
    });
}

}  // namespace

Value makeAnalyserNodeValue(Value contextValue, Value options) {
    ev::Persistent context(contextValue), opts(options);
    auto host = std::make_unique<HostAnalyserNode>();
    // The two together: one of them alone may be past the other's default.
    host->minDecibels = numberOption(opts.get(), "minDecibels", host->minDecibels);
    host->maxDecibels = numberOption(opts.get(), "maxDecibels", host->maxDecibels);
    if (!(host->minDecibels < host->maxDecibels)) {
        return throwDomException("IndexSizeError", "AnalyserNode: minDecibels must be under maxDecibels");
    }
    auto render = std::make_shared<RenderNode>(AudioNodeType::Analyser, 1, 1);
    render->analysis = std::make_shared<broaudio::AnalysisBuffer>(kMostFft);
    return makeAudioNode(context.get(), g_analyserNodeClass, std::move(host), std::move(render));
}

void installAudioAnalyserGlobals() {
    installNodeClass(g_analyserNodeClass, "AnalyserNode", makeAnalyserNodeValue, decorateAnalyserNodeProto,
                     {"fftSize", "smoothingTimeConstant"});
}

} // namespace broaudio::api
