#include "host_audio_live.h"
#include "host_audio_synth_graph.h"
#include "host_audio_verified_dsp.h"
#include <broaudio/capture_gate.h>
#include <broaudio/dsp/resampler.h>
#include <broaudio/io/audio_file.h>

#include <algorithm>
#include <optional>
#include <string_view>

namespace broaudio::api {

HostClass g_audioContextClass;

HostAudioContext::~HostAudioContext() { closeLiveContext(live); }

void hostAudioContextDtor(void* p) {
    delete static_cast<HostAudioContext*>(p);
}

static Value rejectedPromise(const char* name, const char* message) {
    ev::Persistent p(ev::createPromise());
    ev::Persistent err(hostMakeDomError(name, message));
    ev::rejectPromise(p.get(), err.get());
    return p.get();
}

// suspend() and resume(): the graph stops or goes on at once, `state` and the
// promise follow on the tick.
static Value setRunning(Value contextValue, HostAudioContext& ctx, bool running) {
    ev::Persistent context(contextValue);
    ctx.live->pause(!running);
    ev::Persistent p(ev::createPromise());
    changeStateOnTick(context.get(), running ? "running" : "suspended", p.get());
    return p.get();
}

HostAudioContext* hostAudioContextOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* p = static_cast<HostAudioContext*>(g_audioContextClass.unwrap(v));
    if (!p || p->tag != kHostAudioContextTag) return nullptr;
    return p;
}

// new AudioContext({ latencyHint, sampleRate }): what is not one is refused.
struct ContextOptions {
    int rate = 0;                          // asked for, or 0
    std::optional<double> periodSeconds;   // what the latencyHint makes of the device's; 0: the shortest
};

static ContextOptions readContextOptions(Value value) {
    ContextOptions out;
    if (ev::isUndefined(value) || ev::isNull(value)) return out;
    if (!ev::isObject(value)) ev::throwTypeError("AudioContext: the options must be an object");
    ev::Persistent options(value);
    ev::Persistent hint(ev::getProperty(options.get(), "latencyHint"));
    if (ev::isString(hint.get())) {
        const std::string h = ev::toUtf8(hint.get());
        if (h != "interactive" && h != "balanced" && h != "playback") {
            ev::throwTypeError("AudioContext: latencyHint cannot be '" + h + "'");
        }
        out.periodSeconds = h == "interactive" ? 0.0 : h == "balanced" ? 0.010 : 0.020;
    } else if (!ev::isUndefined(hint.get())) {
        const Value v = hint.get();
        // (Two periods are kept waiting for the device.)
        out.periodSeconds = std::clamp(finiteAt(std::span<const Value>(&v, 1), 0, "AudioContext: latencyHint") * 0.5, 0.0, 0.1);
    }
    if (ev::isUndefined(ev::getProperty(options.get(), "sampleRate"))) return out;
    const double rate = numberOption(options.get(), "sampleRate", 0.0);
    if (!(rate >= 3000.0 && rate <= 768000.0)) throwNotSupportedError("AudioContext: sampleRate must be in 3000..768000");
    out.rate = static_cast<int>(std::lround(rate));
    return out;
}

Value makeAudioContextValue(Value options) {
    const ContextOptions asked = readContextOptions(options);
    if (auto* e = getAudioEngine(); e && asked.periodSeconds) e->setOutputPeriodSeconds(*asked.periodSeconds);
    auto* ctx = new HostAudioContext();
    ctx->live = openLiveContext(asked.rate);
    ctx->live->pause(false);
    ObjectBuilder b(g_audioContextClass.make(ctx, hostAudioContextDtor));

    b.set("destination", makeDestinationNodeValue(b.get()));
    b.set("listener", makeListenerValue(*contextGraph(b.get())));
    b.set("onstatechange", ev::null());
    changeStateOnTick(b.get(), "running", ev::undefined());
    return b.get();
}

// The node factories and decodeAudioData: BaseAudioContext's members, on
// AudioContext and OfflineAudioContext alike.
void decorateBaseAudioContextMembers(ObjectBuilder& b) {
    b.accessor("audioWorklet", [](Value self, std::span<const Value>) { return audioWorkletOf(self); });
    const auto factory = [&b](const char* name, Value (*make)(Value context, Value options)) {
        b.def(name, 0, [name, make](Value self, std::span<const Value>) {
            requireGraph(self, name);
            return make(self, ev::undefined());
        });
    };
    factory("createGain", makeGainNodeValue);
    factory("createOscillator", makeOscillatorNodeValue);
    factory("createConstantSource", makeConstantSourceNodeValue);
    factory("createBufferSource", makeAudioBufferSourceNodeValue);
    factory("createBiquadFilter", makeBiquadFilterNodeValue);
    factory("createAnalyser", makeAnalyserNodeValue);
    factory("createPanner", makePannerNodeValue);
    factory("createStereoPanner", makeStereoPannerNodeValue);
    factory("createDynamicsCompressor", makeDynamicsCompressorNodeValue);
    factory("createWaveShaper", makeWaveShaperNodeValue);
    factory("createConvolver", makeConvolverNodeValue);

    b.def("createDelay", 1, [](Value self, std::span<const Value> a) {
        requireGraph(self, "createDelay");
        return makeDelayNodeValue(self, hasArg(a, 0) ? finiteAt(a, 0, "createDelay: maxDelayTime") : 1.0);
    });
    b.def("createChannelSplitter", 1, [](Value self, std::span<const Value> a) {
        requireGraph(self, "createChannelSplitter");
        return makeChannelSplitterNodeValue(self, hasArg(a, 0) ? numAt(a, 0) : 6.0);
    });
    b.def("createChannelMerger", 1, [](Value self, std::span<const Value> a) {
        requireGraph(self, "createChannelMerger");
        return makeChannelMergerNodeValue(self, hasArg(a, 0) ? numAt(a, 0) : 6.0);
    });
    b.def("createIIRFilter", 2, [](Value self, std::span<const Value> a) {
        requireGraph(self, "createIIRFilter");
        return makeIIRFilterNodeValue(self, a.empty() ? ev::undefined() : a[0], a.size() < 2 ? ev::undefined() : a[1]);
    });

    b.def("createScriptProcessor", 0, [](Value self, std::span<const Value> a) {
        requireGraph(self, "createScriptProcessor");
        return makeScriptProcessorNodeValue(self, a);
    });

    b.def("createPeriodicWave", 2, [](Value, std::span<const Value> a) -> Value {
        if (a.size() < 2 || ev::isUndefined(a[0]) || ev::isUndefined(a[1])) {
            return ev::throwTypeError("createPeriodicWave: 2 arguments required");
        }
        const bool disable = a.size() > 2 && ev::isObject(a[2]) && ev::toBool(ev::getProperty(a[2], "disableNormalization"));
        return periodicWaveOf(a[0], a[1], disable);
    });

    b.accessor("renderQuantumSize", [](Value, std::span<const Value>) { return ev::fromDouble(kRenderQuantum); }, nullptr);

    b.def("createBuffer", 3, [](Value self_, std::span<const Value> a) {
        if (a.size() < 2) ev::throwTypeError("createBuffer: 3 arguments required");
        // A missing rate is the context's.
        const double channels = numAt(a, 0), length = numAt(a, 1);
        const double rate = hasArg(a, 2) ? numAt(a, 2) : contextSampleRate(self_);
        requireBufferShape(channels, length, rate);
        return makeAudioBufferValue(static_cast<int>(channels), static_cast<int>(length), static_cast<int>(rate));
    });

    // decodeAudioData
    b.def("decodeAudioData", 3, [](Value self_, std::span<const Value> a) -> Value {
        // Decoded to the context's rate: the engine's, or an offline context's own.
        const int engRate = contextSampleRate(self_);
        // The callbacks are read from `a` (rooted) at each use, never from a
        // local copy: every call below allocates.
        const bool hasSuccessCb = a.size() >= 2 && ev::isFunction(a[1]);
        const bool hasErrorCb = a.size() >= 3 && ev::isFunction(a[2]);
        ev::Persistent p(ev::createPromise());
        auto fail = [&](const std::string& msg, const char* name = "EncodingError") -> Value {
            ev::Persistent err(hostMakeDomError(name, msg));
            if (hasErrorCb) {
                const Value arg = err.get();
                ev::call(a[2], ev::undefined(), std::span<const Value>(&arg, 1));
            }
            ev::rejectPromise(p.get(), err.get());
            return p.get();
        };
        if (a.empty()) {
            ev::Persistent err(hostMakeDomError("TypeError", "decodeAudioData: audio buffer argument required"));
            ev::rejectPromise(p.get(), err.get());
            return p.get();
        }

        if (isDetachedBuffer(a[0])) return fail("decodeAudioData: the buffer is detached", "DataCloneError");
        const uint8_t* rawData = nullptr;
        size_t rawLen = 0, elemSize = 1;
        if (!bufferBytes(a[0], &rawData, &rawLen, &elemSize) || rawLen == 0) {
            return fail("decodeAudioData: invalid buffer");
        }

        // rawData points into the moving heap; the decode consumes it before
        // anything allocates.
        broaudio::AudioFileData data = broaudio::loadAudioFileFromMemory(rawData, rawLen);
        if (!data.valid()) {
            return fail(data.error.empty() ? "decodeAudioData: failed to decode audio" : data.error);
        }

        std::vector<float> samples;
        int numFrames = data.numFrames;
        if (data.sampleRate > 0 && data.sampleRate != engRate && data.channels > 0) {
            samples = broaudio::resample(data.samples.data(), data.numFrames, data.channels, data.sampleRate, engRate);
            numFrames = static_cast<int>(samples.size() / data.channels);
        } else {
            samples = std::move(data.samples);
        }

        ev::Persistent bufVal(makeAudioBufferValue(data.channels, numFrames, engRate));
        HostAudioBuffer* hostBuf = hostAudioBufferOf(bufVal.get());
        if (hostBuf && numFrames > 0 && data.channels > 0) {
            hostBuf->channels.resize(data.channels, std::vector<float>(numFrames, 0.0f));
            for (int c = 0; c < data.channels; ++c) {
                for (int i = 0; i < numFrames; ++i) {
                    hostBuf->channels[c][i] = samples[i * data.channels + c];
                }
            }
        }

        ev::Persistent samplesArr(makeFloat32Array(samples));
        // The AudioDecodedBuffer fields, on the AudioBuffer and (for the
        // synchronous `ctx.decodeAudioData(bytes).samples` form) on the
        // promise itself.
        auto decorate = [&](ev::Persistent& target) {
            target.set(ev::setProperty(target.get(), "samples", samplesArr.get()));
            target.set(ev::setProperty(target.get(), "channels", ev::fromDouble(data.channels)));
            target.set(ev::setProperty(target.get(), "sampleRate", ev::fromDouble(engRate)));
            target.set(ev::setProperty(target.get(), "numFrames", ev::fromDouble(numFrames)));
        };
        decorate(bufVal);
        decorate(p);

        if (hasSuccessCb) {
            const Value arg = bufVal.get();
            ev::call(a[1], ev::undefined(), std::span<const Value>(&arg, 1));
        }
        ev::resolvePromise(p.get(), bufVal.get());
        return p.get();
    });

}

void decorateAudioContextProto(ObjectBuilder& b) {
    // 1. Properties
    b.accessor("currentTime", [](Value self, std::span<const Value>) {
        const AudioGraph* g = contextGraph(self);
        return ev::fromDouble(g ? g->now() : 0.0);
    }, nullptr);

    b.accessor("sampleRate", [](Value self, std::span<const Value>) {
        return ev::fromDouble(contextSampleRate(self));
    }, nullptr);

    b.accessor("state", [](Value self_, std::span<const Value>) {
        HostAudioContext* ctx = hostAudioContextOf(self_);
        return ev::fromUtf8(ctx ? ctx->state : "closed");
    }, nullptr);

    // What is heard now, and when that is on the clock of performance.now().
    b.def("getOutputTimestamp", 0, [](Value self, std::span<const Value>) {
        const AudioGraph& graph = requireGraph(self, "getOutputTimestamp");
        auto* e = getAudioEngine();
        const double heard = std::max(0.0, graph.now() - (e ? e->outputLatencySeconds() : 0.0));
        double at = 0.0;
        ev::Persistent clock(ev::getGlobal("performance"));
        if (ev::isObject(clock.get())) {
            const ev::CallResult r = ev::call(ev::getProperty(clock.get(), "now"), clock.get(), {});
            if (!r.thrown) at = ev::toDouble(r.value);
        }
        ObjectBuilder o;
        o.set("contextTime", ev::fromDouble(heard));
        o.set("performanceTime", ev::fromDouble(at));
        return o.get();
    });

    b.accessor("outputLatency", [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->outputLatencySeconds() : 0.0);
    }, nullptr);

    b.accessor("totalOutputLatency", [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->totalPlayoutLatencySeconds() : 0.0);
    }, nullptr);

    b.accessor("outputLatencyOffset",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromDouble(e ? e->outputLatencyOffsetSeconds() : 0.0);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setOutputLatencyOffsetSeconds(numAt(a, 0));
            return ev::undefined();
        });

    b.def("getLimiterStats", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        ObjectBuilder o;
        if (e) {
            const LimiterStats s = e->limiterStats();
            o.set("totalFrames", ev::fromDouble(static_cast<double>(s.totalFrames)));
            o.set("activeFrames", ev::fromDouble(static_cast<double>(s.activeFrames)));
            o.set("activeRatio", ev::fromDouble(s.activeRatio()));
            o.set("peakReductionDb", ev::fromDouble(s.peakReductionDb));
            o.set("lastReductionDb", ev::fromDouble(s.lastReductionDb));
            o.set("lookAheadSeconds", ev::fromDouble(e->limiterLookaheadSeconds()));
        } else {
            o.set("totalFrames", ev::fromDouble(0.0));
            o.set("activeFrames", ev::fromDouble(0.0));
            o.set("activeRatio", ev::fromDouble(0.0));
            o.set("peakReductionDb", ev::fromDouble(0.0));
            o.set("lastReductionDb", ev::fromDouble(0.0));
            o.set("lookAheadSeconds", ev::fromDouble(0.0));
        }
        return o.get();
    });

    b.def("resetLimiterStats", 0, [](Value, std::span<const Value>) {
        if (auto* e = getAudioEngine()) e->resetLimiterStats();
        return ev::undefined();
    });

    b.accessor("baseLatency", [](Value, std::span<const Value>) {
        return ev::fromDouble(0.0);
    }, nullptr);

    b.accessor("masterGain",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromDouble(e ? e->masterGain() : 1.0);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setMasterGain(static_cast<float>(numAt(a, 0)));
            return ev::undefined();
        });

    b.accessor("recording", [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromBool(e ? e->isRecording() : false);
    }, nullptr);

    b.accessor("dopplerFactor",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromDouble(e ? e->dopplerFactor() : 1.0);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setDopplerFactor(static_cast<float>(numAt(a, 0)));
            return ev::undefined();
        });

    b.accessor("micMuted",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromBool(e ? e->isMicMuted() : false);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setMicMuted(boolAt(a, 0));
            return ev::undefined();
        });

    b.accessor("micMonitorGain",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromDouble(e ? e->micMonitorGain() : 0.0);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setMicMonitorGain(static_cast<float>(numAt(a, 0)));
            return ev::undefined();
        });

    b.accessor("micBus",
        [](Value, std::span<const Value>) {
            auto* e = getAudioEngine();
            return ev::fromDouble(e ? e->micBus() : 0);
        },
        [](Value, std::span<const Value> a) {
            auto* e = getAudioEngine();
            if (e && !a.empty()) e->setMicBus(i32At(a, 0));
            return ev::undefined();
        });

    // BaseAudioContext is an EventTarget: 'statechange' fires on the tick
    // after suspend(), resume() or close() changes `state`.
    decorateEventTargetMembers(b);

    // 2. Lifecycle
    b.def("suspend", 0, [](Value self_, std::span<const Value>) {
        HostAudioContext* ctx = hostAudioContextOf(self_);
        if (!ctx || ctx->state == "closed") return rejectedPromise("InvalidStateError", "suspend: the context is closed");
        return setRunning(self_, *ctx, false);
    });

    b.def("resume", 0, [](Value self_, std::span<const Value>) {
        HostAudioContext* ctx = hostAudioContextOf(self_);
        if (!ctx || ctx->state == "closed") return rejectedPromise("InvalidStateError", "resume: the context is closed");
        return setRunning(self_, *ctx, true);
    });

    b.def("close", 0, [](Value self_, std::span<const Value>) {
        HostAudioContext* ctx = hostAudioContextOf(self_);
        if (!ctx || ctx->state == "closed") return rejectedPromise("InvalidStateError", "close: the context is closed already");
        {
            ctx->state = "closed";
            queueTargetEvent(self_, "statechange");
            closeAudioWorklet(self_);
            ctx = hostAudioContextOf(self_);
            closeLiveContext(ctx->live);
            if (auto* e = getAudioEngine(); e && !anyLiveContext()) {
                e->stopMicCapture();
                e->stopRecording();
                e->setMasterPaused(true);
            }
        }
        ev::Persistent p{ev::createPromise()};
        ev::resolvePromise(p.get(), ev::undefined());
        return p.get();
    });

    // 3. The BaseAudioContext members, shared with OfflineAudioContext.
    decorateBaseAudioContextMembers(b);

    registerAudioContextMedia(b);

    b.def("createVoiceAllocator", 1, [](Value, std::span<const Value> a) {
        return makeVoiceAllocatorValue(a.empty() ? 16 : i32At(a, 0));
    });

    b.def("createModMatrix", 0, [](Value, std::span<const Value>) {
        return makeModMatrixValue();
    });

    b.def("createMidiInput", 0, [](Value, std::span<const Value>) {
        return makeMidiInputValue();
    });

    b.def("createSequence", 1, [](Value, std::span<const Value> a) -> Value {
        if (a.empty()) return ev::undefined();
        HostVoiceAllocator* va = ev::isObject(a[0]) ? hostVoiceAllocatorOf(a[0]) : nullptr;
        if (!va) return ev::throwTypeError("Expected VoiceAllocator argument");
        return makeSequenceValue(a[0]);
    });

    b.def("decodeAudioFile", 1, [](Value, std::span<const Value> a) -> Value {
        if (a.empty()) return ev::null();
        std::string path = audioReadPath(ev::toUtf8(a[0]));
        broaudio::AudioFileData data = broaudio::loadAudioFile(path.c_str());
        if (!data.valid()) return ev::null();

        auto* e = getAudioEngine();
        int engRate = e ? e->sampleRate() : 48000;
        std::vector<float> samples;
        int numFrames = data.numFrames;
        if (data.sampleRate > 0 && data.sampleRate != engRate && data.channels > 0) {
            samples = broaudio::resample(data.samples.data(), data.numFrames, data.channels, data.sampleRate, engRate);
            numFrames = static_cast<int>(samples.size() / data.channels);
        } else {
            samples = std::move(data.samples);
        }

        ObjectBuilder res;
        Value samplesArr = ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(samples.size()));
        ev::fillTypedArray(samplesArr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(samples.data()),
                                                                samples.size() * sizeof(float)));
        res.set("samples", samplesArr);
        res.set("channels", ev::fromDouble(data.channels));
        res.set("sampleRate", ev::fromDouble(engRate));
        res.set("numFrames", ev::fromDouble(numFrames));
        return res.get();
    });

    // 5. Recording & WAV
    b.def("startRecording", 0, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (!e) return ev::undefined();
        int channels = 1;
        double seconds = 60.0;
        if (!a.empty() && ev::isObject(a[0])) {
            ev::Persistent opt(a[0]);
            Value c = ev::getProperty(opt.get(), "channels");
            if (!ev::isUndefined(c) && !ev::isObject(c)) {
                double d = ev::toDouble(c);
                if (!std::isnan(d)) channels = d >= 2.0 ? 2 : 1;
            }
            Value s = ev::getProperty(opt.get(), "seconds");
            if (!ev::isUndefined(s) && !ev::isObject(s)) {
                double d = ev::toDouble(s);
                if (d > 0.0) seconds = d;
            }
        }
        e->startRecording(channels, seconds);
        return ev::undefined();
    });

    b.accessor("recordingChannels", [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->recordChannels() : 1);
    }, nullptr);

    b.def("stopRecording", 0, [](Value, std::span<const Value>) -> Value {
        auto* e = getAudioEngine();
        if (!e) return ev::null();
        e->stopRecording();
        std::vector<float> rec = e->getRecordBuffer();
        if (rec.empty()) return ev::null();
        Value arr = ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(rec.size()));
        ev::fillTypedArray(arr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(rec.data()),
                                                        rec.size() * sizeof(float)));
        return arr;
    });

    b.def("exportRecordingToWav", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (!e || a.empty()) return ev::fromBool(false);
        std::string path = audioWritePath(ev::toUtf8(a[0]));
        return ev::fromBool(e->exportRecordingToWav(path.c_str()));
    });

    // saveWav(path, Float32Array samples, channels, sampleRate) -> bool. The
    // samples must be a typed array (a TypeError otherwise); the path goes
    // through the host's resolver like every other file the context writes.
    b.def("saveWav", 4, [](Value, std::span<const Value> a) -> Value {
        if (a.size() < 4) return ev::fromBool(false);
        std::string path = audioWritePath(ev::toUtf8(a[0]));
        std::vector<float> samples;
        if (!readFloatArrayArg(a[1], FloatArrayArg::Float32Only, "saveWav: samples", samples)) {
            return ev::undefined();
        }
        int channels = i32At(a, 2);
        int sampleRate = i32At(a, 3);
        if (channels <= 0 || sampleRate <= 0) return ev::fromBool(false);
        int frames = static_cast<int>(samples.size()) / channels;
        return ev::fromBool(broaudio::saveWav(path.c_str(), samples.data(),
                                              frames, channels, sampleRate));
    });

    // 6. Master effect shortcuts
    b.def("allocateFilterSlot", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->allocateFilterSlot() : -1);
    });

    b.def("releaseFilterSlot", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->releaseFilterSlot(i32At(a, 0));
        return ev::undefined();
    });

    b.def("setFilterEnabled", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setFilterEnabled(i32At(a, 0), boolAt(a, 1));
        return ev::undefined();
    });

    b.def("setFilterType", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setFilterType(i32At(a, 0), parseFilterType(ev::toUtf8(a[1])));
        return ev::undefined();
    });

    b.def("setFilterFrequency", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setFilterFrequency(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setFilterQ", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setFilterQ(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setFilterGain", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setFilterGain(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setDelayEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setDelayEnabled(boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setDelayTime", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setDelayTime(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setDelayFeedback", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setDelayFeedback(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setDelayMix", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setDelayMix(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setReverbEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusReverbEnabled(0, boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setReverbRoomSize", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusReverbRoomSize(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setReverbDamping", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusReverbDamping(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setReverbMix", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusReverbMix(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    // Master chorus and compressor: the bus-0 effects under the short names
    // the delay and reverb shortcuts above already use.
    b.def("setChorusEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusEnabled(0, boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setChorusRate", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusRate(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setChorusDepth", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusDepth(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setChorusMix", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusMix(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setChorusFeedback", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusFeedback(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setChorusBaseDelay", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusChorusBaseDelay(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setCompressorEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusCompressorEnabled(0, boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setCompressorThreshold", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusCompressorThreshold(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setCompressorRatio", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusCompressorRatio(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setCompressorAttack", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusCompressorAttack(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setCompressorRelease", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setBusCompressorRelease(0, static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setLimiterEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setLimiterEnabled(boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setLimiterThreshold", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setLimiterThreshold(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setLimiterRelease", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setLimiterRelease(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    attachAudioContextVerifiedDspMethods(b);

    // 7. Spatial shortcuts
    b.def("setListenerPosition", 3, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 3) {
            e->setListenerPosition(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)), static_cast<float>(numAt(a, 2)));
        }
        return ev::undefined();
    });

    b.def("setListenerOrientation", 6, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 6) {
            e->setListenerOrientation(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)), static_cast<float>(numAt(a, 2)),
                                     static_cast<float>(numAt(a, 3)), static_cast<float>(numAt(a, 4)), static_cast<float>(numAt(a, 5)));
        }
        return ev::undefined();
    });

    b.def("setListenerVelocity", 3, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 3) {
            e->setListenerVelocity(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)), static_cast<float>(numAt(a, 2)));
        }
        return ev::undefined();
    });

    b.def("setHeadModelEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setHeadModelEnabled(boolAt(a, 0));
        return ev::undefined();
    });

    b.def("setHeadModelIldStrength", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setHeadModelIldStrength(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setHeadModelBehindAttenuation", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setHeadModelBehindAttenuation(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setHeadModelNearCutoff", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setHeadModelNearCutoff(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setHeadModelFarCutoffRatio", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setHeadModelFarCutoffRatio(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setHeadModelElevation", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setHeadModelElevation(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setHeadModelCutoffRange", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setHeadModelCutoffRange(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    // 8. Modular AudioContext methods
    registerAudioContextClips(b);
    registerAudioContextPlayback(b);
    registerAudioContextVoice(b);
    registerAudioContextVoiceExt(b);
    registerAudioContextBuses(b);
    registerAudioContextBusFx(b);
    registerAudioContextSynthExt(b);
    registerAudioContextPresets(b);
    registerAudioContextSynthGraph(b);
}

void installAudioGlobals() {
    // 1. AudioContext
    g_audioContextClass.install(
        "AudioContext", 0,
        [](Value, std::span<const Value> a) { return makeAudioContextValue(a.empty() ? ev::undefined() : a[0]); },
        decorateAudioContextProto);
    inheritEventTarget(g_audioContextClass);

    // 2. The nodes, their params and AudioBuffer
    installAudioNodeGlobals();
    installAudioParamClass();
    installAudioBufferClass();
    installAudioSourceGlobals();
    installAudioFilterGlobals();
    installAudioAnalyserGlobals();
    installAudioSpatialGlobals();
    installAudioEffectGlobals();
    installAudioScriptGlobals();
    installOfflineAudioGlobals();

    // 3. MediaStream, AudioWorklet, the synth and the sequencer
    installAudioSynthGlobals();
    installAudioMediaStreamGlobals();
    installAudioMediaElementGlobals();
    installAudioWorkletGlobals();
    installAudioSequencerGlobals();
    installAudioVerifiedDspGlobals();

    // 4. getUserMedia: starts engine mic capture and resolves with a
    // MediaStream (for createMediaStreamSource), or rejects with
    // Error("Failed to access microphone"). Installed as the global
    // `__nativeGetUserMedia` and, when the realm already has a `navigator`,
    // as navigator.mediaDevices.getUserMedia.
    ev::setGlobalFunction("__nativeGetUserMedia", 1, [](Value, std::span<const Value>) -> Value {
        ev::Persistent p(ev::createPromise());
        if (std::string refused = broaudio::checkCaptureGate("getUserMedia"); !refused.empty()) {
            ev::Persistent err(hostMakeDomError("NotAllowedError", refused));
            ev::rejectPromise(p.get(), err.get());
            return p.get();
        }
        auto* e = getAudioEngine();
        if (!e || !e->startMicCapture()) {
            ev::Persistent err(hostMakeDomError(nullptr, "Failed to access microphone"));
            ev::rejectPromise(p.get(), err.get());
            return p.get();
        }
        ev::Persistent stream(makeMediaStreamValue());
        ev::resolvePromise(p.get(), stream.get());
        return p.get();
    });
    ev::GlobalValue nav = ev::globalValue("navigator");
    if (nav.found && ev::isObject(nav.value)) {
        ev::Persistent navigator(nav.value);
        ev::Persistent mediaDevices(ev::getProperty(navigator.get(), "mediaDevices"));
        if (!ev::isObject(mediaDevices.get())) {
            mediaDevices.set(ev::createObject());
            ev::setProperty(navigator.get(), "mediaDevices", mediaDevices.get());
        }
        ev::Persistent fn(ev::getGlobal("__nativeGetUserMedia"));
        ev::setProperty(mediaDevices.get(), "getUserMedia", fn.get());
    }
}

} // namespace broaudio::api
