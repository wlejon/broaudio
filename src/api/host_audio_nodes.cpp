#include "host_audio_internal.h"

namespace broaudio::api {

HostClass g_audioNodeClass;
HostClass g_audioDestinationNodeClass;
HostClass g_gainNodeClass;
HostClass g_oscillatorNodeClass;
HostClass g_periodicWaveClass;
HostClass g_biquadFilterNodeClass;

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

void hostAudioNodeDtor(void* p) {
    delete static_cast<HostAudioNode*>(p);
}

void hostGainDtor(void* p) {
    delete static_cast<HostGainNode*>(p);
}

void hostOscillatorDtor(void* p) {
    auto* osc = static_cast<HostOscillatorNode*>(p);
    if (osc) {
        if (osc->voiceId >= 0) {
            // Runs in the sweep: never create the default engine from here.
            auto* e = existingAudioEngine();
            if (e) {
                e->stopVoice(osc->voiceId, e->currentTime());
                e->removeVoice(osc->voiceId);
            }
        }
        delete osc;
    }
}

void hostPeriodicWaveDtor(void* p) {
    delete static_cast<HostPeriodicWave*>(p);
}

void hostBiquadFilterDtor(void* p) {
    auto* filter = static_cast<HostBiquadFilterNode*>(p);
    if (filter) {
        if (filter->slot >= 0) {
            // Runs in the sweep: never create the default engine from here.
            auto* e = existingAudioEngine();
            if (e) {
                e->releaseFilterSlot(filter->slot);
            }
        }
        delete filter;
    }
}

HostAudioNode* hostAudioNodeOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    // Every node class inherit()s g_audioNodeClass, so this answers for any
    // node's payload (each leads with its HostAudioNode) and nothing else.
    auto* p = static_cast<HostAudioNode*>(g_audioNodeClass.unwrap(v));
    if (!p || p->tag != kHostAudioNodeTag) return nullptr;
    return p;
}

HostPeriodicWave* hostPeriodicWaveOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* p = static_cast<HostPeriodicWave*>(g_periodicWaveClass.unwrap(v));
    if (!p || p->tag != kHostPeriodicWaveTag) return nullptr;
    return p;
}

// Append `target` to the node's `_targets` array (created on first use).
static void appendConnectTarget(const ev::Persistent& self, const ev::Persistent& target) {
    ev::Persistent arr(ev::getProperty(self.get(), "_targets"));
    if (!ev::isObject(arr.get())) {
        arr.set(ev::makeArray(0));
        ev::setProperty(self.get(), "_targets", arr.get());
    }
    Value lenV = ev::getProperty(arr.get(), "length");
    const uint32_t n = ev::isNumber(lenV) ? saturateU32(ev::toDouble(lenV)) : 0;
    ev::setElement(arr.get(), n, target.get());
}

static bool sameNode(Value a, Value b) {
    if (ev::toBits(a) == ev::toBits(b)) return true;
    void* da = ev::handleData(a);
    return da != nullptr && da == ev::handleData(b);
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
    if (ev::isFunction(handler.get())) {
        const Value arg = evt.get();
        ev::call(handler.get(), node.get(), std::span<const Value>(&arg, 1));
    }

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
        if (!ev::isFunction(fn.get())) continue;
        const Value arg = evt.get();
        ev::call(fn.get(), node.get(), std::span<const Value>(&arg, 1));
    }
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

// The master-bus effect a Delay / DynamicsCompressor / WaveShaper /
// Convolver node stands for, switched on (fully wet) and set from the node's
// params at engine time `t`. The compressor's threshold is dB on the node and
// linear on the bus; its attack and release are seconds on the node and
// milliseconds on the bus.
static void driveMasterEffect(broaudio::Engine& eng, HostAudioNode* node, double t) {
    constexpr int kMaster = Engine::MASTER_BUS_ID;
    switch (node->nodeType) {
    case AudioNodeType::Delay: {
        auto* dn = reinterpret_cast<HostDelayNode*>(node);
        eng.setDelayEnabled(true);
        eng.setDelayTime(dn->delayTimeParam ? dn->delayTimeParam->evaluate(t) : 0.0f);
        eng.setDelayMix(1.0f);
        break;
    }
    case AudioNodeType::DynamicsCompressor: {
        auto* comp = reinterpret_cast<HostDynamicsCompressorNode*>(node);
        const float th = comp->thresholdParam ? comp->thresholdParam->evaluate(t) : -24.0f;
        const float ra = comp->ratioParam ? comp->ratioParam->evaluate(t) : 12.0f;
        const float at = comp->attackParam ? comp->attackParam->evaluate(t) : 0.003f;
        const float re = comp->releaseParam ? comp->releaseParam->evaluate(t) : 0.25f;
        eng.setBusCompressorEnabled(kMaster, true);
        eng.setBusCompressorThreshold(kMaster, compressorThresholdLinear(th));
        eng.setBusCompressorRatio(kMaster, ra);
        eng.setBusCompressorAttack(kMaster, at * 1000.0f);
        eng.setBusCompressorRelease(kMaster, re * 1000.0f);
        break;
    }
    case AudioNodeType::WaveShaper:
        eng.setBusDistortionEnabled(kMaster, true);
        eng.setBusDistortionMode(kMaster, DistortionMode::SoftClip);
        eng.setBusDistortionMix(kMaster, 1.0f);
        break;
    case AudioNodeType::Convolver:
        eng.setBusReverbEnabled(kMaster, true);
        eng.setBusReverbMix(kMaster, 1.0f);
        break;
    default:
        break;
    }
}

// connect/disconnect live once on AudioNode.prototype (the class check pins
// that). Every AudioNode records its connect() targets in its own `_targets`
// array -- a property, so the collector sees the edge and a feedback loop of
// otherwise-unreferenced nodes is collectable -- for the start()-time graph
// walk (GainNode volume, PannerNode spatialization, ...). connect also
// dispatches on the node kind for connections that mean something to the
// engine: biquad connect/disconnect enables/disables its filter slot, and
// the mic source connecting to an analyser points the analyser at the mic
// ring.
void decorateAudioNodeProto(ObjectBuilder& b) {
    b.def("connect", 3, [](Value self_, std::span<const Value> a) -> Value {
        if (!hasArg(a, 0)) return ev::throwTypeError("AudioNode.connect: destination argument required");
        ev::Persistent target(a[0]);
        if (!hostAudioNodeOf(target.get()) && !hostAudioParamOf(target.get())) {
            return ev::throwTypeError("AudioNode.connect: destination must be an AudioNode or AudioParam");
        }
        ev::Persistent self(self_);
        HostAudioNode* node = hostAudioNodeOf(self.get());
        const bool toParam = hostAudioParamOf(target.get()) != nullptr;
        if (node) {
            const uint32_t output = hasArg(a, 1) ? saturateU32(numAt(a, 1)) : 0;
            const uint32_t input = hasArg(a, 2) && !toParam ? saturateU32(numAt(a, 2)) : 0;
            const uint32_t port = (std::min<uint32_t>(output, 0xffff) << 16) | std::min<uint32_t>(input, 0xffff);
            // The same edge twice is one edge.
            std::vector<ev::Persistent> existing = connectTargetsOf(self.get());
            node->targetPorts.resize(existing.size(), 0);
            for (size_t i = 0; i < existing.size(); ++i) {
                if (node->targetPorts[i] == port && sameNode(existing[i].get(), target.get()))
                    return toParam ? ev::undefined() : target.get();
            }
            appendConnectTarget(self, target);
            node->targetPorts.push_back(port);
            // An offline context's graph is rendered from these edges alone
            // (host_audio_offline_graph.cpp); nothing in the engine changes.
            if (node->offline) return toParam ? ev::undefined() : target.get();
            auto* eng = getAudioEngine();
            const double now = eng ? eng->currentTime() : 0.0;
            switch (node->nodeType) {
            case AudioNodeType::BiquadFilter:
                if (HostBiquadFilterNode* filter = filterOf(self.get())) {
                    if (eng && filter->slot >= 0) eng->setFilterEnabled(filter->slot, true);
                }
                break;
            case AudioNodeType::MediaStreamSource:
                if (HostAnalyserNode* analyser = analyserOf(target.get())) analyser->source = 1;
                break;
            default:
                // Nothing for an analyser here. Sources play to the master
                // bus whether connected or not, so an analyser fed by a live
                // source (an oscillator, or any path from one) reads the
                // engine's output mix, where that source is. Only a buffer
                // source's start() switches it to its input tap, which that
                // start fills (host_audio_buffer.cpp); flagging the tap here
                // made an oscillator-fed analyser read an empty tap.
                break;
            }

            // A master-bus effect node on either end of the edge switches its
            // effect on.
            if (eng) {
                driveMasterEffect(*eng, node, now);
                if (HostAudioNode* destNode = hostAudioNodeOf(target.get())) driveMasterEffect(*eng, destNode, now);
            }
            walkMediaElementSources();
            workletGraphChanged(self.get());
        }
        return toParam ? ev::undefined() : target.get();
    });

    b.def("disconnect", 1, [](Value self_, std::span<const Value> a) -> Value {
        ev::Persistent self(self_);
        HostAudioNode* node = hostAudioNodeOf(self.get());
        if (node) {
            // disconnect(), disconnect(output), disconnect(destination
            // [, output [, input]]).
            const bool all = a.empty() || ev::isUndefined(a[0]);
            const bool byOutput = !all && ev::isNumber(a[0]);
            ev::Persistent target(all || byOutput ? ev::undefined() : a[0]);
            const bool hasOut = byOutput || hasArg(a, 1);
            const uint32_t output = byOutput ? saturateU32(numAt(a, 0)) : hasArg(a, 1) ? saturateU32(numAt(a, 1)) : 0;
            const bool hasIn = !byOutput && hasArg(a, 2);
            const uint32_t input = hasIn ? saturateU32(numAt(a, 2)) : 0;
            std::vector<ev::Persistent> targets = connectTargetsOf(self.get());
            node->targetPorts.resize(targets.size(), 0);
            std::vector<ev::Persistent> kept;
            std::vector<uint32_t> keptPorts;
            for (size_t i = 0; i < targets.size(); ++i) {
                const uint32_t port = node->targetPorts[i];
                const bool match = all || ((byOutput || sameNode(targets[i].get(), target.get())) &&
                                           (!hasOut || (port >> 16) == output) &&
                                           (!hasIn || (port & 0xffff) == input));
                if (match) {
                    if (HostAnalyserNode* an = analyserOf(targets[i].get())) an->hasConnectedInput = false;
                } else {
                    kept.push_back(std::move(targets[i]));
                    keptPorts.push_back(port);
                }
            }
            node->targetPorts = std::move(keptPorts);
            ev::Persistent arr(ev::makeArray(0));
            for (size_t i = 0; i < kept.size(); ++i) {
                arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), kept[i].get()));
            }
            ev::setProperty(self.get(), "_targets", arr.get());
            if (node->offline) return ev::undefined();
            if (node->nodeType == AudioNodeType::BiquadFilter) {
                if (HostBiquadFilterNode* filter = filterOf(self.get())) {
                    auto* eng = getAudioEngine();
                    if (eng && filter->slot >= 0) eng->setFilterEnabled(filter->slot, false);
                }
            } else if (node->nodeType == AudioNodeType::Delay) {
                auto* eng = getAudioEngine();
                if (eng) eng->setDelayEnabled(false);
            } else if (node->nodeType == AudioNodeType::DynamicsCompressor) {
                auto* eng = getAudioEngine();
                if (eng) eng->setBusCompressorEnabled(Engine::MASTER_BUS_ID, false);
            } else if (node->nodeType == AudioNodeType::WaveShaper) {
                auto* eng = getAudioEngine();
                if (eng) eng->setBusDistortionEnabled(Engine::MASTER_BUS_ID, false);
            } else if (node->nodeType == AudioNodeType::Convolver) {
                auto* eng = getAudioEngine();
                if (eng) eng->setBusReverbEnabled(Engine::MASTER_BUS_ID, false);
            }
            walkMediaElementSources();
            workletGraphChanged(self.get());
        }
        return ev::undefined();
    });

    decorateEventTargetMembers(b);

    b.accessor("numberOfInputs", [](Value self_, std::span<const Value>) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        if (!node) return ev::fromDouble(1.0);
        if (node->nodeType == AudioNodeType::Oscillator ||
            node->nodeType == AudioNodeType::BufferSource || node->nodeType == AudioNodeType::MediaElementSource) {
            return ev::fromDouble(0.0);
        }
        if (node->nodeType == AudioNodeType::ChannelMerger) {
            auto* m = reinterpret_cast<HostChannelMergerNode*>(node);
            return ev::fromDouble(m->numberOfInputs);
        }
        uint32_t in = 1, out = 1;
        workletPorts(node, in, out);
        return ev::fromDouble(in);
    }, nullptr);

    b.accessor("numberOfOutputs", [](Value self_, std::span<const Value>) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        if (!node) return ev::fromDouble(1.0);
        if (node->nodeType == AudioNodeType::Destination || node->nodeType == AudioNodeType::MediaStreamDestination) {
            return ev::fromDouble(0.0);
        }
        if (node->nodeType == AudioNodeType::ChannelSplitter) {
            auto* s = reinterpret_cast<HostChannelSplitterNode*>(node);
            return ev::fromDouble(s->numberOfOutputs);
        }
        uint32_t in = 1, out = 1;
        workletPorts(node, in, out);
        return ev::fromDouble(out);
    }, nullptr);

    // The channel mixing of the node's inputs: kept on the node and followed
    // by an offline context's render; the engine mixes as it always does.
    b.accessor("channelCount", [](Value self_, std::span<const Value>) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        return ev::fromDouble(node ? node->channelCount : 2.0);
    }, [](Value self_, std::span<const Value> a) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        if (!node) return ev::undefined();
        const double n = numAt(a, 0);
        if (!(n >= 1.0 && n <= 32.0)) return throwNotSupportedError("AudioNode.channelCount: out of range");
        node->channelCount = static_cast<uint32_t>(n);
        return ev::undefined();
    });

    b.accessor("channelCountMode", [](Value self_, std::span<const Value>) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        const uint8_t m = node ? node->channelCountMode : HostAudioNode::kModeMax;
        return ev::fromUtf8(m == HostAudioNode::kModeExplicit ? "explicit"
                            : m == HostAudioNode::kModeClampedMax ? "clamped-max" : "max");
    }, [](Value self_, std::span<const Value> a) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        if (!node || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string m = ev::toUtf8(a[0]);
        if (m == "max") node->channelCountMode = HostAudioNode::kModeMax;
        else if (m == "clamped-max") node->channelCountMode = HostAudioNode::kModeClampedMax;
        else if (m == "explicit") node->channelCountMode = HostAudioNode::kModeExplicit;
        return ev::undefined();
    });

    b.accessor("channelInterpretation", [](Value self_, std::span<const Value>) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        return ev::fromUtf8(node && node->discrete ? "discrete" : "speakers");
    }, [](Value self_, std::span<const Value> a) {
        HostAudioNode* node = hostAudioNodeOf(self_);
        if (!node || a.empty() || !ev::isString(a[0])) return ev::undefined();
        const std::string m = ev::toUtf8(a[0]);
        if (m == "discrete") node->discrete = true;
        else if (m == "speakers") node->discrete = false;
        return ev::undefined();
    });
}

Value makeGainNodeValue() {
    auto* gain = new HostGainNode();
    gain->base.nodeType = AudioNodeType::Gain;
    gain->gainParam = makeAudioParam(AudioParamTarget::Gain, -1, 1.0f, -3.4e38f, 3.4e38f, 1.0f);
    ObjectBuilder b(g_gainNodeClass.make(gain, hostGainDtor));
    b.set("gain", makeAudioParamValue(gain->gainParam));
    return b.get();
}

void decoratePeriodicWaveProto(ObjectBuilder&) {}

Value makePeriodicWaveValue(const float* real, const float* imag, int count, bool disableNorm) {
    auto* pw = new HostPeriodicWave();
    pw->disableNormalization = disableNorm;
    if (real && count > 0) pw->real.assign(real, real + count);
    if (imag && count > 0) pw->imag.assign(imag, imag + count);

    if (count > 0) {
        constexpr int N = broaudio::WavetableBank::TABLE_SIZE;
        std::vector<float> table(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            double phase = 2.0 * M_PI * n / N;
            double sum = 0.0;
            for (int k = 0; k < count; ++k) {
                double r = (k < static_cast<int>(pw->real.size())) ? pw->real[k] : 0.0;
                double im = (k < static_cast<int>(pw->imag.size())) ? pw->imag[k] : 0.0;
                sum += r * std::cos(k * phase) + im * std::sin(k * phase);
            }
            table[n] = static_cast<float>(sum);
        }

        if (!disableNorm) {
            float maxAbs = 0.0f;
            for (float s : table) maxAbs = std::max(maxAbs, std::abs(s));
            if (maxAbs > 1e-6f) {
                float inv = 1.0f / maxAbs;
                for (float& s : table) s *= inv;
            }
        }

        auto* eng = getAudioEngine();
        int sr = eng ? eng->sampleRate() : 48000;
        pw->wavetable = broaudio::WavetableBank::createFromWaveform(table.data(), N, sr);
    }

    return g_periodicWaveClass.make(pw, hostPeriodicWaveDtor);
}

// A DelayNode / DynamicsCompressorNode on a started path drives the master
// bus's delay / compressor: point its params there, so later value sets and
// automation reach it (host_audio_live.cpp applyDirectTarget).
static void bindToMasterBus(HostDelayNode* dn) {
    if (dn->delayTimeParam) dn->delayTimeParam->targetId = Engine::MASTER_BUS_ID;
}

static void bindToMasterBus(HostDynamicsCompressorNode* comp) {
    for (const ParamRef* p : {&comp->thresholdParam, &comp->kneeParam, &comp->ratioParam,
                              &comp->attackParam, &comp->releaseParam}) {
        if (*p) (*p)->targetId = Engine::MASTER_BUS_ID;
    }
}

void engageMasterEffect(broaudio::Engine& eng, HostAudioNode* node, double t) {
    if (!node) return;
    switch (node->nodeType) {
    case AudioNodeType::Delay:
        bindToMasterBus(reinterpret_cast<HostDelayNode*>(node));
        break;
    case AudioNodeType::DynamicsCompressor:
        bindToMasterBus(reinterpret_cast<HostDynamicsCompressorNode*>(node));
        break;
    case AudioNodeType::WaveShaper:
    case AudioNodeType::Convolver:
        break;
    default:
        return;
    }
    driveMasterEffect(eng, node, t);
}

void decorateOscillatorNodeProto(ObjectBuilder& b) {
    // connect(gain) is handled by the shared AudioNode.connect (see
    // decorateAudioNodeProto); start() reads the remembered gain.value.
    b.accessor("type",
               [](Value self_, std::span<const Value>) {
                   HostOscillatorNode* osc = oscOf(self_);
                   if (!osc) return ev::undefined();
                   return ev::fromUtf8(osc->type);
               },
               [](Value self_, std::span<const Value> a) {
                   HostOscillatorNode* osc = oscOf(self_);
                   if (!osc || a.empty() || ev::isObject(a[0]) || ev::isUndefined(a[0])) return ev::undefined();
                   std::string t = ev::toUtf8(a[0]);
                   if (osc->base.offline) {
                       // Web Audio's four, and 'custom' only through setPeriodicWave.
                       if (t == "custom") return throwInvalidStateError("OscillatorNode.type: 'custom' is set by setPeriodicWave");
                       if (t != "sine" && t != "square" && t != "sawtooth" && t != "triangle") return ev::undefined();
                       osc->type = t;
                       return ev::undefined();
                   }
                   osc->type = t;
                   auto* eng = getAudioEngine();
                   if (eng && osc->voiceId >= 0) {
                       eng->setWaveform(osc->voiceId, parseWaveform(t));
                   }
                   return ev::undefined();
               });

    // start(when = now): applies the connected GainNode's gain.value to the
    // voice first, so `osc.connect(gain); gain.gain.value = 0.3; osc.start()`
    // plays at 0.3 the way the graph says.
    b.def("start", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostOscillatorNode* osc = oscOf(self_);
        if (!osc) return ev::undefined();
        if (osc->started) return ev::throwError("OscillatorNode cannot be started more than once");
        if (hasArg(a, 0) && !(numAt(a, 0) >= 0.0)) {
            return ev::throwRangeError("OscillatorNode.start: when must be a non-negative number");
        }
        osc->started = true;
        if (osc->base.offline) {
            osc->startTime = hasArg(a, 0) ? numAt(a, 0) : osc->frequencyParam->now();
            return ev::undefined();
        }
        auto* eng = getAudioEngine();
        if (!eng || osc->voiceId < 0) return ev::undefined();
        double when = hasArg(a, 0) ? numAt(a, 0) : eng->currentTime();
        // `osc` is host memory and does not move; the node object is read
        // through a Persistent because the walk below allocates.
        ev::Persistent self(self_);
        LiveSource& live = *osc->live;
        live.pathGains.clear();

        std::vector<ev::Persistent> queue;
        std::vector<HostAudioNode*> visited;
        pushConnectedTargets(self.get(), queue, when);
        while (!queue.empty()) {
            ev::Persistent curObj = std::move(queue.back());
            queue.pop_back();
            HostAudioNode* cur = hostAudioNodeOf(curObj.get());
            if (!cur || std::find(visited.begin(), visited.end(), cur) != visited.end()) continue;
            visited.push_back(cur);
            if (cur->nodeType == AudioNodeType::AudioWorklet) continue;  // routed below

            // Gain, pan and position are live: the path's params go on the
            // voice's LiveSource, which recomputes them whenever one changes
            // and on every tick (host_audio_live.cpp).
            if (cur->nodeType == AudioNodeType::Gain) {
                auto* gn = reinterpret_cast<HostGainNode*>(cur);
                if (gn->gainParam) live.pathGains.push_back(gn->gainParam);
            } else if (cur->nodeType == AudioNodeType::StereoPanner) {
                auto* sp = reinterpret_cast<HostStereoPannerNode*>(cur);
                if (sp->panParam) live.pathPan = sp->panParam;
            } else if (cur->nodeType == AudioNodeType::Panner) {
                auto* pn = reinterpret_cast<HostPannerNode*>(cur);
                for (int i = 0; i < 3; ++i) live.position[i] = pn->positionParams[i];
                live.posWritten = false;
                eng->setVoiceSpatialEnabled(osc->voiceId, true);
                eng->setVoiceSpatialRefDistance(osc->voiceId, pn->refDistance);
                eng->setVoiceSpatialMaxDistance(osc->voiceId, pn->maxDistance);
                eng->setVoiceSpatialRolloff(osc->voiceId, pn->rolloffFactor);
                eng->setVoiceSpatialDistanceModel(osc->voiceId, parseDistanceModel(pn->distanceModel));
            } else {
                engageMasterEffect(*eng, cur, when);
            }

            pushConnectedTargets(curObj.get(), queue, when);
        }

        workletSourceStarted(self.get(), osc->live);
        refreshLiveParams(eng->currentTime());
        eng->startVoice(osc->voiceId, when);
        holdPlayingSource(osc->live, self.get());
        return ev::undefined();
    });

    b.def("stop", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostOscillatorNode* osc = oscOf(self_);
        if (!osc) return ev::undefined();
        if (!osc->started) {
            return throwInvalidStateError("OscillatorNode.stop: the node has not been started");
        }
        if (hasArg(a, 0) && !(numAt(a, 0) >= 0.0)) {
            return ev::throwRangeError("OscillatorNode.stop: when must be a non-negative number");
        }
        osc->stopped = true;
        if (osc->base.offline) {
            osc->stopTime = hasArg(a, 0) ? numAt(a, 0) : osc->frequencyParam->now();
            return ev::undefined();
        }
        auto* eng = getAudioEngine();
        if (eng && osc->voiceId >= 0) {
            double when = hasArg(a, 0) ? numAt(a, 0) : eng->currentTime();
            eng->stopVoice(osc->voiceId, when);
        }
        return ev::undefined();
    });

    b.accessor("voiceId", [](Value self_, std::span<const Value>) {
        HostOscillatorNode* osc = oscOf(self_);
        return ev::fromDouble(osc ? osc->voiceId : -1);
    }, nullptr);

    b.def("setPeriodicWave", 1, [](Value self_, std::span<const Value> a) -> Value {
        HostOscillatorNode* osc = oscOf(self_);
        if (!osc || a.empty()) return ev::undefined();
        HostPeriodicWave* pw = hostPeriodicWaveOf(a[0]);
        if (!pw) return ev::throwTypeError("setPeriodicWave: expected PeriodicWave");
        osc->type = "custom";
        osc->waveReal = pw->real;
        osc->waveImag = pw->imag;
        osc->waveNormalize = !pw->disableNormalization;
        if (osc->base.offline) return ev::undefined();
        auto* eng = getAudioEngine();
        if (eng && osc->voiceId >= 0 && pw->wavetable) {
            eng->setWaveform(osc->voiceId, broaudio::Waveform::Wavetable);
            eng->setVoiceWavetable(osc->voiceId, pw->wavetable);
        }
        return ev::undefined();
    });
}

Value makeOscillatorNodeValue() {
    auto* osc = new HostOscillatorNode();
    osc->base.nodeType = AudioNodeType::Oscillator;

    const bool offline = offlineCreationClock() != nullptr;
    auto* eng = offline ? nullptr : getAudioEngine();
    if (eng) {
        osc->voiceId = eng->createVoice();
        eng->setWaveform(osc->voiceId, broaudio::Waveform::Sine);
        eng->setFrequency(osc->voiceId, 440.0f);
    }

    int voiceId = osc->voiceId;
    osc->frequencyParam = makeAudioParam(AudioParamTarget::VoiceFrequency, voiceId, 440.0f, 0.0f, 24000.0f, 440.0f);
    osc->detuneParam = makeAudioParam(AudioParamTarget::VoiceDetune, voiceId, 0.0f, -153600.0f, 153600.0f, 0.0f);
    osc->panParam = makeAudioParam(AudioParamTarget::VoicePan, voiceId, 0.0f, -1.0f, 1.0f, 0.0f);
    osc->gainParam = makeAudioParam(AudioParamTarget::Gain, voiceId, 1.0f, 0.0f, 10.0f, 1.0f);

    // The voice's frequency, gain and pan are functions of these params (and,
    // once started, of the params on its path): live from creation, so a set
    // before start() reaches the voice as one after it does.
    if (!offline) {
        osc->live = std::make_shared<LiveSource>();
        osc->live->kind = LiveSource::Kind::Voice;
        osc->live->id = voiceId;
        osc->live->pitch = osc->frequencyParam;
        osc->live->detune = osc->detuneParam;
        osc->live->ownGain = osc->gainParam;
        osc->live->ownPan = osc->panParam;
        registerLiveSource(osc->live);
    }

    ObjectBuilder b(g_oscillatorNodeClass.make(osc, hostOscillatorDtor));
    b.set("frequency", makeAudioParamValue(osc->frequencyParam));
    b.set("detune", makeAudioParamValue(osc->detuneParam));
    // Beyond Web Audio: the oscillator is a synth voice, so its envelope,
    // pan, pitch bend and gain are params too (audio-api.js).
    b.set("pan", makeAudioParamValue(osc->panParam));
    b.set("attack", makeAudioParamValue(AudioParamTarget::VoiceAttack, voiceId, 0.01f, 0.0f, 60.0f, 0.01f));
    b.set("decay", makeAudioParamValue(AudioParamTarget::VoiceDecay, voiceId, 0.1f, 0.0f, 60.0f, 0.1f));
    b.set("sustain", makeAudioParamValue(AudioParamTarget::VoiceSustain, voiceId, 1.0f, 0.0f, 1.0f, 1.0f));
    b.set("release", makeAudioParamValue(AudioParamTarget::VoiceRelease, voiceId, 0.04f, 0.0f, 60.0f, 0.04f));
    b.set("pitchBend", makeAudioParamValue(AudioParamTarget::VoicePitchBend, voiceId, 0.0f, -24.0f, 24.0f, 0.0f));
    b.set("gain", makeAudioParamValue(osc->gainParam));
    return b.get();
}

void decorateBiquadFilterNodeProto(ObjectBuilder& b) {
    // The filter slot runs while the node is connected; the shared
    // AudioNode.connect/disconnect toggle it (see decorateAudioNodeProto).
    b.accessor("type",
               [](Value self_, std::span<const Value>) {
                   HostBiquadFilterNode* filter = filterOf(self_);
                   if (!filter) return ev::undefined();
                   return ev::fromUtf8(filter->type);
               },
               [](Value self_, std::span<const Value> a) {
                   HostBiquadFilterNode* filter = filterOf(self_);
                   if (!filter || a.empty() || ev::isObject(a[0]) || ev::isUndefined(a[0])) return ev::undefined();
                   std::string t = ev::toUtf8(a[0]);
                   filter->type = t;
                   auto* eng = getAudioEngine();
                   if (eng && filter->slot >= 0) {
                       eng->setFilterType(filter->slot, parseFilterType(t));
                   }
                   return ev::undefined();
               });

    b.def("getFrequencyResponse", 3, [](Value self_, std::span<const Value> a) -> Value {
        HostBiquadFilterNode* filter = filterOf(self_);
        if (!filter || a.size() < 3) return ev::undefined();

        // The params' values now, automation included -- what the slot runs.
        auto* now = getAudioEngine();
        const double t = now ? now->currentTime() : 0.0;
        double f0 = filter->frequencyParam->evaluate(t);
        double Q = filter->qParam->evaluate(t);
        double gainDb = filter->gainParam->evaluate(t);
        double detuneCents = filter->detuneParam->evaluate(t);
        // computedFrequency = frequency * 2^(detune / 1200) (Web Audio).
        if (detuneCents != 0.0) f0 *= std::pow(2.0, detuneCents / 1200.0);

        std::vector<float> freqStorage;
        if (!readFloatArrayArg(a[0], FloatArrayArg::Float32OrPlain,
                               "BiquadFilterNode.getFrequencyResponse: frequencyHz", freqStorage)) {
            return ev::undefined();
        }
        const float* freqs = freqStorage.data();
        const size_t count = freqStorage.size();

        // The outputs are written in place: Float32Arrays only, never another
        // element type written through as floats.
        if (!outArrayArg(a[1], ev::elements::Float32,
                         "BiquadFilterNode.getFrequencyResponse: magResponse", "a Float32Array")) {
            return ev::undefined();
        }
        if (!outArrayArg(a[2], ev::elements::Float32,
                         "BiquadFilterNode.getFrequencyResponse: phaseResponse", "a Float32Array")) {
            return ev::undefined();
        }
        if (count == 0) return ev::undefined();
        ev::TypedArrayInfo magInfo = ev::typedArrayInfo(a[1]);
        ev::TypedArrayInfo phaseInfo = ev::typedArrayInfo(a[2]);

        auto* eng = getAudioEngine();
        int sr = eng ? eng->sampleRate() : 48000;

        // Compute RBJ filter coefficients
        double w0 = 2.0 * M_PI * f0 / sr;
        double alpha = std::sin(w0) / (2.0 * std::max(0.0001, Q));
        double A = std::pow(10.0, gainDb / 40.0);
        double b0 = 1.0, b1 = 0.0, b2 = 0.0, a0 = 1.0, a1 = 0.0, a2 = 0.0;

        std::string type = filter->type;
        if (type == "lowpass") {
            b0 = (1.0 - std::cos(w0)) / 2.0;
            b1 = 1.0 - std::cos(w0);
            b2 = (1.0 - std::cos(w0)) / 2.0;
            a0 = 1.0 + alpha;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha;
        } else if (type == "highpass") {
            b0 = (1.0 + std::cos(w0)) / 2.0;
            b1 = -(1.0 + std::cos(w0));
            b2 = (1.0 + std::cos(w0)) / 2.0;
            a0 = 1.0 + alpha;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha;
        } else if (type == "bandpass") {
            b0 = alpha;
            b1 = 0.0;
            b2 = -alpha;
            a0 = 1.0 + alpha;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha;
        } else if (type == "notch") {
            b0 = 1.0;
            b1 = -2.0 * std::cos(w0);
            b2 = 1.0;
            a0 = 1.0 + alpha;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha;
        } else if (type == "peaking") {
            b0 = 1.0 + alpha * A;
            b1 = -2.0 * std::cos(w0);
            b2 = 1.0 - alpha * A;
            a0 = 1.0 + alpha / A;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha / A;
        } else if (type == "lowshelf") {
            double sqrtA = std::sqrt(A);
            b0 = A * ((A + 1.0) - (A - 1.0) * std::cos(w0) + 2.0 * sqrtA * alpha);
            b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * std::cos(w0));
            b2 = A * ((A + 1.0) - (A - 1.0) * std::cos(w0) - 2.0 * sqrtA * alpha);
            a0 = (A + 1.0) + (A - 1.0) * std::cos(w0) + 2.0 * sqrtA * alpha;
            a1 = -2.0 * ((A - 1.0) + (A + 1.0) * std::cos(w0));
            a2 = (A + 1.0) + (A - 1.0) * std::cos(w0) - 2.0 * sqrtA * alpha;
        } else if (type == "highshelf") {
            double sqrtA = std::sqrt(A);
            b0 = A * ((A + 1.0) + (A - 1.0) * std::cos(w0) + 2.0 * sqrtA * alpha);
            b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * std::cos(w0));
            b2 = A * ((A + 1.0) + (A - 1.0) * std::cos(w0) - 2.0 * sqrtA * alpha);
            a0 = (A + 1.0) - (A - 1.0) * std::cos(w0) + 2.0 * sqrtA * alpha;
            a1 = 2.0 * ((A - 1.0) - (A + 1.0) * std::cos(w0));
            a2 = (A + 1.0) - (A - 1.0) * std::cos(w0) - 2.0 * sqrtA * alpha;
        } else { // allpass
            b0 = 1.0 - alpha;
            b1 = -2.0 * std::cos(w0);
            b2 = 1.0 + alpha;
            a0 = 1.0 + alpha;
            a1 = -2.0 * std::cos(w0);
            a2 = 1.0 - alpha;
        }

        // Normalize by a0
        b0 /= a0; b1 /= a0; b2 /= a0;
        a1 /= a0; a2 /= a0;

        size_t n = std::min({count, static_cast<size_t>(magInfo.elementCount), static_cast<size_t>(phaseInfo.elementCount)});
        float* magOut = reinterpret_cast<float*>(magInfo.data);
        float* phaseOut = reinterpret_cast<float*>(phaseInfo.data);

        for (size_t i = 0; i < n; ++i) {
            double w = 2.0 * M_PI * freqs[i] / sr;
            double cos_w = std::cos(w);
            double sin_w = std::sin(w);
            double cos_2w = std::cos(2.0 * w);
            double sin_2w = std::sin(2.0 * w);

            double num_r = b0 + b1 * cos_w + b2 * cos_2w;
            double num_i = -b1 * sin_w - b2 * sin_2w;
            double den_r = 1.0 + a1 * cos_w + a2 * cos_2w;
            double den_i = -a1 * sin_w - a2 * sin_2w;

            double den_mag2 = den_r * den_r + den_i * den_i;
            if (den_mag2 > 1e-12) {
                double r = (num_r * den_r + num_i * den_i) / den_mag2;
                double im = (num_i * den_r - num_r * den_i) / den_mag2;
                magOut[i] = static_cast<float>(std::sqrt(r * r + im * im));
                phaseOut[i] = static_cast<float>(std::atan2(im, r));
            } else {
                magOut[i] = 1.0f;
                phaseOut[i] = 0.0f;
            }
        }

        return ev::undefined();
    });
}

Value makeBiquadFilterNodeValue() {
    auto* filter = new HostBiquadFilterNode();
    filter->base.nodeType = AudioNodeType::BiquadFilter;

    const bool offline = offlineCreationClock() != nullptr;
    auto* eng = offline ? nullptr : getAudioEngine();
    if (eng) {
        filter->slot = eng->allocateFilterSlot();
        if (filter->slot < 0) {
            delete filter;
            return ev::throwError("No filter slots available");
        }
        // Allocated but off: creating a node does not change the sound. The
        // slot filters the master mix while the node is connected
        // (AudioNode.connect / disconnect toggle it).
        eng->setFilterEnabled(filter->slot, false);
        eng->setFilterType(filter->slot, broaudio::BiquadFilter::Type::Lowpass);
        eng->setFilterFrequency(filter->slot, 350.0f);
        eng->setFilterQ(filter->slot, 1.0f);
        eng->setFilterGain(filter->slot, 0.0f);
    }

    filter->frequencyParam = makeAudioParam(AudioParamTarget::FilterFrequency, filter->slot, 350.0f, 0.0f, 24000.0f, 350.0f);
    filter->detuneParam = makeAudioParam(AudioParamTarget::FilterDetune, filter->slot, 0.0f, -153600.0f, 153600.0f, 0.0f);
    filter->qParam = makeAudioParam(AudioParamTarget::FilterQ, filter->slot, 1.0f, 0.0001f, 1000.0f, 1.0f);
    filter->gainParam = makeAudioParam(AudioParamTarget::FilterGain, filter->slot, 0.0f, -40.0f, 40.0f, 0.0f);

    // The slot's cutoff is the computed frequency, frequency * 2^(detune /
    // 1200), recomputed whenever either param moves (host_audio_live.cpp).
    if (!offline) {
        filter->live = std::make_shared<LiveFilter>();
        filter->live->slot = filter->slot;
        filter->live->frequency = filter->frequencyParam;
        filter->live->detune = filter->detuneParam;
        filter->live->lastFrequency = 350.0f;
        registerLiveFilter(filter->live);
    }

    ObjectBuilder b(g_biquadFilterNodeClass.make(filter, hostBiquadFilterDtor));
    b.set("frequency", makeAudioParamValue(filter->frequencyParam));
    b.set("detune", makeAudioParamValue(filter->detuneParam));
    b.set("Q", makeAudioParamValue(filter->qParam));
    b.set("gain", makeAudioParamValue(filter->gainParam));
    return b.get();
}

} // namespace broaudio::api
