// AudioContext playback-instance and stream methods, beside the clip
// create/play core in host_audio_clips.cpp: clip introspection (channels,
// waveform), transport on a playing instance (playing, region, rate,
// position, seek), per-instance spatialization and bus routing, and the two
// stream sources (a ring the app pushes samples into, and a worker-decoded
// file). Every method is a thin call into broaudio::Engine.

#include "host_audio_internal.h"
#include <cctype>

namespace broaudio::api {

void registerAudioContextPlayback(ObjectBuilder& b) {
    // ---- Clip introspection ------------------------------------------------
    b.def("getClipChannels", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e && !a.empty() ? e->getClipChannels(i32At(a, 0)) : 0);
    });

    // getClipWaveform(clipId, numBins) -> Float32Array(numBins * 2) of
    // interleaved [min, max] pairs, zero-filled where the engine has nothing
    // (unknown clip, empty clip) so a display can index it unconditionally;
    // undefined for numBins outside 1..1024.
    b.def("getClipWaveform", 2, [](Value, std::span<const Value> a) -> Value {
        auto* e = getAudioEngine();
        if (!e || a.size() < 2) return ev::undefined();
        int clipId = i32At(a, 0);
        int numBins = i32At(a, 1);
        if (numBins <= 0 || numBins > 1024) return ev::undefined();
        std::vector<float> out(static_cast<size_t>(numBins) * 2, 0.0f);
        std::vector<float> wf = e->getClipWaveform(clipId, numBins);
        size_t n = std::min(out.size(), wf.size());
        if (n > 0) std::memcpy(out.data(), wf.data(), n * sizeof(float));
        return makeFloat32Array(out);
    });

    // ---- Transport on a playback instance ----------------------------------
    b.def("setPlaybackPlaying", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackPlaying(i32At(a, 0), boolAt(a, 1));
        return ev::undefined();
    });

    b.def("setPlaybackRegion", 3, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 3) e->setPlaybackRegion(i32At(a, 0), i32At(a, 1), i32At(a, 2));
        return ev::undefined();
    });

    b.def("setPlaybackRate", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackRate(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("getPlaybackPosition", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e && !a.empty() ? e->getPlaybackPosition(i32At(a, 0)) : 0);
    });

    b.def("getPlaybackPositionSeconds", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e && !a.empty() ? e->getPlaybackPositionSeconds(i32At(a, 0)) : 0.0);
    });

    b.def("seekPlayback", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->seekPlayback(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    // ---- Spatialization and routing ----------------------------------------
    b.def("setPlaybackSpatialEnabled", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialEnabled(i32At(a, 0), boolAt(a, 1));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialPosition", 4, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 4) {
            e->setPlaybackSpatialPosition(i32At(a, 0), static_cast<float>(numAt(a, 1)),
                                          static_cast<float>(numAt(a, 2)), static_cast<float>(numAt(a, 3)));
        }
        return ev::undefined();
    });

    b.def("setPlaybackSpatialVelocity", 4, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 4) {
            e->setPlaybackSpatialVelocity(i32At(a, 0), static_cast<float>(numAt(a, 1)),
                                          static_cast<float>(numAt(a, 2)), static_cast<float>(numAt(a, 3)));
        }
        return ev::undefined();
    });

    b.def("setPlaybackSpatialRefDistance", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialRefDistance(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialMaxDistance", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialMaxDistance(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialRolloff", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialRolloff(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialDistanceModel", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialDistanceModel(i32At(a, 0), parseDistanceModel(ev::toUtf8(a[1])));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialOcclusion", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialOcclusion(i32At(a, 0), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setPlaybackEarlyReflections", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (!e || a.empty()) return ev::undefined();
        const int id = i32At(a, 0);
        if (a.size() < 2 || !ev::isObject(a[1])) {
            e->setPlaybackEarlyReflections(id, nullptr, 0);
            return ev::undefined();
        }
        ev::Persistent arr(a[1]);
        const int n = std::clamp(static_cast<int>(ev::toDouble(ev::getProperty(arr.get(), "length"))),
                                 0, kMaxEarlyReflections);
        EarlyReflectionTap taps[kMaxEarlyReflections];
        const float sr = static_cast<float>(e->sampleRate());
        int outN = 0;
        for (int i = 0; i < n; ++i) {
            ev::Persistent item(ev::getElement(arr.get(), static_cast<uint32_t>(i)));
            if (!ev::isObject(item.get())) continue;
            EarlyReflectionTap tap;
            Value vFrames = ev::getProperty(item.get(), "delayFrames");
            Value vSec = ev::getProperty(item.get(), "delaySeconds");
            if (ev::isNumber(vFrames)) tap.delayFrames = static_cast<float>(ev::toDouble(vFrames));
            else if (ev::isNumber(vSec)) tap.delayFrames = static_cast<float>(ev::toDouble(vSec)) * sr;
            Value vL = ev::getProperty(item.get(), "gainL");
            Value vR = ev::getProperty(item.get(), "gainR");
            Value vG = ev::getProperty(item.get(), "gain");
            if (ev::isNumber(vL)) tap.gainL = static_cast<float>(ev::toDouble(vL));
            else if (ev::isNumber(vG)) tap.gainL = static_cast<float>(ev::toDouble(vG));
            if (ev::isNumber(vR)) tap.gainR = static_cast<float>(ev::toDouble(vR));
            else if (ev::isNumber(vG)) tap.gainR = static_cast<float>(ev::toDouble(vG));
            Value vLp = ev::getProperty(item.get(), "lpCoeff");
            if (ev::isNumber(vLp)) tap.lpCoeff = static_cast<float>(ev::toDouble(vLp));
            taps[outN++] = tap;
        }
        e->setPlaybackEarlyReflections(id, taps, outN);
        return ev::undefined();
    });

    b.def("getPlaybackDopplerRatio", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e && !a.empty() ? e->getPlaybackDopplerRatio(i32At(a, 0)) : 1.0);
    });

    // spatialSources(): lock-free snapshot of all active spatialized playbacks
    // (position, velocity, gain, occlusion, HRTF state) for world acoustics & critics.
    b.def("spatialSources", 0, [](Value, std::span<const Value>) -> Value {
        auto* e = getAudioEngine();
        if (!e) return hostArrayOf(0, [](size_t) { return ev::undefined(); });
        const auto list = e->activeSpatialPlaybacks();
        return hostArrayOf(list.size(), [&](size_t i) {
            const auto& pb = list[i];
            ObjectBuilder o;
            o.set("id", static_cast<double>(pb.instanceId));
            o.set("clipId", static_cast<double>(pb.clipId));
            o.set("playing", pb.playing);
            o.set("looping", pb.looping);
            o.set("isSynth", pb.isSynth);
            {
                ev::Persistent p(hostArrayOf(3, [&](size_t k) {
                    return ev::fromDouble(static_cast<double>(pb.pos[k]));
                }));
                o.set("position", p.get());
            }
            {
                ev::Persistent v(hostArrayOf(3, [&](size_t k) {
                    return ev::fromDouble(static_cast<double>(pb.vel[k]));
                }));
                o.set("velocity", v.get());
            }
            o.set("gain", static_cast<double>(pb.gain));
            o.set("occlusion", static_cast<double>(pb.occlusion));
            o.set("refDistance", static_cast<double>(pb.refDistance));
            o.set("maxDistance", static_cast<double>(pb.maxDistance));
            o.set("rolloff", static_cast<double>(pb.rolloff));
            o.set("dopplerRatio", static_cast<double>(pb.dopplerRatio));
            o.set("hrtf", pb.hrtf);
            return o.get();
        });
    });

    b.def("setPlaybackBus", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackBus(i32At(a, 0), i32At(a, 1));
        return ev::undefined();
    });

    // set{Playback,Voice,Bus}Group(id, group): the listener's sound group
    // (music, effects, voice, ambience, interface) a sound belongs to, for
    // its volume and equalizer in the output stage (mix/output_stage.h).
    static constexpr auto groupSetter = [](void (Engine::*set)(int, SoundGroup)) {
        return [set](Value, std::span<const Value> a) -> Value {
            if (a.size() < 2) return ev::throwTypeError("a sound group needs an id and a group name");
            SoundGroup g;
            if (!parseSoundGroup(ev::toUtf8(a[1]), g))
                return ev::throwTypeError("sound group must be 'music', 'effects', 'voice', 'ambience' or 'interface'");
            if (auto* e = getAudioEngine()) (e->*set)(i32At(a, 0), g);
            return ev::undefined();
        };
    };
    b.def("setPlaybackGroup", 2, groupSetter(&Engine::setPlaybackGroup));
    b.def("setVoiceGroup", 2, groupSetter(&Engine::setVoiceGroup));
    b.def("setBusGroup", 2, groupSetter(&Engine::setBusGroup));

    // setPlaybackSend(playbackId, sendBusId, amount, rampSeconds?): aux send
    // from a playback instance, the counterpart of setVoiceSend / setBusSend.
    // The amount ramps linearly when rampSeconds > 0, de-zippered otherwise.
    b.def("setPlaybackSend", 4, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 3) {
            e->setPlaybackSend(i32At(a, 0), i32At(a, 1), static_cast<float>(numAt(a, 2)), rampAt(a, 3));
        }
        return ev::undefined();
    });

    // ---- Physical distance -------------------------------------------------
    // World scale, ISO 9613-1 air absorption and propagation delay; see
    // Engine (engine.h) for the model behind each.
    b.def("setSpatialMetresPerUnit", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setSpatialMetresPerUnit(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setSpatialAirConditions", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2)
            e->setSpatialAirConditions(static_cast<float>(numAt(a, 0)), static_cast<float>(numAt(a, 1)));
        return ev::undefined();
    });

    b.def("setSpatialAirAbsorptionStrength", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setSpatialAirAbsorptionStrength(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialAirAbsorption", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialAirAbsorption(i32At(a, 0), boolAt(a, 1));
        return ev::undefined();
    });

    b.def("setSpatialSpeedOfSound", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setSpatialSpeedOfSound(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setSpatialMaxPropagationDelay", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setSpatialMaxPropagationDelay(static_cast<float>(numAt(a, 0)));
        return ev::undefined();
    });

    b.def("setPlaybackSpatialPropagationDelay", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) e->setPlaybackSpatialPropagationDelay(i32At(a, 0), boolAt(a, 1));
        return ev::undefined();
    });

    b.def("setSpatialPanningModel", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) {
            std::string m = ev::toUtf8(a[0]);
            for (char& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            e->setSpatialPanningModel(m == "hrtf");
        }
        return ev::undefined();
    });

    b.def("getSpatialPanningModel", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromUtf8((e && e->spatialHrtfEnabled()) ? "HRTF" : "equalpower");
    });

    b.def("setPlaybackSpatialHrtf", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && a.size() >= 2) {
            int mode = -1;
            if (!ev::isUndefined(a[1]) && !ev::isNull(a[1])) {
                if (ev::isString(a[1])) {
                    std::string s = ev::toUtf8(a[1]);
                    if (s == "auto" || s == "inherit") mode = -1;
                    else mode = (s == "hrtf" || s == "HRTF" || s == "true") ? 1 : 0;
                } else {
                    mode = ev::toBool(a[1]) ? 1 : 0;
                }
            }
            e->setPlaybackSpatialHrtf(i32At(a, 0), mode);
        }
        return ev::undefined();
    });

    // ---- Compiled voice chains ---------------------------------------------
    // The per-voice chain runs as a brass kernel once its shape is compiled;
    // same samples either way. Off forces the interpreted chain (A/B).
    b.def("setVoiceJitEnabled", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->setVoiceJitEnabled(boolAt(a, 0));
        return ev::undefined();
    });

    b.def("isVoiceJitEnabled", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromBool(e ? e->isVoiceJitEnabled() : false);
    });

    b.def("isVoiceJitAvailable", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromBool(e ? e->isVoiceJitAvailable() : false);
    });

    b.def("getVoiceJitActiveVoices", 0, [](Value, std::span<const Value>) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->voiceJitActiveVoices() : 0);
    });

    // ---- Streams -----------------------------------------------------------
    // createStream(channels = 1, ringFrames = 0) -> playbackId for a live PCM
    // source. ringFrames 0 lets the engine pick (~2 s at the engine rate).
    b.def("createStream", 2, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (!e) return ev::fromDouble(-1);
        int channels = a.size() >= 1 ? i32At(a, 0) : 1;
        int ringFrames = a.size() >= 2 ? i32At(a, 1) : 0;
        return ev::fromDouble(e->createStream(channels, ringFrames));
    });

    // pushStreamSamples(streamId, Float32Array) -> frames written. Samples
    // must be interleaved at the engine sample rate. A non-typed-array
    // second argument is a TypeError, not a silent 0.
    b.def("pushStreamSamples", 2, [](Value, std::span<const Value> a) -> Value {
        auto* e = getAudioEngine();
        if (!e || a.size() < 2) return ev::fromDouble(0);
        int id = i32At(a, 0);
        std::vector<float> samples;
        if (!readFloatArrayArg(a[1], FloatArrayArg::Float32Only, "pushStreamSamples: samples", samples)) {
            return ev::undefined();
        }
        return ev::fromDouble(e->pushStreamSamples(id, samples.data(), static_cast<int>(samples.size())));
    });

    b.def("closeStream", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        if (e && !a.empty()) e->closeStream(i32At(a, 0));
        return ev::undefined();
    });

    // createStreamFromFile(path, options?) -> playbackId. Disk-streamed
    // playback: the file decodes incrementally on a broaudio worker thread
    // into a ring the mixer consumes. Throws with the decode error on
    // failure. options: { ringFrames, prebufferFrames, loop, gain }, each
    // coerced the way a JS number/boolean would be (a string "4096" counts).
    b.def("createStreamFromFile", 2, [](Value, std::span<const Value> a) -> Value {
        auto* e = getAudioEngine();
        if (!e || a.empty() || ev::isUndefined(a[0])) {
            return ev::throwTypeError("createStreamFromFile: file path required");
        }
        std::string path = audioReadPath(ev::toUtf8(a[0]));
        broaudio::FileStreamOptions opts;
        if (a.size() >= 2 && ev::isObject(a[1])) {
            ev::Persistent opt(a[1]);
            auto numberOpt = [&](const char* key, double& out) {
                Value v = ev::getProperty(opt.get(), key);
                if (ev::isUndefined(v) || ev::isObject(v)) return false;
                double d = ev::toDouble(v);
                if (std::isnan(d)) return false;
                out = d;
                return true;
            };
            double d = 0.0;
            if (numberOpt("ringFrames", d)) opts.ringFrames = saturateI32(d);
            if (numberOpt("prebufferFrames", d)) opts.prebufferFrames = saturateI32(d);
            if (numberOpt("gain", d)) opts.gain = static_cast<float>(d);
            Value loop = ev::getProperty(opt.get(), "loop");
            if (!ev::isUndefined(loop)) opts.loop = ev::toBool(loop);
        }
        std::string err;
        int id = e->createStreamFromFile(path.c_str(), opts, &err);
        if (id < 0) {
            return ev::throwError("createStreamFromFile: " + (err.empty() ? std::string("failed to open stream") : err));
        }
        return ev::fromDouble(id);
    });

    b.def("getStreamStats", 1, [](Value, std::span<const Value> a) -> Value {
        auto* e = getAudioEngine();
        if (!e || a.empty()) return ev::null();
        broaudio::StreamStats stats = e->getStreamStats(i32At(a, 0));
        if (!stats.valid) return ev::null();
        ObjectBuilder obj;
        obj.set("decodedFrames", ev::fromDouble(stats.decodedFrames));
        obj.set("playedFrames", ev::fromDouble(stats.playedFrames));
        obj.set("bufferedFrames", ev::fromDouble(stats.bufferedFrames));
        obj.set("underrunFrames", ev::fromDouble(stats.underrunFrames));
        obj.set("finished", ev::fromBool(stats.finished));
        obj.set("buffering", ev::fromBool(stats.buffering));
        obj.set("duration", ev::fromDouble(stats.durationSeconds));
        obj.set("position", ev::fromDouble(stats.positionSeconds));
        return obj.get();
    });

    // getStreamDuration(playbackId) -> seconds; 0 when unknown, for a live
    // stream, or for anything that is not a stream.
    b.def("getStreamDuration", 1, [](Value, std::span<const Value> a) {
        auto* e = getAudioEngine();
        return ev::fromDouble(e && !a.empty() ? e->getStreamDuration(i32At(a, 0)) : 0.0);
    });
}

} // namespace broaudio::api
