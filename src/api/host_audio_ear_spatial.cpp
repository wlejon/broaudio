// `bro.ear.spatial(clip, opts?)`: stereo/binaural spatial analysis preserving
// both channels (never mixes down to mono). Returns ITD, IACC, broadband &
// band-split ILD, Woodworth azimuth, and delay-aligned Mid/Side timbre.

#include "host_audio_internal.h"
#include "host_audio_ear.h"

#include <broaudio/ear/spatial.h>
#include <broaudio/io/audio_file.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;

bool numberProp(Value obj, std::string_view name, double& out) {
    if (!ev::isObject(obj)) return false;
    Value v = ev::getProperty(obj, name);
    if (!ev::isNumber(v)) return false;
    const double d = ev::toDouble(v);
    if (!std::isfinite(d)) return false;
    out = d;
    return true;
}

void setNum(ObjectBuilder& b, std::string_view name, double d) {
    if (std::isnan(d)) b.set(name, ev::null());
    else b.set(name, ev::fromDouble(d));
}

struct MultiChannelClip {
    std::vector<float> interleaved;
    size_t frames = 0;
    int channels = 0;
    int sampleRate = 0;
};

// Reads clip argument preserving all channels (interleaved).
bool readSpatialClip(Value v, double fallbackRate, int fallbackChannels,
                     const char* who, MultiChannelClip& out) {
    ev::Persistent root(v);
    if (ev::isString(root.get())) {
        const std::string given = ev::toUtf8(root.get());
        const std::string path = audioReadPath(given);
        AudioFileData data = loadAudioFile(path.c_str());
        if (!data.valid()) {
            ev::throwError(std::string(who) + ": " +
                           (data.error.empty() ? "could not decode " + given : data.error));
            return false;
        }
        out.interleaved = std::move(data.samples);
        out.frames = static_cast<size_t>(std::max(0, data.numFrames));
        out.channels = std::max(1, data.channels);
        out.sampleRate = data.sampleRate;
        return true;
    }
    if (BufferRef buf = hostAudioBufferRef(root.get())) {
        const int chs = std::max(1, static_cast<int>(buf->channels.size()));
        const size_t n = static_cast<size_t>(std::max(0, buf->length));
        out.interleaved.assign(n * static_cast<size_t>(chs), 0.0f);
        for (int c = 0; c < static_cast<int>(buf->channels.size()); ++c) {
            const auto& ch = buf->channels[static_cast<size_t>(c)];
            for (size_t i = 0; i < ch.size() && i < n; ++i) {
                out.interleaved[i * static_cast<size_t>(chs) + static_cast<size_t>(c)] = ch[i];
            }
        }
        out.frames = n;
        out.channels = chs;
        out.sampleRate = buf->sampleRate;
        return true;
    }
    const std::string what = std::string(who) + ": clip";
    if (ev::isTypedArray(root.get())) {
        std::vector<float> samples;
        if (!readFloatArrayArg(root.get(), FloatArrayArg::Float32Only, what.c_str(), samples)) {
            return false;
        }
        if (!(fallbackRate > 0)) {
            ev::throwTypeError(std::string(who) + ": a bare Float32Array clip needs opts.sampleRate");
            return false;
        }
        const int ch = std::clamp(fallbackChannels > 0 ? fallbackChannels : 1, 1, 64);
        out.frames = samples.size() / static_cast<size_t>(ch);
        out.channels = ch;
        out.sampleRate = static_cast<int>(std::lround(fallbackRate));
        out.interleaved = std::move(samples);
        return true;
    }
    if (ev::isObject(root.get()) && !ev::isFunction(root.get())) {
        Value sv = ev::getProperty(root.get(), "samples");
        if (!ev::isUndefined(sv)) {
            std::vector<float> samples;
            if (!readFloatArrayArg(sv, FloatArrayArg::Float32Only, (what + ".samples").c_str(), samples)) {
                return false;
            }
            double rate = fallbackRate;
            double chans = fallbackChannels > 0 ? static_cast<double>(fallbackChannels) : 1.0;
            numberProp(root.get(), "sampleRate", rate);
            if (!numberProp(root.get(), "channels", chans)) {
                numberProp(root.get(), "numberOfChannels", chans);
            }
            const int ch = std::clamp(static_cast<int>(chans), 1, 64);
            if (!(rate > 0)) {
                ev::throwTypeError(std::string(who) + ": clip.sampleRate must be a positive number");
                return false;
            }
            out.frames = samples.size() / static_cast<size_t>(ch);
            out.channels = ch;
            out.sampleRate = static_cast<int>(std::lround(rate));
            out.interleaved = std::move(samples);
            return true;
        }
    }
    ev::throwTypeError(std::string(who) +
                       ": clip must be a path, an AudioBuffer, {samples, sampleRate, channels?} "
                       "or a Float32Array with opts.sampleRate");
    return false;
}

Value spatialFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.spatial";
    if (a.empty()) return ev::throwTypeError("bro.ear.spatial(clip, opts?): a clip is required");

    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    double rate = 0.0;
    double chans = 0.0;
    ear::SpatialOptions o;
    if (ev::isObject(opts.get())) {
        double d = 0.0;
        if (numberProp(opts.get(), "sampleRate", d)) rate = d;
        if (numberProp(opts.get(), "channels", d)) chans = d;
        if (numberProp(opts.get(), "maxItdSec", d) && d > 0.0) o.maxItdSec = std::clamp(d, 0.0001, 0.01);
        if (numberProp(opts.get(), "headRadiusMeters", d) && d > 0.0) o.headRadiusMeters = d;
        if (numberProp(opts.get(), "speedOfSound", d) && d > 0.0) o.speedOfSound = d;
        if (numberProp(opts.get(), "slices", d)) o.slices = std::clamp(static_cast<int>(d), 0, 128);
    }

    MultiChannelClip clip;
    if (!readSpatialClip(a[0], rate, static_cast<int>(chans), who, clip)) return ev::undefined();

    const ear::SpatialMeasurement m =
        ear::analyzeSpatial(clip.interleaved.data(), clip.frames, clip.channels, clip.sampleRate, o);

    ObjectBuilder r;
    r.set("sampleRate", static_cast<double>(m.sampleRate));
    r.set("channels", static_cast<double>(m.channels));
    r.set("duration", m.duration);
    r.set("leftRmsDb", m.leftRmsDb);
    r.set("rightRmsDb", m.rightRmsDb);
    r.set("itdSec", m.itdSec);
    r.set("iacc", m.iacc);
    r.set("ildDb", m.ildDb);
    r.set("ildLowDb", m.ildLowDb);
    r.set("ildHighDb", m.ildHighDb);
    setNum(r, "azimuthDeg", m.azimuthDeg);
    r.set("azimuthConfidence", m.azimuthConfidence);
    r.set("alignedCentroidHz", m.alignedCentroidHz);
    r.set("highBandShareDb", m.highBandShareDb);
    r.set("sideToMidDb", m.sideToMidDb);
    r.set("combLossDb", m.combLossDb);
    {
        ev::Persistent arr(hostArrayOf(m.timeline.size(), [&](size_t i) {
            const ear::SpatialSlice& s = m.timeline[i];
            ObjectBuilder so;
            so.set("time", s.time);
            so.set("duration", s.duration);
            so.set("rmsDb", s.rmsDb);
            so.set("ildDb", s.ildDb);
            so.set("itdSec", s.itdSec);
            so.set("iacc", s.iacc);
            setNum(so, "azimuthDeg", s.azimuthDeg);
            so.set("alignedCentroidHz", s.alignedCentroidHz);
            return so.get();
        }));
        r.set("timeline", arr.get());
    }
    return r.get();
}

} // namespace

void registerEarSpatial(ObjectBuilder& ear) {
    ear.def("spatial", 2, spatialFn);
}

} // namespace broaudio::api
