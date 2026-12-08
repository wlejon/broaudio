// bro.ear.loudness() and bro.ear.cochleagram(): the hearing models
// (include/broaudio/ear/hearing.h) for scripts. ISO 532-1 loudness (both
// methods) with DIN 45692 sharpness, and the cochleagram picture. Clips are
// read as every bro.ear function reads them (host_audio_ear.h readEarClip);
// a cochleagram's `path` is written like spectrogram's (bro.image's encoder
// when the host has one, else the ear's own PNG writer).

#include "host_audio_ear.h"
#include "host_audio_internal.h"

#include <broaudio/ear/hearing.h>

#include <cmath>
#include <filesystem>

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;

bool num(Value obj, std::string_view name, double& out) {
    if (!ev::isObject(obj)) return false;
    Value v = ev::getProperty(obj, name);
    if (!ev::isNumber(v)) return false;
    const double d = ev::toDouble(v);
    if (!std::isfinite(d)) return false;
    out = d;
    return true;
}

bool str(Value obj, std::string_view name, std::string& out) {
    if (!ev::isObject(obj)) return false;
    Value v = ev::getProperty(obj, name);
    if (!ev::isString(v)) return false;
    out = ev::toUtf8(v);
    return true;
}

bool flag(Value obj, std::string_view name, bool& out) {
    if (!ev::isObject(obj)) return false;
    Value v = ev::getProperty(obj, name);
    if (!ev::isBool(v)) return false;
    out = ev::toBool(v);
    return true;
}

void setNum(ObjectBuilder& o, std::string_view name, double v) {
    if (std::isfinite(v)) o.set(name, v);
    else o.setNull(name);
}

double optRate(Value opts) {
    double r = 0;
    num(opts, "sampleRate", r);
    return r;
}

Value float32Array(const float* p, size_t n) {
    ev::Persistent arr(ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(n)));
    if (n > 0) {
        ev::fillTypedArray(arr.get(), std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(p), n * sizeof(float)));
    }
    return arr.get();
}

// fullScaleDbSpl and field: the calibration both functions take.
bool readLoudnessOptions(Value opts, const char* who, ear::LoudnessOptions& o) {
    double d;
    std::string s;
    if (num(opts, "fullScaleDbSpl", d)) o.fullScaleDbSpl = std::clamp(d, -100.0, 300.0);
    if (str(opts, "field", s)) {
        if (s == "free") o.field = ear::SoundField::Free;
        else if (s == "diffuse") o.field = ear::SoundField::Diffuse;
        else {
            ev::throwTypeError(std::string(who) + ": field must be 'free' or 'diffuse'");
            return false;
        }
    }
    return true;
}

const char* fieldName(ear::SoundField f) { return f == ear::SoundField::Free ? "free" : "diffuse"; }

Value eventValue(const ear::LoudnessEvent& e) {
    ObjectBuilder o;
    o.set("onsetTime", e.onsetTime);
    o.set("endTime", e.endTime);
    o.set("peakTime", e.peakTime);
    setNum(o, "Nmax", e.nMax);
    setNum(o, "LNmax", e.lnMax);
    setNum(o, "sharpness", e.sharpness);
    setNum(o, "riseTime", e.riseTime);
    setNum(o, "fallTime", e.fallTime);
    setNum(o, "decayTime", e.decayTime);
    return o.get();
}

Value loudnessFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.loudness";
    if (a.empty()) return ev::throwTypeError("bro.ear.loudness(clip, opts?): clip is required");
    ev::Persistent clipV(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    ear::Clip clip;
    if (!readEarClip(clipV.get(), optRate(opts.get()), who, clip)) return ev::undefined();
    ear::LoudnessOptions o;
    if (!readLoudnessOptions(opts.get(), who, o)) return ev::undefined();
    double d;
    bool b, withSpecific = false;
    if (num(opts.get(), "timeSkip", d)) o.timeSkip = std::clamp(d, 0.0, 3600.0);
    if (flag(opts.get(), "events", b)) o.events = b;
    flag(opts.get(), "specific", withSpecific);

    const ear::LoudnessReport r = ear::loudness(clip, o);
    ObjectBuilder out;
    out.set("fullScaleDbSpl", r.fullScaleDbSpl);
    out.set("field", fieldName(r.field));
    out.set("duration", r.duration);
    setNum(out, "N", r.n);
    setNum(out, "LN", r.ln);
    setNum(out, "sharpness", r.sharpness);
    out.set("specific", float32Array(r.specific.data(), r.specific.size()));
    {
        ev::Persistent arr(hostArrayOf(r.thirdOctaveDb.size(), [&](size_t i) { return ev::fromDouble(r.thirdOctaveDb[i]); }));
        out.set("thirdOctaveDb", arr.get());
    }
    out.set("timeStep", ear::kLoudnessStep);
    out.set("frames", static_cast<double>(r.frames));
    out.set("envelope", float32Array(r.envelope.data(), r.envelope.size()));
    setNum(out, "Nmax", r.nMax);
    setNum(out, "NmaxTime", r.nMaxTime);
    setNum(out, "LNmax", r.lnMax);
    setNum(out, "N5", r.n5);
    setNum(out, "LN5", r.ln5);
    setNum(out, "sharpnessAtNmax", r.sharpnessAtMax);
    out.set("specificAtNmax", float32Array(r.specificAtMax.data(), r.specificAtMax.size()));
    if (withSpecific) out.set("specificTime", float32Array(r.specificTime.data(), r.specificTime.size()));
    {
        ev::Persistent arr(hostArrayOf(r.events.size(), [&](size_t i) { return eventValue(r.events[i]); }));
        out.set("events", arr.get());
    }
    out.set("text", r.text);
    return out.get();
}

// A single clip, or an array-like of clips?
bool isClipList(Value v) {
    if (!ev::isObject(v) || ev::isTypedArray(v) || ev::isFunction(v)) return false;
    if (hostAudioBufferRef(v)) return false;
    ev::Persistent root(v);
    if (!ev::isUndefined(ev::getProperty(root.get(), "samples"))) return false;
    return ev::isNumber(ev::getProperty(root.get(), "length"));
}

// A clip argument, with a path's file name as its default label.
bool readLabelledClip(Value v, double rate, const char* who, ear::Clip& clip, std::string& label) {
    ev::Persistent root(v);
    if (ev::isString(root.get())) label = std::filesystem::path(ev::toUtf8(root.get())).filename().string();
    return readEarClip(root.get(), rate, who, clip);
}

// bro.image.encodePngFile when the host has it (a real deflate), else the
// ear's own stored-block writer. True when the file was written.
bool writePngFile(const std::string& path, Value data, const ear::CochleagramImage& img) {
    ev::Persistent dataRoot(data);
    ev::GlobalValue broV = ev::globalValue("bro");
    if (broV.found && ev::isObject(broV.value)) {
        ev::Persistent bro(broV.value);
        Value imageV = ev::getProperty(bro.get(), "image");
        if (ev::isObject(imageV)) {
            ev::Persistent image(imageV);
            Value fnV = ev::getProperty(image.get(), "encodePngFile");
            if (ev::isFunction(fnV)) {
                ev::Persistent fn(fnV);
                ev::Persistent pathV(ev::fromUtf8(path));
                const Value args[5] = {pathV.get(), dataRoot.get(), ev::fromDouble(img.width),
                                       ev::fromDouble(img.height), ev::fromDouble(4)};
                ev::CallResult r = ev::call(fn.get(), image.get(), std::span<const Value>(args, 5));
                if (r.thrown) {
                    ev::throwValue(r.value);
                    return false;
                }
                return ev::toBool(r.value);
            }
        }
    }
    return ear::writePng(audioWritePath(path), img.rgba.data(), img.width, img.height);
}

Value cochleagramFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.cochleagram";
    if (a.empty()) return ev::throwTypeError("bro.ear.cochleagram(clipOrClips, opts?): a clip is required");
    ev::Persistent input(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    const double rate = optRate(opts.get());
    std::vector<ear::Clip> clips;
    std::vector<std::string> labels;
    if (isClipList(input.get())) {
        const uint32_t n = saturateU32(ev::toDouble(ev::getProperty(input.get(), "length")));
        if (n == 0 || n > 64) return ev::throwRangeError(std::string(who) + ": between 1 and 64 clips");
        clips.resize(n);
        labels.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            Value e = ev::getElement(input.get(), i);
            if (!readLabelledClip(e, rate, who, clips[i], labels[i])) return ev::undefined();
        }
    } else {
        clips.resize(1);
        labels.resize(1);
        if (!readLabelledClip(input.get(), rate, who, clips[0], labels[0])) return ev::undefined();
    }

    ear::CochleagramOptions o;
    std::string path;
    if (!readLoudnessOptions(opts.get(), who, o.loudness)) return ev::undefined();
    if (ev::isObject(opts.get())) {
        double d;
        std::string s;
        if (num(opts.get(), "width", d)) o.width = static_cast<int>(d);
        if (num(opts.get(), "height", d)) o.height = static_cast<int>(d);
        if (num(opts.get(), "envelopeHeight", d)) o.envelopeHeight = static_cast<int>(d);
        if (num(opts.get(), "logStart", d)) o.logStart = d;
        if (num(opts.get(), "fromOnset", d)) o.fromOnset = d;
        if (num(opts.get(), "maxSpecific", d)) o.maxSpecific = d;
        if (num(opts.get(), "maxLoudness", d)) o.maxLoudness = d;
        if (num(opts.get(), "fontScale", d)) o.fontScale = static_cast<int>(d);
        if (str(opts.get(), "layout", s)) {
            if (s == "stack") o.stacked = true;
            else if (s == "side") o.stacked = false;
            else return ev::throwTypeError(std::string(who) + ": layout must be 'stack' or 'side'");
        }
        if (str(opts.get(), "timeScale", s)) {
            if (s == "linear") o.timeScale = ear::TimeScale::Linear;
            else if (s == "log") o.timeScale = ear::TimeScale::Log;
            else return ev::throwTypeError(std::string(who) + ": timeScale must be 'linear' or 'log'");
        }
        str(opts.get(), "path", path);
        Value lv = ev::getProperty(opts.get(), "labels");
        if (ev::isObject(lv)) {
            ev::Persistent lr(lv);
            const uint32_t n = saturateU32(ev::toDouble(ev::getProperty(lr.get(), "length")));
            for (uint32_t i = 0; i < n && i < labels.size(); ++i) {
                Value e = ev::getElement(lr.get(), i);
                if (ev::isString(e)) labels[i] = ev::toUtf8(e);
            }
        }
    }

    std::vector<const ear::Clip*> ptrs;
    for (const ear::Clip& c : clips) ptrs.push_back(&c);
    const ear::CochleagramImage img = ear::cochleagram(ptrs, labels, o);
    if (img.rgba.empty()) return ev::throwError(std::string(who) + ": nothing to draw (no clip has a sample rate)");

    ev::Persistent data(ev::createTypedArray(ev::elements::Uint8Clamped, static_cast<uint32_t>(img.rgba.size())));
    ev::fillTypedArray(data.get(), std::span<const uint8_t>(img.rgba.data(), img.rgba.size()));
    if (!path.empty() && !writePngFile(path, data.get(), img)) {
        return ev::throwError(std::string(who) + ": could not write " + path);
    }
    ObjectBuilder out;
    out.set("width", static_cast<double>(img.width));
    out.set("height", static_cast<double>(img.height));
    out.set("data", data.get());
    out.set("duration", img.duration);
    out.set("maxSpecific", img.maxSpecific);
    out.set("maxLoudness", img.maxLoudness);
    out.set("fullScaleDbSpl", o.loudness.fullScaleDbSpl);
    out.set("field", fieldName(o.loudness.field));
    {
        ev::Persistent arr(hostArrayOf(img.panels.size(), [&](size_t i) {
            const ear::CochleagramPanel& p = img.panels[i];
            ObjectBuilder po;
            po.set("label", p.label);
            po.set("x", static_cast<double>(p.x));
            po.set("y", static_cast<double>(p.y));
            po.set("width", static_cast<double>(p.width));
            po.set("height", static_cast<double>(p.height));
            po.set("envelopeY", static_cast<double>(p.envelopeY));
            po.set("envelopeHeight", static_cast<double>(p.envelopeHeight));
            po.set("duration", p.duration);
            setNum(po, "Nmax", p.nMax);
            setNum(po, "NmaxTime", p.nMaxTime);
            setNum(po, "N5", p.n5);
            setNum(po, "LNmax", p.lnMax);
            setNum(po, "sharpnessAtNmax", p.sharpnessAtMax);
            return po.get();
        }));
        out.set("panels", arr.get());
    }
    if (!path.empty()) out.set("path", path);
    return out.get();
}

} // namespace

void registerEarHearing(ObjectBuilder& ear) {
    ear.def("loudness", 2, loudnessFn);
    ear.def("cochleagram", 2, cochleagramFn);
}

} // namespace broaudio::api
