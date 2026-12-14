// `bro.ear.decompose(clip, opts?)`: a sound as the parts a SynthGraph is
// built from, and that graph (include/broaudio/ear/decompose.h).

#include "host_audio_internal.h"
#include "host_audio_ear.h"

#include <broaudio/ear/decompose.h>

#include <cmath>
#include <stdexcept>

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;

void setNum(ObjectBuilder& b, std::string_view name, double d) {
    if (std::isnan(d)) b.set(name, ev::null());
    else b.set(name, ev::fromDouble(d));
}

Value pointsValue(const std::vector<ear::DecompPoint>& pts) {
    return hostArrayOf(pts.size(), [&](size_t i) {
        ObjectBuilder o;
        o.set("time", pts[i].time);
        o.set("value", pts[i].value);
        return o.get();
    });
}

Value numbersValue(const std::vector<double>& v) {
    return hostArrayOf(v.size(), [&](size_t i) { return ev::fromDouble(v[i]); });
}

// JSON.parse(text), or null when the realm lacks JSON.
Value parseJson(const std::string& text) {
    ev::GlobalValue g = ev::globalValue("JSON");
    if (!g.found || !ev::isObject(g.value)) return ev::null();
    ev::Persistent obj(g.value);
    ev::Persistent f(ev::getProperty(obj.get(), "parse"));
    ev::Persistent s(ev::fromUtf8(text));
    const Value args[1] = {s.get()};
    ev::CallResult r = ev::call(f.get(), obj.get(), std::span<const Value>(args, 1));
    if (r.thrown) ev::throwValue(r.value);
    return r.value;
}

Value partValue(const ear::DecompPart& p) {
    ObjectBuilder o;
    o.set("kind", ev::fromUtf8(p.kind));
    o.set("energyShare", p.energyShare);
    o.set("onset", p.onset);
    o.set("peakTime", p.peakTime);
    o.set("end", p.end);
    { ev::Persistent a(pointsValue(p.envelope)); o.set("envelope", a.get()); }
    { ev::Persistent a(numbersValue(p.spectrumDb)); o.set("spectrumDb", a.get()); }
    o.set("tiltDbPerOctave", p.tiltDbPerOctave);
    {
        ev::Persistent a(hostArrayOf(p.resonances.size(), [&](size_t i) {
            ObjectBuilder r;
            r.set("hz", p.resonances[i].hz);
            r.set("bandwidthHz", p.resonances[i].bandwidthHz);
            r.set("gainDb", p.resonances[i].gainDb);
            return r.get();
        }));
        o.set("resonances", a.get());
    }
    setNum(o, "f0Hz", p.f0Hz);
    setNum(o, "f0MinHz", p.f0MinHz);
    setNum(o, "f0MaxHz", p.f0MaxHz);
    { ev::Persistent a(pointsValue(p.f0Contour)); o.set("f0Contour", a.get()); }
    setNum(o, "subharmonicDb", p.subharmonicDb);
    setNum(o, "flutterHz", p.flutterHz);
    o.set("flutterDepthDb", p.flutterDepthDb);
    o.set("flutterRegularity", p.flutterRegularity);
    return o.get();
}

Value decomposeFn(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("bro.ear.decompose(clip, opts?): clip is required");
    ev::Persistent clip(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    double rate = 0;
    ear::DecomposeOptions o;
    if (ev::isObject(opts.get())) {
        Value v = ev::getProperty(opts.get(), "sampleRate");
        if (ev::isNumber(v)) rate = ev::toDouble(v);
        v = ev::getProperty(opts.get(), "resynthesize");
        if (ev::isBool(v)) o.resynthesize = ev::toBool(v);
        v = ev::getProperty(opts.get(), "minShare");
        if (ev::isNumber(v)) o.minShare = ev::toDouble(v);
    }
    ear::Clip c;
    if (!readEarClip(clip.get(), rate, "bro.ear.decompose", c)) return ev::undefined();
    ear::Decomposition d;
    try {
        d = ear::decompose(c, o);
    } catch (const std::exception& e) {
        return ev::throwTypeError(std::string("bro.ear.decompose: ") + e.what());
    }

    ObjectBuilder r;
    r.set("sampleRate", static_cast<double>(d.sampleRate));
    r.set("duration", d.duration);
    { ev::Persistent arr(numbersValue(d.bandHz)); r.set("bandHz", arr.get()); }
    {
        ev::Persistent arr(hostArrayOf(d.parts.size(), [&](size_t i) { return partValue(d.parts[i]); }));
        r.set("parts", arr.get());
    }
    if (d.graphJson.empty()) {
        r.set("graph", ev::null());
        r.set("resynthesis", ev::null());
    } else {
        ev::Persistent g(parseJson(d.graphJson));
        r.set("graph", g.get());
        ear::Clip rc;
        rc.sampleRate = d.sampleRate;
        rc.samples = std::move(d.resynthesis);
        ev::Persistent rv(earClipValue(rc));
        r.set("resynthesis", rv.get());
    }
    setNum(r, "explained", d.explained);
    r.set("text", ev::fromUtf8(d.text));
    return r.get();
}

} // namespace

void registerEarDecompose(ObjectBuilder& ear) {
    ear.def("decompose", 2, decomposeFn);
}

} // namespace broaudio::api
