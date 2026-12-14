// `bro.ear.quality(clip, opts?)`: what is wrong with a sound, from the
// signal alone (include/broaudio/ear/quality.h): faults, periodicity,
// aliasing, band balance, roughness, and verdicts in words.

#include "host_audio_internal.h"
#include "host_audio_ear.h"

#include <broaudio/ear/quality.h>

#include <cmath>

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;

void setNum(ObjectBuilder& b, std::string_view name, double d) {
    if (std::isnan(d)) b.set(name, ev::null());
    else b.set(name, ev::fromDouble(d));
}

Value qualityFn(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("bro.ear.quality(clip, opts?): clip is required");
    ev::Persistent clip(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    double rate = 0;
    if (ev::isObject(opts.get())) {
        Value v = ev::getProperty(opts.get(), "sampleRate");
        if (ev::isNumber(v)) rate = ev::toDouble(v);
    }
    ear::Clip c;
    if (!readEarClip(clip.get(), rate, "bro.ear.quality", c)) return ev::undefined();
    const ear::Quality q = ear::quality(c);

    ObjectBuilder r;
    r.set("sampleRate", static_cast<double>(q.sampleRate));
    r.set("duration", q.duration);
    r.set("clippedPercent", q.clippedPercent);
    r.set("flatTopRuns", static_cast<double>(q.flatTopRuns));
    r.set("dcOffset", q.dcOffset);
    {
        ev::Persistent arr(hostArrayOf(q.clickTimes.size(), [&](size_t i) { return ev::fromDouble(q.clickTimes[i]); }));
        r.set("clickTimes", arr.get());
    }
    r.set("voicedPercent", q.voicedPercent);
    r.set("periodicity", q.periodicity);
    setNum(r, "hnrDb", q.hnrDb);
    setNum(r, "f0Hz", q.f0Hz);
    r.set("noisePercent", q.noisePercent);
    setNum(r, "aliasDb", q.aliasDb);
    setNum(r, "aliasContrastDb", q.aliasContrastDb);
    r.set("aliasSpread", q.aliasSpread);
    r.set("steadyFrames", static_cast<double>(q.steadyFrames));
    {
        ObjectBuilder b;
        b.set("lowDb", q.bands.lowDb);
        b.set("midDb", q.bands.midDb);
        b.set("presenceDb", q.bands.presenceDb);
        b.set("airDb", q.bands.airDb);
        r.set("bands", b.get());
    }
    r.set("roughness", q.roughness);
    {
        ev::Persistent arr(hostArrayOf(q.verdicts.size(), [&](size_t i) { return ev::fromUtf8(q.verdicts[i]); }));
        r.set("verdicts", arr.get());
    }
    r.set("text", ev::fromUtf8(q.text));
    return r.get();
}

} // namespace

void registerEarQuality(ObjectBuilder& ear) {
    ear.def("quality", 2, qualityFn);
}

} // namespace broaudio::api
