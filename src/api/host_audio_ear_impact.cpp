// bro.ear.readImpact(): the impact reader (include/broaudio/reference/reader.h)
// for scripts. readImpact(clip, opts?) reads an impact sound as the sphere
// drop that would have made it: per quantity a value and an 80% interval in
// natural units, the raw estimates in the reader's (log) units, a misfit
// percentile and a text report.
//
// opts.weights is a reader file (resolved and permission-checked like a clip
// path); without it, the reader in data/ of the
// broaudio tree this was built from (BROAUDIO_IMPACT_READER_DEFAULT). Loaded
// readers are kept per path for the life of the process.

#include "host_audio_ear.h"
#include "host_audio_internal.h"

#include <broaudio/reference/reader.h>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>

#ifndef BROAUDIO_IMPACT_READER_DEFAULT
#define BROAUDIO_IMPACT_READER_DEFAULT ""
#endif

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;
namespace ref = broaudio::reference;

// The reader's labels as quantities in natural units.
struct Quantity {
    const char* label;
    const char* name;
    bool log;
};
constexpr Quantity kQuantities[] = {
    {"logLowestMode", "lowestModeHz", true}, {"logContact", "contactTime", true}, {"logRadius", "radius", true},
    {"logWaveSpeed", "waveSpeed", true},     {"logLoss", "lossFactor", true},     {"logYoung", "youngPa", true},
    {"logMass", "mass", true},               {"restitution", "restitution", false},
    {"modalShare", "ringingShare", false},   {"logSpeed", "speed", true},         {"logEnergy", "energy", true},
};

std::shared_ptr<const ref::ImpactReader> readerAt(const std::string& path, std::string& error) {
    static std::mutex mu;
    static std::map<std::string, std::shared_ptr<const ref::ImpactReader>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second;
    auto r = std::make_shared<ref::ImpactReader>();
    if (!ref::loadImpactReader(path, *r, &error)) return nullptr;
    cache[path] = r;
    return r;
}

Value readImpactFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.readImpact";
    if (a.empty()) return ev::throwTypeError(std::string(who) + "(clip, opts?): a clip is required");
    ev::Persistent clipV(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    double rate = 0;
    std::string path = BROAUDIO_IMPACT_READER_DEFAULT;
    bool levelTrusted = false;
    if (ev::isObject(opts.get())) {
        Value rv = ev::getProperty(opts.get(), "sampleRate");
        if (ev::isNumber(rv)) rate = ev::toDouble(rv);
        Value wv = ev::getProperty(opts.get(), "weights");
        if (ev::isString(wv)) path = audioReadPath(ev::toUtf8(wv));  // resolved and gated like a clip path
        else if (!ev::isUndefined(wv)) return ev::throwTypeError(std::string(who) + ": opts.weights must be a path");
        Value lv = ev::getProperty(opts.get(), "levelTrusted");
        if (ev::isBool(lv)) levelTrusted = ev::toBool(lv);
    }
    if (path.empty()) return ev::throwTypeError(std::string(who) + ": opts.weights (a reader file) is required in this build");
    std::string err;
    const auto reader = readerAt(path, err);
    if (!reader) return ev::throwRangeError(std::string(who) + ": " + err);
    ear::Clip clip;
    if (!readEarClip(clipV.get(), rate, who, clip)) return ev::undefined();

    const ref::ImpactFeatures f = ref::impactFeatures(clip.samples.data(), clip.samples.size(), clip.sampleRate);
    const ref::ImpactReading r = ref::readImpact(*reader, f, levelTrusted);
    ObjectBuilder out;
    out.set("ok", f.ok);
    out.set("misfitPercentile", r.misfitPercentile);
    out.set("levelUsed", r.levelUsed);
    if (f.ok && std::isfinite(f.levelDb)) out.set("levelDb", f.levelDb);
    else out.setNull("levelDb");
    {
        ObjectBuilder q;
        for (const ref::ImpactEstimate& e : r.labels) {
            if (!e.reported || !f.ok) continue;
            for (const Quantity& k : kQuantities) {
                if (e.label != k.label) continue;
                auto nat = [&](double v) { return k.log ? std::exp(v) : v; };
                ObjectBuilder o;
                o.set("value", nat(e.mean));
                o.set("low", nat(e.low));
                o.set("high", nat(e.high));
                ev::Persistent ov(o.get());
                q.set(k.name, ov.get());
            }
        }
        ev::Persistent qv(q.get());
        out.set("quantities", qv.get());
    }
    {
        ev::Persistent arr(hostArrayOf(f.ok ? r.labels.size() : 0, [&](size_t i) {
            const ref::ImpactEstimate& e = r.labels[i];
            ObjectBuilder o;
            o.set("label", e.label);
            o.set("mean", e.mean);
            o.set("sd", e.sd);
            o.set("low", e.low);
            o.set("high", e.high);
            o.set("reported", e.reported);
            return o.get();
        }));
        out.set("labels", arr.get());
    }
    out.set("text", r.text);
    return out.get();
}

} // namespace

void registerEarImpact(ObjectBuilder& ear) { ear.def("readImpact", 2, readImpactFn); }

} // namespace broaudio::api
