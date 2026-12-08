// bro.ear.reference() and bro.ear.check(): the impact reference
// (include/broaudio/reference/impact.h) and the event-against-event
// comparison (include/broaudio/ear/check.h) for scripts.
//
// reference(spec) simulates a solid sphere (or, with shape 'box', a
// rectangular solid: include/broaudio/reference/box.h) dropped onto a floor
// and returns the pressure at an observer as a clip every bro.ear function
// takes, with its parts (the rigid stop and the modes), the contact force,
// each contact and mode, the closed-form predictions and notes on what was
// assumed.
// check(clip, reference, opts?) takes a clip or a reference() result as the
// reference.

#include "host_audio_ear.h"
#include "host_audio_internal.h"

#include <broaudio/ear/check.h>
#include <broaudio/ear/cues.h>
#include <broaudio/reference/box.h>
#include <broaudio/reference/impact.h>

#include <cmath>

namespace broaudio::api {

namespace {

namespace ear = broaudio::ear;
namespace ref = broaudio::reference;

bool num(Value obj, std::string_view name, double& out) {
    if (!ev::isObject(obj)) return false;
    Value v = ev::getProperty(obj, name);
    if (!ev::isNumber(v)) return false;
    const double d = ev::toDouble(v);
    if (!std::isfinite(d)) return false;
    out = d;
    return true;
}

void setNum(ObjectBuilder& o, std::string_view name, double v) {
    if (std::isfinite(v)) o.set(name, v);
    else o.setNull(name);
}

// A material: a name, or {name?, youngPa, poisson, density, lossFactor, yieldPa}
// (a name fills the fields not given).
bool readMaterial(Value v, const char* who, const char* field, ref::Material& out) {
    ev::Persistent root(v);
    if (ev::isString(root.get())) {
        const std::string name = ev::toUtf8(root.get());
        if (!ref::namedMaterial(name, out)) {
            std::string known;
            for (const std::string& n : ref::materialNames()) known += (known.empty() ? "" : ", ") + n;
            ev::throwTypeError(std::string(who) + ": unknown " + field + " material '" + name + "' (known: " + known + ")");
            return false;
        }
        return true;
    }
    if (!ev::isObject(root.get())) {
        ev::throwTypeError(std::string(who) + ": " + field + " must be a material name or object");
        return false;
    }
    Value nv = ev::getProperty(root.get(), "name");
    if (ev::isString(nv)) {
        const std::string name = ev::toUtf8(nv);
        if (!ref::namedMaterial(name, out)) out.name = name;
    } else {
        out.name = "custom";
    }
    num(root.get(), "youngPa", out.youngPa);
    num(root.get(), "poisson", out.poisson);
    num(root.get(), "density", out.density);
    num(root.get(), "lossFactor", out.lossFactor);
    num(root.get(), "yieldPa", out.yieldPa);
    return true;
}

Value materialValue(const ref::Material& m) {
    ObjectBuilder o;
    o.set("name", m.name);
    o.set("youngPa", m.youngPa);
    o.set("poisson", m.poisson);
    o.set("density", m.density);
    o.set("lossFactor", m.lossFactor);
    o.set("yieldPa", m.yieldPa);
    return o.get();
}

// spec[name] as exactly n finite numbers; false (no throw) when absent, a
// TypeError when malformed.
bool numArray(Value obj, std::string_view name, size_t n, double* out, const char* who, bool& threw) {
    threw = false;
    Value v = ev::getProperty(obj, name);
    if (ev::isUndefined(v)) return false;
    ev::Persistent root(v);
    if (!ev::isObject(root.get()) ||
        static_cast<size_t>(ev::toDouble(ev::getProperty(root.get(), "length"))) != n) {
        threw = true;
        ev::throwTypeError(std::string(who) + ": spec." + std::string(name) + " must be an array of " +
                           std::to_string(n) + " numbers");
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        Value e = ev::getElement(root.get(), static_cast<uint32_t>(i));
        const double d = ev::isNumber(e) ? ev::toDouble(e) : NAN;
        if (!std::isfinite(d)) {
            threw = true;
            ev::throwTypeError(std::string(who) + ": spec." + std::string(name) + " must hold finite numbers");
            return false;
        }
        out[i] = d;
    }
    return true;
}

Value resultValue(const ref::ImpactReference& r, const ref::Material& body, const ref::Material& floor,
                  const char* shape);

// The box form of reference(spec): shape 'box' and size [lx, ly, lz].
Value referenceBox(Value specV, const char* who) {
    ev::Persistent spec(specV);
    for (const char* sphereOnly : {"radius"}) {
        if (!ev::isUndefined(ev::getProperty(spec.get(), sphereOnly))) {
            return ev::throwTypeError(std::string(who) + ": spec." + sphereOnly + " is for spheres; a box takes size");
        }
    }
    ref::BoxDrop d;
    {
        Value mv = ev::getProperty(spec.get(), "material");
        if (ev::isUndefined(mv)) return ev::throwTypeError(std::string(who) + ": spec.material is required");
        if (!readMaterial(mv, who, "material", d.body)) return ev::undefined();
        Value fv = ev::getProperty(spec.get(), "floor");
        if (ev::isUndefined(fv)) ref::namedMaterial("concrete", d.floor);
        else if (!readMaterial(fv, who, "floor", d.floor)) return ev::undefined();
    }
    bool threw = false;
    if (!numArray(spec.get(), "size", 3, d.size.data(), who, threw)) {
        if (threw) return ev::undefined();
        return ev::throwTypeError(std::string(who) + ": spec.size [lx, ly, lz] (m) is required for a box");
    }
    const bool hasQuat = numArray(spec.get(), "orientation", 4, d.orientation.data(), who, threw);
    if (threw) return ev::undefined();
    double deg[3];
    if (numArray(spec.get(), "rotationDeg", 3, deg, who, threw)) {
        if (hasQuat) return ev::throwTypeError(std::string(who) + ": give orientation or rotationDeg, not both");
        d.orientation = ref::boxOrientationDeg(deg[0], deg[1], deg[2]);
    }
    if (threw) return ev::undefined();
    numArray(spec.get(), "angularVelocity", 3, d.angularVelocity.data(), who, threw);
    if (threw) return ev::undefined();
    double v;
    num(spec.get(), "mass", d.mass);
    num(spec.get(), "speed", d.speed);
    num(spec.get(), "dropHeight", d.dropHeight);
    num(spec.get(), "restitution", d.restitution);
    num(spec.get(), "edgeRadius", d.edgeRadius);
    num(spec.get(), "edgeSpacing", d.edgeSpacing);
    num(spec.get(), "maxContactTime", d.maxContactTime);
    if (num(spec.get(), "maxImpacts", v)) d.maxImpacts = static_cast<int>(std::clamp(v, 1.0, 1000.0));
    if (num(spec.get(), "maxModes", v)) d.maxModes = static_cast<int>(std::clamp(v, 0.0, 100000.0));
    num(spec.get(), "duration", d.duration);
    if (num(spec.get(), "sampleRate", v)) d.sampleRate = static_cast<int>(std::lround(v));
    num(spec.get(), "maxModeHz", d.maxModeHz);
    {
        Value ov = ev::getProperty(spec.get(), "observer");
        if (ev::isObject(ov)) {
            ev::Persistent o(ov);
            num(o.get(), "distance", d.observerDistance);
            num(o.get(), "elevationDeg", d.observerElevationDeg);
            num(o.get(), "azimuthDeg", d.observerAzimuthDeg);
        }
        Value mv = ev::getProperty(spec.get(), "floorMirror");
        if (ev::isBool(mv)) d.floorMirror = ev::toBool(mv);
    }
    ref::ImpactReference r;
    std::string err;
    if (!ref::boxDrop(d, r, &err)) return ev::throwRangeError(std::string(who) + ": " + err);
    ev::Persistent res(resultValue(r, d.body, d.floor, "box"));
    ev::Persistent size(hostArrayOf(3, [&](size_t i) { return ev::fromDouble(d.size[i]); }));
    ev::setProperty(res.get(), "size", size.get());
    return res.get();
}

Value referenceFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.reference";
    if (a.empty() || !ev::isObject(a[0])) return ev::throwTypeError(std::string(who) + "(spec): a spec object is required");
    ev::Persistent spec(a[0]);
    Value shapeV = ev::getProperty(spec.get(), "shape");
    if (ev::isString(shapeV) && ev::toUtf8(shapeV) == "box") return referenceBox(spec.get(), who);
    if (!ev::isUndefined(shapeV) && !(ev::isString(shapeV) && ev::toUtf8(shapeV) == "sphere")) {
        return ev::throwTypeError(std::string(who) + ": shape must be 'sphere' or 'box'");
    }
    for (const char* boxOnly : {"size", "orientation", "rotationDeg", "angularVelocity", "edgeRadius", "edgeSpacing",
                                "maxContactTime"}) {
        if (!ev::isUndefined(ev::getProperty(spec.get(), boxOnly))) {
            return ev::throwTypeError(std::string(who) + ": spec." + boxOnly + " is for shape 'box'");
        }
    }
    ref::SphereDrop d;
    {
        Value mv = ev::getProperty(spec.get(), "material");
        if (ev::isUndefined(mv)) return ev::throwTypeError(std::string(who) + ": spec.material is required");
        if (!readMaterial(mv, who, "material", d.sphere)) return ev::undefined();
        Value fv = ev::getProperty(spec.get(), "floor");
        if (ev::isUndefined(fv)) ref::namedMaterial("concrete", d.floor);
        else if (!readMaterial(fv, who, "floor", d.floor)) return ev::undefined();
    }
    double v;
    if (!num(spec.get(), "radius", d.radius)) return ev::throwTypeError(std::string(who) + ": spec.radius (m) is required");
    num(spec.get(), "mass", d.mass);
    num(spec.get(), "speed", d.speed);
    num(spec.get(), "dropHeight", d.dropHeight);
    num(spec.get(), "restitution", d.restitution);
    if (num(spec.get(), "maxImpacts", v)) d.maxImpacts = static_cast<int>(std::clamp(v, 1.0, 1000.0));
    if (num(spec.get(), "maxModes", v)) d.maxModes = static_cast<int>(std::clamp(v, 0.0, 100000.0));
    num(spec.get(), "duration", d.duration);
    if (num(spec.get(), "sampleRate", v)) d.sampleRate = static_cast<int>(std::lround(v));
    num(spec.get(), "maxModeHz", d.maxModeHz);
    {
        Value ov = ev::getProperty(spec.get(), "observer");
        if (ev::isObject(ov)) {
            ev::Persistent o(ov);
            num(o.get(), "distance", d.observerDistance);
            num(o.get(), "elevationDeg", d.observerElevationDeg);
        }
        Value mv = ev::getProperty(spec.get(), "floorMirror");
        if (ev::isBool(mv)) d.floorMirror = ev::toBool(mv);
    }

    ref::ImpactReference r;
    std::string err;
    if (!ref::sphereDrop(d, r, &err)) return ev::throwRangeError(std::string(who) + ": " + err);
    return resultValue(r, d.sphere, d.floor, "sphere");
}

Value resultValue(const ref::ImpactReference& r, const ref::Material& body, const ref::Material& floor,
                  const char* shape) {
    auto clipOf = [&](const std::vector<float>& s, int rate) {
        ear::Clip c;
        c.samples = s;
        c.sampleRate = rate;
        return earClipValue(c);
    };
    ObjectBuilder out;
    out.set("shape", std::string(shape));
    {
        ev::Persistent p(clipOf(r.pressure, r.sampleRate));
        out.set("pressure", p.get());
        ev::Persistent rg(clipOf(r.rigid, r.sampleRate));
        out.set("rigid", rg.get());
        ev::Persistent md(clipOf(r.modal, r.sampleRate));
        out.set("modal", md.get());
        ev::Persistent f(clipOf(r.force, static_cast<int>(r.forceRate)));
        out.set("force", f.get());
    }
    out.set("sampleRate", static_cast<double>(r.sampleRate));
    out.set("peakPa", r.peakPa);
    out.set("peakSplDb", r.peakSplDb);
    out.set("rigidEnergyShare", r.rigidEnergyShare);
    out.set("massUsed", r.massUsed);
    out.set("speedUsed", r.speedUsed);
    {
        ev::Persistent m(materialValue(body));
        out.set("material", m.get());
        ev::Persistent f(materialValue(floor));
        out.set("floor", f.get());
    }
    {
        ev::Persistent arr(hostArrayOf(r.contacts.size(), [&](size_t i) {
            const ref::Contact& c = r.contacts[i];
            ObjectBuilder o;
            o.set("time", c.time);
            o.set("duration", c.duration);
            o.set("approachSpeed", c.approachSpeed);
            o.set("reboundSpeed", c.reboundSpeed);
            o.set("restitution", c.restitution);
            o.set("peakForce", c.peakForce);
            o.set("maxIndent", c.maxIndent);
            o.set("contactRadius", c.contactRadius);
            o.set("meanPressure", c.meanPressure);
            o.set("yielded", c.yielded);
            o.set("plasticWork", c.plasticWork);
            o.set("modalEnergy", c.modalEnergy);
            o.set("forceBandHz", c.forceBandHz);
            return o.get();
        }));
        out.set("contacts", arr.get());
    }
    {
        ev::Persistent arr(hostArrayOf(r.modes.size(), [&](size_t i) {
            const ref::ModeResult& m = r.modes[i];
            ObjectBuilder o;
            o.set("degree", static_cast<double>(m.mode.degree));
            o.set("overtone", static_cast<double>(m.mode.overtone));
            o.set("freqHz", m.mode.freqHz);
            o.set("modalMass", m.mode.modalMass);
            o.set("t60", m.t60);
            o.set("energy", m.energy);
            o.set("radiatedPeakPa", m.radiatedPeakPa);
            o.set("radiatedEnergyShare", m.radiatedEnergyShare);
            return o.get();
        }));
        out.set("modes", arr.get());
    }
    {
        const ref::Predictions& p = r.predictions;
        ObjectBuilder o;
        o.set("hertzDuration", p.hertzDuration);
        o.set("hertzPeakForce", p.hertzPeakForce);
        o.set("hertzMeanPressure", p.hertzMeanPressure);
        o.set("yieldSpeed", p.yieldSpeed);
        o.set("effectiveModulus", p.effectiveModulus);
        o.set("materialMass", p.materialMass);
        o.set("massRatio", p.massRatio);
        o.set("lowestModeHz", p.lowestModeHz);
        o.set("contactToModePeriod", p.contactToModePeriod);
        out.set("predictions", o.get());
    }
    {
        ev::Persistent arr(hostArrayOf(r.notes.size(), [&](size_t i) { return ev::fromUtf8(r.notes[i]); }));
        out.set("notes", arr.get());
    }
    out.set("text", r.text);
    return out.get();
}

Value checkFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.check";
    if (a.size() < 2) return ev::throwTypeError(std::string(who) + "(clip, reference, opts?): two clips are required");
    ev::Persistent clipV(a[0]);
    ev::Persistent refV(a[1]);
    ev::Persistent opts(a.size() > 2 ? a[2] : ev::undefined());
    double rate = 0;
    num(opts.get(), "sampleRate", rate);
    ear::CheckOptions o;
    double v;
    if (num(opts.get(), "clipEvent", v)) o.clipEvent = static_cast<int>(v);
    if (num(opts.get(), "referenceEvent", v)) o.referenceEvent = static_cast<int>(v);

    ear::Clip clip, reference;
    if (!readEarClip(clipV.get(), rate, who, clip)) return ev::undefined();
    // A reference() result: its pressure is the reference, and its notes come along.
    Value refClip = refV.get();
    Value pressure = ev::isObject(refV.get()) ? ev::getProperty(refV.get(), "pressure") : ev::undefined();
    ev::Persistent pressureRoot(pressure);
    if (ev::isObject(pressure)) refClip = pressureRoot.get();
    if (!readEarClip(refClip, rate, who, reference)) return ev::undefined();

    const ear::CheckReport rep = ear::check(clip, reference, o);
    ObjectBuilder out;
    {
        ev::Persistent arr(hostArrayOf(rep.findings.size(), [&](size_t i) {
            const ear::Finding& f = rep.findings[i];
            ObjectBuilder fo;
            fo.set("feature", f.feature);
            setNum(fo, "clip", f.clip);
            setNum(fo, "reference", f.reference);
            setNum(fo, "difference", f.difference);
            setNum(fo, "severity", f.severity);
            fo.set("audible", std::fabs(f.severity) >= 1.0);
            fo.set("message", f.message);
            return fo.get();
        }));
        out.set("findings", arr.get());
    }
    out.set("audible", static_cast<double>(rep.audible));
    std::string text = rep.text;
    if (ev::isObject(pressure)) {
        Value notes = ev::getProperty(refV.get(), "notes");
        if (ev::isObject(notes)) {
            ev::Persistent nr(notes);
            const uint32_t n = saturateU32(ev::toDouble(ev::getProperty(nr.get(), "length")));
            for (uint32_t i = 0; i < n; ++i) {
                Value s = ev::getElement(nr.get(), i);
                if (ev::isString(s)) text += "reference note: " + ev::toUtf8(s) + "\n";
            }
        }
    }
    out.set("text", text);
    out.set("clipTranscript", rep.clip.text);
    out.set("referenceTranscript", rep.reference.text);
    return out.get();
}

Value cuesFn(Value, std::span<const Value> a) {
    const char* who = "bro.ear.cues";
    if (a.empty()) return ev::throwTypeError(std::string(who) + "(clip, opts?): a clip is required");
    ev::Persistent clipV(a[0]);
    ev::Persistent opts(a.size() > 1 ? a[1] : ev::undefined());
    double rate = 0;
    num(opts.get(), "sampleRate", rate);
    ear::Clip clip;
    if (!readEarClip(clipV.get(), rate, who, clip)) return ev::undefined();
    const ear::Cues c = ear::cues(clip);
    ObjectBuilder out;
    {
        ev::Persistent arr(hostArrayOf(c.partials.size(), [&](size_t i) {
            const ear::PartialLoss& p = c.partials[i];
            ObjectBuilder po;
            setNum(po, "freqHz", p.freqHz);
            setNum(po, "t60", p.t60);
            setNum(po, "lossFactor", p.lossFactor);
            setNum(po, "levelDb", p.levelDb);
            return po.get();
        }));
        out.set("partials", arr.get());
    }
    setNum(out, "lossFactor", c.lossFactor);
    out.set("material", c.material);
    setNum(out, "resonantShare", c.resonantShare);
    out.set("resonanceBands", static_cast<double>(c.resonanceBands));
    {
        ev::Persistent arr(hostArrayOf(c.resonanceHz.size(), [&](size_t i) { return ev::fromDouble(c.resonanceHz[i]); }));
        out.set("resonanceHz", arr.get());
    }
    {
        ev::Persistent arr(hostArrayOf(c.formants.size(), [&](size_t i) {
            ObjectBuilder fo;
            setNum(fo, "freqHz", c.formants[i].freqHz);
            setNum(fo, "prominenceDb", c.formants[i].prominenceDb);
            return fo.get();
        }));
        out.set("formants", arr.get());
    }
    setNum(out, "glideOctaves", c.glideOctaves);
    setNum(out, "glideStartHz", c.glideStartHz);
    setNum(out, "glideEndHz", c.glideEndHz);
    {
        ev::Persistent arr(hostArrayOf(c.bounces.size(), [&](size_t i) {
            const ear::Bounce& b = c.bounces[i];
            ObjectBuilder bo;
            setNum(bo, "time", b.time);
            setNum(bo, "peakDb", b.peakDb);
            setNum(bo, "gapBefore", b.gapBefore);
            setNum(bo, "impliedSpeed", b.impliedSpeed);
            setNum(bo, "impliedHeight", b.impliedHeight);
            setNum(bo, "levelChangeDb", b.levelChangeDb);
            setNum(bo, "expectedChangeDb", b.expectedChangeDb);
            return bo.get();
        }));
        out.set("bounces", arr.get());
    }
    setNum(out, "impliedRestitution", c.impliedRestitution);
    setNum(out, "bounceMismatchDb", c.bounceMismatchDb);
    out.set("text", c.text);
    return out.get();
}

} // namespace

void registerEarReference(ObjectBuilder& ear) {
    ear.def("reference", 1, referenceFn);
    ear.def("check", 3, checkFn);
    ear.def("cues", 2, cuesFn);
}

} // namespace broaudio::api
