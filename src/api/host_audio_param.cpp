#include "host_audio_internal.h"
#include "embed/embed_bind.h"
#include <algorithm>
#include <cmath>

namespace broaudio::api {

HostClass g_audioParamClass;

void hostAudioParamDtor(void* p) {
    delete static_cast<HostAudioParamHandle*>(p);
}

static HostAudioParamHandle* paramHandleOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* h = static_cast<HostAudioParamHandle*>(g_audioParamClass.unwrap(v));
    if (!h || h->tag != kHostAudioParamTag) return nullptr;
    return h;
}

HostAudioParam* hostAudioParamOf(Value v) {
    HostAudioParamHandle* h = paramHandleOf(v);
    return h ? h->param.get() : nullptr;
}

ParamRef hostAudioParamRef(Value v) {
    HostAudioParamHandle* h = paramHandleOf(v);
    return h ? h->param : nullptr;
}

float HostAudioParam::evaluate(double t) const {
    if (timeline.empty()) return std::clamp(value, minValue, maxValue);
    return std::clamp(paramSegmentAt(value, timeline, t).at(t), minValue, maxValue);
}

double HostAudioParam::now() const {
    if (graph) return graph->now();
    auto* e = existingAudioEngine();
    return e ? e->currentTime() : 0.0;
}

// How far back the renderer may still be asked for a value.
constexpr double kSettledSeconds = 0.1;

// Keeps the points in order, a later call after an earlier one of the same time,
// and lets go of those that say nothing about now any more. A point in the past
// counts from now.
void HostAudioParam::insert(ParamTimelineEvent e) {
    const double t = now();
    e.time = std::max(e.time, t);
    size_t settled = 0;
    for (size_t i = 0; i < timeline.size() && timeline[i].time <= t; ++i)
        if (timeline[i].type != ParamEventType::SetTarget && timeline[i].type != ParamEventType::SetValueCurve) settled = i;
    timeline.erase(timeline.begin(), timeline.begin() + static_cast<std::ptrdiff_t>(settled));
    // A value that only ever glides on (setTargetAtTime() once a frame) never
    // has such a point: what came before the last glide well under way becomes
    // the value that one began from.
    size_t glide = 0;
    for (size_t i = 0; i < timeline.size() && timeline[i].time < t - kSettledSeconds; ++i) glide = i;
    if (glide > 1 && timeline[glide].type == ParamEventType::SetTarget) {
        const auto upTo = timeline.begin() + static_cast<std::ptrdiff_t>(glide);
        const double at = timeline[glide].time;
        ParamTimelineEvent from;
        from.time = at;
        from.value = paramSegmentAt(value, std::vector<ParamTimelineEvent>(timeline.begin(), upTo), at).at(at);
        timeline.erase(timeline.begin() + 1, upTo);
        timeline.front() = std::move(from);
    }
    const auto it = std::upper_bound(timeline.begin(), timeline.end(), e.time,
                                     [](double t, const ParamTimelineEvent& o) { return t < o.time; });
    timeline.insert(it, std::move(e));
}

// What a first ramp starts from: the value now.
void HostAudioParam::anchor() {
    if (timeline.empty()) addSetValue(value, now());
}

// NotSupportedError for a point inside a curve.
void HostAudioParam::requireOutsideCurves(double time) const {
    const double at = std::max(time, now());
    for (const ParamTimelineEvent& e : timeline)
        if (e.type == ParamEventType::SetValueCurve && at >= e.time && at < e.end())
            throwNotSupportedError("AudioParam: a setValueCurveAtTime() is under way at that time");
}

void HostAudioParam::addSetValue(float val, double startTime) {
    ParamTimelineEvent e;
    e.time = startTime;
    e.value = val;
    insert(std::move(e));
}

void HostAudioParam::addLinearRamp(float val, double endTime) {
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::LinearRamp;
    e.time = endTime;
    e.value = val;
    insert(std::move(e));
}

void HostAudioParam::addExponentialRamp(float val, double endTime) {
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::ExponentialRamp;
    e.time = endTime;
    e.value = val;
    insert(std::move(e));
}

void HostAudioParam::addSetTarget(float target, double startTime, float timeConstant) {
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::SetTarget;
    e.time = startTime;
    e.value = target;
    e.timeConstant = timeConstant;
    insert(std::move(e));
}

void HostAudioParam::addSetValueCurve(const float* data, size_t count, double startTime, double duration) {
    ParamTimelineEvent e;
    e.type = ParamEventType::SetValueCurve;
    e.time = startTime;
    e.duration = duration;
    e.curve.assign(data, data + count);
    insert(std::move(e));
}

// Also a curve that is under way at that time.
void HostAudioParam::cancelScheduledValues(double cancelTime) {
    const double at = std::max(cancelTime, now());
    std::erase_if(timeline, [&](const ParamTimelineEvent& e) {
        return e.time >= at || (e.type == ParamEventType::SetValueCurve && at < e.end());
    });
}

// What was under way goes on up to that time, a ramp along the line it was on, a
// curve along its own.
void HostAudioParam::cancelAndHoldAtTime(double cancelTime) {
    const double at = std::max(cancelTime, now());
    std::erase_if(timeline, [&](const ParamTimelineEvent& e) { return e.type == ParamEventType::SetValueCurve && e.time >= at; });
    for (ParamTimelineEvent& e : timeline) {
        if (e.type != ParamEventType::SetValueCurve || at >= e.end()) continue;
        e.cut = at;
        std::erase_if(timeline, [&](const ParamTimelineEvent& later) { return later.time > at; });
        return;
    }
    ParamTimelineEvent hold;
    hold.time = at;
    hold.value = paramSegmentAt(value, timeline, at).at(at);
    const auto later = std::upper_bound(timeline.begin(), timeline.end(), at,
                                        [](double t, const ParamTimelineEvent& e) { return t < e.time; });
    if (later != timeline.end() && (later->type == ParamEventType::LinearRamp || later->type == ParamEventType::ExponentialRamp))
        hold.type = later->type;
    timeline.erase(later, timeline.end());
    if (!timeline.empty() || hold.type != ParamEventType::SetValue) insert(std::move(hold));
}

// `value = val`: with a timeline, a point of it now.
void setAudioParamValue(const ParamRef& p, float val) {
    val = std::clamp(val, p->minValue, p->maxValue);
    if (p->timeline.empty()) {
        p->value = val;
    } else {
        p->requireOutsideCurves(p->now());
        p->addSetValue(val, p->now());
    }
    if (p->graph) p->graph->paramChanged(p);
}

static void paramTimelineChanged(const ParamRef& p) {
    if (p->graph) p->graph->paramChanged(p);
}

double HostAudioParamHandle::valueGet() const noexcept {
    if (!param) return 0.0;
    if (param->timeline.empty()) return static_cast<double>(param->value);
    return static_cast<double>(param->evaluate(param->now()));
}

void HostAudioParamHandle::valueSet(double v) {
    if (!std::isfinite(v) || std::abs(v) > kMostFloat) ev::throwTypeError("AudioParam.value must be a finite number");
    if (param) setAudioParamValue(param, static_cast<float>(v));
}

static ParamRef paramArg(Value self, std::span<const Value> a, size_t needed) {
    ParamRef p = hostAudioParamRef(self);
    if (!p) ev::throwTypeError("AudioParam: not an AudioParam");
    if (a.size() < needed) ev::throwTypeError("AudioParam: " + std::to_string(needed) + " arguments required");
    return p;
}

static void decorateAudioParamProto(ObjectBuilder& b) {
    b.accessor("automationRate", [](Value self_, std::span<const Value>) -> Value {
        const ParamRef p = hostAudioParamRef(self_);
        return p ? ev::fromUtf8(p->kRate ? "k-rate" : "a-rate") : ev::undefined();
    }, [](Value self_, std::span<const Value> a) -> Value {
        const ParamRef p = hostAudioParamRef(self_);
        const std::string rate = p && !a.empty() ? ev::toUtf8(a[0]) : std::string();
        if (rate != "a-rate" && rate != "k-rate") return ev::undefined();
        if (p->alwaysKRate && rate == "a-rate") {
            return throwInvalidStateError("AudioParam.automationRate: this param is always k-rate");
        }
        p->kRate = rate == "k-rate";
        paramTimelineChanged(p);
        return ev::undefined();
    });

    b.def("setValueAtTime", 2, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 2);
        const float v = floatAt(a, 0, "setValueAtTime: value");
        const double t = timeAt(a, 1, "setValueAtTime: startTime");
        p->requireOutsideCurves(t);
        p->addSetValue(v, t);
        paramTimelineChanged(p);
        return self;
    });

    b.def("linearRampToValueAtTime", 2, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 2);
        const float v = floatAt(a, 0, "linearRampToValueAtTime: value");
        const double t = timeAt(a, 1, "linearRampToValueAtTime: endTime");
        p->requireOutsideCurves(t);
        p->addLinearRamp(v, t);
        paramTimelineChanged(p);
        return self;
    });

    b.def("exponentialRampToValueAtTime", 2, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 2);
        const float v = floatAt(a, 0, "exponentialRampToValueAtTime: value");
        if (v == 0.0f) return ev::throwRangeError("exponentialRampToValueAtTime: value must not be 0");
        const double t = timeAt(a, 1, "exponentialRampToValueAtTime: endTime");
        p->requireOutsideCurves(t);
        p->addExponentialRamp(v, t);
        paramTimelineChanged(p);
        return self;
    });

    b.def("setTargetAtTime", 3, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 3);
        const float target = floatAt(a, 0, "setTargetAtTime: target");
        const double t = timeAt(a, 1, "setTargetAtTime: startTime");
        const double timeConstant = timeAt(a, 2, "setTargetAtTime: timeConstant");
        p->requireOutsideCurves(t);
        p->addSetTarget(target, t, static_cast<float>(timeConstant));
        paramTimelineChanged(p);
        return self;
    });

    b.def("setValueCurveAtTime", 3, [](Value self_, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self_, a, 3);
        // Reading a plain-array curve allocates; the receiver is returned
        // afterwards, so it is rooted first.
        ev::Persistent self(self_);
        const std::vector<double> values = finiteNumbers(a[0], "setValueCurveAtTime: values");
        const std::vector<float> curve(values.begin(), values.end());
        const double t = std::max(timeAt(a, 1, "setValueCurveAtTime: startTime"), p->now());
        const double duration = finiteAt(a, 2, "setValueCurveAtTime: duration");
        if (duration <= 0.0) return ev::throwRangeError("setValueCurveAtTime: duration must be over 0");
        if (curve.size() < 2) return throwInvalidStateError("setValueCurveAtTime: needs 2 values or more");
        p->requireOutsideCurves(t);
        for (const ParamTimelineEvent& e : p->timeline)
            if (e.time > t && e.time < t + duration) {
                return throwNotSupportedError("setValueCurveAtTime: something else is scheduled within that time");
            }
        p->addSetValueCurve(curve.data(), curve.size(), t, duration);
        paramTimelineChanged(p);
        return self.get();
    });

    b.def("cancelScheduledValues", 1, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 1);
        p->cancelScheduledValues(timeAt(a, 0, "cancelScheduledValues: cancelTime"));
        paramTimelineChanged(p);
        return self;
    });

    b.def("cancelAndHoldAtTime", 1, [](Value self, std::span<const Value> a) -> Value {
        const ParamRef p = paramArg(self, a, 1);
        p->cancelAndHoldAtTime(timeAt(a, 0, "cancelAndHoldAtTime: cancelTime"));
        paramTimelineChanged(p);
        return self;
    });
}

void installAudioParamClass() {
    ev::bindClass<HostAudioParamHandle, &g_audioParamClass>(g_audioParamClass, "AudioParam", /*global=*/true)
        .prop<&HostAudioParamHandle::valueGet, &HostAudioParamHandle::valueSet>("value")
        .prop<&HostAudioParamHandle::defaultValueGet>("defaultValue")
        .prop<&HostAudioParamHandle::minValueGet>("minValue")
        .prop<&HostAudioParamHandle::maxValueGet>("maxValue")
        .method<&HostAudioParamHandle::getValueAtTime>("getValueAtTime")
        .decorate(decorateAudioParamProto)
        .install();
}

ParamRef makeAudioParam(float value, float minValue, float maxValue) {
    auto param = std::make_shared<HostAudioParam>();
    param->value = param->defaultValue = value;
    param->minValue = minValue;
    param->maxValue = maxValue;
    return param;
}

Value makeAudioParamValue(const ParamRef& param) {
    auto* h = new HostAudioParamHandle();
    h->param = param;
    return g_audioParamClass.make(h, hostAudioParamDtor);
}

} // namespace broaudio::api
