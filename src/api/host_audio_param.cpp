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

void HostAudioParam::insert(ParamTimelineEvent e) {
    const auto it = std::upper_bound(timeline.begin(), timeline.end(), e.time,
                                     [](double t, const ParamTimelineEvent& o) { return t < o.time; });
    timeline.insert(it, std::move(e));
}

// What a first ramp starts from: the value now.
void HostAudioParam::anchor() {
    if (timeline.empty()) addSetValue(value, now());
}

void HostAudioParam::addSetValue(float val, double startTime) {
    if (!std::isfinite(val) || !std::isfinite(startTime)) return;
    ParamTimelineEvent e;
    e.time = startTime;
    e.value = std::clamp(val, minValue, maxValue);
    insert(std::move(e));
}

void HostAudioParam::addLinearRamp(float val, double endTime) {
    if (!std::isfinite(val) || !std::isfinite(endTime)) return;
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::LinearRamp;
    e.time = endTime;
    e.value = std::clamp(val, minValue, maxValue);
    insert(std::move(e));
}

void HostAudioParam::addExponentialRamp(float val, double endTime) {
    if (!std::isfinite(val) || !std::isfinite(endTime)) return;
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::ExponentialRamp;
    e.time = endTime;
    e.value = std::clamp(val, minValue, maxValue);
    insert(std::move(e));
}

void HostAudioParam::addSetTarget(float target, double startTime, float timeConstant) {
    if (!std::isfinite(target) || !std::isfinite(startTime) || !std::isfinite(timeConstant)) return;
    anchor();
    ParamTimelineEvent e;
    e.type = ParamEventType::SetTarget;
    e.time = startTime;
    e.value = std::clamp(target, minValue, maxValue);
    e.timeConstant = timeConstant;
    insert(std::move(e));
}

void HostAudioParam::addSetValueCurve(const float* data, size_t count, double startTime, double duration) {
    if (!std::isfinite(startTime) || !std::isfinite(duration)) return;
    ParamTimelineEvent e;
    e.type = ParamEventType::SetValueCurve;
    e.time = startTime;
    e.duration = duration;
    e.curve.assign(data, data + count);
    for (float& v : e.curve) v = std::isfinite(v) ? std::clamp(v, minValue, maxValue) : defaultValue;
    insert(std::move(e));
}

void HostAudioParam::cancelScheduledValues(double cancelTime) {
    auto it = std::lower_bound(timeline.begin(), timeline.end(), cancelTime,
        [](const ParamTimelineEvent& e, double t) { return e.time < t; });
    timeline.erase(it, timeline.end());
}

void HostAudioParam::cancelAndHoldAtTime(double cancelTime) {
    float heldVal = evaluate(cancelTime);
    cancelScheduledValues(cancelTime);
    addSetValue(heldVal, cancelTime);
}

void setAudioParamValue(const ParamRef& p, float val) {
    p->timeline.clear();
    p->value = std::clamp(val, p->minValue, p->maxValue);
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

void HostAudioParamHandle::valueSet(double v) noexcept {
    if (param) setAudioParamValue(param, static_cast<float>(v));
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

    b.def("setValueAtTime", 2, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            float val = static_cast<float>(numAt(a, 0));
            double time = a.size() >= 2 ? numAt(a, 1) : 0.0;
            p->addSetValue(val, time);
            paramTimelineChanged(p);
        }
        return self_;
    });

    b.def("linearRampToValueAtTime", 2, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            float val = static_cast<float>(numAt(a, 0));
            double time = a.size() >= 2 ? numAt(a, 1) : 0.0;
            p->addLinearRamp(val, time);
            paramTimelineChanged(p);
        }
        return self_;
    });

    b.def("exponentialRampToValueAtTime", 2, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            float val = static_cast<float>(numAt(a, 0));
            double time = a.size() >= 2 ? numAt(a, 1) : 0.0;
            p->addExponentialRamp(val, time);
            paramTimelineChanged(p);
        }
        return self_;
    });

    b.def("setTargetAtTime", 3, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            float target = static_cast<float>(numAt(a, 0));
            double startTime = a.size() >= 2 ? numAt(a, 1) : 0.0;
            float timeConstant = a.size() >= 3 ? static_cast<float>(numAt(a, 2)) : 0.0f;
            p->addSetTarget(target, startTime, timeConstant);
            paramTimelineChanged(p);
        }
        return self_;
    });

    b.def("setValueCurveAtTime", 3, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        // Reading a plain-array curve allocates; the receiver is returned
        // afterwards, so it is rooted first.
        ev::Persistent self(self_);
        if (p && !a.empty()) {
            std::vector<float> curve;
            double startTime = a.size() >= 2 ? numAt(a, 1) : 0.0;
            double duration = a.size() >= 3 ? numAt(a, 2) : 0.0;
            if (!readFloatArrayArg(a[0], FloatArrayArg::Float32OrPlain,
                                   "AudioParam.setValueCurveAtTime: values", curve)) {
                return ev::undefined();
            }
            if (!curve.empty()) p->addSetValueCurve(curve.data(), curve.size(), startTime, duration);
            paramTimelineChanged(p);
        }
        return self.get();
    });

    b.def("cancelScheduledValues", 1, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            p->cancelScheduledValues(numAt(a, 0));
            paramTimelineChanged(p);
        }
        return self_;
    });

    b.def("cancelAndHoldAtTime", 1, [](Value self_, std::span<const Value> a) -> Value {
        ParamRef p = hostAudioParamRef(self_);
        if (p && !a.empty()) {
            p->cancelAndHoldAtTime(numAt(a, 0));
            paramTimelineChanged(p);
        }
        return self_;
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
