// The renderer (host_audio_render.h): takes up what the JS thread published,
// then the plan's nodes in order, one quantum at a time.

#include "host_audio_render.h"
#include "host_audio_worklet.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace broaudio::api {

// ---- Channel mixing (Web Audio, "Channel Up-Mixing and Down-Mixing") ----------

void mixInto(const AudioBus& in, AudioBus& out, bool discrete) {
    if (in.silent) return;
    out.silent = false;
    const int ni = in.channels, no = out.channels;
    auto add = [&](int oc, int ic, float g) {
        float* d = out.channel(oc);
        const float* s = in.channel(ic);
        for (int i = 0; i < kRenderQuantum; ++i) d[i] += s[i] * g;
    };
    if (ni == no) {
        for (int c = 0; c < ni; ++c) add(c, c, 1.0f);
        return;
    }
    const float r = static_cast<float>(std::sqrt(0.5));
    if (!discrete) {
        if (ni == 1 && (no == 2 || no == 4)) { add(0, 0, 1.0f); add(1, 0, 1.0f); return; }
        if (ni == 1 && no == 6) { add(2, 0, 1.0f); return; }
        if (ni == 2 && (no == 4 || no == 6)) { add(0, 0, 1.0f); add(1, 1, 1.0f); return; }
        if (ni == 4 && no == 6) { add(0, 0, 1.0f); add(1, 1, 1.0f); add(4, 2, 1.0f); add(5, 3, 1.0f); return; }
        if (ni == 2 && no == 1) { add(0, 0, 0.5f); add(0, 1, 0.5f); return; }
        if (ni == 4 && no == 1) { for (int c = 0; c < 4; ++c) add(0, c, 0.25f); return; }
        if (ni == 6 && no == 1) { add(0, 0, r); add(0, 1, r); add(0, 2, 1.0f); add(0, 4, 0.5f); add(0, 5, 0.5f); return; }
        if (ni == 4 && no == 2) { add(0, 0, 0.5f); add(0, 2, 0.5f); add(1, 1, 0.5f); add(1, 3, 0.5f); return; }
        if (ni == 6 && no == 2) { add(0, 0, 1.0f); add(0, 2, r); add(0, 4, r); add(1, 1, 1.0f); add(1, 2, r); add(1, 5, r); return; }
        if (ni == 6 && no == 4) { add(0, 0, 1.0f); add(0, 2, r); add(1, 1, 1.0f); add(1, 2, r); add(2, 4, 1.0f); add(3, 5, 1.0f); return; }
    }
    for (int c = 0; c < std::min(ni, no); ++c) add(c, c, 1.0f);
}

// ---- Params -------------------------------------------------------------------

float ParamSegment::at(double t) const {
    switch (kind) {
    case Kind::Constant:
        return v0;
    case Kind::Linear:
        return v0 + (v1 - v0) * static_cast<float>((t - t0) / (t1 - t0));
    case Kind::Exponential:
        return v0 * std::pow(v1 / v0, static_cast<float>((t - t0) / (t1 - t0)));
    case Kind::Target:
        return v1 + (v0 - v1) * std::exp(-static_cast<float>((t - t0) / timeConstant));
    case Kind::Curve: {
        const double at = (t - t0) / (t1 - t0) * static_cast<double>(curve->size() - 1);
        const size_t i0 = static_cast<size_t>(at);
        const size_t i1 = std::min(i0 + 1, curve->size() - 1);
        return (*curve)[i0] + ((*curve)[i1] - (*curve)[i0]) * static_cast<float>(at - static_cast<double>(i0));
    }
    }
    return v0;
}

ParamSegment paramSegmentAt(float value, const std::vector<ParamTimelineEvent>& events, double t) {
    // The point after `t`: a ramp starts from the one before it.
    const auto after = std::upper_bound(events.begin(), events.end(), t,
                                        [](double at, const ParamTimelineEvent& e) { return at < e.time; });
    // What a point sets outright owes nothing to the points before it: start
    // from the last such point, so a long automation costs what a short one does.
    size_t from = static_cast<size_t>(after - events.begin());
    const size_t next = from;
    while (from > 0) {
        const ParamEventType type = events[--from].type;
        if (type != ParamEventType::SetTarget && type != ParamEventType::SetValueCurve) break;
    }
    ParamSegment s;
    s.v0 = value;
    for (size_t i = from; i < next; ++i) {
        const ParamTimelineEvent& e = events[i];
        switch (e.type) {
        case ParamEventType::SetValue:
        case ParamEventType::LinearRamp:
        case ParamEventType::ExponentialRamp:
            s = ParamSegment{};
            s.t0 = e.time;
            s.v0 = e.value;
            break;
        case ParamEventType::SetTarget: {
            const float v0 = s.at(e.time);
            s = ParamSegment{};
            s.t0 = e.time;
            s.v0 = e.value;
            if (e.timeConstant > 0.0f) {
                s.kind = ParamSegment::Kind::Target;
                s.v0 = v0;
                s.v1 = e.value;
                s.timeConstant = e.timeConstant;
            }
            break;
        }
        case ParamEventType::SetValueCurve: {
            if (e.curve.empty()) break;
            s = ParamSegment{};
            s.t0 = e.time;
            s.v0 = e.curve.back();
            if (e.duration <= 0.0) break;
            s.kind = ParamSegment::Kind::Curve;
            s.t1 = e.time + e.duration;
            s.until = e.end();
            s.curve = &e.curve;
            if (t < s.until) return s;
            const float held = e.cut < s.t1 ? s.at(e.cut) : e.curve.back();
            s = ParamSegment{};
            s.t0 = e.end();
            s.v0 = held;
            break;
        }
        }
    }
    if (next == events.size()) return s;
    const ParamTimelineEvent& e = events[next];
    const bool ramp = e.type == ParamEventType::LinearRamp || e.type == ParamEventType::ExponentialRamp;
    // A target's approach goes on until the ramp's own point.
    if (ramp && s.kind != ParamSegment::Kind::Target) {
        s.t1 = e.time;
        s.v1 = e.value;
        if (s.t1 <= s.t0) s.v0 = e.value;
        else if (e.type == ParamEventType::LinearRamp) s.kind = ParamSegment::Kind::Linear;
        else if (s.v0 * s.v1 > 0.0f) s.kind = ParamSegment::Kind::Exponential;
        // (Between 0 or two signs there is no such ramp: it stays, then jumps.)
    }
    s.until = e.time;
    return s;
}

// `param`'s values over one quantum: its timeline at each frame's time (once
// for a k-rate param) plus the audio connected to it, clamped to its range.
// True when they are all the same. With `smooth` a value that was simply set
// is reached over the quantum rather than at its first frame.
bool Renderer::paramValues(const PlanNode& n, size_t i, bool smooth, float* out) {
    const PlanParam& slot = n.params[i];
    RenderParam& p = *slot.param;
    const auto clamped = [&](float v) { return std::clamp(v, p.minValue, p.maxValue); };
    bool constant = true;
    if (!p.events) {
        const float v = clamped(p.value);
        if (smooth && p.rendered && p.last != v) {
            const float step = (v - p.last) / kRenderQuantum;
            for (int f = 0; f < kRenderQuantum; ++f) out[f] = p.last + step * static_cast<float>(f + 1);
            constant = false;
        } else {
            std::fill(out, out + kRenderQuantum, v);
        }
    } else if (p.kRate) {
        std::fill(out, out + kRenderQuantum, clamped(paramSegmentAt(p.value, *p.events, sameTime(k_.time0)).at(k_.time0)));
    } else {
        double t = k_.time0;
        ParamSegment s = paramSegmentAt(p.value, *p.events, sameTime(t));
        for (int f = 0; f < kRenderQuantum; ++f) {
            t = k_.time0 + f / k_.sampleRate;
            if (sameTime(t) >= s.until) s = paramSegmentAt(p.value, *p.events, sameTime(t));
            constant = constant && s.kind == ParamSegment::Kind::Constant;
            out[f] = clamped(s.at(t));
        }
        constant = constant && out[0] == out[kRenderQuantum - 1];
    }
    p.last = out[kRenderQuantum - 1];
    p.rendered = true;
    if (slot.inputs.empty()) return constant;

    // Audio, each edge down-mixed to mono by itself.
    sum_.setSilent(1);
    for (const PlanEdge& e : slot.inputs) {
        float from = 1.0f, to = 1.0f;
        const AudioBus* b = mixEdge(e, from, to);
        if (!b || b->silent) continue;
        mono_.setSilent(1);
        addScaled(*b, mono_, false, from, to);
        mixInto(mono_, sum_, false);
    }
    const float* m = sum_.channel(0);
    for (int f = 0; f < kRenderQuantum; ++f) {
        const float v = out[f] + (p.kRate ? m[0] : m[f]);
        out[f] = clamped(std::isnan(v) ? p.defaultValue : v);
    }
    return constant && (p.kRate || sum_.silent);
}

// ---- Transactions ---------------------------------------------------------------

Renderer::Renderer(double sampleRate, bool live) {
    k_.sampleRate = sampleRate;
    k_.live = live;
    for (AudioBus* b : {&in_, &one_, &mono_, &sum_, &scaled_}) b->reserve(kMaxChannels);
    kept_.push_back(std::make_unique<Transaction>());
    head_ = kept_.front().get();
}

void Renderer::publish(std::unique_ptr<Transaction> t) {
    t->serial = ++published_;
    if (t->plan) t->plan->serial = t->serial;
    Transaction* last = kept_.back().get();
    kept_.push_back(std::move(t));
    last->next.store(kept_.back().get(), std::memory_order_release);
}

void Renderer::reclaim() {
    // The one last taken up is still what `head_` is.
    const uint64_t done = applied_.load(std::memory_order_acquire);
    while (kept_.size() > 1 && kept_.front()->serial < done) kept_.pop_front();
}

void Renderer::applyPublished() {
    while (Transaction* t = head_->next.load(std::memory_order_acquire)) {
        apply(*t);
        head_ = t;
        applied_.store(t->serial, std::memory_order_release);
    }
}

void Renderer::apply(Transaction& t) {
    for (Transaction::ParamChange& c : t.params) {
        c.param->value = c.value;
        c.param->kRate = c.kRate;
        std::swap(c.param->events, c.events);
    }
    for (Transaction::SettingsChange& c : t.settings) std::swap(c.node->settings, c.settings);
    if (!t.plan) return;

    std::swap(plan_, t.plan);
    for (PlanNode& n : plan_->nodes) {
        RenderNode& r = *n.node;
        if (n.storage) {
            // The larger one, with what the node remembers.
            std::copy(r.storage.mem.begin(), r.storage.mem.end(), n.storage->mem.begin());
            for (size_t c = 0; c < r.storage.line.size(); ++c) std::swap(r.storage.line[c], n.storage->line[c]);
            std::copy(r.storage.widths.begin(), r.storage.widths.end(), n.storage->widths.begin());
            std::swap(r.storage, *n.storage);
        }
    }
}

// ---- Edges ----------------------------------------------------------------------

// What `e` carries this quantum and the gains it starts and ends at; null when
// it carries nothing. Once a quantum for each edge.
const AudioBus* Renderer::mixEdge(const PlanEdge& e, float& from, float& to) {
    const PlanNode& src = plan_->nodes[static_cast<size_t>(e.src)];
    if (e.output >= static_cast<int>(src.outputs.size())) return nullptr;
    const AudioBus& bus = src.outputs[static_cast<size_t>(e.output)];
    EdgeFade& f = *e.fade;
    const float target = e.cut ? 0.0f : 1.0f;
    if (f.gain < 0.0f) f.gain = k_.live && src.node->sounded && !e.cut ? 0.0f : target;
    if (bus.silent) f.gain = target;  // nothing to be heard jumping
    from = f.gain;
    if (f.gain != target) {
        constexpr float step = 1.0f / kFadeQuanta;
        f.gain = f.gain < target ? std::min(target, f.gain + step) : std::max(target, f.gain - step);
    }
    to = f.gain;
    if (e.cut && f.gain == 0.0f) f.gone.store(true, std::memory_order_release);
    return from == 0.0f && to == 0.0f ? nullptr : &bus;
}

void Renderer::addScaled(const AudioBus& in, AudioBus& out, bool discrete, float from, float to) {
    if (from == 1.0f && to == 1.0f) return mixInto(in, out, discrete);
    scaled_.setSilent(in.channels);
    scaled_.silent = in.silent;
    const float step = (to - from) / kRenderQuantum;
    for (int c = 0; c < in.channels; ++c)
        for (int i = 0; i < kRenderQuantum; ++i)
            scaled_.channel(c)[i] = in.channel(c)[i] * (from + step * static_cast<float>(i + 1));
    mixInto(scaled_, out, discrete);
}

void Renderer::mixInput(const PlanNode& n, int input, AudioBus& bus) {
    const std::vector<PlanEdge>& edges = n.inputs[static_cast<size_t>(input)];
    int channels = 1;
    for (const PlanEdge& e : edges) {
        const PlanNode& src = plan_->nodes[static_cast<size_t>(e.src)];
        if (e.output < static_cast<int>(src.outputs.size()) && !(e.cut && e.fade->gain == 0.0f))
            channels = std::max(channels, src.outputs[static_cast<size_t>(e.output)].channels);
    }
    const NodeSettings& s = *n.node->settings;
    const int count = static_cast<int>(s.channelCount);
    if (s.channelCountMode == NodeSettings::kModeExplicit) channels = count;
    else if (s.channelCountMode == NodeSettings::kModeClampedMax) channels = std::min(channels, count);
    bus.setSilent(channels);
    for (const PlanEdge& e : edges) {
        float from = 1.0f, to = 1.0f;
        if (const AudioBus* b = mixEdge(e, from, to)) addScaled(*b, bus, s.discrete, from, to);
    }
}

// ---- A quantum --------------------------------------------------------------------

bool Renderer::hearsActive(const std::vector<PlanEdge>& edges) const {
    return std::any_of(edges.begin(), edges.end(), [&](const PlanEdge& e) {
        return plan_->nodes[static_cast<size_t>(e.src)].node->active && !(e.cut && e.fade->gain == 0.0f);
    });
}

void Renderer::processListener(PlanNode& n) {
    n.outputs[0].setSilent(1);
    bool constant = true;
    for (size_t i = 0; i < listener_.size(); ++i) constant = paramValues(n, i, false, listener_[i].data()) && constant;
    double* fields[3] = {k_.listener.pos, k_.listener.forward, k_.listener.up};
    for (size_t i = 0; i < listener_.size(); ++i) fields[i / 3][i % 3] = listener_[i][0];
    k_.listenerPath = constant ? nullptr : listener_.data();
}

// A delay in a cycle hears this quantum only once the quantum is over.
void Renderer::writeSplitDelay(PlanNode& n) {
    RenderNode& r = *n.node;
    mixInput(n, 0, in_);
    if (in_.silent && r.asleep) return;
    r.asleep = false;
    writeDelay(r, in_);
    settle(r, n.outputs[0], in_.silent, tailFrames(r.kind, *r.settings, k_.sampleRate));
}

// Puts a node with a memory to sleep once all it remembers is silence.
void Renderer::settle(RenderNode& r, AudioBus& out, bool heardSilence, int64_t tail) {
    bool quiet = heardSilence;
    for (int c = 0; quiet && c < out.channels; ++c)
        for (int i = 0; quiet && i < kRenderQuantum; ++i) quiet = std::abs(out.channel(c)[i]) < 1e-10f;
    r.quietFrames = quiet ? r.quietFrames + kRenderQuantum : 0;
    if (r.quietFrames <= tail) return;
    r.asleep = true;
    r.panned = false;
}

void Renderer::processWorklet(PlanNode& n, WorkletRealm* realm) {
    RenderNode& r = *n.node;
    WorkletIo& io = r.io;
    io.inputs.resize(n.inputs.size());
    bool connected = false;
    for (size_t i = 0; i < n.inputs.size(); ++i) {
        if (!hearsActive(n.inputs[i])) {
            io.inputs[i].setSilent(0);
            continue;
        }
        connected = true;
        mixInput(n, static_cast<int>(i), io.inputs[i]);
    }
    // process() said it has nothing more to say without input.
    r.active = connected || r.worklet->active.load(std::memory_order_relaxed);
    if (!r.active) {
        for (AudioBus& o : n.outputs) o.setSilent(1);
        return;
    }
    io.params.resize(n.params.size());
    io.constant.assign(n.params.size(), 1);
    for (size_t i = 0; i < n.params.size(); ++i)
        io.constant[i] = paramValues(n, i, false, io.params[i].data()) ? 1 : 0;
    realm->process(*r.worklet, io, k_.frame0);
    for (size_t o = 0; o < io.outputs.size() && o < n.outputs.size(); ++o) {
        n.outputs[o].copy(io.outputs[o]);
        n.outputs[o].silent = false;
    }
}

void Renderer::process(PlanNode& n, WorkletRealm* realm) {
    RenderNode& r = *n.node;
    const bool heard = std::any_of(n.inputs.begin(), n.inputs.end(), [&](const auto& edges) { return hearsActive(edges); });
    if (n.muted || (r.kind == AudioNodeType::AudioWorklet && !realm)) {
        for (AudioBus& o : n.outputs) o.setSilent(1);
        r.active = false;
        return;
    }
    if (r.kind == AudioNodeType::AudioWorklet) return processWorklet(n, realm);
    if (r.kind == AudioNodeType::Listener) return processListener(n);

    AudioBus& out = n.outputs[0];
    const bool merger = r.kind == AudioNodeType::ChannelMerger;
    if (!n.inputs.empty() && !merger && !n.split) mixInput(n, 0, in_);
    const int64_t tail = tailFrames(r.kind, *r.settings, k_.sampleRate);
    if (tail > 0) {
        r.active = n.split ? !r.asleep : heard || !r.asleep;
        if (n.split ? r.asleep : in_.silent && r.asleep) return out.setSilent(1);
        r.asleep = false;
    } else if (!n.inputs.empty()) {
        // A kernel is of the time as well.
        r.active = heard || r.kind == AudioNodeType::VerifiedDsp || r.kind == AudioNodeType::ScriptProcessor;
        const bool passes = r.kind == AudioNodeType::Gain || r.kind == AudioNodeType::StereoPanner ||
                            r.kind == AudioNodeType::Panner ||
                            (r.kind == AudioNodeType::WaveShaper && !shapesSilence(*r.settings)) ||
                            r.kind == AudioNodeType::ChannelSplitter || merger;
        if (!r.active && passes) {
            for (AudioBus& o : n.outputs) o.setSilent(1);
            return;
        }
    }

    // Only a gain and a stereo pan jump audibly when a script sets them.
    const bool jumps = r.kind == AudioNodeType::Gain || r.kind == AudioNodeType::StereoPanner;
    const bool smooth = k_.live && jumps && r.sounded;
    float p[6][kRenderQuantum];
    bool constant = true;
    for (size_t i = 0; i < n.params.size() && i < 6; ++i) constant = paramValues(n, i, smooth, p[i]) && constant;

    switch (r.kind) {
    case AudioNodeType::Gain:
        processGain(in_, p[0], out);
        break;
    case AudioNodeType::Oscillator:
        processOscillator(r, p[0], p[1], constant, k_, out);
        break;
    case AudioNodeType::ConstantSource:
        processConstantSource(r, p[0], k_, out);
        break;
    case AudioNodeType::BufferSource:
        processBufferSource(r, p[0][0], p[1][0], k_, out);
        break;
    case AudioNodeType::MediaStreamSource:
    case AudioNodeType::MediaElementSource:
        processInput(r, k_, out);
        break;
    case AudioNodeType::BiquadFilter:
        processBiquad(r, in_, p[0], p[1], p[2], p[3], constant, k_, out);
        break;
    case AudioNodeType::IIRFilter:
        processIIR(r, in_, out);
        break;
    case AudioNodeType::Delay:
        if (n.split) {
            readDelay(r, p[0], r.written, kRenderQuantum, k_, out);
            return;
        }
        writeDelay(r, in_);
        readDelay(r, p[0], r.written - kRenderQuantum, 0, k_, out);
        break;
    case AudioNodeType::StereoPanner:
        processStereoPanner(in_, p[0], out);
        break;
    case AudioNodeType::Panner:
        processPanner(r, in_, p, constant, k_, out);
        break;
    case AudioNodeType::ScriptProcessor:
        processScript(r, in_, out);
        break;
    case AudioNodeType::VerifiedDsp:
        processVerifiedDsp(r, in_, k_, out);
        break;
    case AudioNodeType::WaveShaper:
        processWaveShaper(r, in_, out);
        break;
    case AudioNodeType::Convolver:
        processConvolver(r, in_, out);
        break;
    case AudioNodeType::DynamicsCompressor: {
        const float at[5] = {p[0][0], p[1][0], p[2][0], p[3][0], p[4][0]};
        processCompressor(r, in_, at, k_, out);
        break;
    }
    case AudioNodeType::ChannelSplitter:
        for (size_t o = 0; o < n.outputs.size(); ++o) {
            AudioBus& b = n.outputs[o];
            b.setSilent(1);
            if (static_cast<int>(o) >= in_.channels || in_.silent) continue;
            const float* from = in_.channel(static_cast<int>(o));
            std::copy(from, from + kRenderQuantum, b.channel(0));
            b.silent = false;
        }
        break;
    case AudioNodeType::ChannelMerger:
        out.setSilent(static_cast<int>(n.inputs.size()));
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            mixInput(n, static_cast<int>(i), one_);
            if (one_.silent) continue;
            mono_.setSilent(1);
            mixInto(one_, mono_, false);
            std::copy(mono_.channel(0), mono_.channel(0) + kRenderQuantum, out.channel(static_cast<int>(i)));
            out.silent = false;
        }
        break;
    case AudioNodeType::Analyser:
        mono_.setSilent(1);
        mixInto(in_, mono_, false);
        if (r.analysis) r.analysis->write(mono_.channel(0), kRenderQuantum);
        out.copy(in_);
        break;
    case AudioNodeType::MediaStreamDestination: {
        out.copy(in_);
        if (!r.record || r.record->ring.availableWrite() < static_cast<size_t>(kRenderQuantum) * 2) break;
        one_.setSilent(2);
        mixInto(in_, one_, r.settings->discrete);
        float pairs[kRenderQuantum * 2];
        for (int i = 0; i < kRenderQuantum; ++i) {
            pairs[i * 2] = one_.channel(0)[i];
            pairs[i * 2 + 1] = one_.channel(1)[i];
        }
        r.record->ring.push(pairs, static_cast<size_t>(kRenderQuantum) * 2);
        break;
    }
    case AudioNodeType::Destination:
    case AudioNodeType::AudioWorklet:
    case AudioNodeType::Listener:
        out.copy(in_);
        break;
    }

    if (tail <= 0) return;
    settle(r, out, in_.silent, tail);
    if (r.asleep) out.setSilent(1);
}

const AudioBus* Renderer::renderQuantum(const ListenerState& listener, WorkletRealm* realm, int64_t inputWaiting) {
    k_.frame0 = frame;
    k_.time0 = static_cast<double>(frame) / k_.sampleRate;
    k_.listener = listener;
    k_.listenerPath = nullptr;
    k_.inputWaiting = inputWaiting;
    frame += kRenderQuantum;
    if (!plan_) return nullptr;
    for (PlanNode& n : plan_->nodes) {
        RenderNode& r = *n.node;
        r.sounded = r.soundsNow;
        process(n, realm);
        r.soundsNow = false;
        for (const AudioBus& o : n.outputs) r.soundsNow = r.soundsNow || !o.silent;
        r.sounding.store(r.soundsNow, std::memory_order_relaxed);
    }
    for (const int i : plan_->split) writeSplitDelay(plan_->nodes[static_cast<size_t>(i)]);
    if (plan_->destination < 0) return nullptr;
    const AudioBus& heard = plan_->nodes[static_cast<size_t>(plan_->destination)].outputs[0];
    return heard.silent ? nullptr : &heard;
}

}  // namespace broaudio::api
