// MediaElementAudioSourceNode: an <audio> or <video> element's sound in the
// graph. The host plays the element; the graph says how loud and where. What
// the node is connected to is walked whenever an edge changes, and the gains
// and pans on the way are evaluated on every tick, as a playing source's are
// (host_audio_live.cpp).

#include "host_audio_internal.h"

#include <algorithm>

namespace broaudio::api {

HostClass g_mediaElementAudioSourceNodeClass;

namespace {

struct ElementSource {
    // The element's: gone with it.
    std::weak_ptr<MediaElementOutput> output;
    ev::Persistent node;
    std::vector<ParamRef> gains, pans;
    bool heard = false;  // reaches a destination
};

// Per thread and never freed, for the reason LiveRegistry is.
std::vector<std::unique_ptr<ElementSource>>& elementSources() {
    static thread_local auto* list = new std::vector<std::unique_ptr<ElementSource>>();
    return *list;
}

std::function<std::shared_ptr<MediaElementOutput>(Value)>& outputOf() {
    static std::function<std::shared_ptr<MediaElementOutput>(Value)> fn;
    return fn;
}

void dropEnded() {
    auto& list = elementSources();
    list.erase(std::remove_if(list.begin(), list.end(), [](const auto& s) { return s->output.expired(); }), list.end());
}

void walk(ElementSource& s, double t) {
    auto* eng = getAudioEngine();
    s.gains.clear();
    s.pans.clear();
    s.heard = false;
    std::vector<ev::Persistent> queue;
    std::vector<HostAudioNode*> visited;
    pushConnectedTargets(s.node.get(), queue, t);
    while (!queue.empty()) {
        ev::Persistent obj = std::move(queue.back());
        queue.pop_back();
        HostAudioNode* cur = hostAudioNodeOf(obj.get());
        if (!cur || std::find(visited.begin(), visited.end(), cur) != visited.end()) continue;
        visited.push_back(cur);
        if (cur->nodeType == AudioNodeType::Destination) {
            s.heard = true;
        } else if (cur->nodeType == AudioNodeType::Gain) {
            if (auto& p = reinterpret_cast<HostGainNode*>(cur)->gainParam) s.gains.push_back(p);
        } else if (cur->nodeType == AudioNodeType::StereoPanner) {
            if (auto& p = reinterpret_cast<HostStereoPannerNode*>(cur)->panParam) s.pans.push_back(p);
        } else if (cur->nodeType == AudioNodeType::AudioWorklet) {
            continue;  // host_audio_worklet_route.cpp takes it from here
        } else if (eng) {
            engageMasterEffect(*eng, cur, t);
        }
        pushConnectedTargets(obj.get(), queue, t);
    }
}

void write(ElementSource& s, double t) {
    const auto out = s.output.lock();
    if (!out) return;
    float gain = s.heard ? 1.0f : 0.0f, pan = 0.0f;
    for (const auto& p : s.gains) gain *= p->evaluate(t);
    for (const auto& p : s.pans) pan += p->evaluate(t);
    if (out->bus != 0) gain = 1.0f, pan = 0.0f;  // the worklet thread applies the path
    out->gain = gain;
    out->pan = std::clamp(pan, -1.0f, 1.0f);
}

double now() {
    auto* e = getAudioEngine();
    return e ? e->currentTime() : 0.0;
}

}  // namespace

void setMediaElementOutput(std::function<std::shared_ptr<MediaElementOutput>(Value)> of) { outputOf() = std::move(of); }

void walkMediaElementSources() {
    dropEnded();
    const double t = elementSources().empty() ? 0.0 : now();
    for (auto& s : elementSources()) {
        walk(*s, t);
        write(*s, t);
    }
}

void refreshMediaElementSources(double t) {
    dropEnded();
    for (auto& s : elementSources()) write(*s, t);
}

std::vector<MediaElementRoute> mediaElementRoutes() {
    std::vector<MediaElementRoute> out;
    for (auto& s : elementSources())
        if (auto o = s->output.lock()) out.push_back({s->node, std::move(o)});
    return out;
}

void shutdownMediaElementSources() { elementSources().clear(); }

Value makeMediaElementSourceNodeValue(Value element) {
    std::shared_ptr<MediaElementOutput> out = ev::isObject(element) && outputOf() ? outputOf()(element) : nullptr;
    if (!out) return ev::throwTypeError("createMediaElementSource: expected an <audio> or <video> element");
    if (out->taken) {
        return throwInvalidStateError("createMediaElementSource: the element is already the source of another node");
    }
    return makeOutputSourceNodeValue(std::move(out), g_mediaElementAudioSourceNodeClass);
}

Value makeOutputSourceNodeValue(std::shared_ptr<MediaElementOutput> out, HostClass& nodeClass) {
    out->taken = true;
    auto* node = new HostAudioNode();
    node->nodeType = AudioNodeType::MediaElementSource;
    auto s = std::make_unique<ElementSource>();
    s->output = out;
    s->node.set(nodeClass.make(node, [](void* p) { delete static_cast<HostAudioNode*>(p); }));
    write(*s, 0.0);
    elementSources().push_back(std::move(s));
    return elementSources().back()->node.get();
}

void installAudioMediaElementGlobals() {
    g_mediaElementAudioSourceNodeClass.install("MediaElementAudioSourceNode", 2,
        [](Value, std::span<const Value> a) {
            // new MediaElementAudioSourceNode(context, { mediaElement })
            return makeMediaElementSourceNodeValue(a.size() > 1 && ev::isObject(a[1]) ? ev::getProperty(a[1], "mediaElement")
                                                                                     : ev::undefined());
        },
        nullptr);
    g_mediaElementAudioSourceNodeClass.inherit(g_audioNodeClass);
}

}  // namespace broaudio::api
