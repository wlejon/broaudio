// MediaElementAudioSourceNode: an <audio> or <video> element's sound in the
// graph. The host plays the element into an engine bus that nothing but the
// graph hears: a ring the node reads (Bus::tap).

#include "host_audio_internal.h"

#include <utility>

namespace broaudio::api {

namespace {

HostClass g_mediaElementAudioSourceNodeClass;

struct ElementSource {
    // The element's: gone with it.
    std::weak_ptr<MediaElementOutput> output;
    ev::Persistent node;
    int bus = -1;
};

// Per thread and never freed, for the reason LiveRegistry is.
std::vector<ElementSource>& elementSources() {
    static thread_local auto* list = new std::vector<ElementSource>();
    return *list;
}

std::function<std::shared_ptr<MediaElementOutput>(Value)>& outputOf() {
    static std::function<std::shared_ptr<MediaElementOutput>(Value)> fn;
    return fn;
}

}  // namespace

void setMediaElementOutput(std::function<std::shared_ptr<MediaElementOutput>(Value)> of) { outputOf() = std::move(of); }

void tickMediaElementSources() {
    std::erase_if(elementSources(), [](const ElementSource& s) {
        if (!s.output.expired()) return false;
        if (auto* e = existingAudioEngine()) e->deleteBus(s.bus);
        return true;
    });
}

void shutdownMediaElementSources() {
    for (const ElementSource& s : elementSources()) {
        if (const auto out = s.output.lock()) out->bus = 0;
        if (auto* e = existingAudioEngine()) e->deleteBus(s.bus);
    }
    elementSources().clear();
}

Value makeMediaElementSourceNodeValue(Value contextValue, Value element) {
    ev::Persistent context(contextValue);
    std::shared_ptr<MediaElementOutput> out = ev::isObject(element) && outputOf() ? outputOf()(element) : nullptr;
    if (!out) return ev::throwTypeError("createMediaElementSource: expected an <audio> or <video> element");
    if (out->taken) {
        return throwInvalidStateError("createMediaElementSource: the element is already the source of another node");
    }
    return makeOutputSourceNodeValue(context.get(), std::move(out), g_mediaElementAudioSourceNodeClass);
}

Value makeOutputSourceNodeValue(Value contextValue, std::shared_ptr<MediaElementOutput> out, HostClass& nodeClass) {
    ev::Persistent context(contextValue);
    auto render = std::make_shared<RenderNode>(AudioNodeType::MediaElementSource, 0, 1);
    render->input = makeGraphInput(context.get(), 2);
    ElementSource s;
    s.output = out;
    if (auto* e = getAudioEngine()) s.bus = e->createBus(render->input->ring);
    s.node.set(makeAudioNode(context.get(), nodeClass, std::make_unique<HostAudioNode>(), std::move(render)));
    out->taken = true;
    out->gain = 1.0f;
    out->pan = 0.0f;
    out->bus = std::max(s.bus, 0);
    elementSources().push_back(std::move(s));
    return elementSources().back().node.get();
}

void installAudioMediaElementGlobals() {
    installNodeClass(g_mediaElementAudioSourceNodeClass, "MediaElementAudioSourceNode",
                     [](Value context, Value options) {
        // new MediaElementAudioSourceNode(context, { mediaElement })
        ev::Persistent ctx(context);
        const Value element = ev::isObject(options) ? ev::getProperty(options, "mediaElement") : ev::undefined();
        return makeMediaElementSourceNodeValue(ctx.get(), element);
    }, nullptr, {});
}

}  // namespace broaudio::api
