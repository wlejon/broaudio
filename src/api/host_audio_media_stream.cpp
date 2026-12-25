// The graph's two ends for a MediaStream. createMediaStreamSource() is the
// microphone's node, or, when the host plays the stream itself
// (setMediaStreamOutput), a source like a media element's
// (host_audio_media_element.cpp). A MediaStreamAudioDestinationNode is where
// the graph is recorded instead of heard: host_audio_worklet_route.cpp routes
// what is connected to it through the context's worklet thread, which puts
// every quantum into the node's ring, and the host reads the ring as the sound
// of the track in `node.stream`.

#include "host_audio_worklet.h"

#include <utility>

namespace broaudio::api {

HostClass g_mediaStreamAudioDestinationNodeClass;

namespace {

std::function<std::shared_ptr<MediaElementOutput>(Value)>& outputOf() {
    static std::function<std::shared_ptr<MediaElementOutput>(Value)> fn;
    return fn;
}

HostMediaStreamDestinationNode* destinationOf(Value v) {
    return nodeOfKind<HostMediaStreamDestinationNode>(v, AudioNodeType::MediaStreamDestination);
}

Value makeDestination(Value contextValue) {
    ev::Persistent context(contextValue);
    const HostAudioContext* live = hostAudioContextOf(context.get());
    if (!live) return ev::throwTypeError("MediaStreamAudioDestinationNode: the first argument must be an AudioContext");
    if (live->state == "closed") return throwInvalidStateError("createMediaStreamDestination: the context is closed");
    const WorkletContextRef ctx = openWorkletContext(context.get());
    if (!ctx) return throwNotSupportedError("createMediaStreamDestination: this program records no audio graphs");

    auto* node = new HostMediaStreamDestinationNode();
    node->base.nodeType = AudioNodeType::MediaStreamDestination;
    node->base.channelCountMode = HostAudioNode::kModeExplicit;
    node->scope = ctx->scope;
    node->record = std::make_shared<LiveRecord>();
    ctx->records.push_back(node->record);
    ObjectBuilder b(g_mediaStreamAudioDestinationNodeClass.make(node, [](void* p) {
        auto* n = static_cast<HostMediaStreamDestinationNode*>(p);
        n->record->released.store(true, std::memory_order_release);
        delete n;
    }));
    // The stream finds what it records by `_node`.
    ObjectBuilder stream(makeMediaStreamValue());
    stream.set("_node", b.get());
    b.set("context", context.get());
    b.set("stream", stream.get());
    rerouteWorklets();
    return b.get();
}

}  // namespace

void setMediaStreamOutput(std::function<std::shared_ptr<MediaElementOutput>(Value)> of) { outputOf() = std::move(of); }

Value makeMediaStreamSourceValue(Value streamValue) {
    ev::Persistent stream(streamValue);
    if (!ev::isObject(stream.get()) || !hostMediaStreamOf(stream.get())) {
        return ev::throwTypeError("Expected MediaStream argument");
    }
    if (outputOf()) {
        if (std::shared_ptr<MediaElementOutput> out = outputOf()(stream.get())) {
            return makeOutputSourceNodeValue(std::move(out), g_mediaStreamAudioSourceNodeClass);
        }
    }
    return makeMediaStreamAudioSourceNodeValue();
}

void installAudioMediaStreamGlobals() {
    g_mediaStreamAudioDestinationNodeClass.install("MediaStreamAudioDestinationNode", 1,
        [](Value, std::span<const Value> a) { return makeDestination(a.empty() ? ev::undefined() : a[0]); },
        [](ObjectBuilder& b) {
            // What was recorded since the last time: stereo, interleaved; null
            // once the context is closed.
            b.def("_take", 0, [](Value self, std::span<const Value>) -> Value {
                HostMediaStreamDestinationNode* n = destinationOf(self);
                if (!n) return ev::null();
                const WorkletContextRef ctx = workletContextFor(n->scope.get());
                if (!ctx || ctx->dead) return ev::null();
                std::vector<float> samples(n->record->ring.availableRead() & ~size_t{1});
                n->record->ring.pop(samples.data(), samples.size());
                const Value arr = ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(samples.size()));
                ev::fillTypedArray(arr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(samples.data()),
                                                                 samples.size() * sizeof(float)));
                return arr;
            });
        });
    g_mediaStreamAudioDestinationNodeClass.inherit(g_audioNodeClass);
}

void registerAudioContextMedia(ObjectBuilder& b) {
    b.def("createMediaStreamSource", 1, [](Value, std::span<const Value> a) -> Value {
        return a.empty() ? ev::undefined() : makeMediaStreamSourceValue(a[0]);
    });
    b.def("createMediaStreamDestination", 0, [](Value self, std::span<const Value>) { return makeDestination(self); });
}

}  // namespace broaudio::api
