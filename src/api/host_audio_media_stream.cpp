// The graph's two ends for a MediaStream. A MediaStreamAudioSourceNode is the
// microphone or, when the host plays the stream itself (setMediaStreamOutput),
// a source like a media element's (host_audio_media_element.cpp). A
// MediaStreamAudioDestinationNode is where the graph is recorded instead of
// heard: every quantum of what is connected to it goes into the node's ring,
// and the host reads the ring as the sound of the track in `node.stream`.

#include "host_audio_internal.h"

#include <utility>

namespace broaudio::api {

namespace {

HostClass g_mediaStreamAudioSourceNodeClass;
HostClass g_mediaStreamAudioDestinationNodeClass;

std::function<std::shared_ptr<MediaElementOutput>(Value)>& outputOf() {
    static std::function<std::shared_ptr<MediaElementOutput>(Value)> fn;
    return fn;
}

Value makeSource(Value contextValue, Value streamValue) {
    ev::Persistent context(contextValue), stream(streamValue);
    if (!hostAudioContextOf(context.get())) {
        return ev::throwTypeError("MediaStreamAudioSourceNode: the first argument must be an AudioContext");
    }
    if (!ev::isObject(stream.get()) || !hostMediaStreamOf(stream.get())) {
        return ev::throwTypeError("Expected MediaStream argument");
    }
    // A stream of video alone has nothing to hear.
    ev::Persistent list(ev::getProperty(stream.get(), "getAudioTracks"));
    if (ev::isFunction(list.get())) {
        const ev::CallResult tracks = ev::call(list.get(), stream.get(), {});
        if (tracks.thrown) return ev::throwValue(tracks.value);
        if (ev::isObject(tracks.value) && ev::toDouble(ev::getProperty(tracks.value, "length")) == 0.0) {
            return throwInvalidStateError("MediaStreamAudioSourceNode: the stream has no audio track");
        }
    }
    if (outputOf()) {
        if (std::shared_ptr<MediaElementOutput> out = outputOf()(stream.get())) {
            ObjectBuilder b(makeOutputSourceNodeValue(context.get(), std::move(out), g_mediaStreamAudioSourceNodeClass));
            b.set("mediaStream", stream.get());
            return b.get();
        }
    }
    auto render = std::make_shared<RenderNode>(AudioNodeType::MediaStreamSource, 0, 1);
    render->input = makeGraphInput(context.get(), 1);
    ObjectBuilder b(makeAudioNode(context.get(), g_mediaStreamAudioSourceNodeClass, std::make_unique<HostAudioNode>(),
                                  std::move(render)));
    b.set("mediaStream", stream.get());
    feedFromMic(hostAudioNodeOf(b.get())->node);
    return b.get();
}

Value makeDestination(Value contextValue) {
    ev::Persistent context(contextValue);
    const HostAudioContext* live = hostAudioContextOf(context.get());
    if (!live) return ev::throwTypeError("MediaStreamAudioDestinationNode: the first argument must be an AudioContext");
    auto render = std::make_shared<RenderNode>(AudioNodeType::MediaStreamDestination, 1, 0);
    render->record = std::make_shared<LiveRecord>();
    ObjectBuilder b(makeAudioNode(context.get(), g_mediaStreamAudioDestinationNodeClass,
                                  std::make_unique<HostAudioNode>(), std::move(render)));
    // The stream finds what it records by `_node`.
    ObjectBuilder stream(makeMediaStreamValue());
    stream.set("_node", b.get());
    b.set("stream", stream.get());
    return b.get();
}

// What was recorded since the last time: stereo, interleaved; null once the
// context is closed.
Value takeRecorded(Value self, std::span<const Value>) {
    const HostAudioNode* n = nodeOfKind(self, AudioNodeType::MediaStreamDestination);
    if (!n || !n->graph() || n->graph()->closed) return ev::null();
    SampleRing& ring = n->node->render->record->ring;
    std::vector<float> samples(ring.availableRead() & ~size_t{1});
    ring.pop(samples.data(), samples.size());
    return makeFloat32Array(samples);
}

}  // namespace

void setMediaStreamOutput(std::function<std::shared_ptr<MediaElementOutput>(Value)> of) { outputOf() = std::move(of); }

void installAudioMediaStreamGlobals() {
    installNodeClass(g_mediaStreamAudioSourceNodeClass, "MediaStreamAudioSourceNode", [](Value context, Value options) {
        // new MediaStreamAudioSourceNode(context, { mediaStream })
        ev::Persistent ctx(context);
        const Value stream = ev::isObject(options) ? ev::getProperty(options, "mediaStream") : ev::undefined();
        return makeSource(ctx.get(), stream);
    }, nullptr, {});
    installNodeClass(g_mediaStreamAudioDestinationNodeClass, "MediaStreamAudioDestinationNode",
                     [](Value context, Value) { return makeDestination(context); },
                     [](ObjectBuilder& b) { b.def("_take", 0, takeRecorded); }, {});
}

void registerAudioContextMedia(ObjectBuilder& b) {
    b.def("createMediaStreamSource", 1, [](Value self, std::span<const Value> a) {
        return makeSource(self, a.empty() ? ev::undefined() : a[0]);
    });
    b.def("createMediaStreamDestination", 0, [](Value self, std::span<const Value>) { return makeDestination(self); });
    b.def("createMediaElementSource", 1, [](Value self, std::span<const Value> a) {
        return makeMediaElementSourceNodeValue(self, a.empty() ? ev::undefined() : a[0]);
    });
}

}  // namespace broaudio::api
