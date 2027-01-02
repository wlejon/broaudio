// ScriptProcessorNode: audio made or changed by a handler on the JS thread, a
// block at a time. The renderer gathers what the node hears into blocks and plays
// back what the script made of them (ScriptPipe); `audioprocess` runs on the tick
// after a block is full, and in an OfflineAudioContext at once, the rendering
// waiting for it. An AudioWorklet does the same without the latency and without
// being at the mercy of the JS thread.

#include "host_audio_worklet.h"

#include <cstdint>
#include <utility>

namespace broaudio::api {

namespace {

HostClass g_scriptProcessorNodeClass;
HostClass g_audioProcessingEventClass;

// The block a program that leaves the choice to us gets: more than two ticks of
// a 60 Hz loop.
constexpr int kDefaultBlock = 2048;
// Frames a script may be behind before the oldest are let go.
constexpr int kMostBehind = 16384;

struct ProcessingEvent {
    uint32_t tag = 0x41504556u;  // 'APEV'
};

struct ScriptEntry {
    GraphNodeRef node;
    WeakObject object;
    ev::Persistent pin;  // a live one's, while it is connected
};

// Per thread and never freed, for the reason LiveRegistry is.
std::vector<std::shared_ptr<ScriptEntry>>& scripts() {
    static thread_local auto* list = new std::vector<std::shared_ptr<ScriptEntry>>();
    return *list;
}

Value makeProcessingEvent() {
    return g_audioProcessingEventClass.make(new ProcessingEvent(), [](void* p) { delete static_cast<ProcessingEvent*>(p); });
}

bool listensTo(const ev::Persistent& target, const char* type) {
    if (ev::isFunction(ev::getProperty(target.get(), std::string("on") + type))) return true;
    const Value map = ev::getProperty(target.get(), "_listeners");
    return ev::isObject(map) && ev::isObject(ev::getProperty(map, type));
}

// One block: the event, and what its outputBuffer then holds.
void processBlock(const ScriptEntry& entry) {
    ScriptPipe& pipe = *entry.node->render->script;
    const size_t frames = static_cast<size_t>(pipe.frames);
    const size_t in = static_cast<size_t>(std::max(pipe.inputs, 1)), out = static_cast<size_t>(pipe.outputs);
    std::vector<float> heard(frames * in), made(frames * out, 0.0f);
    pipe.toScript.pop(heard.data(), heard.size());

    ev::Persistent target(entry.object.get());
    if (ev::isObject(target.get()) && entry.node->graph && listensTo(target, "audioprocess")) {
        const double rate = entry.node->graph->sampleRate();
        const double plays = entry.node->graph->now() + static_cast<double>(frames) / rate;
        ev::Persistent input(makeAudioBufferValue(static_cast<int>(in), pipe.frames, static_cast<int>(rate)));
        std::vector<std::vector<float>>& channels = hostAudioBufferOf(input.get())->channels;
        for (size_t c = 0; c < in; ++c)
            for (size_t i = 0; i < frames; ++i) channels[c][i] = heard[i * in + c];
        ev::Persistent output(makeAudioBufferValue(std::max(pipe.outputs, 1), pipe.frames, static_cast<int>(rate)));
        ObjectBuilder event(makeProcessingEvent());
        event.set("type", "audioprocess");
        event.set("target", target.get());
        event.set("currentTarget", target.get());
        event.set("playbackTime", ev::fromDouble(plays));
        event.set("inputBuffer", input.get());
        event.set("outputBuffer", output.get());
        dispatchTargetEvent(target.get(), "audioprocess", event.get());
        const std::shared_ptr<const PcmData> pcm = bufferPcm(output.get());
        for (size_t c = 0; c < out; ++c)
            for (size_t i = 0; i < frames; ++i) made[i * out + c] = pcm->channels[c][i];
    }
    if (pipe.fromScript.availableWrite() >= made.size()) pipe.fromScript.push(made.data(), made.size());
}

int channelsArg(std::span<const Value> a, size_t i, const char* what) {
    const uint32_t n = hasArg(a, i) ? saturateU32(ev::toDouble(a[i])) : 2;
    if (n > static_cast<uint32_t>(kMaxChannels)) {
        throwDomException("IndexSizeError", std::string("createScriptProcessor: ") + what + " must be in 0..32");
    }
    return static_cast<int>(n);
}

}  // namespace

ScriptPipe::ScriptPipe(int frames_, int inputs_, int outputs_)
    : frames(frames_), inputs(inputs_), outputs(outputs_),
      toScript(static_cast<size_t>(std::max(4 * frames_, 2 * kMostBehind)) * static_cast<size_t>(std::max(inputs_, 1)) + 1),
      fromScript(static_cast<size_t>(std::max(4 * frames_, 2 * kMostBehind)) * static_cast<size_t>(std::max(outputs_, 1)) + 1) {
    // A block to gather the first, and one for the script to work in.
    const std::vector<float> silence(static_cast<size_t>(2 * frames) * static_cast<size_t>(outputs), 0.0f);
    fromScript.push(silence.data(), silence.size());
}

void processScript(RenderNode& n, const AudioBus& in, AudioBus& out) {
    ScriptPipe& pipe = *n.script;
    const size_t inputs = static_cast<size_t>(std::max(pipe.inputs, 1)), outputs = static_cast<size_t>(pipe.outputs);
    float frames[kRenderQuantum * kMaxChannels];
    if (pipe.toScript.availableWrite() >= kRenderQuantum * inputs) {
        for (size_t c = 0; c < inputs; ++c)
            for (size_t i = 0; i < kRenderQuantum; ++i)
                frames[i * inputs + c] = (pipe.inputs > 0 && static_cast<int>(c) < in.channels)
                                             ? in.channel(static_cast<int>(c))[i]
                                             : 0.0f;
        pipe.toScript.push(frames, kRenderQuantum * inputs);
    }
    out.setSilent(std::max(pipe.outputs, 1));
    if (outputs == 0 || pipe.fromScript.availableRead() < kRenderQuantum * outputs) return;
    out.silent = false;
    pipe.fromScript.pop(frames, kRenderQuantum * outputs);
    for (size_t c = 0; c < outputs; ++c)
        for (size_t i = 0; i < kRenderQuantum; ++i) out.channel(static_cast<int>(c))[i] = frames[i * outputs + c];
}

int64_t nextScriptFrame(const AudioGraph& graph, int64_t frame) {
    int64_t next = INT64_MAX;
    for (const auto& s : scripts()) {
        if (s->node->graph != &graph) continue;
        const ScriptPipe& pipe = *s->node->render->script;
        const int64_t have = static_cast<int64_t>(pipe.toScript.availableRead()) / std::max(pipe.inputs, 1);
        next = std::min(next, frame + std::max<int64_t>(pipe.frames - have, kRenderQuantum));
    }
    return next;
}

void tickScriptProcessors(const AudioGraph* graph) {
    if (scripts().empty()) return;
    std::erase_if(scripts(), [](const auto& s) { return !s->node->graph || s->node->graph->closed; });
    // Handlers may make more of them.
    const std::vector<std::shared_ptr<ScriptEntry>> list = scripts();
    for (const auto& s : list) {
        const AudioGraph* g = s->node->graph;
        if (!g || (graph ? g != graph : !g->live())) continue;
        ScriptPipe& pipe = *s->node->render->script;
        const size_t channels = static_cast<size_t>(std::max(pipe.inputs, 1));
        const size_t block = static_cast<size_t>(pipe.frames) * channels;
        size_t waiting = pipe.toScript.availableRead() / block;
        // The program stood still for a while: go on from what is recent.
        const size_t most = std::max<size_t>(2, static_cast<size_t>(kMostBehind / pipe.frames));
        std::vector<float> lost(block);
        for (; g->live() && waiting > most; --waiting) pipe.toScript.pop(lost.data(), block);
        for (; waiting > 0; --waiting) processBlock(*s);
        g = s->node->graph;
        if (!g || !g->live()) continue;
        const bool connected = g->hears(*s->node) || !s->node->out.empty();
        const Value object = ev::isObject(s->pin.get()) ? s->pin.get() : s->object.get();
        s->pin.set(connected ? object : ev::undefined());
    }
}

void shutdownScriptProcessors() { scripts().clear(); }

// createScriptProcessor(bufferSize = 0, numberOfInputChannels = 2, numberOfOutputChannels = 2)
Value makeScriptProcessorNodeValue(Value contextValue, std::span<const Value> a) {
    uint32_t frames = hasArg(a, 0) ? saturateU32(ev::toDouble(a[0])) : 0;
    if (frames == 0) frames = kDefaultBlock;
    if (frames < 256 || frames > 16384 || (frames & (frames - 1)) != 0) {
        return throwDomException("IndexSizeError", "createScriptProcessor: bufferSize must be 0 or a power of 2 in 256..16384");
    }
    const int inputs = channelsArg(a, 1, "numberOfInputChannels"), outputs = channelsArg(a, 2, "numberOfOutputChannels");
    if (inputs == 0 && outputs == 0) {
        return throwDomException("IndexSizeError", "createScriptProcessor: a node needs input or output channels");
    }
    ev::Persistent context(contextValue);
    auto render = std::make_shared<RenderNode>(AudioNodeType::ScriptProcessor, 1, 1);
    render->script = std::make_shared<ScriptPipe>(static_cast<int>(frames), inputs, outputs);
    ObjectBuilder b(makeAudioNode(context.get(), g_scriptProcessorNodeClass, std::make_unique<HostAudioNode>(), std::move(render)));
    b.set("onaudioprocess", ev::null());
    auto entry = std::make_shared<ScriptEntry>();
    entry->node = hostAudioNodeOf(b.get())->node;
    entry->object.set(b.get());
    scripts().push_back(std::move(entry));
    if (!contextGraph(context.get())->live()) keepWithContext(context.get(), b.get());
    return b.get();
}

void installAudioScriptGlobals() {
    // Made by a context alone, as in a browser.
    g_scriptProcessorNodeClass.install("ScriptProcessorNode", 0, nullptr, [](ObjectBuilder& b) {
        b.accessor("bufferSize", [](Value self, std::span<const Value>) {
            const HostAudioNode* n = nodeOfKind(self, AudioNodeType::ScriptProcessor);
            return n ? ev::fromDouble(n->node->render->script->frames) : ev::undefined();
        }, nullptr);
    });
    g_scriptProcessorNodeClass.inherit(g_audioNodeClass);
    g_audioProcessingEventClass.install("AudioProcessingEvent", 2, [](Value, std::span<const Value> a) -> Value {
        if (a.size() < 2 || !ev::isObject(a[1])) return ev::throwTypeError("AudioProcessingEvent: 2 arguments required");
        ObjectBuilder event(makeProcessingEvent());
        event.set("type", ev::toUtf8(a[0]));
        for (const char* name : {"playbackTime", "inputBuffer", "outputBuffer"}) {
            ev::Persistent v(ev::getProperty(a[1], name));
            if (ev::isUndefined(v.get())) return ev::throwTypeError(std::string("AudioProcessingEvent: ") + name + " is required");
            event.set(name, v.get());
        }
        return event.get();
    }, nullptr);
}

}  // namespace broaudio::api
