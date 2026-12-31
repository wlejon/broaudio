#pragma once

#include "api.h"
#include "host_class.h"
#include "object_builder.h"
#include "host_audio_args.h"
#include "host_audio_graph.h"

#include <broaudio/dsp/biquad.h>
#include <broaudio/dsp/delay.h>
#include <broaudio/dsp/distortion.h>
#include <broaudio/dsp/fft.h>
#include <broaudio/dsp/params.h>
#include <broaudio/dsp/resampler.h>
#include <broaudio/engine.h>
#include <broaudio/io/audio_file.h>
#include <broaudio/io/serialization.h>
#include <broaudio/mic_tap.h>
#include <broaudio/midi/midi_input.h>
#include <broaudio/sequencer/sequence.h>
#include <broaudio/synth/modulation.h>
#include <broaudio/synth/voice_allocator.h>
#include <broaudio/synth/wavetable.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace broaudio::api {

struct LiveContext;
using LiveContextRef = std::shared_ptr<LiveContext>;

inline constexpr uint32_t kHostAudioContextTag       = 0x41435458u; // 'ACTX'
inline constexpr uint32_t kHostAudioNodeTag          = 0x414E4F44u; // 'ANOD'
inline constexpr uint32_t kHostAudioParamTag         = 0x41504152u; // 'APAR'
inline constexpr uint32_t kHostAudioBufferTag        = 0x41425546u; // 'ABUF'
inline constexpr uint32_t kHostPeriodicWaveTag       = 0x50574156u; // 'PWAV'
inline constexpr uint32_t kHostVoiceAllocatorTag     = 0x56414C43u; // 'VALC'
inline constexpr uint32_t kHostModMatrixTag          = 0x4D4F444Du; // 'MODM'
inline constexpr uint32_t kHostMidiInputTag          = 0x4D494449u; // 'MIDI'
inline constexpr uint32_t kHostSequenceTag           = 0x53455155u; // 'SEQU'
inline constexpr uint32_t kHostMediaStreamTag        = 0x4D535452u; // 'MSTR'

struct HostAudioContext {
    uint32_t tag = kHostAudioContextTag;
    std::string state = "suspended";
    LiveContextRef live;
    ~HostAudioContext();
};

// An AudioNode's native half: its place in its context's graph
// (host_audio_graph.h), where its settings, params and edges are. A kind that
// a script can ask about more than the graph needs to know has a struct of its
// own. None holds JS values: what a node references in JS (callbacks, its
// buffer) lives as properties on its own JS object, where the collector traces
// it.
struct HostAudioNode {
    uint32_t tag = kHostAudioNodeTag;
    GraphNodeRef node;
    bool hadBuffer = false;  // an AudioBufferSourceNode takes one buffer, ever

    HostAudioNode() = default;
    HostAudioNode(const HostAudioNode&) = delete;
    HostAudioNode& operator=(const HostAudioNode&) = delete;
    // In the sweep: tells the graph, touches no JS.
    virtual ~HostAudioNode();

    AudioNodeType kind() const { return node->render->kind; }
    AudioGraph* graph() const { return node->graph; }
    const ParamRef& param(size_t i) const { return node->params[i]; }
};

// What an AudioParam JS object's handle carries.
struct HostAudioParamHandle {
    uint32_t tag = kHostAudioParamTag;
    ParamRef param;

    double valueGet() const noexcept;
    void valueSet(double v);
    double defaultValueGet() const noexcept { return param ? static_cast<double>(param->defaultValue) : 1.0; }
    double minValueGet() const noexcept { return param ? static_cast<double>(param->minValue) : static_cast<double>(-3.4e38f); }
    double maxValueGet() const noexcept { return param ? static_cast<double>(param->maxValue) : static_cast<double>(3.4e38f); }
    double getValueAtTime(double t) const noexcept { return param ? static_cast<double>(param->evaluate(t)) : 0.0; }
};

// ---------------------------------------------------------------------------
// The live graphs (host_audio_live.cpp)
//
// An AudioContext's graph is a source of the engine's mix: the audio callback
// renders it (host_audio_live.h), and the JS thread publishes what a script
// changed when its turn is over, on every tick and before ctx.renderBlock.
// ---------------------------------------------------------------------------

// A context's graph by its JS object, AudioContext's or OfflineAudioContext's;
// null for anything else.
AudioGraph* contextGraph(Value context);
// The same; a TypeError in `who`'s name for anything else.
AudioGraph& requireGraph(Value context, const char* who);
// The sample rate a context renders at; the engine's for anything else.
int contextSampleRate(Value context);

LiveContextRef openLiveContext(int sampleRate);  // 0: the engine's
// A sound from outside for `context`'s graph, brought at the engine's rate.
std::shared_ptr<GraphInput> makeGraphInput(Value context, int stride);
void closeLiveContext(const LiveContextRef& live);
// Whether another AudioContext is open.
bool anyLiveContext();
// A source of a live graph that has begun: it counts as playing, and its JS
// node is held, as Web Audio keeps a playing source alive, until it has ended;
// then `ended` is fired at it. Nothing for an offline graph's.
void holdPlayingSource(const GraphNodeRef& node, Value object);
// The same for an offline context's, which holds its own (host_audio_offline.cpp).
void holdOfflineSource(Value object);
// The microphone's captured frames into `node`'s input, until it is gone.
void feedFromMic(const GraphNodeRef& node);
// Every live graph's changes to its renderer now, whether or not this turn of
// the program is over.
void flushLiveGraphs();
// Once per host tick, and after ctx.renderBlock: the graphs' own upkeep,
// queued events, `ended` of the sources that have. Runs JS.
void tickLiveParams();
// Drop every live graph and hold without running JS (shutdownAudio).
void shutdownLiveGraphs();
// The engine if one exists, without creating the default one.
broaudio::Engine* existingAudioEngine();

struct HostOscillatorNode : HostAudioNode {
    std::string type = "sine";
};

struct HostPeriodicWave {
    uint32_t tag = kHostPeriodicWaveTag;
    std::vector<float> real;
    std::vector<float> imag;
    bool disableNormalization = false;
};

struct HostAnalyserNode : HostAudioNode {
    int fftSize = 2048;
    double minDecibels = -100.0;
    double maxDecibels = -30.0;
    double smoothingTimeConstant = 0.8;
    // What it reads: 0 = what is connected to it, and with nothing connected
    // the engine's whole output; 1 = the microphone; 2 = both summed (the
    // microphone only while it is not muted).
    int source = 0;
    std::vector<float> smoothedMagnitudes;
    double analysedAt = -1.0;  // the context time they were made at
};

// An AudioBuffer's host copy. Shared like HostAudioParam: the JS object's
// handle and any node the buffer is assigned to each hold a reference.
struct HostAudioBuffer {
    int numberOfChannels = 1;
    int length = 0;
    int sampleRate = 48000;
    std::vector<std::vector<float>> channels;
    // The contents as a node last took them (bufferPcm).
    std::shared_ptr<const PcmData> pcm;
};

using BufferRef = std::shared_ptr<HostAudioBuffer>;

// The JS AudioBuffer's own half. `channelViews[ch]` is the Float32Array
// getChannelData(ch) handed out (undefined until then): the channel's live
// storage, which the script may write into. It is kept here rather than on
// the JS object, where a script could see, replace or delete it. No cycle
// runs through it (a view never references its AudioBuffer), so rooting it
// from the payload leaks nothing; the handle is made with a Deferred
// finalizer, because a Persistent may only be released on a plain host
// stack, never inside the sweep.
struct HostAudioBufferHandle {
    uint32_t tag = kHostAudioBufferTag;
    BufferRef buffer;
    std::vector<ev::Persistent> channelViews;
};

struct HostConvolverNode : HostAudioNode {
    bool normalize = true;
};

struct HostWaveShaperNode : HostAudioNode {
    std::string oversample = "none";
};

// Fire event `type` at a node or context: its `on<type>` property, then the
// listeners added with addEventListener, each called with this = the target
// and `event`, or, when that is not an object, a fresh {type, target,
// currentTarget}. Runs JS. (host_audio_nodes.cpp)
void dispatchTargetEvent(Value target, const char* type, Value event);
// addEventListener / removeEventListener / dispatchEvent on a prototype (the
// EventTarget members of AudioNode and AudioContext).
void decorateEventTargetMembers(ObjectBuilder& b);
void inheritEventTarget(HostClass& cls);
// On the next tick `state` is the context's, its `statechange` is due and
// `promise` resolves. Without a promise: the start of a new one.
void changeStateOnTick(Value context, const char* state, Value promise);
// Fire `type` at `target` on the next tick (tickLiveParams), as the context's
// statechange is queued after the change it reports.
void queueTargetEvent(Value target, const char* type);

struct HostVoiceAllocator {
    uint32_t tag = kHostVoiceAllocatorTag;
    std::unique_ptr<broaudio::VoiceAllocator> allocator;
};

struct HostModMatrix {
    uint32_t tag = kHostModMatrixTag;
    broaudio::ModMatrix* matrix = nullptr;
};

struct HostMidiInput {
    uint32_t tag = kHostMidiInputTag;
    std::unique_ptr<broaudio::MidiInput> midi;
};

struct HostSequence {
    uint32_t tag = kHostSequenceTag;
    std::unique_ptr<broaudio::Sequence> seq;
    // One stable key per automation lane, in lane order. A lane's JS
    // callback lives on the sequence object as `_laneCbs["k<key>"]` (traced,
    // so a callback closing over its sequence is collectable), and the
    // lane's C++ closure captures only the key -- removing a lane shifts the
    // indices of the ones after it but never re-points them.
    std::vector<int> laneKeys;
    int nextLaneKey = 0;
};

struct HostMediaStream {
    uint32_t tag = kHostMediaStreamTag;
};

// ---------------------------------------------------------------------------
// HostClass Declarations (extern)
// ---------------------------------------------------------------------------

extern HostClass g_audioNodeClass;
extern HostClass g_audioDestinationNodeClass;
extern HostClass g_audioParamClass;
extern HostClass g_audioContextClass;
extern HostClass g_audioBufferClass;
extern HostClass g_periodicWaveClass;
extern HostClass g_voiceAllocatorClass;
extern HostClass g_modMatrixClass;
extern HostClass g_midiInputClass;
extern HostClass g_sequenceClass;
extern HostClass g_mediaStreamClass;

// ---------------------------------------------------------------------------
// Destructors
// ---------------------------------------------------------------------------

void hostAudioContextDtor(void* p);
void hostAudioNodeDtor(void* p);  // every node class's
void hostAudioParamDtor(void* p);
void hostAudioBufferDtor(void* p);
void hostPeriodicWaveDtor(void* p);
void hostVoiceAllocatorDtor(void* p);
void hostModMatrixDtor(void* p);
void hostMidiInputDtor(void* p);
void hostSequenceDtor(void* p);
void hostMediaStreamDtor(void* p);

// ---------------------------------------------------------------------------
// Unwrap Helpers
// ---------------------------------------------------------------------------

HostAudioContext* hostAudioContextOf(Value v);
HostAudioNode* hostAudioNodeOf(Value v);
HostAudioParam* hostAudioParamOf(Value v);
ParamRef hostAudioParamRef(Value v);
HostAudioBuffer* hostAudioBufferOf(Value v);
BufferRef hostAudioBufferRef(Value v);
// The Float32Array getChannelData(ch) returned for AudioBuffer `v`, or
// undefined when there is none (never asked for, or `v` is not an
// AudioBuffer). Allocates nothing.
Value audioBufferChannelView(Value v, int ch);
// The contents of AudioBuffer `v` now, as a node takes them; the last taken
// when nothing changed since. Null when `v` is not one. Allocates nothing in
// the JS heap.
std::shared_ptr<const PcmData> bufferPcm(Value v);
HostPeriodicWave* hostPeriodicWaveOf(Value v);

template <typename T = HostAudioNode>
T* nodeOfKind(Value v, AudioNodeType kind) {
    HostAudioNode* n = hostAudioNodeOf(v);
    return n && n->kind() == kind ? static_cast<T*>(n) : nullptr;
}

inline HostOscillatorNode* oscOf(Value v) { return nodeOfKind<HostOscillatorNode>(v, AudioNodeType::Oscillator); }
inline HostAnalyserNode* analyserOf(Value v) { return nodeOfKind<HostAnalyserNode>(v, AudioNodeType::Analyser); }
inline HostWaveShaperNode* waveShaperOf(Value v) { return nodeOfKind<HostWaveShaperNode>(v, AudioNodeType::WaveShaper); }
inline HostConvolverNode* convolverOf(Value v) { return nodeOfKind<HostConvolverNode>(v, AudioNodeType::Convolver); }

HostVoiceAllocator* hostVoiceAllocatorOf(Value v);
HostModMatrix* hostModMatrixOf(Value v);
HostMidiInput* hostMidiInputOf(Value v);
HostSequence* hostSequenceOf(Value v);
HostMediaStream* hostMediaStreamOf(Value v);

// ---------------------------------------------------------------------------
// Helpers & Node Value Creators
// ---------------------------------------------------------------------------

// `param.value = val`: what was scheduled is dropped.
void setAudioParamValue(const ParamRef& p, float val);
ParamRef makeAudioParam(float value, float minValue, float maxValue);
Value makeAudioParamValue(const ParamRef& param);

inline constexpr float kMostFloat = 3.402823466e+38f;

// A param of a kind of node, in the order Renderer::process reads them.
struct ParamSpec {
    const char* name;
    float value;
    float minValue = -kMostFloat;
    float maxValue = kMostFloat;
    bool alwaysKRate = false;
};
// Joins `host` (its own, new) to `graph` as `render`, with the channel mixing
// Web Audio gives its kind, and makes its JS object, which has `context` and, by
// "_<name>", each param.
Value makeAudioNode(Value context, HostClass& cls, std::unique_ptr<HostAudioNode> host,
                    std::shared_ptr<RenderNode> render, std::span<const ParamSpec> params = {});
// Joins `render` to `graph` with the channel mixing Web Audio gives its kind.
GraphNodeRef joinGraph(AudioGraph& graph, std::shared_ptr<RenderNode> render, std::vector<ParamRef> params);
// `class Mine extends GainNode`: `node`, which `cls` made, as the Mine that
// `instance` (its constructor's receiver) is.
Value asSubclass(Value instance, HostClass& cls, Value node);
// A node constructor, `new X(context, options)`: `make` checks the context, and
// each of `members` that the options have is then set on the node, a param's
// value or the property of that name. So are the three channel mixing members.
// `params`: its AudioParams, read-only accessors of the class.
// What a script may ask an AudioBuffer to be; throws NotSupportedError else.
void requireBufferShape(double channels, double length, double sampleRate);

void installNodeClass(HostClass& cls, const char* name, Value (*make)(Value context, Value options),
                      std::function<void(ObjectBuilder&)> decorate, std::vector<const char*> members,
                      std::vector<const char*> params = {});
void applyNodeOptions(Value node, Value options, const std::vector<const char*>& members);
// A member of an options object, or `fallback` when there is none.
// WebIDL's integers: what is not finite is 0.
double integerOption(Value options, const char* name, double fallback);
double numberOption(Value options, const char* name, double fallback);

// AudioNode and GainNode (host_audio_nodes.cpp), the sources
// (host_audio_sources.cpp), AnalyserNode (host_audio_analyser.cpp)
void decorateAudioNodeProto(ObjectBuilder& b);
void installAudioParamClass();
void installAudioNodeGlobals();
void installAudioSourceGlobals();
void installAudioAnalyserGlobals();
Value makeGainNodeValue(Value context, Value options);
Value makeOscillatorNodeValue(Value context, Value options);
Value makeConstantSourceNodeValue(Value context, Value options);
Value makeAudioBufferSourceNodeValue(Value context, Value options);
Value makePeriodicWaveValue(std::vector<float> real, std::vector<float> imag, bool disableNorm);
Value periodicWaveOf(Value real, Value imag, bool disableNorm);  // as a script gives them

// BiquadFilterNode and IIRFilterNode (host_audio_filters.cpp)
void installAudioFilterGlobals();
Value makeBiquadFilterNodeValue(Value context, Value options);
Value makeIIRFilterNodeValue(Value context, Value feedforward, Value feedback);
Value makeAnalyserNodeValue(Value context, Value options);

// Buffer creators & decorators (host_audio_buffer.cpp)
void decorateAudioBufferProto(ObjectBuilder& b);
Value makeAudioBufferValue(int channels, int length, int sampleRate);
// The global AudioBuffer class on the calling thread, once. installAudio
// mounts it with the rest of Web Audio; installSynthGraph mounts it alone so
// render() works in a worker realm, which has no AudioContext.
void installAudioBufferClass();

// Context creators & decorators (host_audio_context.cpp)
void decorateAudioContextProto(ObjectBuilder& b);
// The node factories and decodeAudioData, on AudioContext.prototype and
// OfflineAudioContext.prototype alike.
void decorateBaseAudioContextMembers(ObjectBuilder& b);
Value makeAudioContextValue(Value options);

// OfflineAudioContext (host_audio_offline.cpp)
void installOfflineAudioGlobals();
AudioGraph* offlineContextGraph(Value context);
extern HostClass g_offlineAudioContextClass;

// ScriptProcessorNode (host_audio_script.cpp).
void installAudioScriptGlobals();
Value makeScriptProcessorNodeValue(Value context, std::span<const Value> args);
// The `audioprocess` events that are due, of `graph` alone or, without one, of
// every live graph. Runs JS.
void tickScriptProcessors(const AudioGraph* graph = nullptr);
// The frame at which the next of `graph`'s script processors has to be asked,
// after `frame`; INT64_MAX without one.
int64_t nextScriptFrame(const AudioGraph& graph, int64_t frame);
void shutdownScriptProcessors();
// Keeps `object` for as long as `context` is.
void keepWithContext(Value context, Value object);

// Panners, the destination and the listener (host_audio_spatial.cpp)
void installAudioSpatialGlobals();
Value makeDestinationNodeValue(Value context);
// The context's AudioListener; its params are the graph's.
Value makeListenerValue(AudioGraph& graph);
Value makePannerNodeValue(Value context, Value options);
Value makeStereoPannerNodeValue(Value context, Value options);

// Delay, compressor, shaper, convolver, splitter and merger
// (host_audio_effects.cpp), and the bus methods (host_audio_dsp.cpp)
void installAudioEffectGlobals();
Value makeDelayNodeValue(Value context, double maxDelayTime);
Value makeDynamicsCompressorNodeValue(Value context, Value options);
Value makeWaveShaperNodeValue(Value context, Value options);
Value makeConvolverNodeValue(Value context, Value options);
Value makeChannelSplitterNodeValue(Value context, double numberOfOutputs);
Value makeChannelMergerNodeValue(Value context, double numberOfInputs);
void registerAudioContextBuses(ObjectBuilder& b);

// Synth creators & globals (host_audio_synth.cpp)
void installAudioSynthGlobals();
void installAudioSequencerGlobals();
Value makeVoiceAllocatorValue(int maxVoices);
Value makeModMatrixValue();
Value makeMidiInputValue();
// `allocatorObj` is the VoiceAllocator JS object; the sequence keeps it (as
// `_allocator`) so update() can run the allocator's voice-setup callback.
Value makeSequenceValue(Value allocatorObj);
Value makeMediaStreamValue();

// MediaElementAudioSourceNode (host_audio_media_element.cpp).
void installAudioMediaElementGlobals();
Value makeMediaElementSourceNodeValue(Value context, Value element);
// A node of `nodeClass` for the sound of what plays into `out`: from now on
// into the node alone. It lives as long as `out` does.
Value makeOutputSourceNodeValue(Value context, std::shared_ptr<MediaElementOutput> out, HostClass& nodeClass);
void tickMediaElementSources();
void shutdownMediaElementSources();

// MediaStreamAudioSourceNode of any MediaStream, and
// MediaStreamAudioDestinationNode (host_audio_media_stream.cpp).
void installAudioMediaStreamGlobals();
void registerAudioContextMedia(ObjectBuilder& b);

// AudioWorklet (host_audio_worklet.h).
void installAudioWorkletGlobals();
Value audioWorkletOf(Value context);
void tickAudioWorklets();
void closeAudioWorklet(Value context);
void registerAudioContextVoice(ObjectBuilder& b);
void registerAudioContextClips(ObjectBuilder& b);
// The rest of the AudioContext surface, one file each: short ADSR names,
// unison, per-voice spatial, bus routing, note scheduling
// (host_audio_voice_ext.cpp); clip introspection, playback transport,
// per-instance spatial, streams (host_audio_playback.cpp); chorus feedback,
// EQ, distortion, effect order, offline processing (host_audio_bus_fx.cpp).
void registerAudioContextVoiceExt(ObjectBuilder& b);
void registerAudioContextPlayback(ObjectBuilder& b);
void registerAudioContextBusFx(ObjectBuilder& b);
// getModMatrix, wavetables, getSpectrum, renderBlock
// (host_audio_synth_ext.cpp).
void registerAudioContextSynthExt(ObjectBuilder& b);
// The four preset families (voice / bus / mod / engine) as plain JS objects:
// toJson / fromJson / apply, plus savePreset / loadPreset
// (host_audio_presets.cpp).
void registerAudioContextPresets(ObjectBuilder& b);
// Sequence automation lanes/points beyond addAutomationLane
// (host_audio_sequence_ext.cpp); called from decorateSequenceProto.
void decorateSequenceAutomation(ObjectBuilder& b);
// The property name a lane's callback has in the sequence's `_laneCbs`.
inline std::string sequenceLaneKey(int key) { return "k" + std::to_string(key); }
// ---------------------------------------------------------------------------
// File paths and background work (host_audio_io.cpp)
// ---------------------------------------------------------------------------
// A path the app handed a loader or saver, resolved and asked of the host's
// access gate (embed/embed_access.h; api.h, "Access").
struct AudioPath {
    std::string resolved;  // what the host's resolver made of it (api.h setPathResolver)
    std::string subject;   // `resolved` absolute and lexically normal: what the gate was asked
    std::string refusal;   // the gate's sentence; empty when allowed
};
// Read: the path resolves as given. Write: the parent directory resolves (it
// exists), the file name is appended.
AudioPath askAudioRead(const std::string& path);
AudioPath askAudioWrite(const std::string& path);
// The same for a synchronous native: the resolved path, or the refusal thrown
// (an Error, code EACCES, the path; it never returns then).
std::string audioReadPath(const std::string& path);
std::string audioWritePath(const std::string& path);
// createClipFromFileAsync's worker: decodes `resolvedPath` on a background
// thread and returns the promise that tickAsyncJobs() (api.h) later settles
// on the JS thread — resolved with the clip id, or rejected with an Error
// whose message is "<path>: <decoder's reason>".
Value launchClipLoad(const std::string& resolvedPath);
// decodeAudioData (host_audio_decode.cpp): `bytes` decoded to `rate` on a
// thread of its own; the promise settles, and the callbacks (or undefined) are
// called, from tickDecodes, which tickAsyncJobs() calls.
Value launchDecode(std::vector<uint8_t> bytes, int rate, Value onSuccess, Value onError);
void tickDecodes();
void shutdownDecodes();
// Join every outstanding job without touching JS (shutdownAudio).
void shutdownAsyncJobs();
void shutdownActiveMic();
void shutdownActiveLoopback();
// Wavetable bank registry helpers
std::shared_ptr<broaudio::WavetableBank> findWavetable(int id);
int registerWavetable(std::shared_ptr<broaudio::WavetableBank> bank);
void deleteWavetable(int id);
// String/Enum parsers & formatters
broaudio::BiquadFilter::Type parseFilterType(const std::string& str);
const char* filterTypeToString(broaudio::BiquadFilter::Type type);
broaudio::Waveform parseWaveform(const std::string& str);
const char* waveformToString(broaudio::Waveform wf);
broaudio::DistortionMode parseDistortionMode(const std::string& str);
const char* distortionModeToString(broaudio::DistortionMode mode);
broaudio::LfoShape parseLfoShape(const std::string& str);
const char* lfoShapeToString(broaudio::LfoShape shape);
broaudio::ModSource parseModSource(const std::string& str);
const char* modSourceToString(broaudio::ModSource src);
broaudio::ModDest parseModDest(const std::string& str);
const char* modDestToString(broaudio::ModDest dst);
broaudio::DistanceModel parseDistanceModel(const std::string& str);
const char* distanceModelToString(broaudio::DistanceModel model);
broaudio::EffectSlot parseEffectSlot(const std::string& str, broaudio::EffectSlot def);
const char* effectSlotToString(broaudio::EffectSlot slot);
broaudio::StealPolicy parseStealPolicy(const std::string& str);
void installAudioGlobals();
} // namespace broaudio::api
