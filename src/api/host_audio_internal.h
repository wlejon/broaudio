#pragma once

#include "api.h"
#include "host_class.h"
#include "object_builder.h"
#include "host_audio_args.h"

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
inline constexpr uint32_t kHostMediaStreamNodeTag    = 0x4D534E44u; // 'MSND'

struct HostAudioContext {
    uint32_t tag = kHostAudioContextTag;
    std::string state = "running";
    std::vector<int> voiceIds;
};

enum class AudioNodeType : uint8_t {
    Destination = 0,
    Gain,
    Oscillator,
    BiquadFilter,
    Analyser,
    BufferSource,
    Panner,
    StereoPanner,
    Delay,
    DynamicsCompressor,
    WaveShaper,
    Convolver,
    ChannelSplitter,
    ChannelMerger,
    MediaStreamSource,
    MediaElementSource,
    MediaStreamDestination,
    ConstantSource,
    IIRFilter,
    AudioWorklet,
    Generic,
};

// An OfflineAudioContext's clock (host_audio_offline.cpp): the time its
// rendering has reached. Shared by the context and every param made for it,
// which schedule against it rather than the engine's clock.
struct OfflineClock {
    double time = 0.0;
};

// A node's state between an offline render's quanta (its phase, filter
// memory, delay line, ...): host_audio_offline_graph.cpp owns the type.
struct OfflineNodeState;

// A node's native half. It holds no JS values: what a node references in JS
// (its connect() targets, callbacks) lives as properties on its own JS
// object, where the collector traces it, so a cycle through a node (a
// feedback loop, a callback closing over the node) is collectable. See
// connectTargetsOf.
struct HostAudioNode {
    uint32_t tag = kHostAudioNodeTag;
    AudioNodeType nodeType = AudioNodeType::Generic;
    // Made by an OfflineAudioContext: rendered by its graph
    // (host_audio_offline_graph.cpp), never by the engine.
    bool offline = false;
    // The channel mixing of the node's inputs (Web Audio's channelCount,
    // channelCountMode, channelInterpretation), which the offline graph
    // follows. 0 = max / speakers.
    enum : uint8_t { kModeMax = 0, kModeClampedMax = 1, kModeExplicit = 2 };
    uint32_t channelCount = 2;
    uint8_t channelCountMode = kModeMax;
    bool discrete = false;
    // The output and input of each connect() edge, in the order of the
    // node's `_targets` (output << 16 | input; 0 for an AudioParam's).
    std::vector<uint32_t> targetPorts;
    std::shared_ptr<OfflineNodeState> offlineState;
};

enum class AudioParamTarget : uint8_t {
    Generic = 0,
    Gain,
    VoiceFrequency,
    VoiceDetune,
    VoicePan,
    FilterFrequency,
    FilterQ,
    FilterGain,
    PlaybackRate,
    PlaybackDetune,
    FilterDetune,
    DelayTime,
    Pan,
    PannerPositionX,
    PannerPositionY,
    PannerPositionZ,
    PannerOrientationX,
    PannerOrientationY,
    PannerOrientationZ,
    CompressorThreshold,
    CompressorKnee,
    CompressorRatio,
    CompressorAttack,
    CompressorRelease,
    VoiceAttack,
    VoiceDecay,
    VoiceSustain,
    VoiceRelease,
    VoicePitchBend,
};

enum class ParamEventType : uint8_t {
    SetValue,
    LinearRamp,
    ExponentialRamp,
    SetTarget,
    SetValueCurve,
};

struct ParamTimelineEvent {
    ParamEventType type = ParamEventType::SetValue;
    double time = 0.0;
    double duration = 0.0;
    float value = 0.0f;
    float timeConstant = 0.0f;
    std::vector<float> curve;
};

// An AudioParam's state. Shared ownership: the JS AudioParam object's handle
// holds one reference and every node (or live source) that reads the param
// holds another, so a node never reads a param the collector has freed — a
// script can delete or overwrite `node.gain` without leaving the node
// pointing at nothing.
struct HostAudioParam {
    AudioParamTarget target = AudioParamTarget::Generic;
    int targetId = -1;
    float value = 1.0f;
    float defaultValue = 1.0f;
    float minValue = -3.402823466e+38f;
    float maxValue = 3.402823466e+38f;
    // k-rate params (a buffer source's playbackRate and detune, a panner's
    // ...) are evaluated once per render quantum, the rest per sample.
    bool kRate = false;
    // An offline context's param: scheduled against that context's clock.
    std::shared_ptr<const OfflineClock> clock;

    // The time a schedule call counts as "now".
    double now() const;

    std::vector<ParamTimelineEvent> timeline;

    float evaluate(double t) const;
    void addSetValue(float val, double startTime);
    void addLinearRamp(float val, double endTime);
    void addExponentialRamp(float val, double endTime);
    void addSetTarget(float target, double startTime, float timeConstant);
    void addSetValueCurve(const float* data, size_t count, double startTime, double duration);
    void cancelScheduledValues(double cancelTime);
    void cancelAndHoldAtTime(double cancelTime);
};

using ParamRef = std::shared_ptr<HostAudioParam>;

// What an AudioParam JS object's handle carries.
struct HostAudioParamHandle {
    uint32_t tag = kHostAudioParamTag;
    ParamRef param;

    double valueGet() const noexcept;
    void valueSet(double v) noexcept;
    double defaultValueGet() const noexcept { return param ? static_cast<double>(param->defaultValue) : 1.0; }
    double minValueGet() const noexcept { return param ? static_cast<double>(param->minValue) : static_cast<double>(-3.4e38f); }
    double maxValueGet() const noexcept { return param ? static_cast<double>(param->maxValue) : static_cast<double>(3.4e38f); }
    double getValueAtTime(double t) const noexcept { return param ? static_cast<double>(param->evaluate(t)) : 0.0; }
};

// ---------------------------------------------------------------------------
// Live params (host_audio_live.cpp)
//
// Engine state that is a function of AudioParams -- a voice's frequency is
// frequency * 2^(detune/1200), its gain the product of its own gain and every
// GainNode on its path, a filter slot's cutoff frequency * 2^(detune/1200) --
// is recomputed from the params whenever one changes and on every tick, so
// value sets and scheduled automation reach sources that are already
// playing. Automation is evaluated at control rate: once per host tick
// (tickAsyncJobs) and once per 128-frame render quantum inside
// ctx.renderBlock; the engine's parameter smoothers interpolate between.
// ---------------------------------------------------------------------------

// A playing (or, for an oscillator, playable) source and the params that
// shape it. Built by start()'s graph walk; the path fields describe the
// nodes downstream of the source (gains multiply, the stereo pan and panner
// position apply). Holds no JS values.
struct LiveSource {
    enum class Kind : uint8_t { Voice, Playback };
    Kind kind = Kind::Voice;
    int id = -1;             // engine voice id / playback id
    ParamRef pitch;          // oscillator frequency / buffer playbackRate
    ParamRef detune;         // cents on top of pitch
    float rateScale = 1.0f;  // playback: buffer sample rate / engine rate
    bool mono = true;        // one channel, which the engine pans into two
    ParamRef ownGain;        // oscillator's own gain param
    ParamRef ownPan;         // oscillator's own pan param
    std::vector<ParamRef> pathGains;
    ParamRef pathPan;        // a StereoPannerNode's pan on the path
    ParamRef position[3];    // a PannerNode's position on the path
    bool ended = false;
    // Last values written, so a refresh that changes nothing writes nothing.
    float lastGain = -1.0f, lastPitch = -1.0f, lastPan = -2.0f;
    float lastPos[3] = {0.0f, 0.0f, 0.0f};
    bool posWritten = false;
};

// What a source's gain is multiplied by on its way to the engine. The engine
// pans every mono source with equal power, 3 dB down in the centre; that is a
// panner node's sound, and a source with none on its path plays at full level.
float unpannedGain(const LiveSource& s, double t);

// A BiquadFilterNode's slot: cutoff = frequency * 2^(detune/1200).
struct LiveFilter {
    int slot = -1;
    ParamRef frequency;
    ParamRef detune;
    float lastFrequency = -1.0f;
};

// DynamicsCompressorNode.threshold is in dB, as Web Audio defines it; the
// engine's bus compressor takes its threshold as a linear amplitude (0..1).
inline float compressorThresholdLinear(float thresholdDb) {
    return std::pow(10.0f, thresholdDb / 20.0f);
}

// While an OfflineAudioContext's factory makes a node (host_audio_offline.cpp):
// that context's clock, else null. The node and param makers read it: an
// offline node takes nothing from the engine (no voice, no filter slot) and
// its params schedule on the clock and drive no engine state.
std::shared_ptr<const OfflineClock> offlineCreationClock();

// Registration. The registry keeps weak references (the node owns its
// LiveSource / LiveFilter) except for playing sources, below.
void registerLiveSource(const std::shared_ptr<LiveSource>& src);
void registerLiveFilter(const std::shared_ptr<LiveFilter>& filter);
// A param got a timeline: evaluate it every tick until the timeline empties.
void noteAutomatedParam(const ParamRef& param);
// A param's timeline was edited: note it for per-tick evaluation and apply
// its value at the current time. Leaves `param->value` (the value the
// timeline's first ramp starts from) alone.
void paramTimelineChanged(const ParamRef& param);
// A buffer source or oscillator that started playing: the registry holds it (and roots its
// JS node, as Web Audio keeps a playing source alive) until its playback ends
// or is stopped, then calls the node's `onended` on the next tick.
void holdPlayingSource(const std::shared_ptr<LiveSource>& src, Value node);
// Recompute and write every live source, filter and automated param at
// engine time `t`. Never runs JS.
void refreshLiveParams(double t);
// refreshLiveParams(now), then dispatch `onended` for finished sources
// (runs JS). What the host tick and renderBlock call.
void tickLiveParams();
// Drop the playing holds without running JS (shutdownAudio).
void shutdownLiveParams();
// The engine if one exists, without creating the default one.
broaudio::Engine* existingAudioEngine();

struct HostGainNode {
    HostAudioNode base;
    ParamRef gainParam;
};

struct HostOscillatorNode {
    HostAudioNode base;
    int voiceId = -1;
    std::string type = "sine";
    bool started = false;
    bool stopped = false;
    ParamRef frequencyParam;
    ParamRef detuneParam;
    ParamRef gainParam;
    ParamRef panParam;
    std::shared_ptr<LiveSource> live;  // registered at creation: the voice exists from then
    // start() / stop() times (an offline node's schedule) and the custom
    // wave setPeriodicWave gave it.
    double startTime = -1.0;
    double stopTime = 1e300;
    std::vector<float> waveReal, waveImag;
    bool waveNormalize = true;
};

struct HostPeriodicWave {
    uint32_t tag = kHostPeriodicWaveTag;
    std::vector<float> real;
    std::vector<float> imag;
    bool disableNormalization = false;
    std::shared_ptr<broaudio::WavetableBank> wavetable;
};

struct HostBiquadFilterNode {
    HostAudioNode base;
    int slot = -1;
    std::string type = "lowpass";
    ParamRef frequencyParam;
    ParamRef detuneParam;
    ParamRef qParam;
    ParamRef gainParam;
    std::shared_ptr<LiveFilter> live;
};

struct HostAnalyserNode {
    HostAudioNode base;
    int fftSize = 2048;
    float minDecibels = -100.0f;
    float maxDecibels = -30.0f;
    float smoothingTimeConstant = 0.8f;
    // What the analyser taps: 0 = engine output, 1 = microphone, 2 = both
    // summed (mic only while it is not muted). A MediaStreamAudioSourceNode
    // connect()ed to the analyser sets 1; the `source` property sets any.
    int source = 0;
    std::vector<float> smoothedMagnitudes;
    std::shared_ptr<broaudio::AnalysisBuffer> inputTapBuffer;
    bool hasConnectedInput = false;
};

// An AudioBuffer's host copy. Shared like HostAudioParam: the JS object's
// handle and any node the buffer is assigned to each hold a reference.
struct HostAudioBuffer {
    int numberOfChannels = 1;
    int length = 0;
    int sampleRate = 48000;
    std::vector<std::vector<float>> channels;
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

struct HostAudioBufferSourceNode {
    HostAudioNode base;
    BufferRef buffer;
    ParamRef playbackRateParam;
    ParamRef detuneParam;
    bool loop = false;
    double loopStart = 0.0;
    double loopEnd = 0.0;
    int clipId = -1;
    int playbackId = -1;
    int playSampleRate = 0;  // the started buffer's rate: loop points are converted with it
    bool started = false;
    bool stopped = false;
    std::shared_ptr<LiveSource> live;  // set by start()
    // start(when, offset, duration) and stop(when), for an offline node.
    double startTime = -1.0;
    double startOffset = 0.0;
    double startDuration = -1.0;  // none
    double stopTime = 1e300;
};

// ConstantSourceNode (an offline context's): `offset` on its output while
// started.
struct HostConstantSourceNode {
    HostAudioNode base;
    ParamRef offsetParam;
    bool started = false;
    double startTime = -1.0;
    double stopTime = 1e300;
};

// IIRFilterNode (an offline context's): the coefficients as given.
struct HostIIRFilterNode {
    HostAudioNode base;
    std::vector<double> feedforward, feedback;
};

struct HostPannerNode {
    HostAudioNode base;
    std::string panningModel = "equalpower";
    std::string distanceModel = "inverse";
    float refDistance = 1.0f;
    float maxDistance = 10000.0f;
    float rolloffFactor = 1.0f;
    float coneInnerAngle = 360.0f;
    float coneOuterAngle = 360.0f;
    float coneOuterGain = 0.0f;
    float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
    float orientX = 1.0f, orientY = 0.0f, orientZ = 0.0f;
    ParamRef positionParams[3];     // positionX / Y / Z
    ParamRef orientationParams[3];  // orientationX / Y / Z
};

struct HostStereoPannerNode {
    HostAudioNode base;
    ParamRef panParam;
    float pan = 0.0f;
};

struct HostDelayNode {
    HostAudioNode base;
    ParamRef delayTimeParam;
    double maxDelayTime = 1.0;
};

struct HostDynamicsCompressorNode {
    HostAudioNode base;
    ParamRef thresholdParam;
    ParamRef kneeParam;
    ParamRef ratioParam;
    ParamRef attackParam;
    ParamRef releaseParam;
    float reduction = 0.0f;
    float envelope = 0.0f;
};

struct HostWaveShaperNode {
    HostAudioNode base;
    std::vector<float> curve;
    std::string oversample = "none";
};

struct HostConvolverNode {
    HostAudioNode base;
    BufferRef buffer;
    bool normalize = true;
};

// A source's start() reaching a master-bus effect node (Delay, Dynamics-
// Compressor, WaveShaper, Convolver): switch the bus effect on from the
// node's params at engine time `t`, and bind a Delay's / compressor's params
// to the master bus so later sets and automation reach it live. Any other
// node type is ignored. (host_audio_nodes.cpp)
void engageMasterEffect(broaudio::Engine& eng, HostAudioNode* node, double t);

// Fire event `type` at a node or context: its `on<type>` property, then the
// listeners added with addEventListener, each called with this = the target
// and `event`, or, when that is not an object, a fresh {type, target,
// currentTarget}. Runs JS. (host_audio_nodes.cpp)
void dispatchTargetEvent(Value target, const char* type, Value event);
// addEventListener / removeEventListener / dispatchEvent on a prototype (the
// EventTarget members of AudioNode and AudioContext).
void decorateEventTargetMembers(ObjectBuilder& b);
// Fire `type` at `target` on the next tick (tickLiveParams), as the context's
// statechange is queued after the change it reports.
void queueTargetEvent(Value target, const char* type);

struct HostChannelSplitterNode {
    HostAudioNode base;
    int numberOfOutputs = 6;
};

struct HostChannelMergerNode {
    HostAudioNode base;
    int numberOfInputs = 6;
};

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

struct HostMediaStreamAudioSourceNode {
    HostAudioNode base;
};

// ---------------------------------------------------------------------------
// HostClass Declarations (extern)
// ---------------------------------------------------------------------------

extern HostClass g_audioNodeClass;
extern HostClass g_audioDestinationNodeClass;
extern HostClass g_audioParamClass;
extern HostClass g_audioContextClass;
extern HostClass g_audioBufferClass;
extern HostClass g_gainNodeClass;
extern HostClass g_oscillatorNodeClass;
extern HostClass g_periodicWaveClass;
extern HostClass g_biquadFilterNodeClass;
extern HostClass g_analyserNodeClass;
extern HostClass g_audioBufferSourceNodeClass;
extern HostClass g_pannerNodeClass;
extern HostClass g_stereoPannerNodeClass;
extern HostClass g_delayNodeClass;
extern HostClass g_dynamicsCompressorNodeClass;
extern HostClass g_waveShaperNodeClass;
extern HostClass g_convolverNodeClass;
extern HostClass g_channelSplitterNodeClass;
extern HostClass g_channelMergerNodeClass;
extern HostClass g_voiceAllocatorClass;
extern HostClass g_modMatrixClass;
extern HostClass g_midiInputClass;
extern HostClass g_sequenceClass;
extern HostClass g_mediaStreamClass;
extern HostClass g_mediaStreamAudioSourceNodeClass;
extern HostClass g_mediaElementAudioSourceNodeClass;

// ---------------------------------------------------------------------------
// Destructors
// ---------------------------------------------------------------------------

void hostAudioContextDtor(void* p);
void hostAudioNodeDtor(void* p);
void hostAudioParamDtor(void* p);
void hostAudioBufferDtor(void* p);
void hostGainDtor(void* p);
void hostOscillatorDtor(void* p);
void hostPeriodicWaveDtor(void* p);
void hostBiquadFilterDtor(void* p);
void hostAnalyserDtor(void* p);
void hostAudioBufferSourceDtor(void* p);
void hostPannerDtor(void* p);
void hostStereoPannerDtor(void* p);
void hostDelayDtor(void* p);
void hostDynamicsCompressorDtor(void* p);
void hostWaveShaperDtor(void* p);
void hostConvolverDtor(void* p);
void hostChannelSplitterDtor(void* p);
void hostChannelMergerDtor(void* p);
void hostVoiceAllocatorDtor(void* p);
void hostModMatrixDtor(void* p);
void hostMidiInputDtor(void* p);
void hostSequenceDtor(void* p);
void hostMediaStreamDtor(void* p);
void hostMediaStreamAudioSourceNodeDtor(void* p);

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
HostPeriodicWave* hostPeriodicWaveOf(Value v);

template <typename T>
T* nodeOfKind(Value v, AudioNodeType kind) {
    HostAudioNode* n = hostAudioNodeOf(v);
    if (!n || n->nodeType != kind) return nullptr;
    return reinterpret_cast<T*>(n);
}

inline HostOscillatorNode* oscOf(Value v) {
    return nodeOfKind<HostOscillatorNode>(v, AudioNodeType::Oscillator);
}
inline HostBiquadFilterNode* filterOf(Value v) {
    return nodeOfKind<HostBiquadFilterNode>(v, AudioNodeType::BiquadFilter);
}
inline HostAnalyserNode* analyserOf(Value v) {
    return nodeOfKind<HostAnalyserNode>(v, AudioNodeType::Analyser);
}
inline HostAudioBufferSourceNode* bufSrcOf(Value v) {
    return nodeOfKind<HostAudioBufferSourceNode>(v, AudioNodeType::BufferSource);
}
inline HostPannerNode* pannerOf(Value v) {
    return nodeOfKind<HostPannerNode>(v, AudioNodeType::Panner);
}
inline HostStereoPannerNode* stereoPannerOf(Value v) {
    return nodeOfKind<HostStereoPannerNode>(v, AudioNodeType::StereoPanner);
}
inline HostDelayNode* delayOf(Value v) {
    return nodeOfKind<HostDelayNode>(v, AudioNodeType::Delay);
}
inline HostDynamicsCompressorNode* compressorOf(Value v) {
    return nodeOfKind<HostDynamicsCompressorNode>(v, AudioNodeType::DynamicsCompressor);
}
inline HostWaveShaperNode* waveShaperOf(Value v) {
    return nodeOfKind<HostWaveShaperNode>(v, AudioNodeType::WaveShaper);
}
inline HostConvolverNode* convolverOf(Value v) {
    return nodeOfKind<HostConvolverNode>(v, AudioNodeType::Convolver);
}
inline HostChannelSplitterNode* channelSplitterOf(Value v) {
    return nodeOfKind<HostChannelSplitterNode>(v, AudioNodeType::ChannelSplitter);
}
inline HostChannelMergerNode* channelMergerOf(Value v) {
    return nodeOfKind<HostChannelMergerNode>(v, AudioNodeType::ChannelMerger);
}

HostVoiceAllocator* hostVoiceAllocatorOf(Value v);
HostModMatrix* hostModMatrixOf(Value v);
HostMidiInput* hostMidiInputOf(Value v);
HostSequence* hostSequenceOf(Value v);
HostMediaStream* hostMediaStreamOf(Value v);
HostMediaStreamAudioSourceNode* hostMediaStreamNodeOf(Value v);

// ---------------------------------------------------------------------------
// Helpers & Node Value Creators
// ---------------------------------------------------------------------------

void syncAudioParamValue(HostAudioParam* p, float val);
// A param's state alone (no JS object yet); a node keeps the ref and hands
// makeAudioParamValue(ref) to the property it exposes the param under.
ParamRef makeAudioParam(AudioParamTarget target, int targetId,
                        float initialVal, float minVal, float maxVal, float defaultVal);
Value makeAudioParamValue(const ParamRef& param);
Value makeAudioParamValue(AudioParamTarget target, int targetId,
                          float initialVal, float minVal, float maxVal, float defaultVal);

// Core node creators & decorators (host_audio_nodes.cpp / host_audio_analyser.cpp)
void decorateAudioNodeProto(ObjectBuilder& b);
void decorateAudioParamProto(ObjectBuilder& b);
void installAudioParamClass();
void decorateOscillatorNodeProto(ObjectBuilder& b);
void decoratePeriodicWaveProto(ObjectBuilder& b);
void decorateBiquadFilterNodeProto(ObjectBuilder& b);
void decorateAnalyserNodeProto(ObjectBuilder& b);
void decorateMediaStreamSourceNodeProto(ObjectBuilder& b);
Value makeGainNodeValue();
Value makeOscillatorNodeValue();
Value makePeriodicWaveValue(const float* real, const float* imag, int count, bool disableNorm);
Value makeBiquadFilterNodeValue();
Value makeAnalyserNodeValue();

// Buffer creators & decorators (host_audio_buffer.cpp)
void decorateAudioBufferProto(ObjectBuilder& b);
void decorateAudioBufferSourceNodeProto(ObjectBuilder& b);
Value makeAudioBufferValue(int channels, int length, int sampleRate);
// The global AudioBuffer class on the calling thread, once. installAudio
// mounts it with the rest of Web Audio; installSynthGraph mounts it alone so
// render() works in a worker realm, which has no AudioContext.
void installAudioBufferClass();
Value makeAudioBufferSourceNodeValue();

// Context creators & decorators (host_audio_context.cpp)
void decorateAudioContextProto(ObjectBuilder& b);
// The node factories and decodeAudioData, on AudioContext.prototype and
// OfflineAudioContext.prototype alike.
void decorateBaseAudioContextMembers(ObjectBuilder& b);
Value makeAudioContextValue();

// OfflineAudioContext (host_audio_offline.cpp)
// The sample rate a context renders at: an OfflineAudioContext's own, else
// the engine's.
int contextSampleRate(Value context);
// A node factory call on `context` (a receiver, or a node constructor's
// context argument). When it is an OfflineAudioContext, the nodes made while
// the scope lives are that context's (offlineCreationClock) and finish()
// marks one offline, records it in the context's graph and sets its
// `context`; for any other value both do nothing.
class OfflineNodeScope {
public:
    explicit OfflineNodeScope(Value context);
    ~OfflineNodeScope();
    OfflineNodeScope(const OfflineNodeScope&) = delete;
    OfflineNodeScope& operator=(const OfflineNodeScope&) = delete;
    Value finish(Value node);

private:
    ev::Persistent context_;
    std::shared_ptr<const OfflineClock> previous_;
    bool active_ = false;
};
// OfflineAudioContext, OfflineAudioCompletionEvent, ConstantSourceNode and
// IIRFilterNode on the global object.
void installOfflineAudioGlobals();
extern HostClass g_offlineAudioContextClass;
extern HostClass g_constantSourceNodeClass;
extern HostClass g_iirFilterNodeClass;

// Spatial creators & decorators (host_audio_spatial.cpp)
void decoratePannerNodeProto(ObjectBuilder& b);
void decorateStereoPannerNodeProto(ObjectBuilder& b);
void decorateAudioDestinationNodeProto(ObjectBuilder& b);
Value makeDestinationNodeValue();
Value makeListenerValue();
Value makePannerNodeValue();
Value makeStereoPannerNodeValue();
// Pull a PannerNode's position/orientation AudioParams (evaluated at `when`)
// into its HostPannerNode, so `panner.positionX.value = x` (or a scheduled
// ramp) is what a source started through the panner is placed at. Reads
// properties, so it may allocate.
void syncPannerFromParams(Value pannerObj, double when);
// A node's connect() targets, in connection order. They live on the node's
// JS object as the `_targets` array (a traced edge, not a host root); this
// reads them back rooted. Allocates.
std::vector<ev::Persistent> connectTargetsOf(Value nodeObj);
// Queue the audio nodes `nodeObj` is connected to for a start()-time graph
// walk, syncing any PannerNode among them from its params first. Allocates.
void pushConnectedTargets(Value nodeObj, std::vector<ev::Persistent>& queue, double when);

// DSP creators & decorators (host_audio_dsp.cpp)
void decorateDelayNodeProto(ObjectBuilder& b);
void decorateDynamicsCompressorNodeProto(ObjectBuilder& b);
void decorateWaveShaperNodeProto(ObjectBuilder& b);
void decorateConvolverNodeProto(ObjectBuilder& b);
void decorateChannelSplitterNodeProto(ObjectBuilder& b);
void decorateChannelMergerNodeProto(ObjectBuilder& b);
Value makeDelayNodeValue(double maxDelayTime = 1.0);
Value makeDynamicsCompressorNodeValue();
Value makeWaveShaperNodeValue();
Value makeConvolverNodeValue();
Value makeChannelSplitterNodeValue(int numberOfOutputs = 6);
Value makeChannelMergerNodeValue(int numberOfInputs = 6);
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
Value makeMediaStreamAudioSourceNodeValue();

// MediaElementAudioSourceNode (host_audio_media_element.cpp). The walk follows
// the edges and is for when one changed; the refresh evaluates the params.
void installAudioMediaElementGlobals();
Value makeMediaElementSourceNodeValue(Value element);
void walkMediaElementSources();
void refreshMediaElementSources(double t);
void shutdownMediaElementSources();
struct MediaElementRoute {
    ev::Persistent node;
    std::shared_ptr<MediaElementOutput> output;
};
std::vector<MediaElementRoute> mediaElementRoutes();
// A node of `nodeClass` for the sound that `out` says how loud to play. It
// lives as long as `out` does.
Value makeOutputSourceNodeValue(std::shared_ptr<MediaElementOutput> out, HostClass& nodeClass);

// MediaStreamAudioSourceNode of any MediaStream, and
// MediaStreamAudioDestinationNode (host_audio_media_stream.cpp).
void installAudioMediaStreamGlobals();
Value makeMediaStreamSourceValue(Value stream);
void registerAudioContextMedia(ObjectBuilder& b);

// AudioWorklet (host_audio_worklet.h). What the rest of the graph tells it: a
// live source started, `source`'s edges changed, a live param's value or
// timeline changed.
void installAudioWorkletGlobals();
Value audioWorkletOf(Value context);
void workletSourceStarted(Value node, const std::shared_ptr<LiveSource>& live);
void workletGraphChanged(Value source);
void workletParamChanged(const HostAudioParam* param);
void tickAudioWorklets();
void closeAudioWorklet(Value context);
// An AudioWorkletNode's input and output counts; false for any other node.
bool workletPorts(const HostAudioNode* node, uint32_t& inputs, uint32_t& outputs);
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
