#pragma once

// The Web Audio graph as the thread that renders it has it. One renderer for
// an AudioContext and an OfflineAudioContext: 128-frame quanta, Web Audio's
// channel mixing, a-rate and k-rate params with audio connected to them, and
// cycles through a DelayNode.
//
// The JS thread (host_audio_graph.h) never touches what is rendered. It
// describes a change whole, as a Transaction, and publishes it; the renderer
// takes up what was published at the next quantum by swapping pointers, so it
// neither locks, allocates nor frees, and what it swapped out is freed on the
// JS thread afterwards. A Plan is one state of the graph's shape: its nodes in
// processing order and what each hears.
//
// The files: host_audio_render.cpp the renderer, host_audio_kernels.cpp what
// each kind of node does with a quantum, host_audio_kernels_pan.cpp the panners.

#include <broaudio/core/ring_buffer.h>
#include <broaudio/dsp/stream_resampler.h>
#include <broaudio/spatial/spatial_chain.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace broaudio {
class PartitionedConvolver;
class VerifiedDspProcessor;
}

namespace broaudio::api {

inline constexpr int kRenderQuantum = 128;
inline constexpr int kMaxChannels = 32;
// An edge made or cut while its source sounds fades over this many quanta.
inline constexpr int kFadeQuanta = 4;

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
    VerifiedDsp,
    ScriptProcessor,
    Listener,  // the AudioListener's params, where they are automated or heard into
};

// One output (or input) of a node for one quantum: `channels` planes of
// kRenderQuantum samples. `silent`: every sample is known to be 0.
struct AudioBus {
    int channels = 1;
    bool silent = true;
    std::vector<float> data;  // channels * kRenderQuantum
    float* channel(int c) { return data.data() + static_cast<size_t>(c) * kRenderQuantum; }
    const float* channel(int c) const { return data.data() + static_cast<size_t>(c) * kRenderQuantum; }
    // Room for `n` channels: setSilent(n) and copy() allocate nothing then.
    void reserve(int n) { data.reserve(static_cast<size_t>(n) * kRenderQuantum); }
    void setSilent(int n) {
        channels = n;
        silent = true;
        data.assign(static_cast<size_t>(n) * kRenderQuantum, 0.0f);
    }
    void copy(const AudioBus& from) {
        channels = from.channels;
        silent = from.silent;
        data.assign(from.data.begin(), from.data.begin() + static_cast<std::ptrdiff_t>(channels) * kRenderQuantum);
    }
};

// Up- or down-mix `in` into `out`'s channel count and add it to `out`
// (Web Audio's speaker rules for 1, 2, 4 and 6 channels, else discrete).
void mixInto(const AudioBus& in, AudioBus& out, bool discrete);

// ---- params -----------------------------------------------------------------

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
    double cut = 1e300;  // when a curve was cut short: it holds what it had come to
    double end() const { return std::min(time + duration, cut); }
};

// A timeline between two of its points: one formula, until `until`.
struct ParamSegment {
    enum class Kind : uint8_t { Constant, Linear, Exponential, Target, Curve };
    Kind kind = Kind::Constant;
    double until = 1e300;
    double t0 = 0.0, t1 = 0.0;
    float v0 = 0.0f, v1 = 0.0f, timeConstant = 0.0f;
    const std::vector<float>* curve = nullptr;
    float at(double t) const;  // t < until
};
// (A time worked out to be a frame's may be a hair past it.)
constexpr double sameTime(double t) { return t * (1.0 + 1e-14); }
ParamSegment paramSegmentAt(float value, const std::vector<ParamTimelineEvent>& events, double t);

struct RenderParam {
    float value = 0.0f, defaultValue = 0.0f, minValue = -3.402823466e+38f, maxValue = 3.402823466e+38f;
    bool kRate = false;
    std::unique_ptr<const std::vector<ParamTimelineEvent>> events;  // null: `value` alone
    float last = 0.0f;  // at the end of the last quantum
    bool rendered = false;
};

// ---- nodes ------------------------------------------------------------------

struct WaveTables;  // an oscillator's band-limited tables
std::shared_ptr<const WaveTables> builtinWaveTables(const std::string& type, double sampleRate);
std::shared_ptr<const WaveTables> customWaveTables(const std::vector<float>& real, const std::vector<float>& imag,
                                                   bool normalize, double sampleRate);

// An AudioBuffer's contents as a node took them.
struct PcmData {
    double rate = 0.0;
    size_t frames = 0;
    std::vector<std::vector<float>> channels;  // each `frames` long
};

// A ConvolverNode's impulse, with the sound it is still answering.
struct NodeConvolver {
    int impulseChannels = 1;
    size_t frames = 0;
    // Left and right of what it hears; four channels take one for each.
    std::shared_ptr<PartitionedConvolver> pair, cross;
};
std::shared_ptr<NodeConvolver> makeNodeConvolver(const PcmData& impulse, bool normalize);

enum class BiquadType : uint8_t { Lowpass, Highpass, Bandpass, Lowshelf, Highshelf, Peaking, Notch, Allpass };
enum class PannerDistance : uint8_t { Linear, Inverse, Exponential };

struct BiquadCoefs {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
};
// Web Audio's BiquadFilterNode formulas: `frequency` in Hz with detune applied.
BiquadCoefs biquadCoefs(BiquadType type, double frequency, double q, double gainDb, double sampleRate);

// Everything about a node that is not a param, an edge or its memory. Each
// kind uses its own fields.
struct NodeSettings {
    // The channel mixing of its inputs.
    enum : uint8_t { kModeMax = 0, kModeClampedMax = 1, kModeExplicit = 2 };
    uint32_t channelCount = 2;
    uint8_t channelCountMode = kModeMax;
    bool discrete = false;
    // A source's schedule: start(when, offset, duration), stop(when).
    double startTime = -1.0;
    double startOffset = 0.0;
    double startDuration = -1.0;  // none
    double stopTime = 1e300;
    std::shared_ptr<const WaveTables> tables;
    std::shared_ptr<const PcmData> pcm;
    bool loop = false;
    double loopStart = 0.0, loopEnd = 0.0;
    BiquadType biquad = BiquadType::Lowpass;
    std::shared_ptr<const std::vector<double>> feedforward, feedback;
    double maxDelayTime = 1.0;
    std::shared_ptr<const std::vector<float>> curve;
    std::shared_ptr<NodeConvolver> convolver;
    bool hrtf = false;
    PannerDistance distance = PannerDistance::Inverse;
    double refDistance = 1.0, maxDistance = 10000.0, rolloffFactor = 1.0;
    double coneInnerAngle = 360.0, coneOuterAngle = 360.0, coneOuterGain = 0.0;
};

// The part of a node's memory whose size follows the graph (its channels, its
// longest delay): made on the JS thread and taken over at a quantum's edge.
struct NodeStorage {
    std::vector<double> mem;               // biquad x1 x2 y1 y2, IIR histories: per channel
    std::vector<std::vector<float>> line;  // delay line, compressor lookahead: per channel
    std::vector<uint8_t> widths;           // delay line: the channels each quantum of it came with
};

struct WorkletIo {
    std::vector<AudioBus> inputs;   // channels 0: nothing is connected
    std::vector<AudioBus> outputs;  // sized and silenced by WorkletRealm::process
    std::vector<std::array<float, kRenderQuantum>> params;
    std::vector<uint8_t> constant;  // the param has one value for the quantum
};

// What an AudioWorkletNode and its processor share.
struct WorkletNodeShared {
    int id = 0;  // from 1; 0 is the scope's own port
    std::string processor;
    uint32_t inputs = 1;
    uint32_t outputs = 1;
    std::vector<uint32_t> outputChannels;  // as given; empty: see workletOutputChannels
    std::vector<std::string> paramNames;
    std::atomic<bool> active{true};     // process() last returned true (or has not run)
    std::atomic<bool> released{false};  // the node is gone
};

using SampleRing = broaudio::RingBuffer<float>;

// Sound from outside the graph (the microphone, a media element), interleaved.
struct GraphInput {
    // The ring's frames are at `ringRate`, the engine's; the graph reads them at
    // `graphRate`.
    GraphInput(int stride_, int ringRate, int graphRate);
    std::shared_ptr<SampleRing> ring;
    const int stride;     // samples per frame

    // The renderer's.
    int64_t available() const;                // frames there, at the graph's rate
    void take(float* frames, int64_t count);  // at most available()
    const std::unique_ptr<StreamResampler> rate;  // null at equal rates
    bool primed = false;
};

// What a MediaStreamAudioDestinationNode records: stereo, interleaved, to the
// JS thread. What nobody reads is lost once it is full.
struct LiveRecord {
    SampleRing ring{size_t{65536}};
};

// A ScriptProcessorNode's blocks on their way to the script and back
// (host_audio_script.cpp), interleaved. What the script made of a block is heard
// one block after it was full; what it is late with is silence.
struct ScriptPipe {
    ScriptPipe(int frames_, int inputs_, int outputs_);
    const int frames, inputs, outputs;  // a block's, and its channels
    SampleRing toScript, fromScript;
};

struct RenderNode {
    RenderNode(AudioNodeType kind_, int inputs_, int outputs_) : kind(kind_), inputs(inputs_), outputs(outputs_) {}

    const AudioNodeType kind;
    const int inputs, outputs;
    // Given before the node is published.
    std::shared_ptr<AnalysisBuffer> analysis;
    std::shared_ptr<GraphInput> input;
    std::shared_ptr<LiveRecord> record;
    std::shared_ptr<WorkletNodeShared> worklet;
    std::shared_ptr<const VerifiedDspProcessor> dsp;
    std::shared_ptr<ScriptPipe> script;

    // The renderer's from here on.
    std::unique_ptr<const NodeSettings> settings;
    NodeStorage storage;
    WorkletIo io;
    bool sounded = false;     // in the quantum before this one
    bool soundsNow = false;
    bool asleep = false;      // hears nothing and has nothing left to say
    // Web Audio's "actively processing": one that is not puts out one channel
    // of silence, and counts for nothing where it is connected.
    bool active = false;
    int64_t quietFrames = 0;
    // Sources: the read position (table samples, buffer frames), content
    // played (buffer frames), whether they began and ran off their end.
    double phase = 0.0;
    double played = 0.0;
    bool begun = false;
    bool finished = false;
    bool looping = false;   // a buffer source has reached its loop
    int channelsSeen = 0;     // of `storage`, in use
    int64_t written = 0;      // to the delay line
    int linePos = 0;
    double gainDb = 0.0;      // compressor
    double panGains[4] = {};  // left from left and right, right from both
    bool panned = false;
    HrtfState head;
    double headGain = 1.0;

    // Read by the JS thread.
    std::atomic<bool> ended{false};
    std::atomic<bool> sounding{false};
    std::atomic<float> reduction{0.0f};
};

// ---- plans ------------------------------------------------------------------

struct EdgeFade {
    float gain = -1.0f;  // -1: not yet heard
    std::atomic<bool> gone{false};  // cut, and faded out
};

struct PlanEdge {
    int src = -1;    // of Plan::nodes
    int output = 0;
    bool cut = false;
    std::shared_ptr<EdgeFade> fade;
};

struct PlanParam {
    std::shared_ptr<RenderParam> param;
    std::vector<PlanEdge> inputs;
};

struct PlanNode {
    std::shared_ptr<RenderNode> node;
    std::vector<std::vector<PlanEdge>> inputs;
    std::vector<PlanParam> params;
    std::vector<AudioBus> outputs;
    std::unique_ptr<NodeStorage> storage;  // larger than what the node has
    // A delay in a cycle: read first, holding at least a quantum, and written
    // once everything else is rendered.
    bool split = false;
    bool muted = false;                    // in a cycle without a delay
};

struct Plan {
    uint64_t serial = 0;
    std::vector<PlanNode> nodes;  // in processing order
    std::vector<int> split;       // those of them that are
    int destination = -1;
};

// ---- the renderer -----------------------------------------------------------

class WorkletRealm;

struct ListenerState {
    double pos[3] = {0, 0, 0};
    double forward[3] = {0, 0, -1};
    double up[3] = {0, 1, 0};
};

struct KernelContext {
    double sampleRate = 44100.0;
    int64_t frame0 = 0;
    double time0 = 0.0;
    bool live = false;
    // Live: the frames of a GraphInput that ought to be waiting.
    int64_t inputWaiting = 0;
    ListenerState listener;
    // Where it moves within the quantum: its nine params, frame by frame.
    const std::array<float, kRenderQuantum>* listenerPath = nullptr;
};

struct Transaction {
    struct ParamChange {
        std::shared_ptr<RenderParam> param;
        float value = 0.0f;
        bool kRate = false;
        std::unique_ptr<const std::vector<ParamTimelineEvent>> events;
    };
    struct SettingsChange {
        std::shared_ptr<RenderNode> node;
        std::unique_ptr<const NodeSettings> settings;
    };
    std::vector<ParamChange> params;
    std::vector<SettingsChange> settings;
    std::unique_ptr<Plan> plan;  // null: the shape stays

    uint64_t serial = 0;
    std::atomic<Transaction*> next{nullptr};
};

class Renderer {
public:
    Renderer(double sampleRate, bool live);
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    double sampleRate() const { return k_.sampleRate; }

    // JS thread.
    void publish(std::unique_ptr<Transaction> t);
    // How many were published and not taken up. Whoever publishes waits while
    // there are several, so a context that does not render gathers none.
    size_t waiting() const { return static_cast<size_t>(published_ - applied_.load(std::memory_order_acquire)); }
    // Frees what the renderer is done with.
    void reclaim();

    // The rendering thread, whichever it is.
    void applyPublished();
    // Renders the quantum at `frame` and moves on. What the destination hears,
    // null when that is silence. Without a realm AudioWorkletNodes are silent.
    const AudioBus* renderQuantum(const ListenerState& listener, WorkletRealm* realm, int64_t inputWaiting);
    int64_t frame = 0;

private:
    void apply(Transaction& t);
    const AudioBus* mixEdge(const PlanEdge& e, float& from, float& to);
    void mixInput(const PlanNode& n, int input, AudioBus& bus);
    bool paramValues(const PlanNode& n, size_t i, bool smooth, float* out);
    void process(PlanNode& n, WorkletRealm* realm);
    void processWorklet(PlanNode& n, WorkletRealm* realm);
    void processListener(PlanNode& n);
    void writeSplitDelay(PlanNode& n);
    bool hearsActive(const std::vector<PlanEdge>& edges) const;
    void settle(RenderNode& r, AudioBus& out, bool heardSilence, int64_t tail);
    void addScaled(const AudioBus& in, AudioBus& out, bool discrete, float from, float to);

    KernelContext k_;
    std::unique_ptr<Plan> plan_;
    AudioBus in_, one_, mono_, sum_, scaled_;
    std::array<std::array<float, kRenderQuantum>, 9> listener_{};

    // Every transaction from the last one taken up on.
    std::deque<std::unique_ptr<Transaction>> kept_;
    Transaction* head_ = nullptr;  // the last one taken up
    uint64_t published_ = 0;
    std::atomic<uint64_t> applied_{0};
};

// ---- kernels (host_audio_kernels.cpp) ---------------------------------------
//
// What each kind of node does with its mixed input and its params' values.
// None allocates: `n.storage` has room for the channels the plan allows.

void processOscillator(RenderNode& n, const float* freq, const float* detune, bool constant, const KernelContext& k,
                       AudioBus& out);
void processConstantSource(RenderNode& n, const float* offset, const KernelContext& k, AudioBus& out);
void processBufferSource(RenderNode& n, float playbackRate, float detune, const KernelContext& k, AudioBus& out);
void processInput(RenderNode& n, const KernelContext& k, AudioBus& out);
void processGain(const AudioBus& in, const float* gain, AudioBus& out);
void processBiquad(RenderNode& n, const AudioBus& in, const float* freq, const float* detune, const float* q,
                   const float* gain, bool constant, const KernelContext& k, AudioBus& out);
void processIIR(RenderNode& n, const AudioBus& in, AudioBus& out);
// A delay's line: `in` goes into it, and the quantum that `written` frames
// lead up to is read out, no less than `least` frames old.
void writeDelay(RenderNode& n, const AudioBus& in);
void readDelay(const RenderNode& n, const float* delayTime, int64_t written, int least, const KernelContext& k, AudioBus& out);
void processStereoPanner(const AudioBus& in, const float* pan, AudioBus& out);
// at: positionX, Y, Z, orientationX, Y, Z.
void processPanner(RenderNode& n, const AudioBus& in, const float at[][kRenderQuantum], bool constant,
                   const KernelContext& k, AudioBus& out);
void processScript(RenderNode& n, const AudioBus& in, AudioBus& out);
// A compiled kernel (broaudio/verified_dsp_kernel.h) over each channel.
void processVerifiedDsp(const RenderNode& n, const AudioBus& in, const KernelContext& k, AudioBus& out);
// The curve makes something of nothing.
bool shapesSilence(const NodeSettings& s);
void processWaveShaper(const RenderNode& n, const AudioBus& in, AudioBus& out);
void processConvolver(RenderNode& n, const AudioBus& in, AudioBus& out);
// params: threshold, knee, ratio, attack, release.
void processCompressor(RenderNode& n, const AudioBus& in, const float params[5], const KernelContext& k, AudioBus& out);

// The storage a node needs for `channels`; null for a kind that keeps none.
std::unique_ptr<NodeStorage> makeNodeStorage(AudioNodeType kind, const NodeSettings& s, int channels, double sampleRate);
// The frames a node may go on sounding for once it hears nothing.
int64_t tailFrames(AudioNodeType kind, const NodeSettings& s, double sampleRate);

}  // namespace broaudio::api
