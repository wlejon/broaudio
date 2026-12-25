#pragma once

// AudioWorklet. Each context with a module has a WorkletScope: one thread with
// a JS realm of its own, in which the modules run, the processors live and
// process() is called. The audio callback never reaches it.
//
//   offline   renderOfflineGraph runs its quantum loop on that thread while
//             the JS thread waits, so process() is called in graph order at
//             the frame it renders, and the result is exact.
//   live      the thread renders ahead. A LiveGraph (host_audio_worklet_
//             route.cpp makes it from the JS graph) says what feeds what; the
//             mixer (host_audio_worklet_mixer.cpp) pulls the engine sources
//             that feed worklets out of lock-free rings the audio callback
//             fills, and pushes what reaches the destination into an engine
//             stream it keeps kWorkletLead frames full.
//
// The files: host_audio_worklet.cpp the JS classes and the per-tick work on
// the JS thread, _route.cpp the live graph, _thread.cpp the thread, _realm.cpp
// the AudioWorkletGlobalScope, _mixer.cpp the live quanta.

#include "host_audio_internal.h"
#include "host_audio_offline.h"

#include <broaudio/audio_worklet_host.h>
#include <broaudio/core/ring_buffer.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace broaudio::api {

// Frames of output kept rendered ahead of the audio callback (21 ms at 48
// kHz); grown by an underrun up to kWorkletMaxLead.
inline constexpr int kWorkletLead = 1024;
inline constexpr int kWorkletMaxLead = 4096;
// Frames a live input waits for before it is read, so that a callback that
// has taken its output but not yet given its input never leaves it short.
inline constexpr int kWorkletCushion = 1024;
// More than this waiting is a stall's leftovers: it goes back to the cushion.
inline constexpr int kWorkletMaxWaiting = kWorkletCushion + 2048;
inline constexpr int kWorkletStreamRing = 16384;

struct WorkletParamInfo {
    std::string name;
    float defaultValue = 0.0f;
    float minValue = -3.402823466e+38f;
    float maxValue = 3.402823466e+38f;
    bool kRate = false;
};

struct WorkletProcessorInfo {
    std::string name;
    std::vector<WorkletParamInfo> params;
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

// One quantum of a node's data.
struct WorkletIo {
    std::vector<AudioBus> inputs;   // channels 0: nothing is connected
    std::vector<AudioBus> outputs;  // sized and silenced by processWorklet
    std::vector<std::array<float, kRenderQuantum>> params;
    std::vector<uint8_t> constant;  // the param has one value for the quantum
};

// ---- live graph -------------------------------------------------------------

// A param as the worklet thread reads it: the JS thread publishes a copy
// whenever it changes.
class ParamFeed {
public:
    void publish(const HostAudioParam& p) {
        auto copy = std::make_shared<const HostAudioParam>(p);
        std::lock_guard<std::mutex> lock(mutex_);
        state_ = std::move(copy);
    }
    std::shared_ptr<const HostAudioParam> read() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

private:
    mutable std::mutex mutex_;
    std::shared_ptr<const HostAudioParam> state_;
};
using FeedRef = std::shared_ptr<ParamFeed>;
using TapRing = broaudio::RingBuffer<float>;

struct LiveTap {
    std::shared_ptr<TapRing> ring;
    int stride = 2;    // samples per frame in the ring
    int channels = 2;  // of them, the source's
};

// What a MediaStreamAudioDestinationNode records: stereo, interleaved, from the
// worklet thread to the JS thread. What nobody reads is lost once it is full.
struct LiveRecord {
    TapRing ring{size_t{65536}};
    std::atomic<bool> released{false};  // the node is gone
};

struct LiveEdge {
    bool fromTap = false;
    int src = 0;  // tap or node
    int output = 0;
    bool toSink = false;
    int dst = 0;  // sink, node, or recordTarget()
    int input = 0;
    std::vector<FeedRef> gains, pans;
};

struct LiveNode {
    std::shared_ptr<WorkletNodeShared> node;
    uint32_t channelCount = 2;
    uint8_t channelCountMode = 0;
    bool discrete = false;
    std::vector<FeedRef> params;
};

struct LiveGraph {
    broaudio::Engine* engine = nullptr;
    bool selfPaced = true;  // false: the engine's render hook paces it (headless)
    std::vector<LiveTap> taps;
    std::vector<LiveNode> nodes;  // in processing order
    std::vector<LiveEdge> edges;
    std::vector<int> sinks;       // engine streams, stereo; the first paces the rest
    std::vector<std::shared_ptr<LiveRecord>> records;
};

// What the bus of an edge's `dst` is among the sinks' and then the records'.
inline int recordTarget(size_t record) { return -1 - static_cast<int>(record); }
inline size_t busOfTarget(const LiveGraph& g, int dst) {
    return dst >= 0 ? static_cast<size_t>(dst) : g.sinks.size() + static_cast<size_t>(-1 - dst);
}

// ---- the worklet thread -----------------------------------------------------

class WorkletScope;

// The AudioWorkletGlobalScope: worklet thread only.
class WorkletRealm {
public:
    explicit WorkletRealm(WorkletScope& scope);
    ~WorkletRealm();
    WorkletRealm(const WorkletRealm&) = delete;
    WorkletRealm& operator=(const WorkletRealm&) = delete;

    void install();
    void addModule(int id, const WorkletModule& module);
    void createProcessor(const std::shared_ptr<WorkletNodeShared>& node, const WorkletMessage& options);
    void destroyProcessor(int id);
    void postMessage(int id, const WorkletMessage& message);
    // One quantum of one processor: io.outputs is what it made, silence when
    // it has thrown or is not there. Clears node.active when process() says so.
    void process(WorkletNodeShared& node, WorkletIo& io, int64_t frame);
    // The microtask checkpoint after a quantum.
    void endQuantum();

private:
    struct Block;
    struct Processor;
    void fail(Processor& p, Value thrown);
    void syncInputs(Processor& p, const WorkletIo& io);
    void syncOutputs(Processor& p, const WorkletIo& io);
    void syncParams(Processor& p, const WorkletIo& io);
    Value registerProcessor(std::span<const Value> a);

    WorkletScope& scope_;
    int64_t frame_ = 0;
    std::unordered_map<std::string, ev::Persistent> classes_;
    std::unordered_map<int, std::unique_ptr<Processor>> processors_;
    ev::Persistent port_;
    std::shared_ptr<bool> portClosed_;
    ev::Persistent pendingPort_;  // of the processor being constructed
};

// The output channels of a node given its inputs: as options.outputChannelCount
// has them; else, with one input and one output, the input's; else one each.
uint32_t workletOutputChannels(const WorkletNodeShared& node, uint32_t output, const WorkletIo& io);

// The live quanta: worklet thread only.
class WorkletMixer {
public:
    void setGraph(std::shared_ptr<const LiveGraph> graph);
    bool running() const { return graph_ && !graph_->sinks.empty(); }
    bool selfPaced() const { return running() && graph_->selfPaced; }
    // Renders until the engine has the lead, and at least `frames`, ahead.
    void renderAhead(WorkletRealm& realm, int frames);

private:
    struct TapState {
        bool primed = false;
        bool playing = false;  // has samples this quantum
        AudioBus bus;
    };
    void readTap(const LiveTap& tap, TapState& state);
    void renderQuantum(WorkletRealm& realm);
    void applyEdge(const LiveEdge& edge, const AudioBus& in, AudioBus& out);

    std::shared_ptr<const LiveGraph> graph_;
    std::unordered_map<const TapRing*, TapState> taps_;
    std::unordered_map<int, WorkletIo> io_;  // by node id
    std::vector<AudioBus> sinkBuses_;
    std::vector<int> primedSinks_;
    std::vector<float> scratch_;
    int64_t frame_ = 0;
    uint64_t underrun_ = 0;
    int lead_ = kWorkletLead;
};

// What the thread tells the JS thread, in order.
struct WorkletEvent {
    enum class Kind : uint8_t { Registered, ModuleDone, Message, ProcessorError, Dead };
    Kind kind = Kind::Message;
    int id = 0;  // module or node
    bool ok = true;
    std::string name, text;
    WorkletProcessorInfo processor;
    std::shared_ptr<WorkletMessage> message;
};

class WorkletScope {
public:
    WorkletScope(std::shared_ptr<AudioWorkletHost> host, double sampleRate, bool live);
    ~WorkletScope();
    WorkletScope(const WorkletScope&) = delete;
    WorkletScope& operator=(const WorkletScope&) = delete;

    AudioWorkletHost& host() const { return *host_; }
    double sampleRate() const { return sampleRate_; }
    bool live() const { return live_; }

    // JS thread: run `job` on the worklet thread, after what was posted before.
    using Job = std::function<void(WorkletRealm&, WorkletMixer&)>;
    void post(Job job);
    // The same, waiting for it. False when the thread has ended, or its
    // program was ended, and `job` did not run to the end.
    bool runSync(Job job);
    void stop();
    std::vector<WorkletEvent> takeEvents();

    // Worklet thread.
    void emit(WorkletEvent event);

private:
    struct Task {
        Job job;
        bool finished = false;  // left the queue
        bool completed = false; // ran to the end
    };
    void threadMain();
    bool guarded(const std::function<void()>& fn);

    std::shared_ptr<AudioWorkletHost> host_;
    std::shared_ptr<void> page_;
    const double sampleRate_;
    const bool live_;

    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<std::shared_ptr<Task>> tasks_;
    bool exited_ = false;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> dead_{false};

    std::mutex eventMutex_;
    std::vector<WorkletEvent> events_;

    std::mutex compartmentMutex_;
    ev::Compartment* compartment_ = nullptr;

    std::thread thread_;
};

// ---- ports ------------------------------------------------------------------

// One end of a worklet's message channel in the calling thread's realm: a
// MessagePort whose postMessage hands the clone to `send`. `closed` is set by
// its close().
using WorkletSend = std::function<void(std::shared_ptr<WorkletMessage>)>;
Value makeWorkletPort(std::shared_ptr<AudioWorkletHost> host, WorkletSend send, std::shared_ptr<bool>& closed);
// A message for `port`: its handlers run now, or once it is started.
void deliverToWorkletPort(AudioWorkletHost& host, Value port, const std::shared_ptr<bool>& closed,
                          const WorkletMessage& message);
// An error's name and message.
void describeThrown(Value thrown, std::string& name, std::string& message);

// ---- the JS thread ----------------------------------------------------------

struct HostAudioWorkletNode {
    HostAudioNode base;
    std::shared_ptr<WorkletScope> scope;
    std::shared_ptr<WorkletNodeShared> shared;
    std::vector<ParamRef> params;  // in the order of shared->paramNames
};

inline HostAudioWorkletNode* workletNodeOf(Value v) {
    return nodeOfKind<HostAudioWorkletNode>(v, AudioNodeType::AudioWorklet);
}

struct HostMediaStreamDestinationNode {
    HostAudioNode base;
    std::shared_ptr<WorkletScope> scope;
    std::shared_ptr<LiveRecord> record;
};

// A JS object held weakly.
class WeakObject {
public:
    void set(Value v);
    Value get() const;  // undefined once collected

private:
    ev::Persistent ref_;
};

// The live graph of one context's worklets as the JS thread keeps it.
struct WorkletRoute {
    struct Tap {
        int bus = -1;
        std::shared_ptr<TapRing> ring;
        const void* owner = nullptr;  // the source on it; null: free
        int channels = 2;
    };
    struct PannerSink {
        const HostPannerNode* panner = nullptr;
        int stream = -1;
        std::shared_ptr<LiveSource> live;  // its position
        bool used = false;
    };
    struct Mixing {
        uint32_t count = 0;
        uint8_t mode = 0;
        bool discrete = false;
        bool operator==(const Mixing&) const = default;
    };
    int stream = -1;
    std::vector<Tap> taps;
    std::vector<PannerSink> panners;
    broaudio::MicTapId mic = broaudio::kInvalidMicTapId;
    std::shared_ptr<TapRing> micRing;
    std::unordered_map<int, bool> connected;   // by node id: an input has an edge
    std::unordered_map<int, Mixing> mixing;    // by node id, as published
};

struct WorkletNodeEntry {
    std::shared_ptr<WorkletNodeShared> shared;
    WeakObject node;
    ev::Persistent pin;  // the node while it may make sound
    std::shared_ptr<bool> portClosed;
};

struct WorkletModuleEntry {
    int id = 0;
    bool loaded = false;
    std::vector<ev::Persistent> waiting;  // addModule() promises
};

struct WorkletContext {
    std::shared_ptr<WorkletScope> scope;
    ev::Realm* realm = nullptr;  // the page's: its worklets end with it
    WeakObject worklet;  // the AudioWorklet object
    std::shared_ptr<bool> portClosed;
    std::unordered_map<std::string, WorkletProcessorInfo> processors;
    std::unordered_map<std::string, WorkletModuleEntry> modules;  // by path or inline URL
    std::vector<WorkletNodeEntry> nodes;
    std::vector<std::shared_ptr<LiveRecord>> records;
    WorkletRoute route;
    ev::Persistent hold;  // an offline context until its last messages are delivered
    int nextId = 1;
    bool dead = false;
};
using WorkletContextRef = std::shared_ptr<WorkletContext>;

std::vector<WorkletContextRef>& workletContexts();
WorkletContextRef workletContextFor(const WorkletScope* scope);
// An AudioContext's, begun if it had none; null where there are no worklets.
WorkletContextRef openWorkletContext(Value context);
// Keeps an offline context's nodes until what its processors sent is delivered.
void holdWorkletContext(const WorkletScope* scope, Value context);

// host_audio_worklet_route.cpp: per tick, and as a context's worklets end.
void rerouteWorklets();
void tickWorkletRoutes();
void releaseWorkletRoute(WorkletContext& ctx);
void releaseAllWorkletRouting();

}  // namespace broaudio::api
