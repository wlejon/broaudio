#pragma once

// AudioWorklet. Each context with a module has a WorkletScope: one thread with
// a JS realm of its own, in which the modules run, the processors live and
// process() is called. An AudioWorkletNode is a node of its context's graph
// like any other, and while there is one the whole graph is rendered on that
// thread: an offline context's while the JS thread waits, a live one's ahead
// of the audio callback, which never comes near it (host_audio_live.h).
//
// The files: host_audio_worklet.cpp the JS classes and the per-tick work on
// the JS thread, _thread.cpp the thread, _realm.cpp the
// AudioWorkletGlobalScope.

#include "host_audio_internal.h"
#include "host_audio_live.h"

#include <broaudio/audio_worklet_host.h>

#include <algorithm>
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

// ---- the worklet thread -----------------------------------------------------

class WorkletScope;

// One end of a worklet's message channel. As any MessagePort it keeps what comes
// until it is started, by start() or by its first `onmessage`.
struct WorkletPort {
    bool closed = false, started = false;
    std::deque<std::shared_ptr<WorkletMessage>> waiting;
    ev::Persistent keep;  // the port itself, from being started until what waits is delivered
};
using WorkletPortRef = std::shared_ptr<WorkletPort>;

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
    void postMessage(int id, std::shared_ptr<WorkletMessage> message);
    // The context's next frame is `frame` at least: what a job sees as
    // currentFrame while nothing is rendered.
    void reach(int64_t frame) { frame_ = std::max(frame_, frame); }
    // One quantum of one processor: io.outputs is what it made, silence when
    // it has thrown or is not there. Clears node.active when process() says so.
    void process(WorkletNodeShared& node, WorkletIo& io, int64_t frame);
    // The microtask checkpoint after a quantum; `next` is the one to come.
    void endQuantum(int64_t next);
    // What came for a port that has been started since.
    void flushPorts();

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
    WorkletPortRef portState_;
    ev::Persistent pendingPort_;  // of the processor being constructed
};

// The output channels of a node given its inputs: as options.outputChannelCount
// has them; else, with one input and one output, the input's; else one each.
uint32_t workletOutputChannels(const WorkletNodeShared& node, uint32_t output, const WorkletIo& io);

// What the thread tells the JS thread, in order.
struct WorkletEvent {
    enum class Kind : uint8_t { Registered, ModuleDone, Message, ProcessorError, Dead };
    Kind kind = Kind::Message;
    int id = 0;  // module or node
    bool ok = true;
    std::string name, text, stack;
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
    using Job = std::function<void(WorkletRealm&)>;
    void post(Job job);
    // The same, waiting for it. False when the thread has ended, or its
    // program was ended, and `job` did not run to the end.
    bool runSync(Job job);
    void stop();
    std::vector<WorkletEvent> takeEvents();
    // JS thread: whatever was posted has run, microtasks and all, so that
    // nothing more is said until something is posted or rendered.
    bool settled();
    // From now on the thread renders `output`'s graph ahead of the callback.
    void drive(std::shared_ptr<LiveOutput> output);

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
    std::shared_ptr<LiveOutput> output_;
    bool busy_ = false;  // with tasks taken from the queue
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

// A WorkletPort's object in the calling thread's realm: a MessagePort whose
// postMessage hands the clone to `send`.
using WorkletSend = std::function<void(std::shared_ptr<WorkletMessage>)>;
Value makeWorkletPort(std::shared_ptr<AudioWorkletHost> host, WorkletSend send, WorkletPortRef& state);
// Runs the handlers of `port` for what waits, if it is started.
void flushWorkletPort(AudioWorkletHost& host, Value port, const WorkletPortRef& state);
// An error's name, message and stack.
void describeThrown(Value thrown, WorkletEvent& e);

// ---- the JS thread ----------------------------------------------------------

struct HostAudioWorkletNode : HostAudioNode {
    std::shared_ptr<WorkletScope> scope;
    ~HostAudioWorkletNode() override { node->render->worklet->released.store(true, std::memory_order_release); }
};

inline HostAudioWorkletNode* workletNodeOf(Value v) {
    return nodeOfKind<HostAudioWorkletNode>(v, AudioNodeType::AudioWorklet);
}

// A JS object held weakly.
class WeakObject {
public:
    void set(Value v);
    Value get() const;  // undefined once collected

private:
    ev::Persistent ref_;
};

struct WorkletNodeEntry {
    std::shared_ptr<WorkletNodeShared> shared;
    WeakObject node;
    ev::Persistent pin;  // the node while it may make sound
    WorkletPortRef port;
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
    WorkletPortRef port;
    std::unordered_map<std::string, WorkletProcessorInfo> processors;
    std::unordered_map<std::string, WorkletModuleEntry> modules;  // by path or inline URL
    std::vector<WorkletNodeEntry> nodes;
    std::weak_ptr<LiveContext> live;  // none: an offline context's
    // An offline context until its processors have settled and what they said is
    // delivered: a script that only waits for a message is held by nothing else.
    ev::Persistent hold;
    uint64_t posts = 0;  // jobs posted by scripts
    int nextId = 1;
    bool dead = false;
};
using WorkletContextRef = std::shared_ptr<WorkletContext>;

std::vector<WorkletContextRef>& workletContexts();
WorkletContextRef workletContextFor(const WorkletScope* scope);
// The thread that renders OfflineAudioContext `context`: null when no node of
// it is an AudioWorkletNode. The context is kept until what its processors
// sent is delivered.
std::shared_ptr<WorkletScope> offlineWorkletScope(Value context);

}  // namespace broaudio::api
