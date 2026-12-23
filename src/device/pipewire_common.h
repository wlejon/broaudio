#pragma once

// What the PipeWire driver's files share: the connection (driver_pipewire.cpp)
// and the endpoints on it (pipewire_endpoint.cpp).
//
// One pw_thread_loop runs the connection. Everything here is guarded by that
// loop's lock, its own callbacks included, but for what an endpoint's process
// callback touches: that runs on PipeWire's realtime data thread.

#include "driver.h"

#include <pipewire/extensions/metadata.h>
#include <pipewire/pipewire.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace broaudio::detail::pipewire {

class PwDriver;

struct LoopLock {
    explicit LoopLock(pw_thread_loop* l) : loop(l) { pw_thread_loop_lock(loop); }
    ~LoopLock() { pw_thread_loop_unlock(loop); }
    LoopLock(const LoopLock&) = delete;
    LoopLock& operator=(const LoopLock&) = delete;
    pw_thread_loop* const loop;
};

// A device, or a stream some program plays.
struct Node {
    enum class Kind { Sink, Source, Program };
    PwDriver* driver = nullptr;
    pw_proxy* proxy = nullptr;
    spa_hook listener{};
    uint32_t id = 0, client = SPA_ID_INVALID;
    Kind kind = Kind::Sink;
    std::string serial;
    std::string name;        // node.name: a device's id to us
    std::string title;       // for people
    std::string position;    // audio.position
    std::string group;       // node.group: nodes that always share a driver
    int channels = 0, rate = 0;
    bool viaPulse = false;   // its client is pipewire-pulse, for another
    uint32_t saidPid = 0;    // application.process.id
    bool running = false;
};

struct Port {
    uint32_t node = 0;
    bool output = false;
    std::string channel;     // "FL", "MONO", ...
};

// What the connection tells an endpoint (loop lock held).
class PwEndpointBase : public Endpoint {
public:
    virtual void connectionLost() = 0;     // calls nobody from here on
    virtual void dropStream() = 0;         // the core is about to go
    virtual void nodeRemoved(uint32_t id) = 0;
    virtual void graphChanged() = 0;       // nodes or ports came or went
    virtual void signalled() = 0;          // it asked, from its process callback
    virtual void tick() = 0;               // every second
};

class PwDriver final : public Driver {
public:
    ~PwDriver() override;
    bool connect(std::string* error);

    AudioApi api() const override { return AudioApi::PipeWire; }
    void onChanged(std::function<void()> changed) override;
    std::vector<DeviceInfo> devices(DeviceFlow flow) override;
    std::vector<PlayingProgram> playingPrograms() override;
    bool supports(StreamInput::From) const override { return true; }
    bool supports(StreamOutput::To) const override { return true; }
    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                   std::string* error) override;

    // --- for endpoints; loop lock held --------------------------------------
    pw_thread_loop* loop() const { return loop_; }
    pw_core* core() const { return ready() ? core_ : nullptr; }
    bool ready() const { return core_ && !broken_ && primed_; }
    pw_loop* dataLoop() const;
    void add(PwEndpointBase* e);
    void remove(PwEndpointBase* e);
    void changed() { if (changed_) changed_(); }
    // Not on the loop's thread. False when time ran out.
    template <class P> bool waitFor(P done, double seconds)
    {
        timespec until{};
        pw_thread_loop_get_time(loop_, &until, static_cast<int64_t>(seconds * 1e9));
        while (!done())
            if (pw_thread_loop_timed_wait_full(loop_, &until) < 0) return done();
        return true;
    }
    // From the realtime thread, no lock: signalled() follows on the loop's.
    void signalFromProcess() { pw_loop_signal_event(pw_thread_loop_get_loop(loop_), event_); }

    const Node* node(uint32_t id) const;
    const Node* device(DeviceFlow flow, const std::string& name) const;
    const std::map<uint32_t, std::unique_ptr<Node>>& nodes() const { return nodes_; }
    const std::map<uint32_t, Port>& ports() const { return ports_; }
    uint32_t pidOf(const Node& n) const;
    // The rate to open at: the one wanted where the graph may run at it.
    int rateFor(int wanted) const;

    // Makes a source the default one; the default before the first of them is
    // back once the last is released, unless somebody chose another meanwhile.
    void claimDefaultSource(const std::string& name);
    void releaseDefaultSource(const std::string& name);

private:
    static void onGlobal(void* data, uint32_t id, uint32_t permissions, const char* type, uint32_t version,
                         const spa_dict* props);
    static void onGlobalRemove(void* data, uint32_t id);
    static void onNodeInfo(void* data, const pw_node_info* info);
    static int onDefault(void* data, uint32_t subject, const char* key, const char* type, const char* value);
    static int onSetting(void* data, uint32_t subject, const char* key, const char* type, const char* value);
    static void onDone(void* data, uint32_t id, int seq);
    static void onError(void* data, uint32_t id, int seq, int res, const char* message);
    static void onTimer(void* data, uint64_t expirations);
    static void onEvent(void* data, uint64_t count);

    bool makeContext(std::string* error);
    bool connectCore();
    void dropCore();
    void reconnect();
    void touch(bool devices);
    void settled();
    void updateTimer();
    bool roundTrip();
    void settleDefaultSource();
    void setDefaultSource(const std::optional<std::string>& json);

    pw_thread_loop* loop_ = nullptr;
    pw_context* context_ = nullptr;
    pw_core* core_ = nullptr;
    pw_registry* registry_ = nullptr;
    pw_metadata *defaults_ = nullptr, *settings_ = nullptr;
    uint32_t defaultsId_ = SPA_ID_INVALID, settingsId_ = SPA_ID_INVALID;
    spa_hook coreListener_{}, registryListener_{}, defaultsListener_{}, settingsListener_{};
    spa_source *timer_ = nullptr, *event_ = nullptr;

    // Changes come in bursts. A sync follows the first, and its answer comes
    // after all they led to: then it is looked at, once.
    int settleSeq_ = -1, tripSeq_ = -1;
    bool again_ = false, devicesDirty_ = false, primed_ = false, broken_ = false;

    std::function<void()> changed_;
    std::vector<PwEndpointBase*> endpoints_;
    std::map<uint32_t, std::unique_ptr<Node>> nodes_;
    std::map<uint32_t, Port> ports_;
    std::map<uint32_t, uint32_t> clientPids_;
    std::string defaultSink_, defaultSource_;
    int clockRate_ = 48000, forcedRate_ = 0;
    std::vector<int> allowedRates_;

    std::optional<std::string> configuredSource_;                // JSON, as the metadata has it
    std::optional<std::optional<std::string>> sourceBefore_;     // set while ours stands in for it
    std::vector<std::string> sourceClaims_;
    std::string lastClaim_;
    bool claimPending_ = false;
};

std::unique_ptr<Endpoint> openEndpoint(PwDriver& driver, const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                       std::string* error);

} // namespace broaudio::detail::pipewire
