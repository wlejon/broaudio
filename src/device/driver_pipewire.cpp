// Linux's devices, by PipeWire: the connection, what is on the graph, the
// defaults, and coming back after the daemon went. Endpoints are
// pipewire_endpoint.cpp's.
//
// A device's id is its node.name, which stays the same from boot to boot.
//
// The daemon restarting ends the connection and every stream on it. The
// endpoints report themselves lost and the device lists are empty; the loop
// tries once a second until a daemon answers, and the shared code then opens
// what it wants anew.

#include "pipewire_common.h"

#include "broaudio/log.h"

#include <spa/utils/result.h>
#include <sys/resource.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <utility>

#ifndef PW_KEY_LOOP_RT_PRIO
#define PW_KEY_LOOP_RT_PRIO "loop.rt-prio"        // before 1.2
#endif

namespace broaudio::detail {
namespace pipewire {
namespace {

constexpr const char* kConfiguredSource = "default.configured.audio.source";

const char* get(const spa_dict* props, const char* key)
{
    const char* v = props ? spa_dict_lookup(props, key) : nullptr;
    return v ? v : "";
}

// {"name":"alsa_output..."} -> alsa_output...
std::string jsonName(const char* json)
{
    const char* k = json ? std::strstr(json, "\"name\"") : nullptr;
    const char* q = k ? std::strchr(k + 6, '"') : nullptr;
    std::string out;
    if (!q) return out;
    for (const char* p = q + 1; *p && *p != '"'; ++p) {
        if (*p == '\\' && p[1]) ++p;
        out.push_back(*p);
    }
    return out;
}

std::string named(const std::string& name)
{
    std::string out = "{ \"name\": \"";
    for (char c : name) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out + "\" }";
}

// The kernel SIGKILLs a process whose realtime thread runs past RLIMIT_RTTIME
// without blocking, and a lowered hard limit cannot be raised again. PipeWire's
// module-rt lowers it, as each context loads, to what rtkit or the desktop
// portal's Realtime interface allows; a portal started before rtkit says 0.
// Then the first tick to land in our callback would kill the whole program.
bool realtimeWouldKill()
{
    rlimit rl{};
    return getrlimit(RLIMIT_RTTIME, &rl) == 0 && rl.rlim_max != RLIM_INFINITY && rl.rlim_max < 10000;
}

} // namespace

// ---------------------------------------------------------------------------
// The connection
// ---------------------------------------------------------------------------

bool PwDriver::makeContext(std::string* error)
{
    auto make = [&](bool realtime) {
        pw_properties* props = realtime ? nullptr : pw_properties_new(PW_KEY_LOOP_RT_PRIO, "0", nullptr);
        return pw_context_new(pw_thread_loop_get_loop(loop_), props, 0);
    };
    bool realtime = !realtimeWouldKill();
    context_ = make(realtime);
    if (context_ && realtime && realtimeWouldKill()) {
        pw_context_destroy(context_);
        realtime = false;
        context_ = make(false);
    }
    if (!realtime)
        log(LogLevel::Warn, "broaudio: PipeWire audio runs without realtime scheduling: RLIMIT_RTTIME is next to "
                            "nothing (a desktop portal started before rtkit does that: restart it, then this)");
    if (!context_ && error) *error = "no PipeWire context";
    return context_ != nullptr;
}

bool PwDriver::connect(std::string* error)
{
    // (Never pw_deinit: other libraries in the process may use PipeWire.)
    static std::once_flag once;
    std::call_once(once, [] { pw_init(nullptr, nullptr); });
    loop_ = pw_thread_loop_new("broaudio-pw", nullptr);
    if (!loop_) {
        if (error) *error = "no PipeWire loop";
        return false;
    }
    if (!makeContext(error)) return false;
    pw_loop* l = pw_thread_loop_get_loop(loop_);
    timer_ = pw_loop_add_timer(l, &PwDriver::onTimer, this);
    event_ = pw_loop_add_event(l, &PwDriver::onEvent, this);
    if (!timer_ || !event_ || pw_thread_loop_start(loop_) < 0) {
        if (error) *error = "the PipeWire loop did not start";
        return false;
    }
    LoopLock lock(loop_);
    if (!connectCore()) {
        if (error) *error = "no PipeWire daemon answers";
        return false;
    }
    if (!waitFor([this] { return primed_ || broken_; }, 3.0) || broken_) {
        if (error) *error = "the PipeWire daemon did not answer";
        return false;
    }
    return true;
}

bool PwDriver::connectCore()
{
    broken_ = primed_ = again_ = false;
    settleSeq_ = tripSeq_ = -1;
    core_ = pw_context_connect(context_, nullptr, 0);
    if (!core_) return false;
    static const pw_core_events coreEvents = [] {
        pw_core_events e{};
        e.version = PW_VERSION_CORE_EVENTS;
        e.done = &PwDriver::onDone;
        e.error = &PwDriver::onError;
        return e;
    }();
    pw_core_add_listener(core_, &coreListener_, &coreEvents, this);
    static const pw_registry_events registryEvents = [] {
        pw_registry_events e{};
        e.version = PW_VERSION_REGISTRY_EVENTS;
        e.global = &PwDriver::onGlobal;
        e.global_remove = &PwDriver::onGlobalRemove;
        return e;
    }();
    registry_ = pw_core_get_registry(core_, PW_VERSION_REGISTRY, 0);
    pw_registry_add_listener(registry_, &registryListener_, &registryEvents, this);
    touch(true);
    return true;
}

void PwDriver::dropCore()
{
    auto drop = [](auto*& object, spa_hook& listener) {
        if (!object) return;
        spa_hook_remove(&listener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy*>(object));
        object = nullptr;
    };
    for (auto& [id, n] : nodes_) drop(n->proxy, n->listener);
    nodes_.clear();
    ports_.clear();
    clientPids_.clear();
    drop(defaults_, defaultsListener_);
    drop(settings_, settingsListener_);
    drop(registry_, registryListener_);
    if (core_) {
        spa_hook_remove(&coreListener_);
        pw_core_disconnect(core_);
        core_ = nullptr;
    }
    defaultsId_ = settingsId_ = SPA_ID_INVALID;
    defaultSink_.clear();
    defaultSource_.clear();
    configuredSource_.reset();
    claimPending_ = !sourceClaims_.empty();
}

PwDriver::~PwDriver()
{
    // (Every endpoint is gone by now.)
    if (loop_) pw_thread_loop_stop(loop_);
    dropCore();
    if (timer_) pw_loop_destroy_source(pw_thread_loop_get_loop(loop_), timer_);
    if (event_) pw_loop_destroy_source(pw_thread_loop_get_loop(loop_), event_);
    if (context_) pw_context_destroy(context_);
    if (loop_) pw_thread_loop_destroy(loop_);
}

void PwDriver::onError(void* data, uint32_t id, int, int res, const char* message)
{
    auto* self = static_cast<PwDriver*>(data);
    if (id != PW_ID_CORE || res != -EPIPE || self->broken_) {
        if (res != -ENOENT)
            log(LogLevel::Info, "broaudio: PipeWire: object %u: %s (%s)", id, message ? message : "", spa_strerror(res));
        return;
    }
    if (self->primed_) log(LogLevel::Warn, "broaudio: the PipeWire daemon went away");
    // Not taken apart here, in one of its own callbacks: the timer does.
    self->broken_ = true;
    for (PwEndpointBase* e : self->endpoints_) e->connectionLost();
    self->updateTimer();
    pw_thread_loop_signal(self->loop_, false);
    self->changed();
}

void PwDriver::reconnect()
{
    for (PwEndpointBase* e : endpoints_) e->dropStream();    // they are the core's
    dropCore();
    if (!connectCore()) broken_ = true;
}

void PwDriver::onTimer(void* data, uint64_t)
{
    auto* self = static_cast<PwDriver*>(data);
    if (self->broken_) self->reconnect();
    else for (PwEndpointBase* e : self->endpoints_) e->tick();
    self->updateTimer();
}

void PwDriver::updateTimer()
{
    const bool wanted = broken_ || !endpoints_.empty();
    timespec first{wanted ? 1 : 0, 0}, every{wanted ? 1 : 0, 0};
    pw_loop_update_timer(pw_thread_loop_get_loop(loop_), timer_, &first, &every, false);
}

void PwDriver::onEvent(void* data, uint64_t)
{
    auto* self = static_cast<PwDriver*>(data);
    for (PwEndpointBase* e : self->endpoints_) e->signalled();
    pw_thread_loop_signal(self->loop_, false);
}

void PwDriver::touch(bool devices)
{
    devicesDirty_ |= devices;
    if (settleSeq_ >= 0) again_ = true;
    else if (core_ && !broken_) settleSeq_ = pw_core_sync(core_, PW_ID_CORE, 0);
}

void PwDriver::onDone(void* data, uint32_t id, int seq)
{
    auto* self = static_cast<PwDriver*>(data);
    if (id != PW_ID_CORE) return;
    if (seq == self->tripSeq_) self->tripSeq_ = -1;
    if (seq == self->settleSeq_) {
        self->settleSeq_ = -1;
        const bool more = std::exchange(self->again_, false);
        if (more) self->touch(false);
        if (!more || self->primed_) self->settled();
    }
    pw_thread_loop_signal(self->loop_, false);
}

void PwDriver::settled()
{
    primed_ = true;
    settleDefaultSource();
    for (PwEndpointBase* e : endpoints_) e->graphChanged();
    if (std::exchange(devicesDirty_, false)) changed();
}

bool PwDriver::roundTrip()
{
    if (!core()) return false;
    tripSeq_ = pw_core_sync(core_, PW_ID_CORE, 0);
    return waitFor([this] { return tripSeq_ < 0 || broken_; }, 2.0) && !broken_;
}

// ---------------------------------------------------------------------------
// The graph
// ---------------------------------------------------------------------------

void PwDriver::onGlobal(void* data, uint32_t id, uint32_t, const char* type, uint32_t, const spa_dict* props)
{
    auto* self = static_cast<PwDriver*>(data);
    if (!props) return;
    const auto is = [&](const char* t) { return std::strcmp(type, t) == 0; };
    if (is(PW_TYPE_INTERFACE_Node)) {
        const std::string cls = get(props, PW_KEY_MEDIA_CLASS);
        // ("/Internal": halves of something that shows itself elsewhere.)
        if (cls.ends_with("/Internal")) return;
        auto n = std::make_unique<Node>();
        if (cls.starts_with("Audio/Sink")) n->kind = Node::Kind::Sink;
        else if (cls.starts_with("Audio/Source")) n->kind = Node::Kind::Source;
        else if (cls == "Stream/Output/Audio") n->kind = Node::Kind::Program;
        else return;
        n->driver = self;
        n->id = id;
        n->serial = get(props, PW_KEY_OBJECT_SERIAL);
        n->name = n->title = get(props, PW_KEY_NODE_NAME);
        if (const char* c = get(props, PW_KEY_CLIENT_ID); *c) n->client = static_cast<uint32_t>(std::strtoul(c, nullptr, 10));
        n->proxy = static_cast<pw_proxy*>(pw_registry_bind(self->registry_, id, type, PW_VERSION_NODE, 0));
        if (!n->proxy) return;
        static const pw_node_events events = [] {
            pw_node_events e{};
            e.version = PW_VERSION_NODE_EVENTS;
            e.info = &PwDriver::onNodeInfo;
            return e;
        }();
        pw_node_add_listener(reinterpret_cast<pw_node*>(n->proxy), &n->listener, &events, n.get());
        self->touch(n->kind != Node::Kind::Program);
        self->nodes_[id] = std::move(n);
    } else if (is(PW_TYPE_INTERFACE_Port)) {
        const char* channel = get(props, PW_KEY_AUDIO_CHANNEL);
        if (!*channel) return;
        self->ports_[id] = {static_cast<uint32_t>(std::strtoul(get(props, PW_KEY_NODE_ID), nullptr, 10)),
                            std::strcmp(get(props, PW_KEY_PORT_DIRECTION), "out") == 0, channel};
        self->touch(false);
    } else if (is(PW_TYPE_INTERFACE_Client)) {
        self->clientPids_[id] = static_cast<uint32_t>(std::strtoul(get(props, PW_KEY_SEC_PID), nullptr, 10));
    } else if (is(PW_TYPE_INTERFACE_Metadata)) {
        const std::string name = get(props, PW_KEY_METADATA_NAME);
        auto bind = [&](pw_metadata*& object, uint32_t& objectId, spa_hook& listener, const pw_metadata_events& events) {
            if (object) return;
            object = static_cast<pw_metadata*>(pw_registry_bind(self->registry_, id, type, PW_VERSION_METADATA, 0));
            if (!object) return;
            objectId = id;
            pw_metadata_add_listener(object, &listener, &events, self);
            self->touch(true);
        };
        static const pw_metadata_events onDefaults{PW_VERSION_METADATA_EVENTS, &PwDriver::onDefault};
        static const pw_metadata_events onSettings{PW_VERSION_METADATA_EVENTS, &PwDriver::onSetting};
        if (name == "default") {
            bind(self->defaults_, self->defaultsId_, self->defaultsListener_, onDefaults);
        } else if (name == "settings") {
            bind(self->settings_, self->settingsId_, self->settingsListener_, onSettings);
        }
    }
}

void PwDriver::onNodeInfo(void* data, const pw_node_info* info)
{
    Node& n = *static_cast<Node*>(data);
    n.running = info->state == PW_NODE_STATE_RUNNING;
    if (!(info->change_mask & PW_NODE_CHANGE_MASK_PROPS) || !info->props) return;
    const spa_dict* p = info->props;
    auto first = [p](std::initializer_list<const char*> keys) -> std::string {
        for (const char* k : keys)
            if (const char* v = get(p, k); *v) return v;
        return {};
    };
    const std::string title = n.kind == Node::Kind::Program
                                  ? first({PW_KEY_APP_NAME, PW_KEY_NODE_DESCRIPTION, PW_KEY_NODE_NAME})
                                  : first({PW_KEY_NODE_DESCRIPTION, PW_KEY_NODE_NICK, PW_KEY_NODE_NAME});
    const int channels = std::atoi(get(p, PW_KEY_AUDIO_CHANNELS)), rate = std::atoi(get(p, PW_KEY_AUDIO_RATE));
    const bool same = title == n.title && channels == n.channels && rate == n.rate;
    n.title = title;
    n.channels = channels;
    n.rate = rate;
    n.position = get(p, "audio.position");
    n.group = get(p, PW_KEY_NODE_GROUP);
    n.viaPulse = std::strcmp(get(p, PW_KEY_CLIENT_API), "pipewire-pulse") == 0;
    n.saidPid = static_cast<uint32_t>(std::strtoul(get(p, PW_KEY_APP_PROCESS_ID), nullptr, 10));
    if (!same) n.driver->touch(n.kind != Node::Kind::Program);
}

void PwDriver::onGlobalRemove(void* data, uint32_t id)
{
    auto* self = static_cast<PwDriver*>(data);
    self->clientPids_.erase(id);
    if (self->ports_.erase(id)) self->touch(false);
    auto forget = [&](pw_metadata*& object, uint32_t& objectId, spa_hook& listener) {
        if (!object || objectId != id) return;
        spa_hook_remove(&listener);
        pw_proxy_destroy(reinterpret_cast<pw_proxy*>(object));
        object = nullptr;
        objectId = SPA_ID_INVALID;
    };
    if (id == self->defaultsId_) {
        self->defaultSink_.clear();
        self->defaultSource_.clear();
        self->configuredSource_.reset();
        self->touch(true);
    }
    forget(self->defaults_, self->defaultsId_, self->defaultsListener_);
    forget(self->settings_, self->settingsId_, self->settingsListener_);
    const auto it = self->nodes_.find(id);
    if (it == self->nodes_.end()) return;
    const bool device = it->second->kind != Node::Kind::Program;
    spa_hook_remove(&it->second->listener);
    pw_proxy_destroy(it->second->proxy);
    self->nodes_.erase(it);
    self->touch(device);
    for (PwEndpointBase* e : self->endpoints_) e->nodeRemoved(id);
}

int PwDriver::onDefault(void* data, uint32_t subject, const char* key, const char*, const char* value)
{
    auto* self = static_cast<PwDriver*>(data);
    if (subject != PW_ID_CORE) return 0;
    const auto is = [key](const char* k) { return !key || std::strcmp(key, k) == 0; };    // (no key: all cleared)
    if (!key) value = nullptr;
    if (is(kConfiguredSource)) self->configuredSource_ = value ? std::optional<std::string>(value) : std::nullopt;
    if (is("default.audio.sink")) self->defaultSink_ = jsonName(value);
    if (is("default.audio.source")) self->defaultSource_ = jsonName(value);
    self->touch(true);
    return 0;
}

int PwDriver::onSetting(void* data, uint32_t subject, const char* key, const char*, const char* value)
{
    auto* self = static_cast<PwDriver*>(data);
    if (subject != PW_ID_CORE || !key || !value) return 0;
    if (std::strcmp(key, "clock.rate") == 0) self->clockRate_ = std::max(1, std::atoi(value));
    else if (std::strcmp(key, "clock.force-rate") == 0) self->forcedRate_ = std::atoi(value);
    else if (std::strcmp(key, "clock.allowed-rates") == 0) {
        self->allowedRates_.clear();
        for (const char* p = value; *p;) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) { ++p; continue; }
            char* end = nullptr;
            self->allowedRates_.push_back(static_cast<int>(std::strtol(p, &end, 10)));
            p = end;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// The default microphone
// ---------------------------------------------------------------------------

void PwDriver::setDefaultSource(const std::optional<std::string>& json)
{
    // (Before the metadata told us of the change itself: a claim and a release
    // may come together.)
    configuredSource_ = json;
    pw_metadata_set_property(defaults_, PW_ID_CORE, kConfiguredSource, json ? "Spa:String:JSON" : nullptr,
                             json ? json->c_str() : nullptr);
}

void PwDriver::settleDefaultSource()
{
    if (!defaults_) return;
    if (claimPending_ && !sourceClaims_.empty()) {
        claimPending_ = false;
        if (!sourceBefore_) sourceBefore_ = configuredSource_;
        setDefaultSource(named(sourceClaims_.back()));
    } else if (sourceClaims_.empty() && sourceBefore_ && configuredSource_) {
        // Released while the daemon was away. It remembers our name as the
        // choice, not what was chosen before.
        if (jsonName(configuredSource_->c_str()) == lastClaim_) setDefaultSource(*sourceBefore_);
        sourceBefore_.reset();
    }
}

void PwDriver::claimDefaultSource(const std::string& name)
{
    sourceClaims_.push_back(name);
    lastClaim_ = name;
    claimPending_ = true;
    settleDefaultSource();    // or once there is a session manager to tell
}

void PwDriver::releaseDefaultSource(const std::string& name)
{
    const auto it = std::find(sourceClaims_.begin(), sourceClaims_.end(), name);
    if (it == sourceClaims_.end()) return;
    sourceClaims_.erase(it);
    if (!defaults_ || !core()) return;    // sourceBefore_ waits for the next daemon
    const bool ours = configuredSource_ && jsonName(configuredSource_->c_str()) == name;
    if (!sourceClaims_.empty()) {
        lastClaim_ = sourceClaims_.back();
        if (ours) setDefaultSource(named(lastClaim_));
    } else {
        if (ours && sourceBefore_) setDefaultSource(*sourceBefore_);
        sourceBefore_.reset();
    }
    // The program may end right after this.
    roundTrip();
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

void PwDriver::onChanged(std::function<void()> changed)
{
    LoopLock lock(loop_);
    changed_ = std::move(changed);
}

pw_loop* PwDriver::dataLoop() const { return pw_data_loop_get_loop(pw_context_get_data_loop(context_)); }

void PwDriver::add(PwEndpointBase* e)
{
    endpoints_.push_back(e);
    if (endpoints_.size() == 1) updateTimer();
}

void PwDriver::remove(PwEndpointBase* e)
{
    std::erase(endpoints_, e);
    if (endpoints_.empty()) updateTimer();
}

const Node* PwDriver::node(uint32_t id) const
{
    const auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : it->second.get();
}

const Node* PwDriver::device(DeviceFlow flow, const std::string& name) const
{
    for (const auto& [id, n] : nodes_)
        if (n->kind == (flow == DeviceFlow::Output ? Node::Kind::Sink : Node::Kind::Source) && n->name == name)
            return n.get();
    return nullptr;
}

uint32_t PwDriver::pidOf(const Node& n) const
{
    // The daemon knows its own clients' for certain. A PulseAudio program's
    // connection is pipewire-pulse's; its pid is what it says it is.
    const auto it = clientPids_.find(n.client);
    return n.viaPulse || it == clientPids_.end() || !it->second ? n.saidPid : it->second;
}

int PwDriver::rateFor(int wanted) const
{
    if (forcedRate_ > 0) return forcedRate_;
    return std::find(allowedRates_.begin(), allowedRates_.end(), wanted) != allowedRates_.end() ? wanted : clockRate_;
}

std::vector<DeviceInfo> PwDriver::devices(DeviceFlow flow)
{
    LoopLock lock(loop_);
    std::vector<DeviceInfo> out;
    if (!ready()) return out;
    const std::string& standard = flow == DeviceFlow::Output ? defaultSink_ : defaultSource_;
    for (const auto& [id, n] : nodes_) {
        if (n->kind != (flow == DeviceFlow::Output ? Node::Kind::Sink : Node::Kind::Source)) continue;
        DeviceInfo d;
        d.id = n->name;
        d.name = n->title;
        d.flow = flow;
        d.isDefault = !standard.empty() && n->name == standard;
        d.channels = n->channels;
        // (Most follow the graph's.)
        d.sampleRate = n->rate ? n->rate : rateFor(clockRate_);
        out.push_back(std::move(d));
    }
    return out;
}

std::vector<PlayingProgram> PwDriver::playingPrograms()
{
    LoopLock lock(loop_);
    std::vector<PlayingProgram> out;
    for (const auto& [id, n] : nodes_) {
        const uint32_t pid = pidOf(*n);
        if (n->kind != Node::Kind::Program || !n->running || !pid) continue;
        if (std::none_of(out.begin(), out.end(), [&](const PlayingProgram& p) { return p.pid == pid; }))
            out.push_back({pid, n->title});
    }
    return out;
}

std::unique_ptr<Endpoint> PwDriver::open(const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                         std::string* error)
{
    return openEndpoint(*this, spec, callbacks, error);
}

} // namespace pipewire

std::unique_ptr<Driver> createPipeWireDriver(std::string* error)
{
    auto d = std::make_unique<pipewire::PwDriver>();
    if (!d->connect(error)) return nullptr;
    return d;
}

} // namespace broaudio::detail
