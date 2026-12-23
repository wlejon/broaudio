// One PipeWire stream: to or from a device, from the programs playing, or
// posing as a microphone.
//
// A stream to or from a device is pinned to it: the shared code follows the
// defaults, not the session manager. It runs at the graph's rate, so PipeWire
// has nothing to resample, and it is connected (silent) from open() on, since
// the period is known only once the graph has called.
//
// What programs play is taken from their own streams: our node is linked to
// each of theirs that is wanted, as it comes, and the graph mixes them. Such a
// node, and a virtual microphone, runs whether or not anything is linked to it
// ("node.always-process"), so that its time goes on.

#include "pipewire_common.h"

#include "broaudio/log.h"

#include <spa/debug/types.h>
#include <spa/node/io.h>
#include <spa/param/audio/format-utils.h>
#include <spa/param/audio/type-info.h>
#include <spa/utils/result.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <utility>

#ifndef PW_KEY_TARGET_OBJECT
#define PW_KEY_TARGET_OBJECT "target.object"      // before 0.3.64
#endif
#ifndef SPA_IO_CLOCK_FLAG_XRUN_RECOVER
#define SPA_IO_CLOCK_FLAG_XRUN_RECOVER (1u << 1)  // before 1.2
#endif
#ifndef SPA_IO_CLOCK_FLAG_DISCONT
#define SPA_IO_CLOCK_FLAG_DISCONT (1u << 4)       // before 1.2
#endif

namespace broaudio::detail::pipewire {
namespace {

constexpr double kOpenSeconds = 3.0;     // a Bluetooth device takes its time
constexpr int kStalledTicks = 3;

// A programs' capture hears each channel apart, to mix 5.1 and 7.1 as they
// should be. In the order of kMix.
constexpr uint32_t kSurround[] = {SPA_AUDIO_CHANNEL_FL,  SPA_AUDIO_CHANNEL_FR, SPA_AUDIO_CHANNEL_FC,
                                  SPA_AUDIO_CHANNEL_LFE, SPA_AUDIO_CHANNEL_RL, SPA_AUDIO_CHANNEL_RR,
                                  SPA_AUDIO_CHANNEL_SL,  SPA_AUDIO_CHANNEL_SR};
constexpr const char* kSurroundNames[] = {"FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"};
constexpr float kMix[][2] = {{1, 0}, {0, 1}, {0.7071f, 0.7071f}, {0, 0}, {0.7071f, 0}, {0, 0.7071f}, {0.7071f, 0}, {0, 0.7071f}};
constexpr int kSurroundChannels = static_cast<int>(std::size(kSurround));

// The accumulated length of the driver's own xruns, where it is told (1.2).
template <class C> uint64_t driverXruns(const C& c)
{
    if constexpr (requires { c.xrun; }) return c.xrun;
    else return 0;
}

// Names travel into rules and commands; keep to what is usual in them.
std::string nodeName(const std::string& s)
{
    std::string out;
    for (char c : s) {
        const bool plain = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-';
        out.push_back(plain ? c : '_');
    }
    return out.empty() ? "broaudio" : out;
}

// "[ FL, FR ]" or "FL,FR", into info's; false when it does not name each one.
bool setPositions(spa_audio_info_raw& info, const std::string& text)
{
    uint32_t n = 0;
    for (size_t i = 0; i < text.size();) {
        size_t end = i;
        while (end < text.size() && std::isalnum(static_cast<unsigned char>(text[end]))) ++end;
        if (end == i) { ++i; continue; }
        const uint32_t c = spa_debug_type_find_type_short(spa_type_audio_channel, text.substr(i, end - i).c_str());
        if (n >= info.channels || c == SPA_ID_INVALID) return false;
        info.position[n++] = c;
        i = end;
    }
    return n == info.channels;
}

uint32_t parentOf(uint32_t pid)
{
    char path[32], line[512];
    std::snprintf(path, sizeof path, "/proc/%u/stat", pid);
    FILE* f = std::fopen(path, "re");
    if (!f) return 0;
    const size_t n = std::fread(line, 1, sizeof line - 1, f);
    std::fclose(f);
    line[n] = 0;
    // "pid (name) S ppid": the name may hold anything, parentheses too.
    const char* p = std::strrchr(line, ')');
    unsigned parent = 0;
    return p && std::sscanf(p + 1, " %*c %u", &parent) == 1 ? parent : 0;
}

bool isOrDescendsFrom(uint32_t pid, uint32_t root)
{
    for (int depth = 0; pid && depth < 64; ++depth, pid = parentOf(pid))
        if (pid == root) return true;
    return false;
}

class PwEndpoint final : public PwEndpointBase {
public:
    PwEndpoint(PwDriver& driver, const EndpointSpec& spec, const EndpointCallbacks& callbacks)
        : driver_(driver), spec_(spec), callbacks_(callbacks)
        , input_(spec.flow == DeviceFlow::Input)
        , programs_(input_ && (spec.input.from == StreamInput::From::OutputOf || spec.input.from == StreamInput::From::AllBut))
        , monitor_(input_ && spec.input.from == StreamInput::From::System)
        , mic_(!input_ && spec.output.to == StreamOutput::To::VirtualMic)
    {
    }
    ~PwEndpoint() override;

    bool open(std::string* error);
    bool start(std::string* error) override;
    const EndpointFormat& format() const override { return format_; }
    bool lost() const override { return lost_.load(std::memory_order_acquire); }

    void connectionLost() override { lose("the connection ended"); }
    void dropStream() override;
    void nodeRemoved(uint32_t id) override;
    void graphChanged() override { if (programs_) linkPrograms(); }
    void signalled() override;
    void tick() override;

private:
    // What the realtime side needs to know of the node driving the graph.
    enum class DrivenBy { Other, OurDevice, Sink };

    static void onProcess(void* data) { static_cast<PwEndpoint*>(data)->process(); }
    static void onIo(void* data, uint32_t id, void* area, uint32_t size);
    static void onState(void* data, pw_stream_state old, pw_stream_state state, const char* error);

    bool connectStream(const Node* device, std::string* error);
    pw_properties* properties() const;
    void lose(const char* why);
    void linkPrograms();
    bool wantsProgram(const Node& n) const;

    void process();
    void watchClock(const spa_io_clock& c);
    int64_t blockTime(const spa_io_clock* c, uint32_t frames) const;
    void render(float* out, uint32_t frames, int64_t heard);
    void capture(const float* in, uint32_t frames, int64_t captured);

    PwDriver& driver_;
    const EndpointSpec spec_;
    const EndpointCallbacks callbacks_;
    const bool input_, programs_, monitor_, mic_;
    EndpointFormat format_;
    int streamChannels_ = 0;         // more than format_'s for programs
    std::string name_;               // node.name
    bool registered_ = false, opened_ = false, claimed_ = false;
    std::string failure_;
    pw_stream* stream_ = nullptr;
    spa_hook listener_{};
    uint32_t deviceNode_ = SPA_ID_INVALID;
    uint64_t seenCycles_ = 0;
    int stalled_ = 0;

    std::map<uint32_t, bool> wanted_;                                  // by node, decided when it came
    std::map<std::pair<uint32_t, uint32_t>, pw_proxy*> links_;         // by output and input port

    std::atomic<bool> started_{false}, lost_{false};
    std::atomic<spa_io_position*> position_{nullptr};
    std::atomic<uint64_t> cycles_{0};
    std::atomic<uint32_t> clockId_{SPA_ID_INVALID};
    std::atomic<double> cycleSeconds_{0.0};
    std::atomic<DrivenBy> drivenBy_{DrivenBy::Other};

    // The process callback's.
    uint64_t nextPosition_ = 0, driverXruns_ = 0;
    std::vector<float> mixed_;
};

PwEndpoint::~PwEndpoint()
{
    started_.store(false, std::memory_order_release);
    LoopLock lock(driver_.loop());
    if (claimed_) driver_.releaseDefaultSource(name_);
    dropStream();
    if (registered_) driver_.remove(this);
}

void PwEndpoint::dropStream()
{
    for (auto& [ports, link] : links_) pw_proxy_destroy(link);
    links_.clear();
    if (!stream_) return;
    // A blocking nothing on the data loop: a callback under way has ended.
    pw_loop* data = nullptr;
#if PW_CHECK_VERSION(1, 1, 0)
    data = pw_stream_get_data_loop(stream_);
#endif
    if (!data) data = driver_.dataLoop();
    if (data)
        pw_loop_invoke(data, [](spa_loop*, bool, uint32_t, const void*, size_t, void*) { return 0; }, 0, nullptr, 0,
                       true, nullptr);
    spa_hook_remove(&listener_);
    pw_stream_destroy(stream_);
    stream_ = nullptr;
}

void PwEndpoint::lose(const char* why)
{
    if (lost_.exchange(true, std::memory_order_acq_rel)) return;
    if (failure_.empty()) failure_ = why;
    pw_thread_loop_signal(driver_.loop(), false);
    // (While opening, open() tells.)
    if (opened_) driver_.changed();
}

void PwEndpoint::nodeRemoved(uint32_t id)
{
    wanted_.erase(id);
    if (id == deviceNode_) lose("the device went away");
}

pw_properties* PwEndpoint::properties() const
{
    pw_properties* p = pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_APP_NAME, spec_.appName.c_str(),
                                         PW_KEY_APP_ID, spec_.appId.c_str(), PW_KEY_NODE_NAME, name_.c_str(),
                                         "state.restore-target", "false", nullptr);
    const int rate = format_.sampleRate;
    pw_properties_setf(p, PW_KEY_NODE_LATENCY, "%d/%d",
                       std::clamp(static_cast<int>(std::lround(spec_.periodSeconds * rate)), 16, 8192), rate);
    pw_properties_setf(p, PW_KEY_NODE_RATE, "1/%d", rate);
    if (!spec_.role.empty()) pw_properties_set(p, PW_KEY_MEDIA_ROLE, spec_.role.c_str());
    const std::string title = !spec_.streamName.empty() ? spec_.streamName : input_ ? "Input" : "Output";
    if (mic_) {
        pw_properties_set(p, PW_KEY_MEDIA_CLASS, "Audio/Source");
        pw_properties_set(p, PW_KEY_NODE_DESCRIPTION, format_.deviceName.c_str());
        pw_properties_set(p, PW_KEY_MEDIA_NAME, format_.deviceName.c_str());
        pw_properties_set(p, "state.restore-props", "false");
    } else {
        pw_properties_set(p, PW_KEY_MEDIA_CATEGORY, input_ ? "Capture" : "Playback");
        pw_properties_set(p, PW_KEY_NODE_DESCRIPTION, spec_.appName.c_str());
        pw_properties_set(p, PW_KEY_MEDIA_NAME, title.c_str());
    }
    if (mic_ || programs_) {
        pw_properties_set(p, PW_KEY_NODE_ALWAYS_PROCESS, "true");
    } else {
        pw_properties_set(p, PW_KEY_TARGET_OBJECT, spec_.device.c_str());
        for (const char* k : {"node.dont-reconnect", "node.dont-fallback", "node.dont-move"})
            pw_properties_set(p, k, "true");
        if (monitor_) pw_properties_set(p, PW_KEY_STREAM_CAPTURE_SINK, "true");
        if (input_) pw_properties_set(p, PW_KEY_STREAM_DONT_REMIX, "true");
    }
    return p;
}

bool PwEndpoint::connectStream(const Node* device, std::string* error)
{
    static const pw_stream_events events = [] {
        pw_stream_events e{};
        e.version = PW_VERSION_STREAM_EVENTS;
        e.state_changed = &PwEndpoint::onState;
        e.io_changed = &PwEndpoint::onIo;
        e.process = &PwEndpoint::onProcess;
        return e;
    }();
    stream_ = pw_stream_new(driver_.core(), name_.c_str(), properties());
    if (!stream_) {
        if (error) *error = "no PipeWire stream";
        return false;
    }
    pw_stream_add_listener(stream_, &listener_, &events, this);

    spa_audio_info_raw info{};
    info.format = SPA_AUDIO_FORMAT_F32;
    info.rate = static_cast<uint32_t>(format_.sampleRate);
    info.channels = static_cast<uint32_t>(streamChannels_);
    if (programs_) {
        std::copy(std::begin(kSurround), std::end(kSurround), info.position);
    } else if (streamChannels_ == 1) {
        info.position[0] = SPA_AUDIO_CHANNEL_MONO;
    } else if (!device || streamChannels_ != device->channels || !setPositions(info, device->position)) {
        if (streamChannels_ == 2) {
            info.position[0] = SPA_AUDIO_CHANNEL_FL;
            info.position[1] = SPA_AUDIO_CHANNEL_FR;
        } else {
            info.flags |= SPA_AUDIO_FLAG_UNPOSITIONED;
        }
    }
    uint8_t room[1024];
    spa_pod_builder b;
    spa_pod_builder_init(&b, room, sizeof room);
    const spa_pod* params[1] = {spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info)};
    const auto flags = static_cast<pw_stream_flags>(PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS |
                                                    (mic_ || programs_ ? 0 : PW_STREAM_FLAG_AUTOCONNECT));
    const int r = pw_stream_connect(stream_, input_ ? PW_DIRECTION_INPUT : PW_DIRECTION_OUTPUT, PW_ID_ANY, flags,
                                    params, 1);
    if (r < 0 && error) *error = std::string("connecting the stream: ") + spa_strerror(r);
    return r >= 0;
}

bool PwEndpoint::open(std::string* error)
{
    LoopLock lock(driver_.loop());
    if (!driver_.core()) {
        if (error) *error = "PipeWire is not running";
        return false;
    }
    const Node* device = nullptr;
    format_.sampleRate = driver_.rateFor(spec_.sampleRate);
    format_.periodSeconds = spec_.periodSeconds;
    name_ = nodeName(spec_.appId) + (input_ ? ".input" : ".output");
    if (programs_) {
        streamChannels_ = kSurroundChannels;
        format_.channels = 2;
        mixed_.resize(2 * 1024);
        format_.deviceName = (spec_.input.from == StreamInput::From::AllBut ? "all but process " : "process ") +
                             std::to_string(spec_.input.pid);
    } else if (mic_) {
        streamChannels_ = format_.channels = spec_.channels;
        format_.deviceName = spec_.output.micName.empty() ? spec_.appName + " microphone" : spec_.output.micName;
        // (The stream's name is the node's, as given: a session manager
        // remembers which names were the default, so a program may want a new
        // one each time.)
        format_.deviceId = name_ = spec_.streamName.empty() ? nodeName(format_.deviceName) : spec_.streamName;
    } else {
        device = driver_.device(input_ && !monitor_ ? DeviceFlow::Input : DeviceFlow::Output, spec_.device);
        if (!device) {
            if (error) *error = "that device is not there";
            return false;
        }
        deviceNode_ = device->id;
        format_.deviceId = device->name;
        format_.deviceName = device->title;
        // Whoever else is linked to it, and whichever node then drives the
        // graph: all that is on one device runs in one cycle, always. Two
        // devices do only where they were made to ("node.group").
        format_.clock = device->group.empty() ? "node " + device->serial : "group " + device->group;
        const int channels = std::clamp(device->channels ? device->channels : 2, 1,
                                        static_cast<int>(std::size(spa_audio_info_raw{}.position)));
        // An input has its device's channels, for one of them to be picked.
        // So does an output of more than a pair; PipeWire fits the rest.
        streamChannels_ = format_.channels = input_ || spec_.channels > 2 ? channels : spec_.channels;
        if (input_ ? spec_.input.exclusive && !monitor_ : spec_.output.exclusive)
            log(LogLevel::Info, "broaudio: %s is shared: PipeWire has no mixer to go past", format_.deviceName.c_str());
    }
    driver_.add(this);
    registered_ = true;
    if (!connectStream(device, error)) return false;

    const bool called = driver_.waitFor([this] { return lost() || cycles_.load(std::memory_order_acquire) > 0; }, kOpenSeconds);
    if (lost() || !called) {
        if (error) *error = lost() ? failure_ : "the device did not start";
        return false;
    }
    if (const double s = cycleSeconds_.load(std::memory_order_relaxed); s > 0.0) format_.periodSeconds = s;
    signalled();
    opened_ = true;
    if (mic_ && spec_.output.makeDefault) {
        driver_.claimDefaultSource(name_);
        claimed_ = true;
    }
    return true;
}

bool PwEndpoint::start(std::string*)
{
    started_.store(true, std::memory_order_release);
    return true;
}

void PwEndpoint::onIo(void* data, uint32_t id, void* area, uint32_t)
{
    if (id == SPA_IO_Position)
        static_cast<PwEndpoint*>(data)->position_.store(static_cast<spa_io_position*>(area), std::memory_order_release);
}

void PwEndpoint::onState(void* data, pw_stream_state old, pw_stream_state state, const char* error)
{
    auto* self = static_cast<PwEndpoint*>(data);
    if (state == PW_STREAM_STATE_ERROR) self->lose(error && *error ? error : "the stream failed");
    else if (state == PW_STREAM_STATE_UNCONNECTED && old != PW_STREAM_STATE_UNCONNECTED) self->lose("the stream was closed");
}

void PwEndpoint::signalled()
{
    const Node* n = driver_.node(clockId_.load(std::memory_order_relaxed));
    drivenBy_.store(!n                         ? DrivenBy::Other
                    : n->id == deviceNode_     ? DrivenBy::OurDevice
                    : n->kind == Node::Kind::Sink ? DrivenBy::Sink
                                                  : DrivenBy::Other,
                    std::memory_order_relaxed);
}

void PwEndpoint::tick()
{
    // All of these are called every cycle, or something is wrong with the
    // device that nobody told us of.
    const uint64_t now = cycles_.load(std::memory_order_relaxed);
    stalled_ = now == seenCycles_ ? stalled_ + 1 : 0;
    seenCycles_ = now;
    if (opened_ && stalled_ >= kStalledTicks) lose("the device stopped");
}

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

bool PwEndpoint::wantsProgram(const Node& n) const
{
    const bool theirs = isOrDescendsFrom(driver_.pidOf(n), spec_.input.pid);
    return theirs == (spec_.input.from == StreamInput::From::OutputOf);
}

void PwEndpoint::linkPrograms()
{
    const uint32_t self = stream_ && !lost() ? pw_stream_get_node_id(stream_) : SPA_ID_INVALID;
    if (self == SPA_ID_INVALID) return;
    const auto& ports = driver_.ports();
    std::erase_if(links_, [&](const auto& l) {
        if (ports.contains(l.first.first) && ports.contains(l.first.second)) return false;
        pw_proxy_destroy(l.second);
        return true;
    });
    // (Decided once: a program whose parent ends later is still its child.)
    for (const auto& [id, n] : driver_.nodes())
        if (n->kind == Node::Kind::Program && !wanted_.contains(id)) wanted_[id] = wantsProgram(*n);

    for (const auto& [in, ours] : ports) {
        if (ours.node != self || ours.output) continue;
        for (const auto& [out, theirs] : ports) {
            const auto w = wanted_.find(theirs.node);
            if (!theirs.output || w == wanted_.end() || !w->second || links_.contains({out, in})) continue;
            const bool toBoth = theirs.channel == "MONO" && (ours.channel == "FL" || ours.channel == "FR");
            if (!toBoth && theirs.channel != ours.channel) continue;
            pw_properties* p = pw_properties_new(PW_KEY_LINK_PASSIVE, "true", PW_KEY_OBJECT_LINGER, "false", nullptr);
            pw_properties_setf(p, PW_KEY_LINK_OUTPUT_PORT, "%u", out);
            pw_properties_setf(p, PW_KEY_LINK_INPUT_PORT, "%u", in);
            auto* link = static_cast<pw_proxy*>(pw_core_create_object(driver_.core(), "link-factory",
                                                                      PW_TYPE_INTERFACE_Link, PW_VERSION_LINK, &p->dict, 0));
            pw_properties_free(p);
            if (link) links_[{out, in}] = link;
        }
    }
}

// ---------------------------------------------------------------------------
// Realtime
// ---------------------------------------------------------------------------

void PwEndpoint::watchClock(const spa_io_clock& c)
{
    if (c.id != clockId_.load(std::memory_order_relaxed)) {
        // Another node drives now: its count is its own.
        clockId_.store(c.id, std::memory_order_relaxed);
        drivenBy_.store(DrivenBy::Other, std::memory_order_relaxed);
        driver_.signalFromProcess();
    } else if (!(c.flags & SPA_IO_CLOCK_FLAG_DISCONT) && started_.load(std::memory_order_relaxed)) {
        // We were late, cycles went by without us, or the driver ran dry.
        if ((c.flags & SPA_IO_CLOCK_FLAG_XRUN_RECOVER) || c.position != nextPosition_ || driverXruns(c) > driverXruns_)
            callbacks_.glitches->fetch_add(1, std::memory_order_relaxed);
    }
    nextPosition_ = c.position + c.duration;
    driverXruns_ = driverXruns(c);
    if (c.rate.denom)
        cycleSeconds_.store(static_cast<double>(c.duration) * c.rate.num / c.rate.denom, std::memory_order_relaxed);
}

// When the block's first frame is heard, or was captured.
int64_t PwEndpoint::blockTime(const spa_io_clock* c, uint32_t frames) const
{
    if (!c || !c->nsec || !c->rate.denom) return steadyNs();
    pw_time t{};
    pw_stream_get_time_n(stream_, &t, sizeof t);
    // The path between us and the device as its nodes tell it, the period it
    // works in included; and what is in the device as the cycle starts, which
    // it tells only while it drives the graph.
    const double tick = 1e9 * c->rate.num / c->rate.denom;
    const double path = static_cast<double>(std::max<int64_t>(0, t.delay)) * tick;
    const double device = static_cast<double>(std::max<int64_t>(0, c->delay)) * tick;
    const double block = 1e9 * frames / format_.sampleRate;
    const double resampler = 1e9 * static_cast<double>(t.buffered) / format_.sampleRate;
    const DrivenBy by = drivenBy_.load(std::memory_order_relaxed);
    const double delay = resampler + (by == DrivenBy::Other ? path : std::max(device, path));
    const auto start = static_cast<int64_t>(c->nsec);
    if (monitor_ && by == DrivenBy::OurDevice)
        // The device took this in the cycle before, and it is heard when all
        // that was ahead of it is.
        return start - static_cast<int64_t>(block + resampler - device);
    // (Programs, and a virtual microphone's listeners, are in this very cycle.)
    if (programs_) return start - static_cast<int64_t>(resampler);
    if (mic_) return start + static_cast<int64_t>(resampler + path);
    return input_ ? start - static_cast<int64_t>(delay) : start + static_cast<int64_t>(delay);
}

void PwEndpoint::render(float* out, uint32_t frames, int64_t heard)
{
    if (started_.load(std::memory_order_acquire) && !lost_.load(std::memory_order_acquire))
        callbacks_.render(callbacks_.user, out, static_cast<int>(frames), heard);
    else
        std::fill_n(out, static_cast<size_t>(frames) * streamChannels_, 0.0f);
}

void PwEndpoint::capture(const float* in, uint32_t frames, int64_t captured)
{
    if (!started_.load(std::memory_order_acquire) || lost_.load(std::memory_order_acquire)) return;
    if (!programs_ || !in) {
        callbacks_.capture(callbacks_.user, in, static_cast<int>(frames), captured);
        return;
    }
    while (frames > 0) {
        const uint32_t n = std::min<uint32_t>(frames, static_cast<uint32_t>(mixed_.size() / 2));
        for (uint32_t i = 0; i < n; ++i, in += kSurroundChannels) {
            float left = 0.0f, right = 0.0f;
            for (int c = 0; c < kSurroundChannels; ++c) {
                left += kMix[c][0] * in[c];
                right += kMix[c][1] * in[c];
            }
            mixed_[2 * i] = left;
            mixed_[2 * i + 1] = right;
        }
        callbacks_.capture(callbacks_.user, mixed_.data(), static_cast<int>(n), captured);
        captured += static_cast<int64_t>(1e9 * n / format_.sampleRate);
        frames -= n;
    }
}

void PwEndpoint::process()
{
    const spa_io_position* position = position_.load(std::memory_order_acquire);
    const spa_io_clock* clock = position ? &position->clock : nullptr;
    if (clock) watchClock(*clock);
    if (cycles_.fetch_add(1, std::memory_order_release) == 0) driver_.signalFromProcess();

    pw_buffer* b = pw_stream_dequeue_buffer(stream_);
    if (!b) return;
    spa_data& d = b->buffer->datas[0];
    const uint32_t stride = static_cast<uint32_t>(sizeof(float)) * static_cast<uint32_t>(streamChannels_);
    if (d.data && input_) {
        const uint32_t offset = std::min(d.chunk->offset, d.maxsize);
        const uint32_t frames = std::min(d.chunk->size, d.maxsize - offset) / stride;
        const bool silent = d.chunk->flags & SPA_CHUNK_FLAG_EMPTY;
        const auto* in = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d.data) + offset);
        if (frames) capture(silent ? nullptr : in, frames, blockTime(clock, frames));
    } else if (d.data) {
        uint32_t frames = d.maxsize / stride;
        if (b->requested) frames = std::min(frames, static_cast<uint32_t>(b->requested));
        if (frames) render(static_cast<float*>(d.data), frames, blockTime(clock, frames));
        d.chunk->offset = 0;
        d.chunk->stride = static_cast<int32_t>(stride);
        d.chunk->size = frames * stride;
    }
    pw_stream_queue_buffer(stream_, b);
}

} // namespace

std::unique_ptr<Endpoint> openEndpoint(PwDriver& driver, const EndpointSpec& spec, const EndpointCallbacks& callbacks,
                                       std::string* error)
{
    auto e = std::make_unique<PwEndpoint>(driver, spec, callbacks);
    if (!e->open(error)) return nullptr;
    return e;
}

} // namespace broaudio::detail::pipewire
