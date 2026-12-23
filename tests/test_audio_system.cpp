// AudioSystem over a scripted driver: devices come, go, fail and change while
// streams go on. The test plays the hardware, calling endpoints itself.

#include "test_harness.h"
#include "broaudio/audio_system.h"
#include "broaudio/capture_gate.h"
#include "device/driver.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <numbers>
#include <thread>
#include <vector>

using namespace broaudio;
using detail::Endpoint;
using detail::EndpointCallbacks;
using detail::EndpointFormat;
using detail::EndpointSpec;

namespace {

struct World;

class FakeEndpoint final : public Endpoint {
public:
    FakeEndpoint(World& w, EndpointSpec s, EndpointFormat f, EndpointCallbacks c)
        : world(w), spec(std::move(s)), fmt(std::move(f)), cb(c) {}
    ~FakeEndpoint() override;
    bool start(std::string*) override { return started = true; }
    const EndpointFormat& format() const override { return fmt; }
    bool lost() const override { return gone; }

    World& world;
    EndpointSpec spec;
    EndpointFormat fmt;
    EndpointCallbacks cb;
    std::atomic<bool> started{false}, gone{false};
};

// The machine, shared by the driver and the test.
struct World {
    std::recursive_mutex mutex;     // held while an endpoint is called or goes
    std::vector<DeviceInfo> list;
    std::vector<FakeEndpoint*> open;
    std::function<void()> changed;
    bool refuse = false;
    std::atomic<int> opens{0};

    void add(const char* id, DeviceFlow flow, bool isDefault, int channels = 2, int rate = 48000)
    {
        {
            std::lock_guard lock(mutex);
            if (isDefault)
                for (auto& d : list)
                    if (d.flow == flow) d.isDefault = false;
            std::erase_if(list, [&](const DeviceInfo& d) { return d.id == id; });
            list.push_back({id, std::string(id) + " (name)", flow, isDefault, channels, rate});
        }
        if (changed) changed();
    }
    void remove(const char* id)
    {
        {
            std::lock_guard lock(mutex);
            std::erase_if(list, [&](const DeviceInfo& d) { return d.id == id; });
            for (auto* e : open)
                if (e->fmt.deviceId == id) e->gone = true;
        }
        changed();
    }
    FakeEndpoint* on(DeviceFlow flow, const std::string& id)
    {
        for (auto* e : open)
            if (e->spec.flow == flow && e->fmt.deviceId == id && e->started && !e->gone) return e;
        return nullptr;
    }
    // The device asks for, or gives, a period. False when nobody is on it.
    bool play(const std::string& id, std::vector<float>& out, int frames)
    {
        std::lock_guard lock(mutex);
        FakeEndpoint* e = on(DeviceFlow::Output, id);
        if (!e) return false;
        out.assign(static_cast<size_t>(frames) * e->fmt.channels, 99.0f);
        e->cb.render(e->cb.user, out.data(), frames, detail::steadyNs() + 5'000'000);
        return true;
    }
    bool record(const std::string& id, const std::vector<float>& in)
    {
        std::lock_guard lock(mutex);
        FakeEndpoint* e = on(DeviceFlow::Input, id);
        if (!e) return false;
        const int n = static_cast<int>(in.size()) / e->fmt.channels;
        e->cb.capture(e->cb.user, in.data(), n, detail::steadyNs() - 3'000'000);
        return true;
    }
};

FakeEndpoint::~FakeEndpoint()
{
    std::lock_guard lock(world.mutex);
    std::erase(world.open, this);
}

class FakeDriver final : public detail::Driver {
public:
    explicit FakeDriver(World& w) : world(w) {}
    AudioApi api() const override { return AudioApi::Null; }
    void onChanged(std::function<void()> f) override { world.changed = std::move(f); }
    std::vector<DeviceInfo> devices(DeviceFlow flow) override
    {
        std::lock_guard lock(world.mutex);
        std::vector<DeviceInfo> out;
        for (auto& d : world.list)
            if (d.flow == flow) out.push_back(d);
        return out;
    }
    bool supports(StreamInput::From) const override { return true; }
    std::unique_ptr<Endpoint> open(const EndpointSpec& spec, const EndpointCallbacks& cb, std::string* error) override
    {
        std::lock_guard lock(world.mutex);
        ++world.opens;
        for (auto& d : world.list) {
            if (d.id != spec.device || world.refuse) continue;
            EndpointFormat f;
            f.sampleRate = d.sampleRate;
            f.channels = d.channels;
            f.periodSeconds = spec.periodSeconds;
            f.deviceId = d.id;
            f.deviceName = d.name;
            auto e = std::make_unique<FakeEndpoint>(world, spec, f, cb);
            world.open.push_back(e.get());
            return e;
        }
        *error = "refused";
        return nullptr;
    }
    World& world;
};

// The callback: a constant or the input, and what it saw.
struct App {
    std::atomic<int> calls{0}, frames{0};
    std::atomic<bool> hadInput{false};
    std::atomic<float> lastIn{0.0f};
    std::atomic<int64_t> inTime{0}, outTime{0};
    float value = 0.5f;
    bool echo = false;
    int channels = 2;
    double phase = 0.0;
    double tone = 0.0;
    static void block(void* user, const AudioBlock& b)
    {
        App& a = *static_cast<App*>(user);
        ++a.calls;
        a.frames += b.frames;
        a.hadInput = b.in != nullptr;
        a.inTime = b.inTimeNs;
        a.outTime = b.outTimeNs;
        if (b.in) a.lastIn = b.in[b.frames - 1];
        for (int i = 0; b.out && i < b.frames; ++i) {
            float v = a.echo ? (b.in ? b.in[i] : 0.0f) : a.value;
            if (a.tone > 0.0) v = 0.5f * static_cast<float>(std::sin(a.phase += a.tone));
            for (int c = 0; c < a.channels; ++c) b.out[i * a.channels + c] = v;
        }
    }
};

template <class F>
bool until(F f, double seconds = 3.0)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!f()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

DeviceStreamConfig outputOnly()
{
    DeviceStreamConfig c;
    c.output.emplace();
    return c;
}

std::vector<int> drain(AudioSystem& sys)
{
    std::vector<int> kinds;
    sys.pollEvents([&](const DeviceEvent& e) { kinds.push_back(static_cast<int>(e.kind)); });
    return kinds;
}

} // namespace

TEST(names)
{
    AudioApi a = AudioApi::Auto;
    ASSERT_TRUE(parseAudioApi("WASAPI", &a) && a == AudioApi::Wasapi);
    ASSERT_TRUE(parseAudioApi("dummy", &a) && a == AudioApi::Null);
    ASSERT_FALSE(parseAudioApi("sdl", &a));
    ASSERT_TRUE(a == AudioApi::Null);
    PASS();
}

TEST(plays_on_the_default_device)
{
    World w;
    w.add("a", DeviceFlow::Output, false);
    w.add("b", DeviceFlow::Output, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    std::vector<float> out;
    ASSERT_TRUE(w.play("b", out, 480));
    ASSERT_TRUE(w.play("b", out, 480));
    ASSERT_NEAR(out[0], 0.5f, 1e-6f);         // faded in by now
    ASSERT_FALSE(w.play("a", out, 480));
    ASSERT_NEAR(s->outputLatencySeconds(), 0.005, 0.002);
    ASSERT_TRUE(s->outputInfo().deviceId == "b");
    ASSERT_EQ(s->stats().frames, 960ull);
    s.reset();
    ASSERT_FALSE(w.play("b", out, 480));      // closed with the stream
    PASS();
}

TEST(goes_on_without_a_device_and_takes_one_that_appears)
{
    World w;
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_FALSE(s->waitOpen(3.0));
    ASSERT_FALSE(s->outputInfo().open);
    ASSERT_TRUE(s->outputInfo().error == "no output device");
    ASSERT_TRUE(until([&] { return app.frames > 4800; }));   // a timer keeps it going
    w.add("late", DeviceFlow::Output, true);
    ASSERT_TRUE(until([&] { return s->outputInfo().open; }));
    const int before = app.calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ASSERT_EQ(app.calls.load(), before);      // the timer handed over
    std::vector<float> out;
    ASSERT_TRUE(w.play("late", out, 128));
    ASSERT_EQ(app.calls.load(), before + 1);
    PASS();
}

TEST(follows_the_default_and_survives_losing_it)
{
    World w;
    w.add("a", DeviceFlow::Output, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    drain(*sys);

    w.add("b", DeviceFlow::Output, true);
    ASSERT_TRUE(until([&] { return s->outputInfo().deviceId == "b"; }));
    auto events = drain(*sys);
    ASSERT_TRUE(events == (std::vector<int>{(int)DeviceEvent::Kind::Added, (int)DeviceEvent::Kind::DefaultChanged,
                                            (int)DeviceEvent::Kind::StreamOpened}));

    // Unplugged with nothing else: the timer. Then the first one again.
    w.remove("a");
    w.remove("b");
    ASSERT_TRUE(until([&] { return !s->outputInfo().open; }));
    const int before = app.frames;
    ASSERT_TRUE(until([&] { return app.frames > before + 4800; }));
    w.add("a", DeviceFlow::Output, true);
    ASSERT_TRUE(until([&] { return s->outputInfo().deviceId == "a"; }));
    PASS();
}

TEST(a_named_device_is_kept_to)
{
    World w;
    w.add("a", DeviceFlow::Output, true);
    w.add("mine", DeviceFlow::Output, false);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    DeviceStreamConfig c = outputOnly();
    c.output->device = "mine";
    auto s = sys->open(c, &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    w.add("c", DeviceFlow::Output, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ASSERT_TRUE(s->outputInfo().deviceId == "mine");
    w.remove("mine");
    ASSERT_TRUE(until([&] { return !s->outputInfo().open; }));
    w.add("mine", DeviceFlow::Output, false);
    ASSERT_TRUE(until([&] { return s->outputInfo().open; }));
    s->setOutput(StreamOutput{});              // now the default
    ASSERT_TRUE(until([&] { return s->outputInfo().deviceId == "c"; }));
    PASS();
}

TEST(a_device_that_refuses_is_tried_again)
{
    World w;
    w.refuse = true;
    w.add("a", DeviceFlow::Output, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_FALSE(s->waitOpen(3.0));
    ASSERT_TRUE(s->outputInfo().error == "refused");
    w.refuse = false;                          // and nobody says so
    ASSERT_TRUE(until([&] { return s->outputInfo().open; }));
    ASSERT_TRUE(w.opens <= 3);
    PASS();
}

TEST(rates_and_channels_are_the_streams_own)
{
    World w;
    w.add("surround", DeviceFlow::Output, true, 6, 44100);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    app.tone = 2.0 * std::numbers::pi * 1000.0 / 48000.0;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    std::vector<float> all, out;
    for (int i = 0; i < 100; ++i) {
        ASSERT_TRUE(w.play("surround", out, 441));
        for (int f = 0; f < 441; ++f) {
            all.push_back(out[f * 6]);
            ASSERT_EQ(out[f * 6 + 1], out[f * 6]);
            ASSERT_EQ(out[f * 6 + 3], 0.0f);
        }
    }
    ASSERT_NEAR(app.frames.load(), 48000, 64);
    int rising = 0;
    for (size_t i = 1; i < all.size(); ++i) rising += all[i - 1] < 0 && all[i] >= 0;
    ASSERT_NEAR(rising, 1000, 2);              // 1 kHz at the device's rate
    PASS();
}

TEST(both_ways_in_one_callback)
{
    World w;
    w.add("out", DeviceFlow::Output, true);
    w.add("mic", DeviceFlow::Input, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    app.echo = true;
    DeviceStreamConfig c = outputOnly();
    c.input.emplace();
    c.input->firstChannel = 1;
    auto s = sys->open(c, &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    std::vector<float> mic(128 * 2), out;
    for (size_t i = 0; i < mic.size(); i += 2) { mic[i] = -1.0f; mic[i + 1] = 0.25f; }
    for (int i = 0; i < 40; ++i) {
        ASSERT_TRUE(w.record("mic", mic));
        ASSERT_TRUE(w.play("out", out, 128));
    }
    ASSERT_TRUE(app.hadInput);
    ASSERT_NEAR(out[0], 0.25f, 1e-3f);         // the second channel only
    ASSERT_GT(app.outTime.load(), app.inTime.load());
    ASSERT_GT(app.inTime.load(), 0ll);
    ASSERT_GT(s->inputLatencySeconds(), 0.0);

    // Taken away, it is silent at once, and the output does not notice.
    ASSERT_TRUE(s->setInput(std::nullopt));
    ASSERT_TRUE(w.play("out", out, 128));
    ASSERT_FALSE(app.hadInput);
    ASSERT_TRUE(until([&] { std::lock_guard l(w.mutex); return w.on(DeviceFlow::Input, "mic") == nullptr; }));

    // Back again; then its device goes, and it hears silence, not nothing.
    ASSERT_TRUE(s->setInput(StreamInput{}));
    ASSERT_TRUE(s->waitOpen(3.0));
    ASSERT_TRUE(w.play("out", out, 128));
    ASSERT_TRUE(app.hadInput);
    PASS();
}

TEST(an_input_alone)
{
    World w;
    w.add("mic", DeviceFlow::Input, true, 2, 44100);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    DeviceStreamConfig c;
    c.input.emplace();
    auto s = sys->open(c, &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    std::vector<float> mic(441 * 2, 0.5f);
    for (int i = 0; i < 100; ++i) ASSERT_TRUE(w.record("mic", mic));
    ASSERT_NEAR(app.frames.load(), 48000, 64);
    ASSERT_NEAR(app.lastIn.load(), 0.5f, 1e-3f);
    ASSERT_TRUE(app.outTime == 0);
    PASS();
}

TEST(the_host_can_refuse_and_take_back_an_input)
{
    World w;
    w.add("out", DeviceFlow::Output, true);
    w.add("mic", DeviceFlow::Input, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;

    std::string answer = "not this app";
    CaptureRevoke revoke;
    int held = 0;
    setCaptureGate([&](const std::string&) { return answer; });
    setCaptureHolder([&](const std::string&, CaptureRevoke r) { revoke = std::move(r); ++held; return uint64_t{7}; },
                     [&](uint64_t) { --held; });
    std::string revoked, error;
    DeviceStreamConfig c = outputOnly();
    c.onInputRevoked = [&](const std::string& why) { revoked = why; };
    auto s = sys->open(c, &App::block, &app);
    ASSERT_FALSE(s->setInput(StreamInput{}, &error));
    ASSERT_TRUE(error == "not this app");
    answer.clear();
    ASSERT_TRUE(s->setInput(StreamInput{}, &error));
    ASSERT_TRUE(s->waitOpen(3.0));
    ASSERT_EQ(held, 1);
    std::vector<float> out;
    ASSERT_TRUE(w.play("out", out, 128));
    ASSERT_TRUE(app.hadInput);
    revoke("taken back");
    ASSERT_TRUE(revoked == "taken back");
    ASSERT_TRUE(w.play("out", out, 128));
    ASSERT_FALSE(app.hadInput);
    ASSERT_TRUE(s->setInput(StreamInput{}));
    s.reset();
    ASSERT_EQ(held, 1);                        // (the revoked one was the host's to forget)
    setCaptureGate(nullptr);
    setCaptureHolder(nullptr, nullptr);
    PASS();
}

TEST(a_system_that_ends_leaves_its_streams_silent)
{
    World w;
    w.add("out", DeviceFlow::Output, true);
    auto sys = detail::makeAudioSystem(std::make_unique<FakeDriver>(w));
    App app;
    auto s = sys->open(outputOnly(), &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    sys.reset();
    std::vector<float> out;
    ASSERT_FALSE(w.play("out", out, 128));
    s->setInput(std::nullopt);
    ASSERT_FALSE(s->waitOpen(0.01));
    s.reset();
    PASS();
}

TEST(the_null_system_keeps_time)
{
    std::string error;
    auto sys = AudioSystem::create(AudioApi::Null, &error);
    ASSERT_TRUE(sys != nullptr);
    App app;
    DeviceStreamConfig c = outputOnly();
    c.input.emplace();
    auto s = sys->open(c, &App::block, &app);
    ASSERT_TRUE(s->waitOpen(3.0));
    const auto t0 = std::chrono::steady_clock::now();
    const int f0 = app.frames;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const double real = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_NEAR((app.frames - f0) / 48000.0, real, 0.1);
    ASSERT_TRUE(app.hadInput);
    PASS();
}

int main() { return runAllTests(); }
