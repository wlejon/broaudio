// VoicePlayout over made networks: a packet is a number, which a decoder made
// for this turns into its 20 ms of a known sound.

#include "broaudio/voice_playout.h"
#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <vector>

using namespace broaudio;

namespace {
std::atomic<uint64_t> g_allocations{0};
}

void* operator new(std::size_t n)
{
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr int kFrame = 960;
constexpr double kHz = 210.0;

struct Random {
    uint32_t seed;
    double next()       // 0 to 1
    {
        seed = seed * 1664525u + 1013904223u;
        return seed / 4294967296.0;
    }
};

// A voice's period, its loudness swelling a little.
float sound(int64_t frame)
{
    const double t = static_cast<double>(frame) / 48000.0, w = 6.283185307179586 * kHz * t;
    return static_cast<float>((0.2 + 0.03 * std::sin(6.2832 * 3.0 * t)) * (std::sin(w) + 0.5 * std::sin(2.0 * w + 1.0) + 0.3 * std::sin(3.0 * w + 2.0)));
}

class Numbers final : public PacketDecoder {
public:
    bool recovers = false;
    int recovered = 0;
    int decode(const uint8_t* packet, size_t size, float* out) override
    {
        uint32_t n = 0;
        if (size != sizeof n) return 0;
        std::memcpy(&n, packet, sizeof n);
        return write(n, out);
    }
    int recover(const uint8_t* next, size_t size, int frames, float* out) override
    {
        uint32_t n = 0;
        if (!recovers || size != sizeof n || frames != kFrame) return 0;
        std::memcpy(&n, next, sizeof n);
        ++recovered;
        return write(n - 1, out);
    }

private:
    static int write(uint32_t n, float* out)
    {
        for (int i = 0; i < kFrame; ++i) out[2 * i] = out[2 * i + 1] = sound(int64_t{n} * kFrame + i);
        return kFrame;
    }
};

constexpr int64_t kStepUs = int64_t{1'000'000} * VoicePlayout::kStep / VoicePlayout::kSampleRate;

struct Call {
    Numbers decoder;
    VoicePlayout playout{decoder};
    std::vector<float> heard;           // the left channel
    std::vector<bool> plays;            // for each step
    std::vector<double> delay;          // for each 10 ms
    uint64_t allocations = 0;

    // `way`: when a packet sent at `ms` arrives, in ms after that; less than 0 for never.
    void run(int packets, const std::function<double(int n, double ms)>& way, const std::function<uint32_t(int)>& timestamp = {})
    {
        struct Arrival { int64_t us; uint32_t n; };
        std::vector<Arrival> arrivals;
        for (int n = 0; n < packets; ++n) {
            const double ms = timestamp ? timestamp(n) / 48.0 : 20.0 * n, late = way(n, ms);
            if (late >= 0.0) arrivals.push_back({static_cast<int64_t>(1000.0 * (ms + late)), static_cast<uint32_t>(n)});
        }
        std::stable_sort(arrivals.begin(), arrivals.end(), [](const Arrival& a, const Arrival& b) { return a.us < b.us; });
        const int64_t end = (arrivals.empty() ? 0 : arrivals.back().us) + 1'000'000;
        heard.reserve(heard.size() + static_cast<size_t>(end / kStepUs + 2) * VoicePlayout::kStep);
        plays.reserve(plays.size() + static_cast<size_t>(end / kStepUs + 2));
        delay.reserve(delay.size() + static_cast<size_t>(end / 10'000 + 2));
        const uint64_t before = g_allocations.load();
        size_t next = 0;
        for (int64_t now = 3'000; now < end; now += kStepUs) {
            for (; next < arrivals.size() && arrivals[next].us <= now; ++next) {
                const uint32_t n = arrivals[next].n;
                playout.insert(static_cast<uint16_t>(65'000 + n), 4'294'000'000u + (timestamp ? timestamp(static_cast<int>(n)) : n * kFrame),
                               reinterpret_cast<const uint8_t*>(&n), sizeof n, arrivals[next].us);
            }
            float out[2 * VoicePlayout::kStep];
            plays.push_back(playout.pull(out, now));
            if (plays.size() % 2 == 1) delay.push_back(playout.stats().delaySeconds);
            for (int i = 0; i < VoicePlayout::kStep; ++i) heard.push_back(out[2 * i]);
        }
        allocations = g_allocations.load() - before;
    }

    double largestStep(double from, double to) const
    {
        float most = 0.0f;
        for (auto i = static_cast<size_t>(from * 48000) + 1; i < std::min(heard.size(), static_cast<size_t>(to * 48000)); ++i)
            most = std::max(most, std::fabs(heard[i] - heard[i - 1]));
        return most;
    }
    double rms(double from, double to) const
    {
        double sum = 0.0;
        size_t n = 0;
        for (auto i = static_cast<size_t>(from * 48000); i < std::min(heard.size(), static_cast<size_t>(to * 48000)); ++i, ++n) sum += heard[i] * heard[i];
        return std::sqrt(sum / static_cast<double>(std::max<size_t>(n, 1)));
    }
    // The least loud 10 ms there are.
    double quietest(double from, double to) const
    {
        double least = 1e9;
        for (double t = from; t < to; t += 0.01) least = std::min(least, rms(t, t + 0.01));
        return least;
    }
    // Periods a second, by the sound's likeness to itself.
    double pitch(double from) const
    {
        const auto a = static_cast<size_t>(from * 48000);
        double best = -1e9;
        int at = 0;
        for (int lag = 150; lag < 350; ++lag) {
            double sum = 0.0;
            for (size_t i = 0; i < 2400; ++i) sum += heard[a + i] * heard[a + i + static_cast<size_t>(lag)];
            if (sum > best) {
                best = sum;
                at = lag;
            }
        }
        return 48000.0 / at;
    }
    void print(const char* what) const
    {
        const VoicePlayoutStats& s = playout.stats();
        std::printf("  %s: wait %.0f of %.0f ms; %llu played, %llu lost, %llu late; concealed %.1f%%, stretched %.0f ms, shortened %.0f ms; step %.3f\n",
                    what, 1e3 * s.delaySeconds, 1e3 * s.targetSeconds, static_cast<unsigned long long>(s.played),
                    static_cast<unsigned long long>(s.lost), static_cast<unsigned long long>(s.late),
                    100.0 * static_cast<double>(s.concealed) / static_cast<double>(std::max<uint64_t>(s.made, 1)),
                    static_cast<double>(s.stretched) / 48.0, static_cast<double>(s.shortened) / 48.0, largestStep(0.2, 1e9));
    }
};

// The largest step the sound itself has.
double ownStep()
{
    float most = 0.0f;
    for (int i = 1; i < 48000; ++i) most = std::max(most, std::fabs(sound(i) - sound(i - 1)));
    return most;
}

} // namespace

TEST(an_even_network_changes_nothing)
{
    Call c;
    c.run(200, [](int, double) { return 30.0; });
    c.print("even");
    const VoicePlayoutStats& s = c.playout.stats();
    ASSERT_EQ(s.played, uint64_t{200});
    ASSERT_EQ(s.lost + s.late + s.stretched + s.shortened, uint64_t{0});
    // Sample for sample, some 10 ms later than it arrived.
    const auto first = static_cast<size_t>(std::find(c.plays.begin(), c.plays.end(), true) - c.plays.begin()) * VoicePlayout::kStep;
    ASSERT_LT(first / 48.0, 48.0);
    for (int i = 480; i < 190 * kFrame; ++i) ASSERT_NEAR(c.heard[first + static_cast<size_t>(i)], sound(i), 1e-6);
    for (size_t i = 10; i < 390; ++i) ASSERT_LT(c.delay[i], 0.017);
    ASSERT_TRUE(c.playout.idle());
    PASS();
}

TEST(a_late_beginning_is_made_up_for)
{
    // The first packets were held up on the way, the later the less: sound
    // begins 300 ms behind what the network turns out to need.
    Call c;
    c.run(500, [](int n, double ms) { return n < 15 ? 320.0 - ms : 20.0; });
    c.print("300 ms behind at first");
    double most = 0.0;
    for (size_t i = 0; i < 100; ++i) most = std::max(most, c.delay[i]);
    std::printf("  at most %.0f ms; after 1, 2, 3 s: %.0f, %.0f, %.0f ms\n", 1e3 * most, 1e3 * c.delay[132], 1e3 * c.delay[232], 1e3 * c.delay[332]);
    ASSERT_GT(most, 0.2);
    ASSERT_LT(c.delay[332], 0.045);
    ASSERT_LT(c.largestStep(0.5, 9.9), 1.6 * ownStep());
    PASS();
}

TEST(jitter_is_waited_for)
{
    Call c;
    Random r{4};
    c.run(1500, [&](int, double) { return 20.0 + 60.0 * r.next(); });
    c.print("60 ms of jitter");
    const VoicePlayoutStats& s = c.playout.stats();
    ASSERT_GT(s.targetSeconds, 0.055);
    ASSERT_LT(s.targetSeconds, 0.085);
    ASSERT_LT(static_cast<double>(s.concealed), 0.02 * static_cast<double>(s.made));
    ASSERT_LT(c.largestStep(0.5, 29.5), 1.6 * ownStep());
    ASSERT_GT(c.quietest(1.0, 29.5), 0.08);
    for (double t = 1.0; t < 29.0; t += 0.5) ASSERT_NEAR(c.pitch(t), kHz, 6.0);
    ASSERT_EQ(c.allocations, uint64_t{0});
    PASS();
}

TEST(the_wait_gets_short_again)
{
    Call c;
    Random r{4};
    c.run(3000, [&](int n, double) { return 20.0 + (n < 500 ? 120.0 * r.next() : 0.0); });
    c.print("jitter for 10 s, then none");
    double most = 0.0;
    for (size_t i = 0; i < 1000; ++i) most = std::max(most, c.delay[i]);
    ASSERT_GT(most, 0.1);
    ASSERT_LT(c.delay[5800], 0.045);
    ASSERT_GT(c.playout.stats().shortened, uint64_t{48 * 50});
    ASSERT_LT(c.largestStep(12.0, 59.5), 1.6 * ownStep());
    ASSERT_GT(c.quietest(12.0, 59.5), 0.08);
    PASS();
}

TEST(lost_packets_are_not_heard)
{
    for (bool recovers : {false, true}) {
        Call c;
        c.decoder.recovers = recovers;
        Random r{8};
        c.run(1000, [&](int n, double) { return n > 5 && n < 990 && r.next() < 0.1 ? -1.0 : 20.0; });
        c.print(recovers ? "10% lost, the next packet knows" : "10% lost");
        const VoicePlayoutStats& s = c.playout.stats();
        ASSERT_GT(s.lost, uint64_t{60});
        ASSERT_EQ(s.lost + s.played, uint64_t{1000});
        ASSERT_LT(c.largestStep(0.5, 19.5), 1.7 * ownStep());
        ASSERT_GT(c.quietest(0.5, 19.5), 0.06);
        if (recovers) {
            ASSERT_GT(c.decoder.recovered, 50);
            // Two lost in a row (1%), the fade after the last packet (0.6%), and
            // 10 ms wherever the packet that knows is itself not there yet: with
            // a wait of 20 ms it comes as late as that. Without it, 10% and more.
            ASSERT_LT(static_cast<double>(s.concealed), 0.05 * static_cast<double>(s.made));
        }
    }
    PASS();
}

TEST(a_silence_is_a_silence)
{
    Call c;
    // The sender stops for a second in the middle; its numbers do not.
    const auto timestamp = [](int n) { return static_cast<uint32_t>(n * kFrame + (n >= 100 ? 48000 : 0)); };
    c.run(200, [](int, double) { return 20.0; }, timestamp);
    c.print("a silence");
    ASSERT_EQ(c.playout.stats().lost, uint64_t{0});
    ASSERT_LT(c.rms(2.3, 2.9), 1e-6);
    ASSERT_GT(c.rms(3.2, 4.5), 0.12);
    ASSERT_LT(c.largestStep(0.2, 5.0), 1.7 * ownStep());
    ASSERT_NEAR(c.playout.stats().targetSeconds, 0.02, 0.011);
    PASS();
}

TEST(a_long_break_and_on_again)
{
    Call c;
    // Two seconds that never come, and a burst of half a second's packets at once.
    c.run(500, [](int n, double ms) { return n >= 100 && n < 200 ? -1.0 : n >= 300 && n < 325 ? 20.0 * 325 - ms + 20.0 : 20.0; });
    c.print("a break and a burst");
    ASSERT_LT(c.rms(2.5, 3.9), 1e-6);
    ASSERT_GT(c.rms(4.3, 5.9), 0.12);
    ASSERT_GT(c.rms(7.5, 9.5), 0.12);
    ASSERT_LT(c.largestStep(0.2, 10.0), 1.7 * ownStep());
    ASSERT_TRUE(c.playout.idle());
    PASS();
}

TEST(a_network_that_gets_much_slower_is_followed)
{
    Call c;
    c.run(500, [](int n, double) { return n < 200 ? 20.0 : 1220.0; });
    c.print("1.2 s more from 4 s on");
    ASSERT_GT(c.quietest(5.7, 11.0), 0.06);
    ASSERT_LT(c.delay[1000], 0.045);
    PASS();
}

int main() { return runAllTests(); }
