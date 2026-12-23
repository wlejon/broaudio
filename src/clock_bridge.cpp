#include "broaudio/clock_bridge.h"

#include "broaudio/core/ring_buffer.h"
#include "broaudio/dsp/stream_resampler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace broaudio {

namespace {

constexpr int    kFade = 64;             // frames of fade-in and of crossfade over a skip
constexpr int    kFeed = 256;            // input frames moved from the ring at a time
constexpr double kMaxTrim = 0.003;       // 5 cents: slower corrections than this are not heard as pitch
constexpr double kMaxDrift = 0.001;      // crystals are within a few hundred ppm of each other
constexpr double kSkipExcess = 0.004;    // margin above the cushion worth skipping rather than trimming
constexpr double kCushionGrowth = 1.5;   // per underrun
constexpr double kCushionDecay = 60.0;   // seconds for an enlarged cushion to fall to 1/e

struct Mark {
    uint64_t frame = 0;   // input frame number
    int64_t  timeNs = 0;
};

} // namespace

struct ClockBridge::Impl {
    explicit Impl(const ClockBridgeConfig& c)
        : cfg(c)
        , ch(std::max(1, c.channels))
        , rate(std::max(1, c.inputRate))
        // A second of room beyond the bound: a push fails only when nothing pulls.
        , ring(static_cast<size_t>((c.maxDelaySeconds + 1.0) * rate) * ch + 1)
        , marks(1024)
        , feed(static_cast<size_t>(kFeed) * ch)
        , blend(static_cast<size_t>(kFade) * ch)
        , last(static_cast<size_t>(ch), 0.0f)
        , step(static_cast<double>(rate) / std::max(1, c.outputRate))
        , cushion(c.cushionSeconds * rate)
        , holdDecay(std::exp(-1.0 / (0.001 * std::max(1, c.outputRate))))
    {
        resampler = StreamResampler::create(ch, rate, std::max(1, c.outputRate),
                                            static_cast<int>((c.maxDelaySeconds + 1.0) * rate) + 1024);
        half = resampler->latencyFrames();
        restartWindow();
    }

    ClockBridgeConfig cfg;
    int ch;
    int rate;
    RingBuffer<float> ring;
    RingBuffer<Mark>  marks;

    // Producer.
    uint64_t pushed = 0;
    std::atomic<int> largestPush{0};
    std::atomic<int64_t> pushedAt{0};   // when the last push arrived

    // Consumer.
    std::unique_ptr<StreamResampler> resampler;
    std::vector<float> feed, blend, last;
    double   step;
    double   half = 0.0;
    double   cushion;              // input frames
    double   holdDecay;
    uint64_t popped = 0;
    bool     playing = false;
    int      fadeIn = 0;           // frames of fade-in left
    double   minNow = 0.0, minPrev = 0.0;
    double   windowInput = 0.0;    // input-rate frames pulled in the current half window
    int      halvesSeen = 0;
    double   integral = 0.0;
    Mark     mark, nextMark;
    bool     haveMark = false, haveNext = false;

    std::atomic<bool>     sPlaying{false};
    std::atomic<uint64_t> sUnderruns{0}, sSkipped{0}, sOverflow{0};
    std::atomic<double>   sQueued{0.0}, sMargin{0.0}, sCushion{0.0}, sDrift{0.0}, sLatency{0.0};

    int64_t now() const
    {
        if (cfg.nowNs) return cfg.nowNs();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void restartWindow()
    {
        minNow = minPrev = std::numeric_limits<double>::infinity();
        windowInput = 0.0;
        halvesSeen = 0;
    }

    // Input frames that can still be played: queued, less the filter's reach.
    double fill() const
    {
        return static_cast<double>(ring.availableRead() / static_cast<size_t>(ch)) + resampler->buffered() - half;
    }

    // Moves input into the resampler until it can give n frames, or the ring is empty.
    void feedFor(int n)
    {
        while (true) {
            const int have = resampler->available();
            if (have >= n) return;
            const int want = std::clamp(static_cast<int>((n - have) * step) + 1, 1, kFeed);
            const int got = static_cast<int>(ring.pop(feed.data(), static_cast<size_t>(want) * ch)) / ch;
            if (got == 0) return;
            resampler->put(feed.data(), got);
            popped += static_cast<uint64_t>(got);
        }
    }

    void feedAll()
    {
        while (const int got = static_cast<int>(ring.pop(feed.data(), feed.size())) / ch) {
            resampler->put(feed.data(), got);
            popped += static_cast<uint64_t>(got);
        }
    }

    // What to have queued before starting: the wait for the next push, and the cushion.
    double startLevel(int n) const
    {
        return std::max(n * step, static_cast<double>(largestPush.load(std::memory_order_relaxed))) + cushion;
    }

    // The last frame heard dies away over a few milliseconds rather than stopping dead.
    void hold(float* out, int n)
    {
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < ch; ++c) {
                last[c] *= static_cast<float>(holdDecay);
                out[i * ch + c] = last[c];
            }
        for (float& v : last)
            if (std::fabs(v) < 1e-9f) v = 0.0f;
    }

    // Once per half window: steer the margin to the cushion. Returns input
    // frames to skip.
    double steer()
    {
        const double margin = std::min(minNow, minPrev);
        minPrev = minNow;
        minNow = std::numeric_limits<double>::infinity();
        const double dt = windowInput / rate;
        windowInput = 0.0;
        if (++halvesSeen < 2) return 0.0;

        cushion = std::max(cfg.cushionSeconds * rate, cushion * std::exp(-dt / kCushionDecay));
        sMargin.store(margin / rate, std::memory_order_relaxed);
        sCushion.store(cushion / rate, std::memory_order_relaxed);

        const double excess = margin - cushion;
        if (excess > kSkipExcess * rate) {
            restartWindow();
            return excess;
        }
        // PI on the margin, critically damped; slow against the window it is
        // measured over.
        const double tau = 4.0 * cfg.windowSeconds;
        const double p = excess / (rate * tau);
        const double unclamped = integral + p;
        if (std::fabs(unclamped) < kMaxTrim)
            integral = std::clamp(integral + p * dt / (4.0 * tau), -kMaxDrift, kMaxDrift);
        resampler->setTrim(1.0 + std::clamp(integral + p, -kMaxTrim, kMaxTrim));
        sDrift.store(integral * 1e6, std::memory_order_relaxed);
        return 0.0;
    }

    void updateLatency(int64_t outNs, double inputPos)
    {
        while (true) {
            if (!haveNext) haveNext = marks.pop(nextMark);
            if (!haveNext || static_cast<double>(nextMark.frame) > inputPos) break;
            mark = nextMark;
            haveMark = true;
            haveNext = false;
        }
        if (!haveMark || mark.timeNs == 0 || outNs == 0) return;
        const double captured = (inputPos - static_cast<double>(mark.frame)) / rate;
        sLatency.store(static_cast<double>(outNs - mark.timeNs) * 1e-9 - captured, std::memory_order_relaxed);
    }

    int pull(float* out, int n, int64_t timeNs)
    {
        double queued = fill();
        if (!playing) {
            if (queued < startLevel(n)) {
                hold(out, n);
                sQueued.store(std::max(0.0, queued) / rate, std::memory_order_relaxed);
                return 0;
            }
            playing = true;
            fadeIn = kFade;
            restartWindow();
            sPlaying.store(true, std::memory_order_relaxed);
        }

        // Between two clocks blocks slide past each other, and what is left
        // after a pull depends on how soon the next push is due. Count it as
        // if that were a whole block away, as it will be at some point: the
        // delay then stays put while they slide. (A late push is not credited:
        // that is what the margin is for.)
        double ahead = 0.0;
        if (!cfg.sharedClock) {
            const double block = largestPush.load(std::memory_order_relaxed);
            const double since = static_cast<double>(now() - pushedAt.load(std::memory_order_acquire)) * 1e-9 * rate;
            ahead = block - std::clamp(since, 0.0, block);
        }

        double skip = 0.0;
        if (queued > cfg.maxDelaySeconds * rate + n * step) {
            skip = queued - std::min(queued, startLevel(n));
            restartWindow();
        } else {
            windowInput += n * step;
            if (windowInput >= 0.5 * cfg.windowSeconds * rate) skip = steer();
        }

        const int fade = std::min(kFade, n);
        const double fadeInput = fade * resampler->step();
        int blended = 0;
        if (skip > fadeInput) {
            feedAll();
            blended = resampler->get(blend.data(), fade);
            resampler->skip(skip - fadeInput);
            sSkipped.fetch_add(static_cast<uint64_t>(skip), std::memory_order_relaxed);
        }

        feedFor(n);
        updateLatency(timeNs, static_cast<double>(popped) - resampler->buffered());
        const int got = resampler->get(out, n);

        for (int i = 0; i < std::min(blended, got); ++i) {
            const float t = static_cast<float>(i + 1) / static_cast<float>(blended + 1);
            for (int c = 0; c < ch; ++c)
                out[i * ch + c] = blend[i * ch + c] + (out[i * ch + c] - blend[i * ch + c]) * t;
        }
        for (int i = 0; i < got && fadeIn > 0; ++i, --fadeIn) {
            const float g = 1.0f - static_cast<float>(fadeIn) / static_cast<float>(kFade + 1);
            for (int c = 0; c < ch; ++c) out[i * ch + c] *= g;
        }
        if (got > 0)
            for (int c = 0; c < ch; ++c) last[c] = out[(got - 1) * ch + c];

        if (got < n) {
            hold(out + static_cast<size_t>(got) * ch, n - got);
            playing = false;
            sPlaying.store(false, std::memory_order_relaxed);
            sUnderruns.fetch_add(1, std::memory_order_relaxed);
            cushion = std::min(cushion * kCushionGrowth, 0.5 * cfg.maxDelaySeconds * rate);
            sCushion.store(cushion / rate, std::memory_order_relaxed);
        }
        queued = std::max(0.0, fill());
        minNow = std::min(minNow, queued - ahead);
        sQueued.store(queued / rate, std::memory_order_relaxed);
        return got;
    }
};

ClockBridge::ClockBridge(const ClockBridgeConfig& config) : impl_(std::make_unique<Impl>(config)) {}
ClockBridge::~ClockBridge() = default;

void ClockBridge::push(const float* frames, int numFrames, int64_t timeNs)
{
    if (!frames || numFrames <= 0) return;
    Impl& b = *impl_;
    if (numFrames > b.largestPush.load(std::memory_order_relaxed))
        b.largestPush.store(numFrames, std::memory_order_relaxed);
    const int room = static_cast<int>(b.ring.availableWrite() / static_cast<size_t>(b.ch));
    const int n = std::min(numFrames, room);
    if (n < numFrames) b.sOverflow.fetch_add(static_cast<uint64_t>(numFrames - n), std::memory_order_relaxed);
    if (n == 0) return;
    b.pushedAt.store(b.now(), std::memory_order_release);
    if (timeNs != 0) b.marks.push(Mark{b.pushed, timeNs});
    b.ring.push(frames, static_cast<size_t>(n) * b.ch);
    b.pushed += static_cast<uint64_t>(n);
}

int ClockBridge::pull(float* out, int numFrames, int64_t timeNs)
{
    if (!out || numFrames <= 0) return 0;
    return impl_->pull(out, numFrames, timeNs);
}

ClockBridgeStats ClockBridge::stats() const
{
    const Impl& b = *impl_;
    ClockBridgeStats s;
    s.playing = b.sPlaying.load(std::memory_order_relaxed);
    s.underruns = b.sUnderruns.load(std::memory_order_relaxed);
    s.skippedFrames = b.sSkipped.load(std::memory_order_relaxed);
    s.overflowFrames = b.sOverflow.load(std::memory_order_relaxed);
    s.queuedSeconds = b.sQueued.load(std::memory_order_relaxed);
    s.marginSeconds = b.sMargin.load(std::memory_order_relaxed);
    s.cushionSeconds = b.sCushion.load(std::memory_order_relaxed);
    s.driftPpm = b.sDrift.load(std::memory_order_relaxed);
    s.latencySeconds = b.sLatency.load(std::memory_order_relaxed);
    return s;
}

const ClockBridgeConfig& ClockBridge::config() const { return impl_->cfg; }

} // namespace broaudio
