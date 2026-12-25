#include "broaudio/bus_output.h"

#include "broaudio/core/ring_buffer.h"
#include "broaudio/dsp/stream_resampler.h"
#include "broaudio/engine.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

namespace broaudio {

struct BusOutput::Player {
    static constexpr int kRingFrames = 8192;
    static constexpr int kPiece = 512;
    static constexpr int kMostHeld = 4096;

    std::shared_ptr<RingBuffer<float>> ring = std::make_shared<RingBuffer<float>>(static_cast<size_t>(kRingFrames) * 2);

    // The device's thread.
    std::unique_ptr<StreamResampler> resampler;
    float piece[kPiece * 2] = {};
    double target = 0.0;            // frames held after a block, on average
    double held = 0.0;              // as it is, smoothed
    bool playing = false;

    std::atomic<float> heldSeconds{0.0f};

    void block(float* out, int frames, int rate)
    {
        while (resampler->buffered() < kMostHeld) {
            const size_t n = ring->pop(piece, static_cast<size_t>(kPiece) * 2) / 2;
            if (n == 0) break;
            resampler->put(piece, static_cast<int>(n));
        }
        // (The engine was away for a while, and hands over all of it at once.)
        if (const double most = target * 3.0 + frames; resampler->buffered() > most) {
            resampler->skip(resampler->buffered() - (target + frames));
            held = target;
        }
        if (!playing && resampler->buffered() >= target + frames) {
            playing = true;
            held = target;
        }
        int made = 0;
        if (playing) {
            made = resampler->get(out, frames);
            if (made < frames) playing = false;      // ran dry: fill up first
            held += 0.01 * (resampler->buffered() - held);
            resampler->setTrim(1.0 + std::clamp((held - target) / target * 0.01, -0.003, 0.003));
        }
        std::fill(out + static_cast<ptrdiff_t>(made) * 2, out + static_cast<ptrdiff_t>(frames) * 2, 0.0f);
        heldSeconds.store(static_cast<float>(resampler->buffered() / rate), std::memory_order_relaxed);
    }
};

BusOutput::BusOutput(Engine& engine, std::string device)
    : engine_(engine), device_(std::move(device)), player_(std::make_unique<Player>())
{
}

BusOutput::~BusOutput()
{
    stream_.reset();
    if (bus_ > 0) engine_.deleteBus(bus_);
}

std::unique_ptr<BusOutput> BusOutput::open(Engine& engine, AudioSystem& system, const std::string& device,
                                           std::string* error)
{
    std::unique_ptr<BusOutput> o(new BusOutput(engine, device));
    const int rate = engine.sampleRate();
    o->player_->resampler = StreamResampler::create(2, rate, rate);
    o->player_->target = 0.025 * rate;
    DeviceStreamConfig sc;
    sc.output.emplace();
    sc.output->device = device;
    sc.sampleRate = rate;
    sc.outputChannels = 2;
    sc.streamName = "Output";
    o->stream_ = system.open(sc, &BusOutput::play, o.get(), error);
    if (!o->stream_) return nullptr;
    o->bus_ = engine.createBus(o->player_->ring);
    if (o->bus_ <= 0) {
        if (error) *error = "the engine has no bus left";
        return nullptr;
    }
    return o;
}

void BusOutput::play(void* user, const AudioBlock& block)
{
    auto* o = static_cast<BusOutput*>(user);
    if (block.out) o->player_->block(block.out, block.frames, o->engine_.sampleRate());
}

double BusOutput::latencySeconds() const
{
    return stream_->outputLatencySeconds() + player_->heldSeconds.load(std::memory_order_relaxed);
}

StreamSideInfo BusOutput::info() const { return stream_->outputInfo(); }

} // namespace broaudio
