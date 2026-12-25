#include "broaudio/voice_processor.h"

#include "echo_canceller.h"
#include "voice_filter.h"
#include "voice_gain.h"
#include "voice_hum.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace broaudio {

using namespace voice;

static_assert(VoiceProcessor::kBlockFrames == kBlock);

struct VoiceProcessor::Impl {
    // With echo taken out, the microphone waits this long, so that a far sound
    // whose time is known only to some milliseconds is still there before its
    // echo.
    static constexpr int kWait = 3;             // blocks: 16 ms

    std::atomic<uint32_t> wanted{0};
    EchoCanceller canceller;
    HumRemover hum;
    bool humOn = false;
    VoiceFilter filter;
    VoiceGain gain;
    float waiting[kWait + 1][kBlock] = {};
    int at = 0;
    bool waited = false;
    float mic[kBlock] = {}, clean[kBlock] = {}, silence[kBlock] = {};
    // A one-pole high-pass at 60 Hz, for rumble and offset the 94 Hz bins
    // cannot tell from the voice's lowest.
    float hpIn = 0.0f, hpOut = 0.0f;

    std::atomic<float> delay{0.0f}, loss{0.0f}, gainDb{0.0f};
    std::atomic<bool> farActive{false}, speech{false}, howling{false};
    std::atomic<int> humHz{0};

    static uint32_t pack(const VoiceSettings& s) { return (s.echo ? 1u : 0u) | (s.noise ? 2u : 0u) | (s.gain ? 4u : 0u); }
};

VoiceProcessor::VoiceProcessor(const VoiceSettings& settings) : impl_(std::make_unique<Impl>())
{
    impl_->wanted.store(Impl::pack(settings), std::memory_order_relaxed);
    impl_->waited = settings.echo;
}

VoiceProcessor::~VoiceProcessor() = default;

void VoiceProcessor::setSettings(const VoiceSettings& settings)
{
    impl_->wanted.store(Impl::pack(settings), std::memory_order_relaxed);
}

VoiceSettings VoiceProcessor::settings() const
{
    const uint32_t w = impl_->wanted.load(std::memory_order_relaxed);
    return {(w & 1u) != 0, (w & 2u) != 0, (w & 4u) != 0};
}

void VoiceProcessor::process(const float* micIn, const float* far, float* out)
{
    Impl& d = *impl_;
    const VoiceSettings want = settings();

    d.at = (d.at + 1) % (Impl::kWait + 1);
    float* const now = d.waiting[d.at];
    constexpr float pole = 0.99218f;
    for (int i = 0; i < kBlock; ++i) {
        const float x = std::isfinite(micIn[i]) ? micIn[i] : 0.0f;
        d.hpOut = pole * (d.hpOut + x - d.hpIn);
        d.hpIn = x;
        now[i] = d.hpOut;
    }
    // (Before the canceller, whose filter learns the notches as part of the room.)
    if (want.noise) d.hum.process(now);
    else if (d.humOn) d.hum.reset();
    d.humOn = want.noise;
    const float* const late = d.waiting[(d.at + 1) % (Impl::kWait + 1)];
    if (want.echo == d.waited) {
        std::copy_n(want.echo ? late : now, kBlock, d.mic);
    } else {
        // From the one delay to the other over a block.
        for (int i = 0; i < kBlock; ++i) {
            const float t = static_cast<float>(i + 1) / kBlock;
            d.mic[i] = want.echo ? now[i] + t * (late[i] - now[i]) : late[i] + t * (now[i] - late[i]);
        }
        d.waited = want.echo;
    }

    VoiceFilter::Echo left;
    if (want.echo) {
        d.canceller.process(d.mic, far ? far : d.silence, d.clean);
        if (d.canceller.farActive()) left.echoable = d.canceller.echoablePower();
        left.changed = d.canceller.pathChanged();
    } else {
        std::copy_n(d.mic, kBlock, d.clean);
    }
    d.filter.process(d.clean, d.mic, left, want.echo, want.noise, out);
    d.gain.process(out, want.gain, d.filter.speech(), d.filter.noiseOut());

    d.delay.store(static_cast<float>(d.canceller.delaySeconds()), std::memory_order_relaxed);
    d.loss.store(d.canceller.erleDb(), std::memory_order_relaxed);
    d.gainDb.store(d.gain.gainDb(), std::memory_order_relaxed);
    d.farActive.store(left.echoable != nullptr, std::memory_order_relaxed);
    d.speech.store(d.filter.speech(), std::memory_order_relaxed);
    d.howling.store(want.noise && d.filter.howling(), std::memory_order_relaxed);
    d.humHz.store(d.hum.hz(), std::memory_order_relaxed);
}

void VoiceProcessor::reset()
{
    Impl& d = *impl_;
    d.canceller.reset();
    d.hum.reset();
    d.filter.reset();
    d.gain.reset();
    for (auto& block : d.waiting) std::fill_n(block, kBlock, 0.0f);
    d.hpIn = d.hpOut = 0.0f;
}

VoiceStats VoiceProcessor::stats() const
{
    const Impl& d = *impl_;
    VoiceStats s;
    // The delay the canceller sees has the wait in it.
    const float seen = d.delay.load(std::memory_order_relaxed);
    s.echoFound = seen > 0.0f;
    if (s.echoFound) s.echoDelaySeconds = seen - static_cast<double>(Impl::kWait * kBlock) / kSampleRate;
    s.echoLossDb = d.loss.load(std::memory_order_relaxed);
    s.gainDb = d.gainDb.load(std::memory_order_relaxed);
    s.farActive = d.farActive.load(std::memory_order_relaxed);
    s.speech = d.speech.load(std::memory_order_relaxed);
    s.howling = d.howling.load(std::memory_order_relaxed);
    s.humHz = d.humHz.load(std::memory_order_relaxed);
    return s;
}

double VoiceProcessor::latencySeconds() const
{
    const int blocks = 2 + (settings().echo ? Impl::kWait : 0);
    return static_cast<double>(blocks * kBlock) / kSampleRate;
}

} // namespace broaudio
