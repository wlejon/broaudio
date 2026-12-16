// audio_loopback_probe: measures a device's real output delay with sound.
// Clicks go out of the speakers and come back in at the microphone; the time
// from a click's sample being handed to the device to its onset arriving
// from the microphone is the round trip, and less the capture side's own
// reported latency, the output's real delay, set beside what the output
// stream reports. Not a ctest (it needs speakers and a microphone in the
// same room, and makes noise).
//
//   audio_loopback_probe [--seconds N] [--backend pipewire|sdl|coreaudio|wasapi]
//                        [--period FRAMES] [--gain G] [--device ID] [--input ID]
//
// Stamps are the steady clock at each callback: a click written at frame i
// of an output callback is stamped then plus i / rate; an onset at frame k
// of an input callback of n frames, then less (n - k) / rate, the newest
// frame being about the callback's time. Callback timing jitters by up to a
// period, so the median of the clicks is reported.

#include "broaudio/device.h"
#include "broaudio/log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace broaudio;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kRate = 48000;
constexpr int kMaxClicks = 256;
constexpr double kEvery = 0.5;       // s between clicks
constexpr double kClickS = 0.003;    // s of each click

double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

struct Shared {
    float gain = 0.5f;
    // Output side.
    std::uint64_t outFrame = 0;
    std::atomic<int> sent{0};
    double sentAt[kMaxClicks] = {};
    // Input side.
    std::uint64_t inFrame = 0;
    double noise = 0.0;          // the room's level before the first click (rms)
    std::uint64_t quietUntil = 0;
    std::atomic<int> heard{0};
    double heardAt[kMaxClicks] = {};
    float peak = 0.0f;
};

void playback(void* user, float* buf, int frames) {
    auto* s = static_cast<Shared*>(user);
    const double t = now();
    const auto every = static_cast<std::uint64_t>(kEvery * kRate);
    const auto len = static_cast<std::uint64_t>(kClickS * kRate);
    for (int i = 0; i < frames; ++i) {
        const std::uint64_t f = s->outFrame + static_cast<std::uint64_t>(i);
        // (The first a second in, once the input has heard the room.)
        const std::uint64_t at = f % every;
        float v = 0.0f;
        if (f >= static_cast<std::uint64_t>(kRate) && at < len) {
            if (at == 0) {
                const int n = s->sent.load(std::memory_order_relaxed);
                if (n < kMaxClicks) {
                    s->sentAt[n] = t + static_cast<double>(i) / kRate;
                    s->sent.store(n + 1, std::memory_order_release);
                }
            }
            v = s->gain * static_cast<float>(std::sin(2.0 * 3.14159265 * 3000.0 * static_cast<double>(at) / kRate));
        }
        buf[2 * i] = buf[2 * i + 1] = v;
    }
    s->outFrame += static_cast<std::uint64_t>(frames);
}

void capture(void* user, float* buf, int frames) {
    auto* s = static_cast<Shared*>(user);
    const double t = now();
    for (int k = 0; k < frames; ++k) {
        const std::uint64_t f = s->inFrame + static_cast<std::uint64_t>(k);
        const float v = std::fabs(buf[2 * k]);
        if (f < static_cast<std::uint64_t>(kRate * 0.8)) {
            // The room, before any click.
            s->noise = std::sqrt(0.999 * s->noise * s->noise + 0.001 * static_cast<double>(v) * v);
            continue;
        }
        s->peak = std::max(s->peak, v);
        if (f < s->quietUntil) continue;
        if (v > std::max(8.0 * s->noise, 0.01)) {
            const int n = s->heard.load(std::memory_order_relaxed);
            if (n < kMaxClicks) {
                s->heardAt[n] = t - static_cast<double>(frames - k) / kRate;
                s->heard.store(n + 1, std::memory_order_release);
            }
            s->quietUntil = f + static_cast<std::uint64_t>(0.3 * kRate);
        }
    }
    s->inFrame += static_cast<std::uint64_t>(frames);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv)
{
    int seconds = 8, period = 128;
    AudioBackendKind kind = AudioBackendKind::Auto;
    std::string device, input;
    auto shared = std::make_unique<Shared>();
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (!std::strcmp(argv[i], "--seconds")) seconds = std::atoi(next());
        else if (!std::strcmp(argv[i], "--backend")) parseAudioBackendKind(next(), &kind);
        else if (!std::strcmp(argv[i], "--period")) period = std::atoi(next());
        else if (!std::strcmp(argv[i], "--gain")) shared->gain = static_cast<float>(std::atof(next()));
        else if (!std::strcmp(argv[i], "--device")) device = next();
        else if (!std::strcmp(argv[i], "--input")) input = next();
    }
    setLogCallback([](LogLevel, const char* msg) { std::printf("[log] %s\n", msg); std::fflush(stdout); });
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string err;
    auto backend = createAudioBackend(kind, &err);
    if (!backend) { std::printf("no backend: %s\n", err.c_str()); return 1; }

    AudioStreamConfig in;
    in.direction = AudioDirection::Capture;
    in.deviceId = input;
    in.sampleRate = kRate;
    in.periodFrames = period;
    in.streamName = "Loopback in";
    // (A backend that only plays, CoreAudio's, hears through SDL. Declared
    // first: a stream must not outlive its backend.)
    std::unique_ptr<AudioBackend> inBackend;
    auto inStream = backend->openStream(in, &capture, shared.get(), &err);
    if (!inStream) {
        inBackend = createAudioBackend(AudioBackendKind::Sdl, &err);
        if (inBackend) inStream = inBackend->openStream(in, &capture, shared.get(), &err);
    }
    if (!inStream) { std::printf("no input: %s\n", err.c_str()); return 1; }

    AudioStreamConfig out;
    out.deviceId = device;
    out.sampleRate = kRate;
    out.periodFrames = period;
    out.streamName = "Loopback out";
    auto outStream = backend->openStream(out, &playback, shared.get(), &err);
    if (!outStream) { std::printf("no output: %s\n", err.c_str()); return 1; }

    inStream->start();
    outStream->start();
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    outStream->stop();
    inStream->stop();

    const AudioStreamInfo oi = outStream->info(), ii = inStream->info();
    const int sent = shared->sent.load(std::memory_order_acquire);
    const int heard = shared->heard.load(std::memory_order_acquire);
    std::vector<double> trips;
    for (int h = 0; h < heard; ++h) {
        // Its click: the last sent before it was heard.
        double best = -1.0;
        for (int c = 0; c < sent; ++c) {
            const double d = shared->heardAt[h] - shared->sentAt[c];
            if (d > 0.0 && d < kEvery) best = best < 0.0 ? d : std::min(best, d);
        }
        if (best > 0.0) trips.push_back(best);
    }
    std::printf("output \"%s\" period %d, reports %.1f ms; input \"%s\" period %d, reports %.1f ms\n",
                oi.deviceName.c_str(), oi.periodFrames, oi.latencySeconds * 1e3,
                ii.deviceName.c_str(), ii.periodFrames, ii.latencySeconds * 1e3);
    std::printf("clicks sent %d, heard %d, matched %zu; room rms %.5f, loudest %.3f\n",
                sent, heard, trips.size(), shared->noise, shared->peak);
    for (double t : trips) std::printf(" %.1f", t * 1e3);
    std::printf("\n");
    if (!trips.empty()) {
        const double rt = median(trips);
        std::printf("SUMMARY round_trip_ms=%.1f output_reported_ms=%.1f input_reported_ms=%.1f output_measured_ms=%.1f\n",
                    rt * 1e3, oi.latencySeconds * 1e3, ii.latencySeconds * 1e3,
                    (rt - ii.latencySeconds) * 1e3);
    } else {
        std::printf("SUMMARY no clicks matched\n");
    }
    return 0;
}
