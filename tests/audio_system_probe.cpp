// audio_system_probe: what AudioSystem does on this machine's devices. Not a
// ctest: it needs them.
//
//   audio_system_probe                      list devices and playing programs
//   audio_system_probe --mic                open the microphone with the output
//                                           (nothing is played) and report
//   audio_system_probe --monitor GAIN       hear the microphone
//   audio_system_probe --round-trip         play faint noise bursts and find
//                                           them in what the machine plays
//                                           (--from-mic: in the microphone, for
//                                           a cable from output to input)
//   audio_system_probe --virtual-mic NAME   be a microphone, with bursts in it
//                                           (--default: the default one)
//   audio_system_probe --output-of PID      hear that program, or with
//                                           --all-but PID the others
//   audio_system_probe --apart              the same with a stream each way, to
//                                           tell a device's delay from ours
//   Options: --out ID, --in ID, --channel N, --exclusive, --raw, --voice,
//            --period FRAMES, --level GAIN, --seconds N
//
// Ids may be any part of a device's name.

#include "broaudio/audio_system.h"
#include "broaudio/log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace broaudio;

namespace {

constexpr int kBurst = 512;           // frames of noise
constexpr int kEvery = 24000;         // frames between bursts

struct Probe {
    float monitor = 0.0f, level = 0.0f;
    int inChannels = 1;
    std::vector<float> noise;
    int64_t position = 0;
    std::vector<float> recorded, played;      // from the first burst on
    size_t used = 0;
    std::atomic<float> peak{0.0f};
    // Each callback: where in the recording it began, and its times.
    struct Mark { size_t at; int64_t in, out, call; };
    std::vector<Mark> marks;

    // When a frame of the recording was captured, heard, and handed over.
    Mark when(size_t frame) const
    {
        auto m = std::upper_bound(marks.begin(), marks.end(), frame, [](size_t f, const Mark& k) { return f < k.at; });
        if (m == marks.begin()) return {};
        --m;
        const auto on = static_cast<int64_t>(1e9 * static_cast<double>(frame - m->at) / 48000.0);
        return {frame, m->in + on, m->out + on, m->call + on};
    }

    static void block(void* user, const AudioBlock& b)
    {
        Probe& p = *static_cast<Probe*>(user);
        float peak = p.peak.load(std::memory_order_relaxed);
        if (p.used < p.recorded.size() && p.marks.size() < p.marks.capacity())
            p.marks.push_back({p.used, b.inTimeNs, b.outTimeNs,
                               std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch()).count()});
        for (int i = 0; i < b.frames; ++i, ++p.position) {
            const float in = b.in ? b.in[static_cast<size_t>(i) * p.inChannels] : 0.0f;
            peak = std::max(peak, std::fabs(in));
            const int at = static_cast<int>(p.position % kEvery);
            const float burst = p.level > 0.0f && at < kBurst ? p.level * p.noise[at] : 0.0f;
            if (p.used < p.recorded.size()) {
                p.recorded[p.used] = in;
                p.played[p.used++] = burst;
            }
            const float v = burst + p.monitor * in;
            if (b.out) b.out[2 * i] = b.out[2 * i + 1] = v;
        }
        p.peak.store(peak, std::memory_order_relaxed);
    }
};

std::string pick(const AudioSystem& sys, DeviceFlow flow, const std::string& part)
{
    for (const DeviceInfo& d : sys.devices(flow))
        if (d.id == part || d.name.find(part) != std::string::npos) return d.id;
    std::printf("no device like \"%s\"\n", part.c_str());
    std::exit(1);
}

} // namespace

int main(int argc, char** argv)
{
    Probe p;
    DeviceStreamConfig c;
    c.output.emplace();
    c.appName = "broaudio probe";
    StreamInput in;
    std::string outName, inName;
    bool open = false, roundTrip = false, fromMic = false, apart = false, mic = false, programs = false;
    int seconds = 5;
    p.level = 0.0f;
    float level = 0.003f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mic") open = true;
        else if (a == "--monitor") { open = true; p.monitor = static_cast<float>(std::atof(next())); }
        else if (a == "--round-trip") open = roundTrip = true;
        else if (a == "--from-mic") fromMic = true;
        else if (a == "--apart") open = roundTrip = apart = true;
        else if (a == "--virtual-mic") { open = mic = true; c.output->to = StreamOutput::To::VirtualMic; c.output->micName = next(); }
        else if (a == "--default") c.output->makeDefault = true;
        else if (a == "--output-of" || a == "--all-but") {
            open = programs = true;
            in.from = a == "--all-but" ? StreamInput::From::AllBut : StreamInput::From::OutputOf;
            in.pid = static_cast<uint32_t>(std::atoi(next()));
            in.channels = 2;
        }
        else if (a == "--out") outName = next();
        else if (a == "--in") inName = next();
        else if (a == "--channel") in.firstChannel = std::atoi(next());
        else if (a == "--exclusive") c.output->exclusive = in.exclusive = true;
        else if (a == "--raw") in.processing = StreamInput::Processing::Raw;
        else if (a == "--voice") in.processing = StreamInput::Processing::Voice;
        else if (a == "--period") c.periodFrames = std::atoi(next());
        else if (a == "--level") level = static_cast<float>(std::atof(next()));
        else if (a == "--seconds") seconds = std::atoi(next());
        else { std::printf("what is %s?\n", a.c_str()); return 1; }
    }
    p.inChannels = in.channels;
    setLogCallback([](LogLevel, const char* s) { std::printf("[log] %s\n", s); });

    std::string error;
    auto sys = AudioSystem::create(AudioApi::Auto, &error);
    if (!sys) { std::printf("%s\n", error.c_str()); return 1; }
    if (!open) {
        for (DeviceFlow flow : {DeviceFlow::Output, DeviceFlow::Input}) {
            std::printf("%s\n", flow == DeviceFlow::Output ? "outputs" : "inputs");
            for (const DeviceInfo& d : sys->devices(flow))
                std::printf("  %c %-52s %d ch %d Hz\n", d.isDefault ? '*' : ' ', d.name.c_str(), d.channels, d.sampleRate);
        }
        std::printf("playing\n");
        for (const PlayingProgram& q : sys->playingPrograms()) std::printf("    %6u %s\n", q.pid, q.name.c_str());
        return 0;
    }

    if (!outName.empty()) c.output->device = pick(*sys, DeviceFlow::Output, outName);
    if (roundTrip && !fromMic) {
        in.from = StreamInput::From::System;
        in.device = c.output->device;
        in.exclusive = false;
    } else if (!inName.empty()) {
        in.device = pick(*sys, DeviceFlow::Input, inName);
    }
    if (!mic) c.input = in;
    if (programs) c.output.reset();
    if (roundTrip || mic) {
        p.level = level;
        uint32_t r = 12345;
        for (int i = 0; i < kBurst; ++i) {
            r = r * 1664525u + 1013904223u;
            p.noise.push_back((r >> 16 & 1) ? 1.0f : -1.0f);
        }
        p.recorded.resize(static_cast<size_t>(seconds + 1) * 48000);
        p.played.resize(p.recorded.size());
        p.marks.reserve(p.recorded.size() / 16);
    }
    if (apart) {
        // Two streams, no bridge: what each side says of its times, checked.
        Probe q;
        q.recorded.resize(p.recorded.size());
        q.played.resize(p.recorded.size());
        q.marks.reserve(p.marks.capacity());
        DeviceStreamConfig rec;
        rec.input = in;
        c.input.reset();
        // (The output first and last: a loopback card stops with it.)
        auto o = sys->open(c, &Probe::block, &p);
        o->waitOpen(5.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        auto r = sys->open(rec, &Probe::block, &q);
        r->waitOpen(5.0);
        std::this_thread::sleep_for(std::chrono::seconds(seconds));
        r.reset();
        o.reset();
        for (size_t at = kEvery; at + kBurst < p.used; at += kEvery) {
            double best = 0.0;
            size_t found = 0;
            const Probe::Mark sent = p.when(at);
            const double due = 1e-9 * static_cast<double>(sent.call - q.when(0).call) * 48000.0;
            if (due < 0.0) continue;
            for (size_t d = static_cast<size_t>(std::max(0.0, due - 4800)); d < due + 14400 && d + kBurst < q.used; ++d) {
                double sum = 0.0;
                for (int i = 0; i < kBurst; ++i) sum += q.recorded[d + i] * p.noise[i];
                if (std::fabs(sum) > best) { best = std::fabs(sum); found = d; }
            }
            const Probe::Mark got = q.when(found);
            std::printf("burst: callback to callback %.2f ms; heard to captured, by their own times, %.2f ms\n",
                        1e-6 * static_cast<double>(got.call - sent.call), 1e-6 * static_cast<double>(got.in - sent.out));
        }
        return 0;
    }
    const auto asked = std::chrono::steady_clock::now();
    auto s = sys->open(c, &Probe::block, &p, &error);
    if (!s) { std::printf("%s\n", error.c_str()); return 1; }
    const bool ok = s->waitOpen(5.0);
    std::printf("%s after %.0f ms\n", ok ? "open" : "NOT open",
                1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - asked).count());
    for (int t = 0; t < seconds; ++t) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const StreamSideInfo o = s->outputInfo(), i = s->inputInfo();
        const DeviceStreamStats st = s->stats();
        std::printf("out %.1f ms (%llu glitches)  in %.1f ms (%llu glitches, drift %+.0f ppm)  sound to ear %.1f ms  "
                    "callback max %.2f ms, %.0f frames each, input peak %.4f %s%s\n",
                    1e3 * o.latencySeconds, (unsigned long long)o.glitches, 1e3 * i.latencySeconds,
                    (unsigned long long)i.glitches, i.driftPpm, 1e3 * (o.latencySeconds + i.latencySeconds),
                    1e3 * st.maxCallbackSeconds, double(st.frames) / double(std::max<uint64_t>(1, st.callbacks)),
                    p.peak.exchange(0.0f), o.error.c_str(), i.error.c_str());
        std::fflush(stdout);
    }
    sys->pollEvents([](const DeviceEvent& e) { std::printf("[event] %d %s\n", static_cast<int>(e.kind), e.name.c_str()); });
    s.reset();

    if (roundTrip) {
        // Each burst's delay, where the recording matches it best.
        for (size_t at = 0; at + kBurst + 9600 < p.used; ++at) {
            if (p.played[at] == 0.0f || (at && p.played[at - 1] != 0.0f)) continue;
            double best = 0.0, energy = 0.0;
            int lag = 0;
            for (int d = 0; d < 9600; ++d) {
                double sum = 0.0;
                for (int i = 0; i < kBurst; ++i) sum += p.recorded[at + d + i] * p.noise[i];
                if (std::fabs(sum) > std::fabs(best)) { best = sum; lag = d; }
            }
            for (int i = 0; i < kBurst; ++i) energy += double(p.recorded[at + lag + i]) * p.recorded[at + lag + i];
            const double match = std::fabs(best) / std::sqrt(energy * kBurst + 1e-30);
            std::printf("burst at %.2f s: back in the callback after %.2f ms (match %.2f)\n", at / 48000.0, lag / 48.0, match);
        }
    }
    return ok ? 0 : 1;
}
