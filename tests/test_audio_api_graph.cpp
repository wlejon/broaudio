// The live graph: an AudioContext is the same renderer an OfflineAudioContext
// is, so one graph gives one sound in both, whatever blocks the device asks
// for; it may be rewired while it plays without a jump; and rendering it
// allocates nothing.

#include "api.h"
#include "embed/embed.h"
#include "eval/eval.h"
#include "broaudio/engine.h"
#include "host_audio_live.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>

namespace ev = bronze::embed;
using Value = bronze::Value;

// ---- Allocations on a thread that says it makes none ------------------------------

static thread_local bool t_counting = false;
static std::atomic<int> g_allocations{0};

// Not on Windows: bronze's shared runtime hands out blocks its callers delete, so
// the two have one operator new between them (brass::fast_new).
#ifndef _WIN32
void* operator new(std::size_t n) {
    if (t_counting) g_allocations.fetch_add(1);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

static const char* kPrelude = R"JS(
    globalThis.expect = function (cond, what) { if (!cond) throw new Error(what); };
    globalThis.RESULT = 'pending';
    globalThis.rand = function (seed) { return () => (seed = seed * 16807 % 2147483647) / 2147483647; };
    // Interleaved stereo, exactly as rendered: the limiter would look ahead.
    globalThis.live = function (build, frames, blocks) {
        const ctx = new AudioContext();
        ctx.setLimiterEnabled(false);
        expect(ctx.currentTime === 0, 'a new engine');
        build(ctx);
        ctx.startRecording({ channels: 2, seconds: 4 });
        for (let at = 0, i = 0; at < frames; i++) { const n = Math.min(blocks[i % blocks.length], frames - at); ctx.renderBlock(n); at += n; }
        return ctx.stopRecording();
    };
    globalThis.same = async function (build, blocks) {
        const frames = 12000, got = live(build, frames, blocks).map((x) => x / 0.5);  // the master gain as it comes
        const off = new OfflineAudioContext(2, frames, 48000);
        build(off);
        const b = await off.startRendering(), l = b.getChannelData(0), r = b.getChannelData(1);
        expect(got.length === frames * 2, 'frames recorded: ' + got.length);
        let loudest = 0;
        for (let i = 0; i < frames; i++) {
            loudest = Math.max(loudest, Math.abs(l[i]), Math.abs(r[i]));
            if (Math.abs(got[2 * i] - l[i]) > 1e-6 || Math.abs(got[2 * i + 1] - r[i]) > 1e-6)
                throw new Error('frame ' + i + ': live ' + got[2 * i] + ', ' + got[2 * i + 1] + '; offline ' + l[i] + ', ' + r[i]);
        }
        expect(loudest > 0.01, 'silent: ' + loudest);
    };
)JS";

// Each on an engine of its own, whose clock begins at 0.
static void run(const char* label, const std::string& body, void (*after)(broaudio::Engine&) = nullptr) {
    std::cout << "  " << label << "..." << std::endl;
    const auto fail = [&](const Value& v) {
        std::cerr << label << ": " << ev::toUtf8(v) << std::endl;
        std::exit(1);
    };
    broaudio::Engine engine;
    if (!engine.initHeadless()) std::exit(1);
    broaudio::api::setAudioEngine(&engine);
    ev::Realm* realm = ev::createRealm();
    {
        ev::RealmScope scope(realm);
        broaudio::api::installAudio();
        for (const std::string& script :
             {std::string(kPrelude), "(async () => {" + body +
                                         "})().then(() => { RESULT = 'SUCCESS'; }, (e) => { RESULT = String(e); });"}) {
            ev::CallResult res = bronze::eval::evalScript(script);
            if (res.thrown) fail(res.value);
        }
        for (int i = 0; i < 64 && ev::microtasksPending(); ++i) ev::drainMicrotasks();
        ev::CallResult r = bronze::eval::evalScript("RESULT");
        if (ev::toUtf8(r.value) != "SUCCESS") fail(r.value);
        if (after) after(engine);
        broaudio::api::shutdownAudio();
    }
    ev::destroyRealm(realm);
    broaudio::api::setAudioEngine(nullptr);
    engine.shutdown();
}

static void test_live_is_offline() {
    // A glide each block, as a game sends one each frame: the live context lets
    // go of those gone by, the offline one has all of them from the start. (Whole
    // quanta a block: a glide asked for inside one already made comes late.)
    run("one graph, live and offline: a value that glides on and on", R"JS(
        const frames = 96256, step = 512, next = rand(7), to = Array.from({ length: frames / step }, () => next());
        const make = (c) => { const s = c.createConstantSource(), g = c.createGain(); g.gain.value = 0.3; s.connect(g).connect(c.destination); s.start(0); return g.gain; };
        const ctx = new AudioContext(); ctx.setLimiterEnabled(false); const gain = make(ctx); ctx.startRecording({ channels: 2, seconds: 4 });
        for (const v of to) { gain.setTargetAtTime(v, ctx.currentTime, 0.05); ctx.renderBlock(step); }
        const got = ctx.stopRecording(), off = new OfflineAudioContext(2, frames, 48000), all = make(off);
        to.forEach((v, k) => all.setTargetAtTime(v, k * step / 48000, 0.05));
        const l = (await off.startRendering()).getChannelData(0);
        for (let i = 0; i < frames; i++) if (Math.abs(got[2 * i] / 0.5 - l[i]) > 1e-5) throw new Error('frame ' + i + ': live ' + got[2 * i] / 0.5 + '; offline ' + l[i]);
    )JS");
    run("one graph, live and offline: sources, automation, effects", R"JS(
        await same((c) => {
            const o = c.createOscillator(), g = c.createGain(), f = c.createBiquadFilter(), p = c.createStereoPanner();
            o.type = 'sawtooth'; o.frequency.setValueAtTime(110, 0); o.frequency.exponentialRampToValueAtTime(880, 0.2);
            g.gain.setValueAtTime(0, 0.01); g.gain.linearRampToValueAtTime(0.4, 0.05); g.gain.setTargetAtTime(0.1, 0.1, 0.03);
            f.frequency.value = 900; p.pan.value = -0.4;
            o.connect(g).connect(f).connect(p).connect(c.destination); o.start(0.01); o.stop(0.22);
        }, [1, 37, 128, 480, 1000, 511]);
    )JS");
    run("one graph, live and offline: modulation, feedback, many channels", R"JS(
        await same((c) => {
            const m = c.createOscillator(), depth = c.createGain(), o = c.createOscillator();
            m.frequency.value = 90; depth.gain.value = 200; m.connect(depth).connect(o.frequency);
            const d = c.createDelay(1), back = c.createGain(); d.delayTime.value = 0.0131; back.gain.value = 0.6;
            o.connect(d); d.connect(back).connect(d);
            const merge = c.createChannelMerger(2); d.connect(merge, 0, 1); o.connect(merge, 0, 0);
            const out = c.createGain(); out.gain.value = 0.2; merge.connect(out).connect(c.destination);
            const b = c.createBuffer(2, 3000, 22050), r = rand(7);
            for (let ch = 0; ch < 2; ch++) { const x = b.getChannelData(ch); for (let i = 0; i < x.length; i++) x[i] = r() - 0.5; }
            const s = c.createBufferSource(); s.buffer = b; s.loop = true; s.playbackRate.value = 1.3;
            const ir = c.createBuffer(2, 5000, 48000);
            for (let ch = 0; ch < 2; ch++) { const x = ir.getChannelData(ch); for (let i = 0; i < x.length; i++) x[i] = (r() - 0.5) * Math.exp(-i / 900); }
            const v = c.createConvolver(); v.buffer = ir;
            s.connect(v).connect(c.createDynamicsCompressor()).connect(out);
            m.start(); o.start(); s.start(0.02);
        }, [480, 480, 441, 1024]);
    )JS");
    run("one graph, live and offline: a panner, a shaper", R"JS(
        await same((c) => {
            const o = c.createOscillator(), w = c.createWaveShaper(), p = c.createPanner();
            w.curve = new Float32Array([-1, -0.2, 0, 0.5, 1]); w.oversample = '4x';
            p.panningModel = 'HRTF'; p.positionX.setValueAtTime(-3, 0); p.positionX.linearRampToValueAtTime(3, 0.2); p.positionZ.value = -1;
            o.connect(w).connect(p).connect(c.destination); o.start();
        }, [256]);
    )JS");
}

static void test_rewired_while_playing() {
    run("connecting and disconnecting while it plays", R"JS(
        const ctx = new AudioContext(), r = rand(42);
        ctx.setLimiterEnabled(false);
        const sources = [], gains = [];
        for (let i = 0; i < 6; i++) { const o = ctx.createOscillator(); o.frequency.value = 80 + 31 * i; o.start(); sources.push(o); }
        for (let i = 0; i < 6; i++) { const g = ctx.createGain(); g.gain.value = 0.15; g.connect(ctx.destination); gains.push(g); }
        const on = new Set();
        const out = new Float32Array(512);
        let last = 0, slope = 0, most = 0, loudest = 0;
        for (let k = 0; k < 600; k++) {
            for (let e = Math.floor(r() * 3); e > 0; e--) {
                const i = Math.floor(r() * 6), j = Math.floor(r() * 6), key = i * 6 + j;
                if (on.delete(key)) sources[i].disconnect(gains[j]);
                else { on.add(key); sources[i].connect(gains[j]); }
            }
            const n = 64 + Math.floor(r() * 448), block = ctx.renderBlock(n);
            for (let i = 0; i < n; i++) { const by = block[i] - last; most = Math.max(most, Math.abs(by - slope)); slope = by; last = block[i]; loudest = Math.max(loudest, Math.abs(last)); }
        }
        // How the slope changes from frame to frame: one edge cut dead changes it by up to 0.075, one
        // faded over a quantum by under 0.001.
        expect(loudest > 0.3, 'heard: ' + loudest);
        expect(most < 0.006, 'a slope changing by ' + most + ' in a sound of ' + loudest);
    )JS");
}

static void test_no_allocation() {
    run("no allocation while it renders", R"JS(
        const c = globalThis.kept = new AudioContext(), o = c.createOscillator(), g = c.createGain(), d = c.createDelay(1), f = c.createGain();
        g.gain.setValueAtTime(0, 0); for (let i = 1; i < 200; i++) g.gain.linearRampToValueAtTime(i % 2, i * 0.01);
        d.delayTime.value = 0.05; f.gain.value = 0.4;
        const b = c.createBuffer(1, 9000, 48000); b.getChannelData(0).fill(0.01);
        const v = c.createConvolver(); v.buffer = b;
        const p = c.createPanner(); p.panningModel = 'HRTF'; p.positionX.value = 2;
        o.connect(g).connect(d).connect(f).connect(d); d.connect(v).connect(p).connect(c.createDynamicsCompressor()).connect(c.destination); g.connect(c.createAnalyser());
        o.start();
    )JS", [](broaudio::Engine& engine) {
        for (int k = 0; k < 40; ++k) {
            if (k == 20) {  // a change of the graph is taken up without allocating too
                ev::CallResult res = bronze::eval::evalScript(
                    "{ const n = kept.createOscillator(); n.connect(kept.createBiquadFilter()).connect(kept.destination); n.start(); }");
                if (res.thrown) std::exit(1);
            }
            broaudio::api::flushLiveGraphs();
            t_counting = k >= 4;
            engine.renderBlock(480);
            t_counting = false;
        }
        if (g_allocations.load() != 0) {
            std::cerr << "allocations while rendering: " << g_allocations.load() << std::endl;
            std::exit(1);
        }
    });
}

int main() {
    std::cout << "Running broaudio API live-graph tests..." << std::endl;
    test_live_is_offline();
    test_rewired_while_playing();
    test_no_allocation();
    std::cout << "All broaudio API live-graph tests passed!" << std::endl;
    return 0;
}
