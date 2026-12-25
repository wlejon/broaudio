// Standalone test for broaudio_api, the bronze-runtime JavaScript binding.
// No bro engine, no window: a fresh bronze realm, installAudio() (which
// lazily creates a broaudio::Engine, falling back to headless when no output
// device opens), then the Web Audio mount points and a node graph checked
// from both the embed API and a compiled script. Nothing here calls
// resume() or starts real playback.

#include "api.h"
#include "embed/embed.h"
#include "eval/eval.h"

#include <broaudio/io/audio_file.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace ev = bronze::embed;
using Value = bronze::Value;

#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED: " #cond " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)

static std::string errorName(Value thrown) {
    return ev::isObject(thrown) ? ev::toUtf8(ev::getProperty(thrown, "name")) : std::string();
}

static void test_mounts() {
    std::cout << "[1/3] mount points..." << std::endl;

    const char* ctors[] = {
        "AudioContext", "AudioNode", "AudioParam",
        "GainNode", "OscillatorNode", "AudioBuffer", "AudioBufferSourceNode",
        "BiquadFilterNode", "AnalyserNode", "PannerNode", "StereoPannerNode",
        "DelayNode", "DynamicsCompressorNode", "WaveShaperNode", "ConvolverNode",
        "ChannelSplitterNode", "ChannelMergerNode",
    };
    for (const char* name : ctors) {
        ev::GlobalValue c = ev::globalValue(name);
        if (!c.found || !ev::isFunction(c.value)) {
            std::cerr << "missing global constructor " << name << std::endl;
            std::exit(1);
        }
    }
}

static void test_context_direct() {
    std::cout << "[2/3] AudioContext via the embed API..." << std::endl;

    Value ctor = ev::globalValue("AudioContext").value;
    ev::CallResult made = ev::construct(ctor, {});
    TEST_CHECK(!made.thrown);
    TEST_CHECK(ev::isObject(made.value));
    ev::Persistent ctx(made.value);

    // Doc'd readonly properties.
    Value sr = ev::getProperty(ctx.get(), "sampleRate");
    TEST_CHECK(ev::isNumber(sr));
    TEST_CHECK(ev::toDouble(sr) > 0.0);
    Value state = ev::getProperty(ctx.get(), "state");
    TEST_CHECK(ev::isString(state));
    Value ct = ev::getProperty(ctx.get(), "currentTime");
    TEST_CHECK(ev::isNumber(ct));
    Value dest = ev::getProperty(ctx.get(), "destination");
    TEST_CHECK(ev::isObject(dest));

    // Node factories return objects carrying the doc'd members.
    const char* factories[] = {
        "createOscillator", "createGain", "createBiquadFilter", "createAnalyser",
        "createVoiceAllocator", "createModMatrix", "createSequence",
    };
    for (const char* name : factories) {
        Value fn = ev::getProperty(ctx.get(), name);
        if (!ev::isFunction(fn)) {
            std::cerr << "missing AudioContext." << name << std::endl;
            std::exit(1);
        }
    }

    ev::Persistent createGain(ev::getProperty(ctx.get(), "createGain"));
    ev::CallResult gainRes = ev::call(createGain.get(), ctx.get(), {});
    TEST_CHECK(!gainRes.thrown);
    TEST_CHECK(ev::isObject(gainRes.value));
    ev::Persistent gain(gainRes.value);
    TEST_CHECK(ev::isObject(ev::getProperty(gain.get(), "gain")));
    TEST_CHECK(ev::isFunction(ev::getProperty(gain.get(), "connect")));
    TEST_CHECK(ev::isFunction(ev::getProperty(gain.get(), "disconnect")));
    ev::Persistent gainProp(ev::getProperty(gain.get(), "gain"));
    Value gainValue = ev::getProperty(gainProp.get(), "value");
    TEST_CHECK(ev::isNumber(gainValue));
    TEST_CHECK(ev::toDouble(gainValue) == 1.0);

    ev::Persistent createOsc(ev::getProperty(ctx.get(), "createOscillator"));
    ev::CallResult oscRes = ev::call(createOsc.get(), ctx.get(), {});
    TEST_CHECK(!oscRes.thrown);
    TEST_CHECK(ev::isObject(oscRes.value));
    ev::Persistent osc(oscRes.value);
    TEST_CHECK(ev::isObject(ev::getProperty(osc.get(), "frequency")));
    TEST_CHECK(ev::isObject(ev::getProperty(osc.get(), "detune")));
    TEST_CHECK(ev::isString(ev::getProperty(osc.get(), "type")));
    TEST_CHECK(ev::isFunction(ev::getProperty(osc.get(), "start")));
    TEST_CHECK(ev::isFunction(ev::getProperty(osc.get(), "stop")));
    TEST_CHECK(ev::isFunction(ev::getProperty(osc.get(), "connect")));
    ev::Persistent freqProp(ev::getProperty(osc.get(), "frequency"));
    Value freqValue = ev::getProperty(freqProp.get(), "value");
    TEST_CHECK(ev::isNumber(freqValue));
    TEST_CHECK(ev::toDouble(freqValue) == 440.0);

    // connect chain: osc -> gain -> destination, each returning its argument.
    ev::Persistent connectOsc(ev::getProperty(osc.get(), "connect"));
    Value gainArg = gain.get();
    ev::CallResult c1 = ev::call(connectOsc.get(), osc.get(), std::span<const Value>(&gainArg, 1));
    TEST_CHECK(!c1.thrown);
    TEST_CHECK(ev::isObject(c1.value));
    ev::Persistent connectGain(ev::getProperty(gain.get(), "connect"));
    ev::Persistent destArg(ev::getProperty(ctx.get(), "destination"));
    Value destArgVal = destArg.get();
    ev::CallResult c2 = ev::call(connectGain.get(), gain.get(), std::span<const Value>(&destArgVal, 1));
    TEST_CHECK(!c2.thrown);

    // createBus() hands back a bus index.
    ev::Persistent createBus(ev::getProperty(ctx.get(), "createBus"));
    TEST_CHECK(ev::isFunction(createBus.get()));
    ev::CallResult busRes = ev::call(createBus.get(), ctx.get(), {});
    TEST_CHECK(!busRes.thrown);
    TEST_CHECK(ev::isNumber(busRes.value));
    TEST_CHECK(ev::toDouble(busRes.value) >= 0.0);

    // Bad arguments throw TypeError rather than silently succeeding.
    ev::CallResult badConnect = ev::call(connectGain.get(), gain.get(), {});
    TEST_CHECK(badConnect.thrown);
    TEST_CHECK(errorName(badConnect.value) == "TypeError");

    ev::Persistent bufCtor(ev::globalValue("AudioBuffer").value);
    ev::CallResult badBuf = ev::construct(bufCtor.get(), {});
    TEST_CHECK(badBuf.thrown);
    TEST_CHECK(errorName(badBuf.value) == "TypeError");
}

static void test_graph_script() {
    std::cout << "[3/3] node graph via bronze eval..." << std::endl;

    const char* script = R"JS(
        (function() {
            const ctx = new AudioContext();
            if (!(ctx instanceof AudioContext)) throw new Error("ctx is not an AudioContext");
            if (typeof ctx.sampleRate !== "number" || !(ctx.sampleRate > 0)) throw new Error("sampleRate: " + ctx.sampleRate);
            if (typeof ctx.state !== "string") throw new Error("state: " + ctx.state);

            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            const filter = ctx.createBiquadFilter();
            const analyser = ctx.createAnalyser();
            if (!(osc instanceof OscillatorNode)) throw new Error("createOscillator type");
            if (!(gain instanceof GainNode)) throw new Error("createGain type");
            if (!(osc instanceof AudioNode) || !(gain instanceof AudioNode)) throw new Error("AudioNode inheritance");
            if (!(gain.gain instanceof AudioParam)) throw new Error("gain.gain is not an AudioParam");
            if (osc.frequency.value !== 440) throw new Error("default frequency " + osc.frequency.value);
            if (typeof analyser.frequencyBinCount !== "number") throw new Error("frequencyBinCount");

            osc.type = "square";
            if (osc.type !== "square") throw new Error("type setter: " + osc.type);
            osc.frequency.value = 220;
            if (osc.frequency.value !== 220) throw new Error("frequency setter: " + osc.frequency.value);
            gain.gain.value = 0.5;
            if (gain.gain.value !== 0.5) throw new Error("gain setter: " + gain.gain.value);
            gain.gain.setValueAtTime(0.25, 0);
            gain.gain.linearRampToValueAtTime(0.75, 1);

            osc.connect(filter).connect(gain).connect(ctx.destination);
            gain.connect(analyser);
            gain.disconnect();

            const bus = ctx.createBus();
            if (typeof bus !== "number") throw new Error("createBus returned " + typeof bus);
            if (typeof ctx.isBusJitEnabled !== "function") throw new Error("missing isBusJitEnabled");
            if (typeof ctx.setBusJitEnabled !== "function") throw new Error("missing setBusJitEnabled");
            if (typeof ctx.isBusJitActive !== "function") throw new Error("missing isBusJitActive");
            if (!ctx.isBusJitEnabled(bus)) throw new Error("bus JIT should be enabled by default");
            ctx.setBusJitEnabled(bus, false);
            if (ctx.isBusJitEnabled(bus)) throw new Error("bus JIT should be disabled after setBusJitEnabled(false)");
            ctx.setBusJitEnabled(bus, true);
            if (!ctx.isBusJitEnabled(bus)) throw new Error("bus JIT should be enabled after setBusJitEnabled(true)");
            ctx.setBusGain(bus, 0.5);
            ctx.deleteBus(bus);

            if (!ctx.isVoiceJitEnabled()) throw new Error("voice JIT should be enabled by default");
            ctx.setVoiceJitEnabled(false);
            if (ctx.isVoiceJitEnabled()) throw new Error("voice JIT should be off after setVoiceJitEnabled(false)");
            ctx.setVoiceJitEnabled(true);
            if (typeof ctx.isVoiceJitAvailable() !== "boolean") throw new Error("isVoiceJitAvailable not boolean");
            if (ctx.getVoiceJitActiveVoices() !== 0) throw new Error("no voice has been mixed yet");

            const buf = new AudioBuffer({ length: 64, numberOfChannels: 2, sampleRate: 48000 });
            if (buf.length !== 64 || buf.numberOfChannels !== 2) throw new Error("AudioBuffer shape");
            const src = ctx.createBufferSource();
            src.buffer = buf;
            src.connect(gain);

            // Test 1: copyToChannel invalidates/updates cached TypedArray from getChannelData
            const testBuf = new AudioBuffer({ length: 16, numberOfChannels: 2, sampleRate: 44100 });
            const chData0 = testBuf.getChannelData(0);
            if (chData0[0] !== 0 || chData0[1] !== 0) throw new Error("buffer not zero-initialized");
            const newSamples = new Float32Array([0.125, 0.25, 0.5, 0.75]);
            testBuf.copyToChannel(newSamples, 0, 0);
            if (Math.abs(chData0[0] - 0.125) > 1e-5 || Math.abs(chData0[1] - 0.25) > 1e-5) {
                throw new Error("copyToChannel failed to synchronize cached channel data: " + chData0[0]);
            }
            const chDataAgain = testBuf.getChannelData(0);
            if (Math.abs(chDataAgain[2] - 0.5) > 1e-5 || Math.abs(chDataAgain[3] - 0.75) > 1e-5) {
                throw new Error("getChannelData after copyToChannel returned stale data");
            }

            // Test 2: AudioParam linear and exponential ramps and setTarget
            const t0 = ctx.currentTime + 1;  // a time that is past counts as now
            const testGain = ctx.createGain();
            testGain.gain.setValueAtTime(0.2, t0 + 0.0);
            testGain.gain.linearRampToValueAtTime(0.8, t0 + 2.0);

            if (Math.abs(testGain.gain.getValueAtTime(t0 + 0.0) - 0.2) > 1e-4) throw new Error("linearRamp at t=0");
            if (Math.abs(testGain.gain.getValueAtTime(t0 + 1.0) - 0.5) > 1e-4) throw new Error("linearRamp at t=1: " + testGain.gain.getValueAtTime(t0 + 1.0));
            if (Math.abs(testGain.gain.getValueAtTime(t0 + 2.0) - 0.8) > 1e-4) throw new Error("linearRamp at t=2");

            const expGain = ctx.createGain();
            expGain.gain.setValueAtTime(1.0, t0 + 0.0);
            expGain.gain.exponentialRampToValueAtTime(16.0, t0 + 4.0);
            if (Math.abs(expGain.gain.getValueAtTime(t0 + 0.0) - 1.0) > 1e-4) throw new Error("exponentialRamp at t=0");
            if (Math.abs(expGain.gain.getValueAtTime(t0 + 2.0) - 4.0) > 1e-4) throw new Error("exponentialRamp at t=2: " + expGain.gain.getValueAtTime(t0 + 2.0));
            if (Math.abs(expGain.gain.getValueAtTime(t0 + 4.0) - 16.0) > 1e-4) throw new Error("exponentialRamp at t=4");

            const targetGain = ctx.createGain();
            targetGain.gain.setValueAtTime(1.0, t0 + 0.0);
            targetGain.gain.setTargetAtTime(0.0, t0, 1.0);
            if (Math.abs(targetGain.gain.getValueAtTime(t0 + 1.0) - 0.367879) > 1e-3) throw new Error("setTarget at t=1: " + targetGain.gain.getValueAtTime(t0 + 1.0));

            // Test 3: AudioBufferSourceNode connected downstream settings (GainNode + PannerNode)
            const playBuf = new AudioBuffer({ length: 64, numberOfChannels: 1, sampleRate: 44100 });
            const playSrc = ctx.createBufferSource();
            playSrc.buffer = playBuf;
            const panner = ctx.createStereoPanner();
            panner.pan.value = 0.5;
            const routeGain = ctx.createGain();
            routeGain.gain.value = 0.4;
            playSrc.connect(panner).connect(routeGain).connect(ctx.destination);
            playSrc.start();

            // Test 4: DynamicsCompressorNode
            const comp = ctx.createDynamicsCompressor();
            if (!(comp instanceof DynamicsCompressorNode)) throw new Error("createDynamicsCompressor type");
            if (!(comp.threshold instanceof AudioParam) || !(comp.ratio instanceof AudioParam)) throw new Error("compressor params");
            if (typeof comp.reduction !== "number") throw new Error("compressor reduction not number");
            comp.threshold.value = -20;
            comp.ratio.value = 8;
            comp.attack.value = 0.001;
            comp.release.value = 0.05;

            // Connect buffer through compressor to verify graph wiring
            const compSrc = ctx.createBufferSource();
            const compBuf = new AudioBuffer({ length: 128, numberOfChannels: 1, sampleRate: 44100 });
            const cData = compBuf.getChannelData(0);
            for (let i = 0; i < 128; i++) cData[i] = 1.0;
            compSrc.buffer = compBuf;
            compSrc.connect(comp).connect(ctx.destination);
            compSrc.start();
            if (comp.reduction > 0) throw new Error("compressor reduction should be <= 0");

            // Test 4b: Real-time DSP node routing (Delay, WaveShaper, Convolver, DynamicsCompressor)
            const osc2 = ctx.createOscillator();
            const delay = ctx.createDelay(2.0);
            delay.delayTime.value = 0.25;
            const ws = ctx.createWaveShaper();
            const conv = ctx.createConvolver();
            conv.buffer = ctx.createBuffer(1, 128, ctx.sampleRate);

            osc2.connect(delay).connect(ws).connect(conv).connect(comp).connect(ctx.destination);
            osc2.start();
            osc2.disconnect();
            delay.disconnect();
            ws.disconnect();
            conv.disconnect();

            // Test 5: StereoPannerNode
            if (typeof panner.pan.value !== "number") throw new Error("panner.pan.value missing");

            // Test 6: AudioContext lifecycle & state tracking
            // Turns to "running" on the next tick, so that a listener can be there for it.
            if (ctx.state !== "suspended") throw new Error("AudioContext initial state should be suspended, got: " + ctx.state);
            ctx.resume();
            if (ctx.state !== "running") throw new Error("AudioContext state after the first resume should be running, got: " + ctx.state);
            ctx.suspend();
            if (ctx.state !== "suspended") throw new Error("AudioContext state after suspend should be suspended, got: " + ctx.state);
            ctx.resume();
            if (ctx.state !== "running") throw new Error("AudioContext state after resume should be running, got: " + ctx.state);
            const closePromise = ctx.close();
            if (ctx.state !== "closed") throw new Error("AudioContext state after close should be closed, got: " + ctx.state);
            if (!(closePromise instanceof Promise)) throw new Error("close() must return a Promise");

            let threw = false;
            try { osc.connect(); } catch (e) { threw = e instanceof TypeError; }
            if (!threw) throw new Error("connect() with no destination should throw TypeError");
            threw = false;
            try { new AudioBuffer({ length: 0, sampleRate: 48000 }); } catch (e) { threw = e.name === "NotSupportedError"; }
            if (!threw) throw new Error("AudioBuffer with length 0 should throw NotSupportedError");

            return "SUCCESS";
        })()
    )JS";

    ev::CallResult res = bronze::eval::evalScript(script);
    if (res.thrown) {
        std::cerr << "eval threw: " << ev::toUtf8(res.value) << std::endl;
        std::exit(1);
    }
    TEST_CHECK(ev::toUtf8(res.value) == "SUCCESS");
}

// bro.ear: measure / compare / spectrogram from a compiled script, over every
// clip form (bare Float32Array, {samples, sampleRate, channels}, AudioBuffer,
// a path), plus the PNG it writes and the members of bro.ear it must keep.
static void test_ear_script() {
    std::cout << "[4/4] bro.ear via bronze eval..." << std::endl;

    namespace fs = std::filesystem;
#ifdef _WIN32
    const long long pid = static_cast<long long>(_getpid());
#else
    const long long pid = static_cast<long long>(getpid());
#endif
    const fs::path dir = fs::temp_directory_path() / ("broaudio_test_ear_" + std::to_string(pid));
    fs::create_directories(dir);
    const std::string wavPath = (dir / "tone.wav").generic_string();
    const std::string pngPath = (dir / "pair.png").generic_string();
    fs::remove(pngPath);
    {
        // 0.5 s stereo 660 Hz, decaying: the path form of a clip.
        const int rate = 44100, frames = rate / 2;
        std::vector<float> s(static_cast<size_t>(frames) * 2);
        for (int i = 0; i < frames; ++i) {
            const double t = static_cast<double>(i) / rate;
            const float v = static_cast<float>(0.5 * std::exp(-t / 0.2) * std::sin(2.0 * 3.141592653589793 * 660.0 * t));
            s[2 * i] = v;
            s[2 * i + 1] = v;
        }
        TEST_CHECK(broaudio::saveWav(wavPath.c_str(), s.data(), frames, 2, rate));
    }

    std::string script = R"JS(
        (function() {
            const ear = bro.ear;
            if (typeof ear.loadClap !== "function") throw new Error("installEar replaced bro.ear");
            for (const k of ["measure", "transcribe", "compare", "spectrogram", "loudness", "cochleagram"]) {
                if (typeof ear[k] !== "function") throw new Error("missing bro.ear." + k);
            }
            const sr = 48000;
            function tone(freq, tau, secs, amp, delay) {
                const n = Math.floor(secs * sr), d = Math.floor((delay || 0) * sr);
                const s = new Float32Array(n + d);
                for (let i = 0; i < n; i++) s[i + d] = amp * Math.exp(-i / sr / tau) * Math.sin(2 * Math.PI * freq * i / sr);
                return s;
            }
            const a = tone(440, 0.3, 1.5, 0.7);
            const m = ear.measure(a, { sampleRate: sr });
            if (!(m.tonality > 0.9)) throw new Error("sine tonality " + m.tonality);
            if (Math.abs(m.partials[0].freqHz - 440) > 2) throw new Error("partial " + m.partials[0].freqHz);
            if (!(m.partials[0].ringTime > 1)) throw new Error("ringTime " + m.partials[0].ringTime);
            if (typeof m.t60 !== "number" || Math.abs(m.t60 - 2.07) > 0.2) throw new Error("t60 " + m.t60);
            if (m.tailEnd !== "end" || m.noiseFloorDb !== null) throw new Error("tailEnd " + m.tailEnd + " " + m.noiseFloorDb);
            if (m.timeline.length !== 8) throw new Error("timeline " + m.timeline.length);
            if (m.ringing.count !== 1 || m.ringing.inharmonicity !== 0) throw new Error("ringing " + JSON.stringify(m.ringing));
            if (typeof m.lufs !== "number") throw new Error("lufs " + m.lufs);

            // Deterministic: the same report twice.
            if (JSON.stringify(ear.measure(a, { sampleRate: sr })) !== JSON.stringify(m)) throw new Error("measure not deterministic");

            // transcribe: two hits of the ringing tone, 0.5 s apart.
            const two = new Float32Array(sr * 2);
            const hit = tone(440, 0.05, 0.4, 0.7);
            two.set(hit, Math.floor(0.1 * sr));
            two.set(hit, Math.floor(0.6 * sr));
            const tr = ear.transcribe({ samples: two, sampleRate: sr });
            if (tr.sampleRate !== sr || tr.events.length !== 2) throw new Error("transcribe events " + tr.events.length);
            if (Math.abs(tr.events[1].onsetTime - 0.6) > 0.002) throw new Error("onset " + tr.events[1].onsetTime);
            if (tr.events[0].bands.length !== 9 || tr.events[0].bands[8].centerHz !== 16000) throw new Error("bands");
            if (!tr.events[0].bands.some((b) => b.t60 === null)) throw new Error("band t60 null");
            if (typeof tr.events[0].text !== "string" || tr.text.split("\n").length !== 3) throw new Error("text " + tr.text);
            if (ear.transcribe(new Float32Array(sr), { sampleRate: sr }).events.length !== 0) throw new Error("silence");

            // reference + check: a granite ball on concrete, checked against itself and against the tone.
            const phys = ear.reference({ material: "stone", floor: "concrete", radius: 0.15, speed: 2, duration: 0.3 });
            if (phys.contacts.length !== 1 || !(phys.contacts[0].duration > 0)) throw new Error("reference contact");
            if (phys.pressure.sampleRate !== 48000 || phys.pressure.samples.length !== 14400) throw new Error("reference clip");
            if (!(phys.modes.length > 0) || phys.material.name !== "granite") throw new Error("reference modes/material");
            if (typeof phys.text !== "string" || !Array.isArray(phys.notes)) throw new Error("reference text");
            const same = ear.check(phys.pressure, phys);
            if (same.audible !== 0) throw new Error("self check audible " + same.text);
            const off = ear.check(hit, phys, { sampleRate: sr });
            if (!(off.audible > 0) || !(off.findings.length > 0)) throw new Error("check found nothing");
            let badMaterial = false;
            try { ear.reference({ material: "unobtainium", radius: 0.1, speed: 1 }); } catch (e) { badMaterial = e instanceof TypeError; }
            if (!badMaterial) throw new Error("unknown material did not throw");

            // White noise, as a stereo {samples, sampleRate, channels} object.
            let seed = 1;
            const noise = new Float32Array(sr * 2);
            for (let i = 0; i < noise.length; i++) { seed = (seed * 1103515245 + 12345) % 2147483648; noise[i] = 0.2 * (seed / 1073741824 - 1); }
            const mn = ear.measure({ samples: noise, sampleRate: sr, channels: 2 });
            if (mn.channels !== 2 || Math.abs(mn.duration - 1) > 1e-9) throw new Error("channels/duration " + mn.channels + " " + mn.duration);
            if (!(mn.flatness > 0.7) || !(mn.tonality < 0.05)) throw new Error("noise " + mn.flatness + " " + mn.tonality);
            if (mn.t60 !== null && typeof mn.t60 !== "number") throw new Error("t60 type");

            // AudioBuffer and a path.
            const buf = new AudioBuffer({ length: a.length, numberOfChannels: 1, sampleRate: sr });
            buf.copyToChannel(a, 0);
            const mb = ear.measure(buf);
            if (mb.tonality !== m.tonality) throw new Error("AudioBuffer measure differs");
            const mp = ear.measure(WAV_PATH);
            if (mp.sampleRate !== 44100 || Math.abs(mp.partials[0].freqHz - 660) > 3) throw new Error("path measure " + mp.sampleRate + " " + (mp.partials[0] && mp.partials[0].freqHz));

            // compare.
            const ref = { samples: a, sampleRate: sr };
            const self = ear.compare(ref, ref);
            if (self.score !== 0) throw new Error("self score " + self.score);
            const shifted = ear.compare({ samples: tone(440, 0.3, 1.5, 0.35, 0.02), sampleRate: sr }, ref);
            if (!(shifted.score < 0.03) || Math.abs(shifted.offsetTime - 0.02) > 0.006) throw new Error("shifted " + JSON.stringify(shifted));
            const far = ear.compare({ samples: noise, sampleRate: sr }, ref);
            if (!(far.score > 0.5)) throw new Error("noise vs tone " + far.score);
            const w = ear.compare({ samples: noise, sampleRate: sr }, ref, { weights: { envelope: 0, spectrum: 0, tonality: 1 } });
            if (Math.abs(w.score - w.tonality) > 1e-12) throw new Error("weights ignored");

            // spectrogram, two clips stacked, written as a PNG.
            const img = ear.spectrogram([ref, { samples: noise, sampleRate: sr }], { width: 300, height: 120, labels: ["tone", "noise"], path: PNG_PATH });
            if (!(img.data instanceof Uint8ClampedArray)) throw new Error("data type");
            if (img.data.length !== img.width * img.height * 4) throw new Error("data size");
            if (img.panels.length !== 2 || img.panels[0].label !== "tone") throw new Error("panels " + JSON.stringify(img.panels));
            if (img.path !== PNG_PATH) throw new Error("path " + img.path);
            const again = ear.spectrogram([ref, { samples: noise, sampleRate: sr }], { width: 300, height: 120, labels: ["tone", "noise"] });
            for (let i = 0; i < img.data.length; i++) if (img.data[i] !== again.data[i]) throw new Error("spectrogram not deterministic at " + i);
            const side = ear.spectrogram([a, a], { sampleRate: sr, layout: "side", scale: "mel" });
            if (side.panels[0].y !== side.panels[1].y) throw new Error("side layout");

            // loudness (ISO 532-1) and cochleagram: a 1 kHz tone at 60 dB SPL in pascals.
            const pa = new Float32Array(sr);
            for (let i = 0; i < sr; i++) pa[i] = 0.02 * Math.SQRT2 * Math.sin(2 * Math.PI * 1000 * i / sr);
            const ld = ear.loudness(pa, { sampleRate: sr, timeSkip: 0.2 });
            if (Math.abs(ld.N - 4.02) > 0.2 || Math.abs(ld.LN - 60) > 1) throw new Error("loudness N " + ld.N + " LN " + ld.LN);
            if (ld.field !== "free" || ld.fullScaleDbSpl !== 94 || ld.timeStep !== 0.002) throw new Error("loudness fields");
            if (!(ld.specific instanceof Float32Array) || ld.specific.length !== 240) throw new Error("specific");
            if (ld.envelope.length !== 500 || ld.frames !== 500 || ld.thirdOctaveDb.length !== 28) throw new Error("envelope");
            if (!(ld.Nmax >= ld.N5) || !(ld.sharpness > 0.9 && ld.sharpness < 1.2)) throw new Error("Nmax/N5/S " + ld.Nmax + " " + ld.N5 + " " + ld.sharpness);
            if (ld.events.length !== 1 || ld.specificTime !== undefined || typeof ld.text !== "string") throw new Error("events/text");
            const louder = ear.loudness(pa, { sampleRate: sr, timeSkip: 0.2, fullScaleDbSpl: 104, specific: true, events: false });
            if (Math.abs(louder.N / ld.N - 2) > 0.15 || louder.specificTime.length !== 500 * 240 || louder.events.length !== 0) throw new Error("fullScaleDbSpl " + louder.N);
            if (ear.loudness(pa, { sampleRate: sr, field: "diffuse" }).field !== "diffuse") throw new Error("diffuse");
            const cg = ear.cochleagram([pa, ref], { sampleRate: sr, width: 200, labels: ["tone"], path: COCHLEA_PATH, timeScale: "log" });
            if (cg.data.length !== cg.width * cg.height * 4 || cg.panels.length !== 2 || cg.panels[0].label !== "tone") throw new Error("cochleagram");
            if (cg.path !== COCHLEA_PATH || !(cg.maxSpecific > 0) || !(cg.panels[0].Nmax > 0)) throw new Error("cochleagram fields");

            // Errors.
            function throwsType(f) { try { f(); } catch (e) { return e instanceof TypeError; } return false; }
            if (!throwsType(() => ear.loudness(pa, { sampleRate: sr, field: "open" }))) throw new Error("bad field");
            if (!throwsType(() => ear.cochleagram(pa, { sampleRate: sr, timeScale: "bark" }))) throw new Error("bad timeScale");
            if (!throwsType(() => ear.measure(new Float32Array(10)))) throw new Error("bare array without sampleRate");
            if (!throwsType(() => ear.measure(42))) throw new Error("number clip");
            if (!throwsType(() => ear.spectrogram(ref, { layout: "diagonal" }))) throw new Error("bad layout");
            let threw = false;
            try { ear.measure("no/such/file.wav"); } catch (e) { threw = true; }
            if (!threw) throw new Error("missing file did not throw");
            return "SUCCESS";
        })()
    )JS";
    auto replace = [&script](const std::string& key, const std::string& value) {
        for (size_t p; (p = script.find(key)) != std::string::npos;) script.replace(p, key.size(), "\"" + value + "\"");
    };
    replace("WAV_PATH", wavPath);
    replace("PNG_PATH", pngPath);
    const std::string cochleaPath = (dir / "cochlea.png").generic_string();
    fs::remove(cochleaPath);
    replace("COCHLEA_PATH", cochleaPath);

    // Another library's member of bro.ear, present before installEar runs.
    ev::CallResult pre = bronze::eval::evalScript("globalThis.bro = { ear: { loadClap: function () { return 1; } } }; 0");
    TEST_CHECK(!pre.thrown);
    broaudio::api::installEar();

    ev::CallResult res = bronze::eval::evalScript(script);
    if (res.thrown) {
        std::cerr << "eval threw: " << ev::toUtf8(res.value) << std::endl;
        std::exit(1);
    }
    TEST_CHECK(ev::toUtf8(res.value) == "SUCCESS");

    std::ifstream png(pngPath, std::ios::binary);
    TEST_CHECK(png.good());
    char sig[8] = {};
    png.read(sig, 8);
    TEST_CHECK(sig[0] == static_cast<char>(0x89) && sig[1] == 'P' && sig[2] == 'N' && sig[3] == 'G');
    TEST_CHECK(fs::file_size(cochleaPath) > 8);
}

static void test_verified_dsp_script() {
    std::cout << "[5] VerifiedDspNode & compileDspKernel..." << std::endl;
    ev::CallResult res = bronze::eval::evalScript(R"JS(
        (() => {
            const ctx = new AudioContext();
            if (typeof ctx.createVerifiedDspNode !== "function") {
                throw new Error("missing ctx.createVerifiedDspNode");
            }
            if (typeof bro.audio.compileDspKernel !== "function") {
                throw new Error("missing bro.audio.compileDspKernel");
            }

            // 1. Create a verified JS DSP node from a plain JS arrow function
            const dsp = ctx.createVerifiedDspNode(
                (sample, time, drive, mix) => {
                    "@kernel";
                    const shaped = Math.tanh(sample * drive + Math.sin(time * 440.0 * 6.2831853) * 0.25);
                    return sample * (1.0 - mix) + shaped * mix;
                },
                { maxAmp: 0.95 }
            );
            if (!dsp.verified || !dsp.zeroAllocProven || !dsp.nanSafeProven || !dsp.mirEquivProven) {
                throw new Error("DSP node failed formal verification flags");
            }
            if (dsp.hotSwapCount !== 1) {
                throw new Error("expected initial hotSwapCount === 1, got " + dsp.hotSwapCount);
            }
            dsp.setParam(0, 2.0);
            dsp.setParam(1, 1.0);
            dsp.connect(ctx.destination);

            const inBlock = new Float32Array(64);
            for (let i = 0; i < 64; i++) inBlock[i] = 0.5;
            const outBlock = dsp.processBlock(inBlock, 48000, 0.0);
            if (!(outBlock instanceof Float32Array) || outBlock.length !== 64) {
                throw new Error("processBlock did not return Float32Array(64)");
            }
            for (let i = 0; i < 64; i++) {
                if (!Number.isFinite(outBlock[i]) || Math.abs(outBlock[i]) > 0.95001) {
                    throw new Error("output sample out of verified [-maxAmp, +maxAmp] bounds: " + outBlock[i]);
                }
            }

            // 2. Live lock-free hot-swap to a new kernel (div-by-zero test for speaker protection)
            const swappedOk = dsp.hotSwap((sample) => sample / 0.0);
            if (!swappedOk || dsp.hotSwapCount !== 2) {
                throw new Error("hotSwap failed or did not increment hotSwapCount");
            }
            if (Math.abs(dsp.evalSample(1.0, 0.0) - 0.95) > 1e-4) {
                throw new Error("+Inf was not clamped to +maxAmp (0.95)");
            }
            if (Math.abs(dsp.evalSample(-1.0, 0.0) + 0.95) > 1e-4) {
                throw new Error("-Inf was not clamped to -maxAmp (-0.95)");
            }
            if (dsp.evalSample(0.0, 0.0) !== 0.0) {
                throw new Error("0.0 / 0.0 (NaN) was not sanitized to 0.0");
            }

            // 3. Reject unsafe JS kernels containing heap allocations or unbounded loops
            let allocThrew = false;
            try {
                ctx.createVerifiedDspNode("(sample) => { const a = new Float32Array(8); return sample; }");
            } catch (e) {
                allocThrew = true;
            }
            if (!allocThrew) {
                throw new Error("createVerifiedDspNode did not reject heap allocation");
            }

            const badSwap = dsp.hotSwap("(sample) => { while (sample > 0) {} return sample; }");
            if (badSwap !== false || dsp.hotSwapCount !== 2) {
                throw new Error("hotSwap should reject unbounded loop and keep previous kernel active");
            }

            // 4. bro.audio.compileDspKernel standalone descriptor
            const compiled = bro.audio.compileDspKernel("(sample, time, gain) => sample * gain", { maxAmp: 0.8 });
            if (!compiled.ok || !compiled.verified || !compiled.nanSafeProven) {
                throw new Error("bro.audio.compileDspKernel failed");
            }
            if (Math.abs(compiled.evalSample(0.5, 0.0, 1.0) - 0.5) > 1e-5) {
                throw new Error("compiled.evalSample mismatch");
            }

            dsp.disconnect();
            return "SUCCESS";
        })()
    )JS");
    if (res.thrown) {
        std::cerr << "verified DSP eval threw: " << ev::toUtf8(res.value) << std::endl;
        std::exit(1);
    }
    TEST_CHECK(ev::toUtf8(res.value) == "SUCCESS");
}

int main() {
    std::cout << "Running broaudio API test..." << std::endl;

    ev::Realm* realm = ev::createRealm();
    {
        ev::RealmScope scope(realm);
        broaudio::api::installAudio();
        test_mounts();
        test_context_direct();
        test_graph_script();
        test_verified_dsp_script();
        test_ear_script();

        broaudio::api::installMic();
        ev::CallResult micStart = bronze::eval::evalScript(R"JS(
            bro.mic.start({ live: false, chunkFrames: 160, samples: true, onChunk: function(c) {} });
            bro.mic.isActive();
        )JS");
        TEST_CHECK(!micStart.thrown && ev::toBool(micStart.value));
    }
    broaudio::api::shutdownAudio();
    ev::destroyRealm(realm);

    // Second realm on the same thread: verify AudioBuffer & SynthGraph.render()
    // work across sequential realms and bro.mic was cleanly reset by shutdownAudio().
    ev::Realm* realm2 = ev::createRealm();
    {
        ev::RealmScope scope(realm2);
        broaudio::api::installSynthGraph();
        ev::CallResult sgRes = bronze::eval::evalScript(R"JS(
            const g = new SynthGraph({
                nodes: {
                    o: { type: "osc", wave: "sine", freq: 440, gain: "e" },
                    e: { type: "env", attack: 0.001, decay: 0.02, sustain: 0, release: 0.005 }
                },
                output: "o"
            });
            const b = g.render({ seed: 1, sampleRate: 48000 });
            if (!(b instanceof AudioBuffer)) throw new Error("SynthGraph.render not instanceof AudioBuffer in realm2");
            if (b.getChannelData(0).length !== b.length) throw new Error("getChannelData failed in realm2");
            "OK";
        )JS");
        if (sgRes.thrown) {
            std::cerr << "realm2 SynthGraph eval threw: " << ev::toUtf8(sgRes.value) << std::endl;
            std::exit(1);
        }
        TEST_CHECK(ev::toUtf8(sgRes.value) == "OK");

        broaudio::api::installAudio();
        broaudio::api::installMic();
        ev::CallResult micCheck = bronze::eval::evalScript(R"JS(
            if (bro.mic.isActive()) throw new Error("bro.mic still active after shutdownAudio()");
            const buf = new AudioBuffer({ length: 32, numberOfChannels: 1, sampleRate: 48000 });
            if (!(buf instanceof AudioBuffer) || buf.getChannelData(0).length !== 32) {
                throw new Error("AudioBuffer broken in realm2");
            }
            "OK";
        )JS");
        if (micCheck.thrown) {
            std::cerr << "realm2 AudioBuffer/mic eval threw: " << ev::toUtf8(micCheck.value) << std::endl;
            std::exit(1);
        }
        TEST_CHECK(ev::toUtf8(micCheck.value) == "OK");
    }
    broaudio::api::shutdownAudio();
    ev::destroyRealm(realm2);

    std::cout << "All broaudio API tests passed!" << std::endl;
    return 0;
}
