// AudioWorkletNodes in a graph: the same sound live and offline, among ordinary
// nodes, in a cycle, with a param; messages both ways; and on a device of its
// own pace, a graph going over to the worklet's thread and back without a break.

#include "api.h"
#include "embed/embed.h"
#include "eval/eval.h"
#include "broaudio/audio_worklet_host.h"
#include "broaudio/engine.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

namespace ev = bronze::embed;
using Value = bronze::Value;

// The least a host can be: modules are data: URLs, messages are JSON.
struct JsonMessage final : broaudio::api::WorkletMessage {
    std::string text;
};

static Value json(const char* fn, Value v) {
    const ev::Persistent arg(v);
    const ev::Persistent object(ev::globalValue("JSON").value);
    const Value a = arg.get();
    return ev::call(ev::getProperty(object.get(), fn), object.get(), std::span<const Value>(&a, 1)).value;
}

class TestHost final : public broaudio::api::AudioWorkletHost {
public:
    bool load(const std::string& url, broaudio::api::WorkletModule& out, std::string& error) override {
        const std::string prefix = "data:text/javascript,";
        if (url.rfind(prefix, 0) != 0) {
            error = "no such module";
            return false;
        }
        out = {url, url.substr(prefix.size()), true};
        return true;
    }
    std::shared_ptr<void> page() override { return nullptr; }
    void enterRealm(const std::shared_ptr<void>&) override {
        realm_ = ev::createRealm();
        ev::enterRealm(realm_);
    }
    ev::CallResult run(const broaudio::api::WorkletModule& m) override {
        return bronze::eval::evalScript("(function () {" + m.code + "\n})()");
    }
    void leaveRealm() override {
        ev::exitRealm();
        ev::destroyRealm(realm_);
    }
    std::shared_ptr<broaudio::api::WorkletMessage> serialize(Value v, std::span<const Value>) override {
        auto m = std::make_shared<JsonMessage>();
        m->text = ev::toUtf8(json("stringify", v));
        return m;
    }
    Value deserialize(const broaudio::api::WorkletMessage& m) override {
        return json("parse", ev::fromUtf8(static_cast<const JsonMessage&>(m).text));
    }
    void report(Value thrown, const char* where) override {
        std::cerr << where << ": " << ev::toUtf8(thrown) << std::endl;
        std::exit(1);
    }
    void wake() override {}

private:
    static thread_local ev::Realm* realm_;  // each worklet has its thread
};

thread_local ev::Realm* TestHost::realm_ = nullptr;

static const char* kPrelude = R"JS(
    globalThis.expect = function (cond, what) { if (!cond) throw new Error(what); };
    globalThis.RESULT = 'pending';
    globalThis.MODULE = 'data:text/javascript,' + `
        registerProcessor('scale', class extends AudioWorkletProcessor {
            static get parameterDescriptors() { return [{ name: 'by', defaultValue: 1 }]; }
            constructor(options) {
                super();
                this.sign = options.processorOptions ? options.processorOptions.sign : 1;
                this.port.onmessage = (e) => { this.sign = e.data.sign; this.port.postMessage({ was: e.data.sign, at: currentFrame }); };
            }
            process(inputs, outputs, { by }) {
                const from = inputs[0], to = outputs[0];
                for (let c = 0; c < to.length; c++) for (let i = 0; i < 128; i++)
                    to[c][i] = from[c] ? from[c][i] * this.sign * (by.length > 1 ? by[i] : by[0]) : 0;
                return true;
            }
        });
        registerProcessor('clock', class extends AudioWorkletProcessor {
            process(inputs, outputs) { outputs[0][0].fill(currentFrame); return true; }
        });
        registerProcessor('throws', class extends AudioWorkletProcessor {
            process() { throw new Error('on purpose'); }
        });`;
)JS";

static std::string evaluate(const std::string& script) {
    ev::CallResult r = bronze::eval::evalScript(script);
    if (r.thrown) {
        std::cerr << "threw: " << ev::toUtf8(r.value) << std::endl;
        std::exit(1);
    }
    return ev::toUtf8(r.value);
}

static void run(const char* label, bool device, const std::string& body) {
    std::cout << "  " << label << "..." << std::endl;
    broaudio::Engine engine;
    broaudio::AudioDeviceConfig config;
    config.backend = broaudio::AudioApi::Null;
    if (!(device ? engine.init(config) : engine.initHeadless())) std::exit(1);
    broaudio::api::setAudioEngine(&engine);
    ev::Realm* realm = ev::createRealm();
    {
        ev::RealmScope scope(realm);
        broaudio::api::installAudio();
        evaluate(kPrelude);
        evaluate("(async () => {" + body + "})().then(() => { RESULT = 'SUCCESS'; }, (e) => { RESULT = String(e); });");
        // A page's frames: each tick settles modules and delivers messages.
        std::string result = "pending";
        for (int i = 0; i < 2000 && result == "pending"; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            broaudio::api::tickAsyncJobs();
            for (int k = 0; k < 64 && ev::microtasksPending(); ++k) ev::drainMicrotasks();
            result = evaluate("globalThis.onTick && onTick(); RESULT");
        }
        if (result != "SUCCESS") {
            std::cerr << label << ": " << result << evaluate("globalThis.STEP ? ', at ' + STEP : ''") << std::endl;
            std::exit(1);
        }
        broaudio::api::shutdownAudio();
    }
    ev::destroyRealm(realm);
    broaudio::api::setAudioEngine(nullptr);
    engine.shutdown();
}

int main() {
    std::cout << "Running broaudio API worklet tests..." << std::endl;
    broaudio::api::setAudioWorkletHost(std::make_shared<TestHost>());

    run("one graph with worklets, live and offline", false, R"JS(
        const frames = 9000, build = async (c) => {
            await c.audioWorklet.addModule(MODULE);
            const o = c.createOscillator(), sweep = c.createOscillator(), f = c.createBiquadFilter(), d = c.createDelay(1);
            const a = new AudioWorkletNode(c, 'scale', { processorOptions: { sign: -1 } }), loop = new AudioWorkletNode(c, 'scale');
            sweep.frequency.value = 30; sweep.connect(a.parameters.get('by'));
            loop.parameters.get('by').value = 0.5; d.delayTime.value = 0.011;
            o.connect(a).connect(f).connect(d).connect(loop).connect(d);
            f.connect(c.destination); d.connect(c.destination);
            o.start(); sweep.start();
        };
        const off = new OfflineAudioContext(2, frames, 48000);
        await build(off);
        const want = (await off.startRendering()).getChannelData(0);
        const timed = new OfflineAudioContext(1, 512, 48000);
        await timed.audioWorklet.addModule(MODULE);
        new AudioWorkletNode(timed, 'clock', { numberOfInputs: 0 }).connect(timed.destination);
        const clock = (await timed.startRendering()).getChannelData(0);
        for (let i = 0; i < 512; i++) expect(clock[i] === i - i % 128, 'currentFrame at ' + i + ': ' + clock[i]);
        const ctx = new AudioContext();
        ctx.setLimiterEnabled(false);
        await build(ctx);
        expect(ctx.currentTime === 0, 'nothing rendered yet');
        ctx.startRecording({ channels: 2, seconds: 1 });
        for (let at = 0; at < frames; at += 450) ctx.renderBlock(450);
        const got = ctx.stopRecording();
        let loudest = 0;
        for (let i = 0; i < frames; i++) {
            loudest = Math.max(loudest, Math.abs(want[i]));
            // (Halved by the master gain.)
            if (Math.abs(got[2 * i] / 0.5 - want[i]) > 1e-6) throw new Error('frame ' + i + ': live ' + got[2 * i] / 0.5 + ', offline ' + want[i]);
        }
        expect(loudest > 0.5, 'silent: ' + loudest);
        await ctx.close();
    )JS");

    run("ports before their handlers, and errors with a place", false, R"JS(
        const c = new OfflineAudioContext(1, 256, 48000);
        expect(c.audioWorklet.port instanceof MessagePort, 'a port before addModule()');
        await c.audioWorklet.addModule(MODULE);
        const w = new AudioWorkletNode(c, 'scale');
        w.port.postMessage({ sign: 3 });
        await new Promise((done) => { let n = 0; globalThis.onTick = () => { if (++n === 20) { globalThis.onTick = null; done(); } }; });
        // From here on nothing but the port holds what waits for it.
        globalThis.STEP = 'start()';
        const said = await new Promise((done) => { w.port.addEventListener('message', (e) => done(e.data)); w.port.start(); });
        expect(said.was === 3, 'kept until start(): ' + JSON.stringify(said));
        globalThis.STEP = 'onmessage';
        const v = new AudioWorkletNode(c, 'scale');
        for (let sign = 4; sign < 12; sign++) {
            v.port.postMessage({ sign });
            const { was } = await new Promise((done) => { v.port.onmessage = (e) => done(e.data); });
            expect(was === sign, 'answered: ' + was + ' to ' + sign);
        }
        globalThis.STEP = 'onmessage, late';
        const u = new AudioWorkletNode(c, 'scale');
        u.port.postMessage({ sign: 5 });
        await new Promise((done) => { let n = 0; globalThis.onTick = () => { if (++n === 20) { globalThis.onTick = null; done(); } }; });
        const late = await new Promise((done) => { u.port.onmessage = (e) => done(e.data); });
        expect(late.was === 5 && typeof u.port.onmessage === 'function', 'late: ' + late.was);
        globalThis.STEP = 'rendering';
        const bad = new AudioWorkletNode(c, 'throws');
        const failed = new Promise((done) => { bad.onprocessorerror = done; });
        bad.connect(c.destination);
        await c.startRendering();
        globalThis.STEP = 'onprocessorerror';
        const e = await failed;
        expect(e.message === 'Error: on purpose' && e.lineno > 0 && e.colno > 0, e.message + ' at ' + e.lineno + ':' + e.colno);
    )JS");

    run("on a device: messages, and over to the worklet's thread and back", true, R"JS(
        const ctx = new AudioContext();
        ctx.setLimiterEnabled(false);
        const until = (t) => new Promise((done) => { globalThis.onTick = () => { if (ctx.currentTime >= t) { globalThis.onTick = null; done(); } }; });
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.frequency.value = 200; g.gain.value = 0.5;
        o.connect(g).connect(ctx.destination); o.start();
        await ctx.audioWorklet.addModule(MODULE);
        await until(0.2);
        ctx.startRecording({ channels: 1, seconds: 4 });
        await until(ctx.currentTime + 0.1);
        // Beside the tone and unheard: the whole graph goes over to its thread.
        const w = new AudioWorkletNode(ctx, 'scale');
        const answer = new Promise((done) => { w.port.onmessage = (e) => done(e.data); });
        ctx.createConstantSource().connect(w);
        w.port.postMessage({ sign: 3 });
        const said = await answer;
        expect(said.was === 3, 'the answer: ' + JSON.stringify(said));
        await until(ctx.currentTime + 0.4);
        const d = ctx.stopRecording();
        // 200 Hz at a quarter of full scale, its slope never changing by over 0.25 (2 pi 200 / 48000)^2.
        let worst = 0, where = 0, loudest = 0;
        for (let i = 1200; i < d.length - 1; i++) {
            const bend = Math.abs(d[i + 1] - 2 * d[i] + d[i - 1]);
            if (bend > worst) { worst = bend; where = i; }
            loudest = Math.max(loudest, Math.abs(d[i]));
        }
        expect(loudest > 0.2, 'heard: ' + loudest);
        expect(worst < 0.001, 'a break of ' + worst + ' at frame ' + where + ' of ' + d.length);
        await ctx.close();
    )JS");

    std::cout << "All broaudio API worklet tests passed!" << std::endl;
    return 0;
}
