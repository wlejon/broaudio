// What a script asks of Web Audio's nodes: the options given to a constructor
// are the node's, what a member cannot take throws, an automation follows the
// specification's rules, and an offline source says when it has ended.

#include "api.h"
#include "embed/embed.h"
#include "eval/eval.h"
#include "broaudio/engine.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace ev = bronze::embed;
using Value = bronze::Value;

static const char* kPrelude = R"JS(
    globalThis.expect = function (cond, what) { if (!cond) throw new Error(what); };
    globalThis.throws = function (fn, name, what) {
        let got = 'nothing';
        try { fn(); } catch (e) { got = e.name; }
        expect(got === name, what + ' threw ' + got + ', not ' + name);
    };
    globalThis.near = function (a, b, what) { expect(Math.abs(a - b) < 1e-4, what + ': ' + a + ', not ' + b); };
    globalThis.RATE = 48000;
    globalThis.ones = function (n) { const b = new AudioBuffer({ length: n, sampleRate: RATE }); b.getChannelData(0).fill(1); return b; };
    globalThis.render = async function (build, frames = 512) {
        const c = new OfflineAudioContext(1, frames, RATE);
        build(c);
        return (await c.startRendering()).getChannelData(0);
    };
)JS";

static void run(const char* name, const std::string& script) {
    std::cout << "  " << name << "..." << std::endl;
    ev::Realm* realm = ev::createRealm();
    std::string result;
    {
        ev::RealmScope scope(realm);
        broaudio::api::installAudio();
        ev::CallResult res = bronze::eval::evalScript(kPrelude);
        if (!res.thrown) {
            res = bronze::eval::evalScript("globalThis.RESULT = 'pending'; (async () => {" + script +
                                           "})().then(() => { RESULT = 'ok'; }, (e) => { RESULT = String(e); });");
        }
        if (res.thrown) {
            result = ev::toUtf8(res.value);
        } else {
            for (int i = 0; i < 100 && ev::microtasksPending(); ++i) ev::drainMicrotasks();
            result = ev::toUtf8(ev::globalValue("RESULT").value);
        }
        broaudio::api::shutdownAudio();
    }
    ev::destroyRealm(realm);
    if (result != "ok") {
        std::cerr << name << ": " << result << std::endl;
        std::exit(1);
    }
}

static void test_options() {
    run("the options of a constructor", R"JS(
        const c = new OfflineAudioContext(1, 512, RATE);
        for (const [node, options] of [
            [AudioBufferSourceNode, { loop: true, loopStart: 0.25, loopEnd: 0.5, channelCount: 1 }],
            [BiquadFilterNode, { type: 'highpass', channelCountMode: 'explicit' }],
            [OscillatorNode, { type: 'square' }], [WaveShaperNode, { oversample: '2x' }],
            [PannerNode, { panningModel: 'HRTF', distanceModel: 'linear', refDistance: 3, coneOuterGain: 0.5 }],
            [AnalyserNode, { fftSize: 64, smoothingTimeConstant: 0.5 }], [GainNode, { channelInterpretation: 'discrete' }]]) {
            const n = new node(c, options);
            for (const [k, v] of Object.entries(options)) {
                expect(n[k] === v, node.name + '.' + k + ': ' + n[k]);
                expect(!Object.hasOwn(n, k), node.name + '.' + k + ' hides the member');
            }
        }
        expect(new GainNode(c, { gain: 0.25 }).gain.value === 0.25, 'gain');
        const buffer = ones(100);
        let got = await render((c) => { const s = new AudioBufferSourceNode(c, { buffer }); s.connect(c.destination); s.start(); });
        expect(got[0] === 1 && got[99] === 1 && got[100] === 0, 'a buffer given to the constructor plays');
        got = await render((c) => { const s = new AudioBufferSourceNode(c, { buffer, loop: true }); s.connect(c.destination); s.start(); });
        expect(got[511] === 1, 'and loops');
        throws(() => new BiquadFilterNode(c, { type: 'none' }), 'TypeError', 'no such type');
        throws(() => new GainNode(c, 42), 'TypeError', 'options that are a number');
        throws(() => new GainNode(c, { gain: NaN }), 'TypeError', 'a gain of NaN');
        throws(() => new GainNode(c, { channelCount: 0 }), 'NotSupportedError', 'no channels');
        throws(() => new AnalyserNode(c, { fftSize: 42 }), 'IndexSizeError', 'an fftSize of 42');
    )JS");
}

static void test_params() {
    run("the calls of a param", R"JS(
        const g = new OfflineAudioContext(1, 512, RATE).createGain().gain;
        throws(() => g.setValueAtTime(NaN, 0), 'TypeError', 'a value of NaN');
        throws(() => g.setValueAtTime(1), 'TypeError', 'no time');
        throws(() => g.setValueAtTime(1, -1), 'RangeError', 'a negative time');
        throws(() => g.exponentialRampToValueAtTime(0, 1), 'RangeError', 'a ramp to 0');
        throws(() => g.setValueCurveAtTime([1], 0, 1), 'InvalidStateError', 'a curve of one value');
        throws(() => { g.value = Infinity; }, 'TypeError', 'a value of Infinity');
        g.setValueCurveAtTime([0, 1], 1, 1);
        throws(() => g.setValueAtTime(1, 1.5), 'NotSupportedError', 'a point inside a curve');
        throws(() => g.setValueCurveAtTime([0, 1], 0.5, 1), 'NotSupportedError', 'curves that overlap');
        g.setValueAtTime(1, 2);

        const steady = (build) => render((c) => { const s = c.createConstantSource(); build(s.offset); s.connect(c.destination); s.start(); }, 1024);
        const at = (f) => f / RATE;
        let v = await steady((p) => { p.setValueAtTime(1, 0); p.linearRampToValueAtTime(2, at(512)); p.cancelAndHoldAtTime(at(256)); });
        near(v[128], 1.25, 'a held ramp on its way'); near(v[256], 1.5, 'where it is held'); near(v[1000], 1.5, 'and after');
        v = await steady((p) => { p.setValueAtTime(0.5, 0); p.setValueCurveAtTime([1, 2], at(128), at(512)); p.cancelScheduledValues(at(256)); });
        near(v[300], 0.5, 'a cancelled curve');
        v = await steady((p) => { p.setValueAtTime(-1, 0); p.exponentialRampToValueAtTime(1, at(512)); });
        near(v[256], -1, 'an exponential ramp between two signs stays'); near(v[512], 1, 'then jumps');
        v = await steady((p) => { p.setValueAtTime(3, at(512)); p.value = 2; });
        near(v[100], 2, 'value set'); near(v[600], 3, 'leaves what is to come');
    )JS");
}

static void test_ended() {
    run("ended, offline", R"JS(
        const heard = [], c = new OfflineAudioContext(1, 1024, RATE);
        const say = (what, n) => { n.onended = () => heard.push(what); return n; };
        const a = say('constant', c.createConstantSource()); a.connect(c.destination); a.start(); a.stop(256 / RATE);
        const b = say('buffer', new AudioBufferSourceNode(c, { buffer: ones(300) })); b.connect(c.destination); b.start();
        say('unconnected', c.createOscillator()).start(); say('longer', c.createOscillator()).start();
        const none = say('no buffer', c.createBufferSource()); none.connect(c.destination); none.start();
        await c.startRendering();
        await new Promise((done) => { let n = 20; const step = () => --n ? Promise.resolve().then(step) : done(); step(); });
        expect(heard.sort().join() === 'buffer,constant,no buffer', 'ended: ' + heard);
    )JS");
}

static void test_backwards() {
    run("a buffer played backwards", R"JS(
        const buffer = new AudioBuffer({ length: 8, sampleRate: RATE });
        buffer.copyToChannel(new Float32Array([0, 1, 2, 3, 4, 5, 6, 7]), 0);
        const play = (options, offset) => render((c) => {
            const s = new AudioBufferSourceNode(c, { buffer, ...options }); s.connect(c.destination); s.start(0, offset / RATE);
        });
        let v = await play({ playbackRate: -1 }, 5);
        expect(Array.from(v.subarray(0, 8)).join() === '5,4,3,2,1,0,0,0', 'once: ' + v.subarray(0, 8));
        v = await play({ playbackRate: -1, loop: true, loopStart: 2 / RATE, loopEnd: 6 / RATE }, 4);
        expect(Array.from(v.subarray(0, 8)).join() === '4,3,2,5,4,3,2,5', 'round: ' + v.subarray(0, 8));
    )JS");
}

int main() {
    std::cout << "Running broaudio API node tests..." << std::endl;
    broaudio::Engine engine;
    if (!engine.initHeadless()) return 1;
    broaudio::api::setAudioEngine(&engine);
    test_options();
    test_params();
    test_ended();
    test_backwards();
    engine.shutdown();
    std::cout << "All broaudio API node tests passed!" << std::endl;
    return 0;
}
