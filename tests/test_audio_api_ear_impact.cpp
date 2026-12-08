// bro.ear.readImpact through the JS binding (src/api/host_audio_ear_impact.cpp),
// with the reader shipped in data/: a simulated drop reads as quantities in
// natural units inside their intervals, near the drop's radius; speed and
// energy appear only with a trusted level; a silent clip reads as not ok; a
// missing reader file and a bad option throw.

#include "api.h"
#include "embed/embed.h"
#include "eval/eval.h"
#include "broaudio/engine.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace ev = bronze::embed;

#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED: " #cond " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)

static void runScript(const char* label, const std::string& script) {
    std::cout << "  " << label << "..." << std::endl;
    ev::CallResult res = bronze::eval::evalScript(script);
    const std::string r = ev::toUtf8(res.value);
    if (res.thrown || r.rfind("SUCCESS", 0) != 0) {
        std::cerr << label << (res.thrown ? " threw: " : " returned: ") << r << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "Running broaudio API ear.readImpact tests..." << std::endl;
    broaudio::Engine engine;
    TEST_CHECK(engine.initHeadless());
    broaudio::api::setAudioEngine(&engine);
    ev::Realm* realm = ev::createRealm();
    {
        ev::RealmScope scope(realm);
        broaudio::api::installAudio();
        broaudio::api::installEar();
        runScript("readImpact on a simulated drop", R"JS((function() {
            function expect(cond, what) { if (!cond) throw new Error(what); }
            function throws(fn, kind, part, what) {
                let err = null;
                try { fn(); } catch (e) { err = e; }
                expect(err !== null && err instanceof kind && err.message.indexOf(part) >= 0,
                       what + ": " + (err ? err.message : "did not throw"));
            }
            const ref = bro.ear.reference({ material: "steel", radius: 0.03, speed: 2, duration: 0.5, maxModes: 40 });
            const r = bro.ear.readImpact(ref.pressure);
            expect(r.ok && !r.levelUsed, "ok, level not used");
            expect(r.misfitPercentile >= 0 && r.misfitPercentile <= 100, "misfit " + r.misfitPercentile);
            const names = ["lowestModeHz", "contactTime", "radius", "waveSpeed", "lossFactor", "youngPa", "mass",
                           "restitution", "ringingShare"];
            for (const n of names) {
                const q = r.quantities[n];
                expect(q && q.low <= q.value && q.value <= q.high, n + " " + JSON.stringify(q));
            }
            expect(r.quantities.speed === undefined && r.quantities.energy === undefined, "no speed without level");
            expect(r.quantities.radius.value > 0.01 && r.quantities.radius.value < 0.09,
                   "radius " + r.quantities.radius.value);
            expect(r.labels.length === 11 && r.labels[0].label === "logLowestMode", "labels");
            expect(typeof r.text === "string" && r.text.indexOf("radius") >= 0, "text");

            const t = bro.ear.readImpact(ref.pressure, { levelTrusted: true });
            expect(t.levelUsed && t.quantities.speed && t.quantities.energy, "speed and energy with a trusted level");
            expect(t.quantities.speed.value > 0.5 && t.quantities.speed.value < 8, "speed " + t.quantities.speed.value);

            const silent = bro.ear.readImpact({ samples: new Float32Array(4800), sampleRate: 48000 });
            expect(!silent.ok && silent.levelDb === null, "silence is not ok");
            throws(() => bro.ear.readImpact(ref.pressure, { weights: "/no/such/reader.bin" }), RangeError,
                   "cannot read", "missing weights");
            throws(() => bro.ear.readImpact(ref.pressure, { weights: 3 }), TypeError, "weights", "bad weights");
            throws(() => bro.ear.readImpact(), TypeError, "clip", "no clip");
            return "SUCCESS";
        })())JS");
        broaudio::api::shutdownAudio();
    }
    ev::destroyRealm(realm);
    engine.shutdown();
    std::cout << "All broaudio API ear.readImpact tests passed!" << std::endl;
    return 0;
}
