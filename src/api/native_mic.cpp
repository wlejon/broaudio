#include "api.h"
#include "host_audio_internal.h"
#include "object_builder.h"

#include "embed/embed_access.h"

#include <broaudio/capture_gate.h>
#include <broaudio/engine.h>
#include <broaudio/audio_system.h>
#include <broaudio/mic_tap.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace broaudio::api {

namespace {

constexpr int kMicRing = 4096;
// Sample-ring budget in floats (64 MB). A large chunkFrames gets fewer sample
// slots rather than a kMicRing * chunkFrames allocation (16 GB at the cap).
constexpr size_t kSampleRingBudget = size_t{1} << 24;

// Relaxed element access for the PCM ring. std::atomic_ref where the library
// has it; Apple's libc++ only ships it from Xcode 16, so older ones use the
// builtins atomic_ref is itself built on (MSVC's STL always has atomic_ref).
inline void relaxedStore(float& dst, float v) {
#if defined(__cpp_lib_atomic_ref)
    std::atomic_ref<float>(dst).store(v, std::memory_order_relaxed);
#else
    __atomic_store(&dst, &v, __ATOMIC_RELAXED);
#endif
}

inline float relaxedLoad(const float& src) {
#if defined(__cpp_lib_atomic_ref)
    return std::atomic_ref<float>(const_cast<float&>(src)).load(std::memory_order_relaxed);
#else
    float v;
    __atomic_load(&src, &v, __ATOMIC_RELAXED);
    return v;
#endif
}

// One bro.mic.start()'s ring, shared by the main thread and the tap callback.
// The callback owns a reference, so a callback still running on the audio
// thread after removeMicTap (the tap list is reclaimed by QSBR, not
// synchronously) writes into the session it started with — never into a
// freed ring or one resized by a restart.
//
// Each chunk slot is a seqlock whose sequence encodes the chunk index: the
// writer publishes 2*idx+1 while writing chunk idx and 2*idx+2 when done. A
// reader of chunk i expects exactly 2*i+2 before and after its copy; any other
// value means the writer lapped the slot (it only moves forward), so chunk i
// is gone and a retry would only yield a newer chunk under i's index — the
// chunk counts as dropped instead. PCM is copied element-wise through
// relaxed atomic_ref accesses, so the overlap a lap can cause is not a data
// race. The audio thread never waits.
struct MicSession {
    MicSession(int chunkFrames_, bool wantSamples_)
        : chunkFrames(chunkFrames_), wantSamples(wantSamples_ && chunkFrames_ > 0)
    {
        if (wantSamples) {
            const size_t cf = static_cast<size_t>(chunkFrames);
            sampleSlots = static_cast<int>(std::min<size_t>(
                kMicRing, std::max<size_t>(8, kSampleRingBudget / cf)));
            sampleRing.assign(static_cast<size_t>(sampleSlots) * cf, 0.0f);
            sampleSeq = std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(sampleSlots));
        }
    }

    const int chunkFrames;
    const bool wantSamples;
    // The sample ring can have fewer slots than the level ring, so it has
    // its own sequence per slot, on the same protocol.
    int sampleSlots = 0;

    std::atomic<uint64_t> slotSeq[kMicRing]{};
    std::atomic<int> peakRingX10000[kMicRing]{};
    std::atomic<int> rmsRingX10000[kMicRing]{};
    std::unique_ptr<std::atomic<uint64_t>[]> sampleSeq;  // value-initialized: 0
    std::vector<float> sampleRing;
    std::atomic<uint64_t> writeCount{0};

    // Main thread only.
    uint64_t lastFired = 0;
    uint64_t dropped = 0;

    // Audio thread (the tap callback) only: the single writer.
    void write(const float* s, int n) {
        float peak = 0.0f, sumSq = 0.0f;
        for (int i = 0; i < n; ++i) {
            float absVal = std::fabs(s[i]);
            if (absVal > peak) peak = absVal;
            sumSq += s[i] * s[i];
        }
        float rms = std::sqrt(sumSq / static_cast<float>(n));

        const uint64_t idx = writeCount.load(std::memory_order_relaxed);
        const int slot = static_cast<int>(idx % kMicRing);
        const size_t sslot = wantSamples ? static_cast<size_t>(idx % static_cast<uint64_t>(sampleSlots)) : 0;
        slotSeq[slot].store(2 * idx + 1, std::memory_order_relaxed);
        if (wantSamples) sampleSeq[sslot].store(2 * idx + 1, std::memory_order_relaxed);
        // Orders the odd stores before every payload store below.
        std::atomic_thread_fence(std::memory_order_release);
        peakRingX10000[slot].store(static_cast<int>(peak * 10000.0f), std::memory_order_relaxed);
        rmsRingX10000[slot].store(static_cast<int>(rms * 10000.0f), std::memory_order_relaxed);
        if (wantSamples) {
            const int cf = chunkFrames;
            const int m = n < cf ? n : cf;
            float* dst = sampleRing.data() + sslot * static_cast<size_t>(cf);
            for (int k = 0; k < m; ++k)
                relaxedStore(dst[k], s[k]);
            for (int k = m; k < cf; ++k)
                relaxedStore(dst[k], 0.0f);
            sampleSeq[sslot].store(2 * idx + 2, std::memory_order_release);
        }
        slotSeq[slot].store(2 * idx + 2, std::memory_order_release);
        writeCount.store(idx + 1, std::memory_order_release);
    }

    // Main thread: read chunk i (i < an acquire-loaded writeCount). False when
    // the writer has lapped it. `samples` is filled only when wantSamples.
    bool read(uint64_t i, int& peak, int& rms, std::vector<float>& samples) const {
        const int slot = static_cast<int>(i % kMicRing);
        const size_t sslot = wantSamples ? static_cast<size_t>(i % static_cast<uint64_t>(sampleSlots)) : 0;
        const uint64_t want = 2 * i + 2;
        if (slotSeq[slot].load(std::memory_order_acquire) != want) return false;
        if (wantSamples && sampleSeq[sslot].load(std::memory_order_acquire) != want) return false;
        peak = peakRingX10000[slot].load(std::memory_order_relaxed);
        rms = rmsRingX10000[slot].load(std::memory_order_relaxed);
        if (wantSamples) {
            const size_t cf = static_cast<size_t>(chunkFrames);
            samples.resize(cf);
            const float* src = sampleRing.data() + sslot * cf;
            for (size_t k = 0; k < cf; ++k)
                samples[k] = relaxedLoad(src[k]);
        }
        // Orders the payload loads before the re-checks: a payload load that
        // saw a lapping write makes that write's odd sequence visible below.
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slotSeq[slot].load(std::memory_order_relaxed) != want) return false;
        if (wantSamples && sampleSeq[sslot].load(std::memory_order_relaxed) != want) return false;
        return true;
    }
};

struct MicState {
    std::shared_ptr<MicSession> session;  // null while stopped
    broaudio::MicTapId tapId = broaudio::kInvalidMicTapId;
    bool active = false;

    bronze::embed::Persistent onChunk;
    bronze::embed::Persistent onError;   // opts.onError: why the capture stopped
};

// Heap-allocated on first use so its Persistent members never touch bronze's
// handle table during C++ static initialization or static destruction.
MicState& micState() {
    static auto* m = new MicState();
    return *m;
}

// The capture thread's staging for bro.loopback: the OS hands buffers of its
// own size; this cuts them into chunkFrames-long chunks for the ring. Touched
// only by the capture thread, sized before the capture starts.
struct LoopbackChunker {
    LoopbackChunker(std::shared_ptr<MicSession> to, int frames) : sess(std::move(to)), buf(static_cast<size_t>(frames), 0.0f) {}
    std::shared_ptr<MicSession> sess;
    std::vector<float> buf;
    size_t fill = 0;
    std::atomic<uint64_t> blocks{0}, frames{0};
    std::atomic<float> peak{0.0f};
    static void block(void* user, const broaudio::AudioBlock& b) {
        auto& c = *static_cast<LoopbackChunker*>(user);
        float peak = c.peak.load(std::memory_order_relaxed) * 0.99f;
        for (int i = 0; i < b.frames; ++i) peak = std::max(peak, std::fabs(b.in[i]));
        c.peak.store(peak, std::memory_order_relaxed);
        c.blocks.fetch_add(1, std::memory_order_relaxed);
        c.frames.fetch_add(static_cast<uint64_t>(b.frames), std::memory_order_relaxed);
        c.push(b.in, b.frames);
    }
    void push(const float* s, int n) {
        while (n > 0) {
            const size_t take = std::min(buf.size() - fill, static_cast<size_t>(n));
            std::copy(s, s + take, buf.data() + fill);
            fill += take;
            s += take;
            n -= static_cast<int>(take);
            if (fill == buf.size()) {
                sess->write(buf.data(), static_cast<int>(fill));
                fill = 0;
            }
        }
    }
};

// bro.loopback: what the machine plays (its mix, or one app's), as bro.mic
// delivers the microphone, alongside it.
struct LoopbackState {
    MicState mic;
    std::shared_ptr<broaudio::AudioSystem> system;    // while asked about or capturing
    std::unique_ptr<LoopbackChunker> chunker;
    std::unique_ptr<broaudio::DeviceStream> stream;   // calls the chunker
    int rate = 0;

    broaudio::AudioSystem& audio() {
        if (!system) system = broaudio::AudioSystem::shared();
        return *system;
    }
    bool supported() { return audio().supports(broaudio::StreamInput::From::System); }
};

LoopbackState& loopbackState() {
    static auto* l = new LoopbackState();
    return *l;
}

} // namespace

void shutdownActiveLoopback() {
    auto& lb = loopbackState();
    // Once the stream is gone no callback runs.
    lb.stream.reset();
    lb.chunker.reset();
    lb.system.reset();
    lb.mic.onChunk.set(ev::undefined());
    lb.mic.onError.set(ev::undefined());
    lb.mic.session.reset();
    lb.mic.active = false;
    lb.rate = 0;
}

static void revokeActiveLoopback(const std::string& refusal) {
    auto& lb = loopbackState();
    ev::Persistent onError{lb.mic.onError.get()};
    shutdownActiveLoopback();
    if (!ev::isFunction(onError.get())) return;
    ev::Persistent err{ev::newAccessError(refusal, "EACCES")};
    Value arg = err.get();
    ev::call(onError.get(), ev::undefined(), std::span<const Value>(&arg, 1));
}

void shutdownActiveMic();

// The host took back the microphone while bro.mic ran (capture_gate.h): the
// capture stops, and opts.onError hears why (an Error named
// PermissionRevoked).
static void revokeActiveMic(const std::string& refusal) {
    auto& mic = micState();
    ev::Persistent onError{mic.onError.get()};
    shutdownActiveMic();
    if (!ev::isFunction(onError.get())) return;
    ev::Persistent err{ev::newAccessError(refusal, "EACCES")};
    Value arg = err.get();
    ev::call(onError.get(), ev::undefined(), std::span<const Value>(&arg, 1));
}

void shutdownActiveMic() {
    auto& mic = micState();
    if (mic.active) {
        auto* e = existingAudioEngine();
        if (e && mic.tapId != broaudio::kInvalidMicTapId) {
            e->removeMicTap(mic.tapId);
        }
    }
    mic.tapId = broaudio::kInvalidMicTapId;
    mic.onChunk.set(ev::undefined());
    mic.onError.set(ev::undefined());
    // The callback's own reference keeps the ring alive for a callback that
    // is still in flight; this only drops the main thread's.
    mic.session.reset();
    mic.active = false;
}

// Hands a capture's new chunks to its onChunk (bro.mic's, or bro.loopback's).
static void drainSession(MicState& mic) {
    if (!mic.active || !mic.session) return;
    // Held for the whole batch: a chunk callback may stop or restart the capture.
    std::shared_ptr<MicSession> sess = mic.session;
    uint64_t w = sess->writeCount.load(std::memory_order_acquire);
    if (w == sess->lastFired) return;
    if (!ev::isFunction(mic.onChunk.get())) {
        sess->lastFired = w;
        return;
    }

    uint64_t start = sess->lastFired;
    if (w - start > static_cast<uint64_t>(kMicRing)) {
        sess->dropped += w - start - kMicRing;
        start = w - kMicRing;
    }
    std::vector<float> chunkBuf;
    for (uint64_t i = start; i < w; ++i) {
        // A chunk callback may have called stop() (or restarted with a new
        // handler): stop delivering the old batch then.
        if (!mic.active || mic.session != sess || !ev::isFunction(mic.onChunk.get()))
            return;
        sess->lastFired = i + 1;
        int pk = 0, rms = 0;
        if (!sess->read(i, pk, rms, chunkBuf)) {
            // Overwritten while earlier chunks of this batch ran their
            // callbacks: the writer lapped it.
            sess->dropped++;
            continue;
        }

        ObjectBuilder o;
        o.set("index", ev::fromDouble(static_cast<double>(i)));
        o.set("peak", ev::fromDouble(pk / 10000.0));
        o.set("rms", ev::fromDouble(rms / 10000.0));
        if (sess->wantSamples) {
            o.set("samples", makeFloat32Array(chunkBuf.data(), chunkBuf.size()));
        }
        Value chunkVal = o.get();
        ev::call(mic.onChunk.get(), ev::undefined(), std::span<const Value>(&chunkVal, 1));
    }
}

void drainMicChunks() {
    // The host's once-per-frame call into broaudio: settle background clip
    // loads here too (api.h tickAsyncJobs), so createClipFromFileAsync
    // resolves without the host pumping a second thing.
    tickAsyncJobs();
    drainSession(micState());
    drainSession(loopbackState().mic);
}

// bro.loopback: start({ source, chunkFrames, targetRate, samples, onChunk, onError }),
// stop, isActive, supported, apps, rate, stats. Chunks as bro.mic's.
static Value makeLoopbackApi() {
    ObjectBuilder lb;

    lb.def("start", 1, [](Value, std::span<const Value> a) -> Value {
        if (!loopbackState().supported()) {
            return ev::throwError("bro.loopback.start: this platform cannot capture what it plays");
        }
        int chunkFrames = 1024;
        int targetRate = 0;
        bool samples = false;
        broaudio::StreamInput in;
        in.from = broaudio::StreamInput::From::System;
        ev::Persistent onChunkCb;
        ev::Persistent onErrorCb;
        if (!a.empty() && ev::isObject(a[0])) {
            const Value& opt = a[0];
            Value cf = ev::getProperty(opt, "chunkFrames");
            if (!ev::isUndefined(cf) && !ev::isObject(cf)) chunkFrames = saturateI32(ev::toDouble(cf));
            Value tr = ev::getProperty(opt, "targetRate");
            if (!ev::isUndefined(tr) && !ev::isObject(tr)) targetRate = saturateI32(ev::toDouble(tr));
            Value sampV = ev::getProperty(opt, "samples");
            if (ev::isBool(sampV)) samples = ev::toBool(sampV);
            Value cb = ev::getProperty(opt, "onChunk");
            if (ev::isFunction(cb)) onChunkCb.set(cb);
            Value eb = ev::getProperty(opt, "onError");
            if (ev::isFunction(eb)) onErrorCb.set(eb);
            // source: 'system' (the default), or { pid, exclude } for one app's
            // audio (or everything but it).
            Value src = ev::getProperty(opt, "source");
            if (ev::isObject(src)) {
                Value pid = ev::getProperty(src, "pid");
                if (ev::isUndefined(pid) || ev::isObject(pid) || ev::toDouble(pid) <= 0) {
                    return ev::throwError("bro.loopback.start: source.pid must be an app's process id (bro.loopback.apps())");
                }
                in.pid = static_cast<std::uint32_t>(ev::toDouble(pid));
                Value ex = ev::getProperty(src, "exclude");
                in.from = (ev::isBool(ex) && ev::toBool(ex)) ? broaudio::StreamInput::From::AllBut
                                                             : broaudio::StreamInput::From::OutputOf;
            } else if (!ev::isUndefined(src) && !(ev::isString(src) && ev::toUtf8(src) == "system")) {
                return ev::throwError("bro.loopback.start: source is 'system' or { pid, exclude }");
            }
        }
        constexpr int kMaxChunkFrames = 1 << 20;
        constexpr int kMaxTargetRate = 768000;
        if (chunkFrames <= 0 || targetRate < 0) {
            return ev::throwError("bro.loopback.start: chunkFrames must be > 0 and targetRate >= 0");
        }
        if (chunkFrames > kMaxChunkFrames || targetRate > kMaxTargetRate) {
            return ev::throwRangeError("bro.loopback.start: chunkFrames must be <= " + std::to_string(kMaxChunkFrames) +
                                       " and targetRate <= " + std::to_string(kMaxTargetRate));
        }
        if (std::string refused = broaudio::checkCaptureGate("bro.loopback.start"); !refused.empty()) {
            return ev::throwError("bro.loopback.start: " + refused);
        }

        shutdownActiveLoopback();
        auto& st = loopbackState();
        broaudio::DeviceStreamConfig cfg;
        cfg.input = in;
        if (targetRate > 0) cfg.sampleRate = targetRate;
        cfg.streamName = "Loopback";
        cfg.onInputRevoked = [](const std::string& refusal) { revokeActiveLoopback(refusal); };
        auto sess = std::make_shared<MicSession>(chunkFrames, samples);
        st.chunker = std::make_unique<LoopbackChunker>(sess, chunkFrames);
        std::string error;
        st.stream = st.audio().open(cfg, &LoopbackChunker::block, st.chunker.get(), &error);
        if (st.stream && !st.stream->waitOpen(3.0)) {
            error = st.stream->inputInfo().error;
            st.stream.reset();
        }
        if (!st.stream) {
            shutdownActiveLoopback();
            return ev::throwError((in.from == broaudio::StreamInput::From::System
                                       ? "bro.loopback.start: the system mix could not be opened: "
                                       : "bro.loopback.start: that app's audio could not be opened (is it still running?): ") +
                                  error);
        }
        st.rate = cfg.sampleRate;
        st.mic.session = sess;
        if (ev::isFunction(onChunkCb.get())) st.mic.onChunk.set(onChunkCb.get());
        if (ev::isFunction(onErrorCb.get())) st.mic.onError.set(onErrorCb.get());
        st.mic.active = true;
        return ev::undefined();
    });

    lb.def("stop", 0, [](Value, std::span<const Value>) -> Value {
        shutdownActiveLoopback();
        return ev::undefined();
    });

    lb.def("isActive", 0, [](Value, std::span<const Value>) -> Value {
        return ev::fromBool(loopbackState().mic.active);
    });

    lb.def("supported", 0, [](Value, std::span<const Value>) -> Value {
        return ev::fromBool(loopbackState().supported());
    });

    lb.def("rate", 0, [](Value, std::span<const Value>) -> Value {
        return ev::fromDouble(loopbackState().rate);
    });

    lb.def("apps", 0, [](Value, std::span<const Value>) -> Value {
        auto procs = loopbackState().audio().playingPrograms();
        return hostArrayOf(procs.size(), [&](size_t i) {
            ObjectBuilder o;
            o.set("pid", static_cast<double>(procs[i].pid));
            o.set("name", ev::fromUtf8(procs[i].name));
            return o.get();
        });
    });

    lb.def("stats", 0, [](Value, std::span<const Value>) -> Value {
        auto& st = loopbackState();
        if (!st.mic.active || !st.chunker) return ev::null();
        const LoopbackChunker& c = *st.chunker;
        const MicSession* sess = st.mic.session.get();
        ObjectBuilder res;
        res.set("framesDelivered", static_cast<double>(c.blocks.load(std::memory_order_relaxed)));
        res.set("samplesDelivered", static_cast<double>(c.frames.load(std::memory_order_relaxed)));
        res.set("rollingPeak", static_cast<double>(c.peak.load(std::memory_order_relaxed)));
        res.set("chunkCount", static_cast<double>(sess ? sess->writeCount.load(std::memory_order_acquire) : 0));
        res.set("dropped", static_cast<double>(sess ? sess->dropped : 0));
        res.set("chunkFrames", static_cast<double>(sess ? sess->chunkFrames : 0));
        res.set("sampleRate", static_cast<double>(st.rate));
        return res.get();
    });

    return lb.get();
}

void installMic() {
    Value broVal = ev::getGlobal("bro");
    ObjectBuilder broObj = ev::isObject(broVal) ? ObjectBuilder(broVal) : ObjectBuilder();

    ObjectBuilder mic;

    mic.def("start", 1, [](Value, std::span<const Value> a) -> Value {
        auto* e = getAudioEngine();
        if (!e) {
            return ev::throwError("bro.mic.start: audio engine not available");
        }

        int chunkFrames = 160;
        int targetRate = 16000;
        bool agc = false;
        bool live = true;
        bool samples = false;
        // Held rooted: the option reads after it allocate.
        ev::Persistent onChunkCb;
        ev::Persistent onErrorCb;

        broaudio::MicTapConfig cfg;

        if (!a.empty() && ev::isObject(a[0])) {
            // Read every option off a[0] (rooted) itself; a local copy of it
            // would be stale after the first getProperty.
            const Value& opt = a[0];

            Value cf = ev::getProperty(opt, "chunkFrames");
            if (!ev::isUndefined(cf) && !ev::isObject(cf)) chunkFrames = saturateI32(ev::toDouble(cf));

            Value tr = ev::getProperty(opt, "targetRate");
            if (!ev::isUndefined(tr) && !ev::isObject(tr)) targetRate = saturateI32(ev::toDouble(tr));

            Value agcV = ev::getProperty(opt, "agc");
            if (ev::isBool(agcV)) agc = ev::toBool(agcV);

            Value liveV = ev::getProperty(opt, "live");
            if (ev::isBool(liveV)) live = ev::toBool(liveV);

            Value sampV = ev::getProperty(opt, "samples");
            if (ev::isBool(sampV)) samples = ev::toBool(sampV);

            Value cb = ev::getProperty(opt, "onChunk");
            if (ev::isFunction(cb)) onChunkCb.set(cb);

            Value eb = ev::getProperty(opt, "onError");
            if (ev::isFunction(eb)) onErrorCb.set(eb);

            Value tp = ev::getProperty(opt, "targetPeak");
            if (!ev::isUndefined(tp) && !ev::isObject(tp)) cfg.agcCfg.targetPeak = static_cast<float>(ev::toDouble(tp));

            Value hl = ev::getProperty(opt, "halfLifeSec");
            if (!ev::isUndefined(hl) && !ev::isObject(hl)) cfg.agcCfg.halfLifeSec = static_cast<float>(ev::toDouble(hl));

            Value ng = ev::getProperty(opt, "noiseGate");
            if (!ev::isUndefined(ng) && !ev::isObject(ng)) cfg.agcCfg.noiseGate = static_cast<float>(ev::toDouble(ng));

            Value mg = ev::getProperty(opt, "maxGain");
            if (!ev::isUndefined(mg) && !ev::isObject(mg)) cfg.agcCfg.maxGain = static_cast<float>(ev::toDouble(mg));
        }

        if (chunkFrames < 0 || targetRate < 0) {
            return ev::throwError("bro.mic.start: chunkFrames and targetRate must be >= 0");
        }
        // The sample ring holds kMicRing chunks; an absurd chunk size would
        // size an allocation that throws out of the binding.
        constexpr int kMaxChunkFrames = 1 << 20;
        constexpr int kMaxTargetRate = 768000;
        if (chunkFrames > kMaxChunkFrames || targetRate > kMaxTargetRate) {
            return ev::throwRangeError("bro.mic.start: chunkFrames must be <= " +
                                       std::to_string(kMaxChunkFrames) +
                                       " and targetRate <= " + std::to_string(kMaxTargetRate));
        }
        if (samples && chunkFrames <= 0) {
            return ev::throwError("bro.mic.start: opts.samples requires chunkFrames > 0");
        }

        shutdownActiveMic();
        auto& ms = micState();

        cfg.chunkFrames = chunkFrames;
        cfg.targetRate = targetRate;
        cfg.agc = agc;

        if (ev::isFunction(onChunkCb.get())) {
            ms.onChunk.set(onChunkCb.get());
        }
        if (ev::isFunction(onErrorCb.get())) {
            ms.onError.set(onErrorCb.get());
        }
        cfg.onRevoked = [](const std::string& refusal) { revokeActiveMic(refusal); };
        // Asked here as well as at the tap, so a refusal says why rather than
        // that the tap failed.
        if (std::string refused = broaudio::checkCaptureGate("bro.mic.start"); !refused.empty()) {
            ms.onChunk.set(ev::undefined());
            ms.onError.set(ev::undefined());
            return ev::throwError("bro.mic.start: " + refused);
        }
        auto sess = std::make_shared<MicSession>(chunkFrames, samples);
        ms.session = sess;

        ms.tapId = e->addMicTap(cfg, [sess](const float* s, int n) {
            if (n > 0) sess->write(s, n);
        });

        if (ms.tapId == broaudio::kInvalidMicTapId) {
            // Not active yet, so shutdownActiveMic would skip this.
            ms.session.reset();
            ms.onChunk.set(ev::undefined());
            ms.onError.set(ev::undefined());
            return ev::throwError("bro.mic.start: addMicTap failed");
        }

        bool opened = true;
        if (live && !e->isMicCapturing()) {
            opened = e->startMicCapture();
        }
        ms.active = true;
        // No microphone could be opened (no capture device, or an audio backend
        // without capture, as headless has): the tap stays for feed(), and
        // onError hears why, so a live source does not wait in silence.
        if (!opened && ev::isFunction(ms.onError.get())) {
            const char* backend = e->audioBackendName();
            ev::Persistent onError{ms.onError.get()};
            ev::Persistent err{ev::newAccessError(std::string("bro.mic.start: no microphone could be opened (audio backend: ") +
                                                      (backend ? backend : "none") + ")",
                                                  "ENODEV")};
            Value arg = err.get();
            ev::call(onError.get(), ev::undefined(), std::span<const Value>(&arg, 1));
        }
        return ev::undefined();
    });

    mic.def("stop", 0, [](Value, std::span<const Value>) -> Value {
        shutdownActiveMic();
        return ev::undefined();
    });

    mic.def("isActive", 0, [](Value, std::span<const Value>) -> Value {
        return ev::fromBool(micState().active);
    });

    mic.def("engineRate", 0, [](Value, std::span<const Value>) -> Value {
        auto* e = getAudioEngine();
        return ev::fromDouble(e ? e->sampleRate() : 0);
    });

    mic.def("backend", 0, [](Value, std::span<const Value>) -> Value {
        auto* e = getAudioEngine();
        return ev::fromUtf8((e && e->audioBackendName()) ? e->audioBackendName() : "none");
    });

    mic.def("devices", 0, [](Value, std::span<const Value>) -> Value {
        auto* e = getAudioEngine();
        if (!e) return hostArrayOf(0, [](size_t) { return ev::undefined(); });
        auto devs = e->audioDevices(broaudio::DeviceFlow::Input);
        return hostArrayOf(devs.size(), [&](size_t i) {
            const auto& d = devs[i];
            ObjectBuilder o;
            o.set("id", ev::fromUtf8(d.id));
            o.set("name", ev::fromUtf8(d.name));
            o.set("isDefault", ev::fromBool(d.isDefault));
            o.set("channels", static_cast<double>(d.channels));
            o.set("sampleRate", static_cast<double>(d.sampleRate));
            return o.get();
        });
    });

    mic.def("stats", 0, [](Value, std::span<const Value>) -> Value {
        auto& ms = micState();
        auto* e = getAudioEngine();
        if (!ms.active || !e || ms.tapId == broaudio::kInvalidMicTapId) {
            return ev::null();
        }
        auto s = e->getMicTapStats(ms.tapId);
        ObjectBuilder res;
        res.set("framesDelivered", static_cast<double>(s.framesDelivered));
        res.set("samplesDelivered", static_cast<double>(s.samplesDelivered));
        res.set("rollingPeak", static_cast<double>(s.rollingPeak));
        const MicSession* sess = ms.session.get();
        res.set("chunkCount", static_cast<double>(sess ? sess->writeCount.load(std::memory_order_acquire) : 0));
        res.set("dropped", static_cast<double>(sess ? sess->dropped : 0));
        res.set("chunkFrames", static_cast<double>(sess ? sess->chunkFrames : 0));
        return res.get();
    });

    mic.def("levels", 1, [](Value, std::span<const Value> a) -> Value {
        int limit = kMicRing;
        if (!a.empty() && !ev::isUndefined(a[0]) && !ev::isObject(a[0])) {
            int maxC = i32At(a, 0);
            if (maxC >= 0 && maxC < limit) limit = maxC;
        }
        // Held across the array build (which allocates and so may run code
        // that stops the mic).
        std::shared_ptr<MicSession> sess = micState().session;
        uint64_t w = sess ? sess->writeCount.load(std::memory_order_acquire) : 0;
        int avail = static_cast<int>(w < static_cast<uint64_t>(kMicRing) ? w : static_cast<uint64_t>(kMicRing));
        int count = avail < limit ? avail : limit;

        return hostArrayOf(static_cast<size_t>(count), [&sess, w, count](size_t k) {
            uint64_t idx = w - static_cast<uint64_t>(count) + static_cast<uint64_t>(k);
            // Level meter: a lapped slot just reads a newer level.
            int pk = sess->peakRingX10000[idx % kMicRing].load(std::memory_order_relaxed);
            return ev::fromDouble(pk / 10000.0);
        });
    });

    mic.def("feed", 2, [](Value, std::span<const Value> a) -> Value {
        if (!micState().active) {
            return ev::throwError("bro.mic.feed: mic capture not started");
        }
        auto* e = getAudioEngine();
        if (!e) {
            return ev::throwError("bro.mic.feed: audio engine not available");
        }
        if (e->isMicCapturing()) {
            return ev::throwError("bro.mic.feed: cannot feed while live mic capture is active");
        }
        if (a.empty()) return ev::undefined();

        std::vector<float> storage;
        if (!readFloatArrayArg(a[0], FloatArrayArg::Float32OrPlain, "bro.mic.feed: samples", storage)) {
            return ev::undefined();
        }
        if (storage.empty()) return ev::undefined();
        const float* samples = storage.data();
        size_t count = storage.size();

        int engRate = e->sampleRate();
        if (a.size() >= 2 && !ev::isUndefined(a[1]) && !ev::isObject(a[1])) {
            int sampleRate = i32At(a, 1);
            if (sampleRate > 0 && sampleRate != engRate) {
                std::string err = "bro.mic.feed: sampleRate=" + std::to_string(sampleRate) +
                                  " must equal engine rate=" + std::to_string(engRate);
                return ev::throwError(err);
            }
        }

        e->injectMicSamples(samples, static_cast<int>(count));
        return ev::undefined();
    });

    mic.def("drain", 0, [](Value, std::span<const Value>) -> Value {
        drainMicChunks();
        return ev::undefined();
    });

    broObj.set("mic", mic.get());
    broObj.set("loopback", makeLoopbackApi());
    ev::setGlobalValue("bro", broObj.get());
}

} // namespace broaudio::api
