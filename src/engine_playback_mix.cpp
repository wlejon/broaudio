// Clip-playback mixing: the source stages (fixed clips and streaming rings)
// and the spatializer that turns a playback's controls into the per-voice
// chain's parameter block (spatial/spatial_chain.h). Audio thread only,
// shared by the realtime and headless render paths.

#include "broaudio/engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace broaudio {

namespace {

inline void deactivate(ClipPlayback& pb) {
    pb.active.store(false, std::memory_order_release);
}

// Time constant of each of the delay line's two cascaded one-poles.
constexpr float kDelaySmoothSeconds = 0.010f;

} // namespace

void Engine::mixPlaybacks(int numFrames, const BusList& buses)
{
    auto currentClips = clips_.load();
    auto currentPlaybacks = playbacks_.load();
    // This block spans absolute samples [blockStart, blockStart+numFrames).
    // generateSamples() already advanced samplesGenerated_ by numFrames, so
    // the counter holds the block's END sample.
    const uint64_t blockEnd = samplesGenerated_.load(std::memory_order_relaxed);
    const uint64_t blockStart = blockEnd >= static_cast<uint64_t>(numFrames)
                                    ? blockEnd - static_cast<uint64_t>(numFrames) : 0;

    const float mpu = metresPerUnit_.load(std::memory_order_relaxed);
    const float c = speedOfSound_.load(std::memory_order_relaxed);
    const float cUnits = c / mpu;
    const float maxDelaySec = maxPropagationDelay_.load(std::memory_order_relaxed);
    const float maxDelaySamples = maxDelaySec * static_cast<float>(sampleRate_);
    const float airStrength = airStrength_.load(std::memory_order_relaxed);
    const float dopplerFactor = dopplerFactor_.load(std::memory_order_relaxed);
    const bool engineHrtf = spatialHrtf_.load(std::memory_order_relaxed);
    const float delaySmooth = 1.0f - std::exp(-1.0f / (kDelaySmoothSeconds * static_cast<float>(sampleRate_)));
    // One refcount per block, not per playback. The RCU snapshot keeps its own
    // reference, so this copy never frees the table on the audio thread.
    const std::shared_ptr<const AirFilterTable> air = airTable_.load();

    // Scratch (initDistanceState): each batched voice's two source planes, the
    // air lane block and the trajectory / L-R planes.
    const size_t stride = chainScratch_.size() / kVoiceBatchPlanes;
    float* const scratch = chainScratch_.data();
    VoiceJitScratch jitScratch;
    jitScratch.lanes = scratch + 2 * kAirLanes * stride;
    jitScratch.traj = jitScratch.lanes + kAirLanes * stride;
    jitScratch.maxFrames = static_cast<int>(stride);

    float* masterBuf = nullptr;
    for (auto& bus : buses) {
        if (bus->id == MASTER_BUS_ID) { masterBuf = bus->buffer.data(); break; }
    }

    // Compiled chains (spatial/voice_jit.h): voices are prepared (spatializer
    // and source) into a batch of up to kAirLanes, which runs in playback
    // order through the compiled kernels where they are published and the
    // interpreted stages where not; same samples either way. Interpreted only,
    // a batch is one voice.
    const bool jitOn = voiceJitEnabled_.load(std::memory_order_relaxed);
    int jitVoices = 0;

    struct Pending {
        ClipPlayback* pb;
        VoiceChainParams P;
        bool ended, synthStop, delayOn, wasPrimed;
        float delayBefore;
    };
    Pending pending[kAirLanes];
    VoiceJitJob jobs[kAirLanes];
    int count = 0, lanes = 0;

    auto flush = [&]() {
        if (count == 0) return;
        if (jitOn) {
            jitVoices += runVoiceBatch(voiceJit_, jobs, count, jitScratch, numFrames);
        } else {
            for (int j = 0; j < count; ++j)
                runVoiceChain(*jobs[j].p, *jobs[j].s, jobs[j].ch, jitScratch.traj,
                              jitScratch.traj + stride, numFrames);
        }
        for (int j = 0; j < count; ++j) {
            Pending& q = pending[j];
            ClipPlayback& pb = *q.pb;
            // A synthesis voice ends by itself (known once it has rendered).
            if (pb.synth && !pb.sourceEnded && (q.synthStop || pb.synth->finished())) q.ended = true;
            if (q.delayOn) {
                // The delay line's effective pitch ratio over the block.
                const float dd = q.wasPrimed ? pb.chain.delayOut - q.delayBefore : 0.0f;
                pb.spatial.lastDopplerRatio.store(std::clamp(1.0f - dd / static_cast<float>(numFrames), 0.5f, 2.0f),
                                                  std::memory_order_relaxed);
            }
            // --- End of a one-shot: drain the delayed tail, then finish ---
            if (q.ended && !pb.sourceEnded) {
                if (q.delayOn) {
                    pb.sourceEnded = true;
                    pb.tailRemaining = static_cast<int>(std::ceil(pb.chain.delayOut)) + 8;
                } else {
                    deactivate(pb);
                }
            } else if (pb.sourceEnded) {
                pb.tailRemaining -= numFrames;
                if (pb.tailRemaining <= 0 || !q.delayOn) deactivate(pb);
            }
        }
        count = 0;
        lanes = 0;
    };

    for (auto& pbPtr : *currentPlaybacks) {
        ClipPlayback& pb = *pbPtr;
        if (!pb.active.load(std::memory_order_acquire)) continue;
        if (!pb.playing.load(std::memory_order_acquire)) continue;

        AudioClip* clip = nullptr;
        if (!pb.synth && !pb.source) {
            for (auto& cl : *currentClips) {
                if (cl->id == pb.clipId) { clip = cl.get(); break; }
            }
            if (!clip) continue;
        }
        if (clip && clip->streaming && clip->streamStartPending.load(std::memory_order_acquire)) continue;

        const int targetBusId = pb.busId.load(std::memory_order_relaxed);
        float* targetBuf = nullptr;
        if (targetBusId != MASTER_BUS_ID) {
            for (auto& bus : buses) {
                if (bus->id == targetBusId) { targetBuf = bus->buffer.data(); break; }
            }
        }
        if (!targetBuf && masterBuf) targetBuf = masterTarget(pb.group.load(std::memory_order_relaxed), masterBuf);
        if (!targetBuf) continue;

        // Lock-free spatial-chain reset when a pooled playback slot changes owner:
        // snap delay line, air filter, HRTF, and gain/pan ramps on sample 0 so the
        // new emitter's transient neither slews from a stale distance nor fades in.
        const uint32_t resetReq = pb.chainResetReq.load(std::memory_order_acquire);
        if (resetReq != pb.chainResetSeen) {
            pb.chainResetSeen = resetReq;
            pb.chain.airPrimed = false;
            pb.chain.delayPrimed = false;
            pb.chain.writePos = 0;
            pb.chain.delayS1 = pb.chain.delayS2 = pb.chain.delayOut = 0.0f;
            pb.chain.panValid = false;
            pb.chain.gain.primed = false;
            pb.chain.distanceGain.primed = false;
            pb.chain.pan.primed = false;
            pb.chain.send.primed = false;
            pb.chain.head = SpatialFilter{};
            pb.chain.hrtf.primed = false;
            std::memset(pb.chain.reflectionZ, 0, sizeof(pb.chain.reflectionZ));
            std::memset(pb.chain.reflectionZR, 0, sizeof(pb.chain.reflectionZR));
            std::memset(pb.chain.reflectionDelay, 0, sizeof(pb.chain.reflectionDelay));
            std::memset(pb.chain.reflectionGainL, 0, sizeof(pb.chain.reflectionGainL));
            std::memset(pb.chain.reflectionGainR, 0, sizeof(pb.chain.reflectionGainR));
            std::memset(pb.chain.reflectionPrimed, 0, sizeof(pb.chain.reflectionPrimed));
            if (PropagationDelayBuffer* db = pb.delayBuffer.load(std::memory_order_acquire)) {
                std::fill(db->data.begin(), db->data.end(), 0.0f);
            }
        }

        VoiceChainParams P;
        P.channels = pb.source || (clip && clip->channels == 2) ? 2 : 1;
        P.bus = targetBuf;
        P.sampleRate = static_cast<float>(sampleRate_);
        float rate = pb.rate.load(std::memory_order_relaxed);
        P.pan = pb.pan.load(std::memory_order_relaxed);
        P.distanceGain = 1.0f;

        // --- Spatializer: one evaluation per block ---
        if (pb.spatial.spatialEnabled.load(std::memory_order_relaxed)) {
            const SpatialResult sr = computeSpatial(listener_, pb.spatial);
            P.distanceGain = sr.gain;
            P.pan = 0.0f;   // centre — the head stage does L/R
            const float occlusion = pb.spatial.occlusion.load(std::memory_order_relaxed);
            P.stages |= kStageHead;
            const int8_t hrtfOv = pb.hrtfOverride.load(std::memory_order_relaxed);
            const bool useHrtf = hrtfOv >= 0 ? (hrtfOv > 0) : engineHrtf;
            if (useHrtf) {
                applyOcclusion(P.head, occlusion, sampleRate_);
                P.hrtf = computeHrtfParams(sr, sampleRate_, headModel_.enabled.load(std::memory_order_relaxed));
            } else {
                P.head = computeHeadParams(sr, headModel_, sampleRate_, occlusion);
                pb.chain.hrtf.primed = false;
            }

            const float metres = bromath::vlen(pb.spatial.position() - listener_.position()) * mpu;
            PropagationDelayBuffer* db = pb.delayBuffer.load(std::memory_order_acquire);
            if (db && pb.propagationDelay.load(std::memory_order_relaxed)) {
                P.stages |= kStageDelay;
                P.delayBuf = db;
                P.delayTarget = std::min(metres / c, maxDelaySec) * static_cast<float>(sampleRate_);
                P.delayMax = maxDelaySamples;
                P.delaySmooth = delaySmooth;
                // Lock-free seqlock snapshot of per-playback early reflection taps.
                const uint32_t rSeq1 = pb.reflectionSeq.load(std::memory_order_acquire);
                if ((rSeq1 & 1u) == 0u) {
                    const int rCount = std::clamp(pb.reflectionCount, 0, kMaxEarlyReflections);
                    EarlyReflectionTap tmp[kMaxEarlyReflections];
                    for (int ri = 0; ri < rCount; ++ri) tmp[ri] = pb.reflections[ri];
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (pb.reflectionSeq.load(std::memory_order_relaxed) == rSeq1 && rCount > 0) {
                        P.reflectionCount = rCount;
                        for (int ri = 0; ri < rCount; ++ri) P.reflections[ri] = tmp[ri];
                    }
                }
            } else {
                // Rate-based Doppler only when the delay line is not producing it.
                const float dop = computeDopplerRatio(listener_, pb.spatial, dopplerFactor, cUnits);
                pb.spatial.lastDopplerRatio.store(dop, std::memory_order_relaxed);
                rate *= dop;
                pb.chain.delayPrimed = false;
            }
            if (air && pb.airAbsorption.load(std::memory_order_relaxed)) {
                P.stages |= kStageAir;
                air->lookup(metres * airStrength, P.airPole, P.airMix);
            } else {
                pb.chain.airPrimed = false;
            }
        } else {
            // Re-enabling spatial later snaps rather than sweeping from stale state.
            pb.chain.delayPrimed = false;
            pb.chain.airPrimed = false;
            pb.chain.hrtf.primed = false;
        }

        // --- Gain and send ramps ---
        pb.chain.gain.update(pb.gain.load(std::memory_order_relaxed), pb.gainRamp, sampleRate_);
        const int sendId = pb.sendBusId.load(std::memory_order_relaxed);
        const float sendAmt = pb.sendAmount.load(std::memory_order_relaxed);
        pb.chain.send.update(sendAmt, pb.sendRamp, sampleRate_);
        if (sendId >= 0 && (sendAmt > 0.0f || pb.chain.send.value != 0.0f || !pb.chain.send.settled())) {
            for (auto& bus : buses) {
                if (bus->id == sendId) { P.send = bus->buffer.data(); break; }
            }
            if (P.send) P.stages |= kStageSend;
        }

        // --- Batch slot ---
        const int needLanes = voiceJitAirLanes(P);
        if (count == kAirLanes || lanes + needLanes > kAirLanes) flush();
        float* srcL = scratch + static_cast<size_t>(2 * count) * stride;
        float* srcR = srcL + stride;

        // --- Source stage ---
        bool ended = false, synthStop = false;
        if (pb.sourceEnded) {
            std::memset(srcL, 0, static_cast<size_t>(numFrames) * sizeof(float));
            std::memset(srcR, 0, static_cast<size_t>(numFrames) * sizeof(float));
        } else if (pb.synth) {
            // The synthesis voice is the chain's source stage, rendered when
            // the batch runs; here only its window in the block, from a
            // scheduled start and stop on the audio clock (as sourceClip).
            const uint64_t blockEndS = blockStart + static_cast<uint64_t>(numFrames);
            const uint64_t stopS = pb.stopSample.load(std::memory_order_relaxed);
            const uint64_t startS = pb.startSample.load(std::memory_order_relaxed);
            int from = 0, to = numFrames;
            if (stopS < blockEndS && stopS <= std::max(blockStart, startS)) {
                ended = true;
                to = 0;
            } else {
                if (startS > blockStart)
                    from = static_cast<int>(std::min<uint64_t>(startS - blockStart, static_cast<uint64_t>(numFrames)));
                if (stopS < blockEndS) {
                    to = static_cast<int>(stopS - blockStart);
                    synthStop = true;
                }
            }
            if (from < to) {
                P.stages |= kStageSource;
                P.source = pb.synth.get();
                P.sourceFrom = from;
                P.sourceTo = to;
                P.sourceBlockStart = blockStart + static_cast<uint64_t>(from);
            } else {
                std::memset(srcL, 0, static_cast<size_t>(numFrames) * sizeof(float));
            }
        } else if (pb.source) {
            ended = !pb.source->render(srcL, srcR, numFrames);
        } else if (clip->streaming) {
            sourceStream(&pb, clip, rate, numFrames, srcL, srcR);
        } else {
            ended = sourceClip(&pb, clip, rate, numFrames, blockStart, srcL, srcR);
        }

        // --- Chain (run when the batch flushes) ---
        Pending& q = pending[count];
        q.pb = &pb;
        q.P = P;
        q.ended = ended;
        q.synthStop = synthStop;
        q.delayOn = (P.stages & kStageDelay) != 0;
        q.wasPrimed = pb.chain.delayPrimed && pb.chain.delayBufSeen == P.delayBuf;
        q.delayBefore = pb.chain.delayOut;
        VoiceJitJob& job = jobs[count];
        job.p = &q.P;
        job.s = &pb.chain;
        job.ch[0] = srcL;
        job.ch[1] = srcR;
        ++count;
        lanes += needLanes;
        if (!jitOn) flush();
    }
    flush();
    voiceJitVoices_.store(jitVoices, std::memory_order_relaxed);
}

bool Engine::sourceClip(ClipPlayback* pb, AudioClip* clip, float rate, int numFrames,
                        uint64_t blockStart, float* L, float* R)
{
    std::memset(L, 0, static_cast<size_t>(numFrames) * sizeof(float));
    std::memset(R, 0, static_cast<size_t>(numFrames) * sizeof(float));

    const int start = pb->regionStart.load(std::memory_order_relaxed);
    int end = pb->regionEnd.load(std::memory_order_relaxed);
    end = end > 0 ? end : clip->numFrames();
    const int len = end - start;
    if (len <= 0) return false;
    const int ch = clip->channels;
    const bool looping = pb->looping.load(std::memory_order_relaxed);

    // Loop window, clamped into the region; a window that is empty, inverted
    // or starts before 0 loops the whole region (Web Audio's actualLoopStart /
    // actualLoopEnd fallback).
    int ls = pb->loopStart.load(std::memory_order_relaxed);
    int le = pb->loopEnd.load(std::memory_order_relaxed);
    if (le > len) le = len;
    if (ls < 0 || le <= ls) { ls = 0; le = len; }

    constexpr int FRAC_BITS = 16;
    constexpr uint64_t FRAC_MASK = (1ULL << FRAC_BITS) - 1;
    const uint64_t increment = static_cast<uint64_t>(rate * (1 << FRAC_BITS) + 0.5f);
    const uint64_t loopStartF = static_cast<uint64_t>(ls) << FRAC_BITS;
    const uint64_t loopEndF = static_cast<uint64_t>(le) << FRAC_BITS;
    const uint64_t loopLenF = loopEndF - loopStartF;
    const uint64_t budget = pb->durationFixed.load(std::memory_order_relaxed);

    // Sample-accurate scheduled start: stay silent until the audio clock
    // reaches startSample, then begin mid-block at the exact frame. 0 (or any
    // past sample) starts immediately. Sample-accurate scheduled stop
    // (stopPlaybackAt): the source ends at stopSample. A stop at or before
    // the start ends it, silent, in the block that holds the stop.
    const uint64_t blockEndS = blockStart + static_cast<uint64_t>(numFrames);
    const uint64_t stopS = pb->stopSample.load(std::memory_order_relaxed);
    const uint64_t startS = pb->startSample.load(std::memory_order_relaxed);
    if (stopS < blockEndS && stopS <= std::max(blockStart, startS)) return true;
    const int endFrame = stopS < blockEndS ? static_cast<int>(stopS - blockStart) : numFrames;

    int startFrame = 0;
    if (startS > blockStart) {
        const uint64_t off = startS - blockStart;
        if (off >= static_cast<uint64_t>(numFrames)) return false;  // starts in a later block
        startFrame = static_cast<int>(off);
    }

    bool ended = false;
    uint64_t pos = pb->playPos.load(std::memory_order_relaxed);
    uint64_t consumed = pb->consumedFixed;
    const float* s = clip->samples.data();
    for (int i = startFrame; i < endFrame; i++) {
        if (looping && pos >= loopEndF) pos = loopStartF + (pos - loopStartF) % loopLenF;
        const int intPos = static_cast<int>(pos >> FRAC_BITS);
        if ((!looping && intPos >= len) || consumed >= budget) { ended = true; break; }
        const float frac = static_cast<float>(pos & FRAC_MASK) / (1 << FRAC_BITS);
        int nextIdx = intPos + 1;
        if (looping && intPos < le && nextIdx >= le) nextIdx = ls;
        else if (nextIdx >= len) nextIdx = intPos;

        if (ch == 2) {
            const int i0 = (start + intPos) * 2;
            const int i1 = (start + nextIdx) * 2;
            L[i] = s[i0] + frac * (s[i1] - s[i0]);
            R[i] = s[i0 + 1] + frac * (s[i1 + 1] - s[i0 + 1]);
        } else {
            const float s0 = s[start + intPos];
            const float s1 = s[start + nextIdx];
            L[i] = s0 + frac * (s1 - s0);
        }
        pos += increment;
        consumed += increment;
    }
    pb->playPos.store(pos, std::memory_order_relaxed);
    pb->consumedFixed = consumed;
    return ended || endFrame < numFrames;
}

void Engine::sourceStream(ClipPlayback* pb, AudioClip* clip, float rate, int numFrames,
                          float* L, float* R)
{
    std::memset(L, 0, static_cast<size_t>(numFrames) * sizeof(float));
    std::memset(R, 0, static_cast<size_t>(numFrames) * sizeof(float));
    const int cap = clip->ringFrames;
    const int ch = clip->channels;
    if (cap <= 0) return;

    // A disk-stream seek the worker has not applied yet: what the ring holds
    // is pre-seek audio the caller already seeked away from. Hold the cursor
    // and stay silent (not starvation) until the fence below is published.
    if (clip->streamSeekApplied.load(std::memory_order_acquire) !=
        clip->streamSeekRequested.load(std::memory_order_relaxed))
        return;

    const uint64_t wf = clip->writeFrames.load(std::memory_order_acquire);
    uint64_t rf = pb->playPos.load(std::memory_order_relaxed);
    // Seek fence: everything below streamFlushFrames is pre-seek audio.
    const uint64_t ff = clip->streamFlushFrames.load(std::memory_order_acquire);
    if (ff > rf) { rf = ff; pb->streamFrac = 0.0f; }
    // Overrun: more than a full ring behind — drop the oldest audio.
    if (wf > rf + static_cast<uint64_t>(cap))
        rf = wf - static_cast<uint64_t>(cap) / 2;

    // Starvation accounting, batched into one relaxed add after the loop.
    int underruns = 0;
    const bool ended = clip->streamEnded.load(std::memory_order_acquire);

    // Playback rate: fractional cursor + linear interpolation, tape-style
    // (pitch follows speed), like clip playback.
    if (!(rate > 0.0f)) rate = 1.0f;
    const bool resampling = (rate < 0.999f || rate > 1.001f);
    const float* s = clip->samples.data();

    for (int i = 0; i < numFrames; i++) {
        if (!resampling) {
            if (rf < wf) {   // else underrun → silence, hold the cursor
                const int slot = static_cast<int>(rf % cap);
                if (ch == 2) { L[i] = s[slot * 2]; R[i] = s[slot * 2 + 1]; }
                else L[i] = s[slot];
                rf++;
            } else if (!ended) {
                underruns++;
            }
        } else if (rf + 1 < wf) {
            // Two neighbours are needed to interpolate, so this runs one frame
            // shallower into the ring than the rate-1 path.
            const int s0 = static_cast<int>(rf % cap);
            const int s1 = static_cast<int>((rf + 1) % cap);
            const float t = pb->streamFrac;
            if (ch == 2) {
                L[i] = s[s0 * 2] + (s[s1 * 2] - s[s0 * 2]) * t;
                R[i] = s[s0 * 2 + 1] + (s[s1 * 2 + 1] - s[s0 * 2 + 1]) * t;
            } else {
                L[i] = s[s0] + (s[s1] - s[s0]) * t;
            }
            float frac = t + rate;
            const int whole = static_cast<int>(frac);   // rate > 1 consumes > 1 frame
            frac -= static_cast<float>(whole);
            rf += static_cast<uint64_t>(whole);
            pb->streamFrac = frac;
        } else if (!ended) {
            underruns++;
        }
    }
    // Release pairs with FileStreamRunner::step()'s acquire load of playPos so
    // the producer cannot overwrite ring slots until this block's reads finish.
    pb->playPos.store(rf, std::memory_order_release);
    if (underruns > 0)
        clip->streamUnderrunFrames.fetch_add(static_cast<uint64_t>(underruns),
                                             std::memory_order_relaxed);
}

} // namespace broaudio
