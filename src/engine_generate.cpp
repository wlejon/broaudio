// Voice synthesis (generateSamples) and finished-voice reaping
// (reapFinishedVoicesLocked), split out of engine.cpp to keep translation
// units concise.

#include "broaudio/engine.h"
#include "broaudio/synth/oscillator.h"
#include "broaudio/synth/wavetable.h"
#include "engine_internal.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace broaudio {

void Engine::generateSamples(int numFrames, const BusList& buses)
{
    auto currentVoices = voices_.load();

    double baseTime = static_cast<double>(samplesGenerated_.load(std::memory_order_relaxed))
                      / static_cast<double>(sampleRate_);
    double sampleDt = 1.0 / static_cast<double>(sampleRate_);
    double endTime = baseTime + numFrames * sampleDt;

    // Drain scheduled events and apply them sample-accurately.
    // Events are sorted by the caller; we apply all events whose timestamp
    // falls within this callback's time window.
    {
        uint32_t r = eventRead_.load(std::memory_order_relaxed);
        uint32_t w = eventWrite_.load(std::memory_order_acquire);
        while (r != w) {
            auto& ev = eventRing_[r];
            if (ev.when > endTime) break; // future event, leave in queue

            // Find the voice and apply the trigger
            for (auto& v : *currentVoices) {
                if (v->id == ev.voiceId) {
                    if (ev.type == ScheduledEvent::Type::NoteOn) {
                        v->markStart(ev.when);
                    } else {
                        v->markRelease(ev.when);
                    }
                    break;
                }
            }

            r = (r + 1) % EVENT_RING_SIZE;
        }
        eventRead_.store(r, std::memory_order_release);
    }

    // Build a quick lookup: bus id -> buffer pointer
    // Master bus is always present; unknown bus ids fall back to master
    float* masterBuf = nullptr;
    for (auto& bus : buses) {
        if (bus->id == MASTER_BUS_ID) { masterBuf = bus->buffer.data(); break; }
    }

    for (auto& voicePtr : *currentVoices) {
        Voice& voice = *voicePtr;

        if (voice.triggerStart.load(std::memory_order_relaxed)) {
            // Clear `over` before clearing `triggerStart` so reapers (which
            // check `!triggerStart` then `over`) never observe (F, T).
            voice.over.store(false, std::memory_order_release);
            if (voice.triggerStart.exchange(false, std::memory_order_acq_rel)) {
                voice.appliedStartSeq = voice.startSeq.load(std::memory_order_relaxed);
                voice.pendingReleaseAt = std::numeric_limits<double>::infinity();
                if (voice.active && voice.started) {
                    voice.envStage = EnvStage::Attack;
                } else {
                    voice.started = true;
                    voice.active = true;
                    for (int u = 0; u < Voice::MAX_UNISON; u++)
                        voice.phases[u] = 0.0f;
                    voice.envStage = EnvStage::Attack;
                    voice.envLevel = 0.0f;
                    voice.smoothGain.init(sampleRate_);
                    voice.smoothGain.snap(voice.gain.load(std::memory_order_relaxed));
                    voice.smoothPan.init(sampleRate_);
                    voice.smoothPan.snap(voice.pan.load(std::memory_order_relaxed));
                    voice.smoothFreq.init(sampleRate_);
                    voice.smoothFreq.snap(voice.frequency.load(std::memory_order_relaxed));
                }
            }
        }

        if (voice.triggerRelease.exchange(false, std::memory_order_acquire)) {
            const uint32_t rel = voice.releaseSeq.load(std::memory_order_relaxed);
            const bool predatesStart =
                static_cast<int32_t>(rel - voice.appliedStartSeq) < 0;
            if (!predatesStart) {
                voice.pendingReleaseAt = std::min(voice.pendingReleaseAt,
                                                  voice.releaseTime.load(std::memory_order_relaxed));
            }
        }

        if (!voice.active || !voice.started) continue;
        if (voice.envStage == EnvStage::Done) continue;

        int targetBusId = voice.busId.load(std::memory_order_relaxed);
        float* buf = nullptr;
        if (targetBusId != MASTER_BUS_ID) {
            for (auto& bus : buses) {
                if (bus->id == targetBusId) { buf = bus->buffer.data(); break; }
            }
        }
        if (!buf && masterBuf) buf = masterTarget(voice.group.load(std::memory_order_relaxed), masterBuf);
        if (!buf) continue;

        int sendId = voice.sendBusId.load(std::memory_order_relaxed);
        float baseSendAmt = voice.sendAmount.load(std::memory_order_relaxed);
        float* sendBuf = nullptr;
        if (sendId >= 0 && baseSendAmt > 0.0f) {
            for (auto& bus : buses) {
                if (bus->id == sendId) { sendBuf = bus->buffer.data(); break; }
            }
        }

        voice.smoothFreq.set(voice.frequency.load(std::memory_order_relaxed));
        voice.smoothGain.set(voice.gain.load(std::memory_order_relaxed));
        voice.smoothPan.set(voice.pan.load(std::memory_order_relaxed));
        float pitchBendSemitones = voice.pitchBend.load(std::memory_order_relaxed);
        float attRate = voice.attackRate.load(std::memory_order_relaxed);
        float decCoeff = voice.decayCoeff.load(std::memory_order_relaxed);
        float susLevel = voice.sustainLevel.load(std::memory_order_relaxed);
        float relCoeff = voice.releaseCoeff.load(std::memory_order_relaxed);
        double startTime = voice.startTime.load(std::memory_order_relaxed);
        Waveform wf = voice.waveform.load(std::memory_order_relaxed);

        std::shared_ptr<const WavetableBank> wtBank;
        if (wf == Waveform::Wavetable) {
            wtBank = voice.wavetable.load(std::memory_order_acquire);
            if (!wtBank) continue;
        }

        bool isNoise = (wf == Waveform::WhiteNoise || wf == Waveform::PinkNoise
                        || wf == Waveform::BrownNoise);

        int unisonN = voice.unisonCountCached;
        {
            uint32_t uv = voice.unisonVersion.load(std::memory_order_acquire);
            if (uv != voice.unisonVersionSeen) {
                voice.unisonVersionSeen = uv;
                unisonN = voice.unisonCount.load(std::memory_order_relaxed);
                voice.unisonCountCached = unisonN;
                float detune = voice.unisonDetune.load(std::memory_order_relaxed);
                float width = voice.unisonStereoWidth.load(std::memory_order_relaxed);
                for (int u = 0; u < unisonN; u++) {
                    if (unisonN > 1) {
                        float t = static_cast<float>(u) / static_cast<float>(unisonN - 1);
                        voice.unisonDetunes[u] = detune * (t - 0.5f);
                        voice.unisonPans[u] = width * (t * 2.0f - 1.0f);
                    } else {
                        voice.unisonDetunes[u] = 0.0f;
                        voice.unisonPans[u] = 0.0f;
                    }
                }
            }
        }
        float unisonGainNorm = 1.0f / std::sqrt(static_cast<float>(unisonN));

        float voiceSpatialGain = 1.0f;
        float voiceSpatialPan = 0.0f;
        HeadParams voiceHeadParams;
        bool voiceSpatialActive = voice.spatial.spatialEnabled.load(std::memory_order_relaxed);
        if (voiceSpatialActive) {
            auto sr = computeSpatial(listener_, voice.spatial);
            voiceSpatialGain = sr.gain;
            voiceSpatialPan = sr.pan;
            voiceHeadParams = computeHeadParams(sr, headModel_, sampleRate_,
                                                voice.spatial.occlusion.load(std::memory_order_relaxed));
            float dop = computeDopplerRatio(
                listener_, voice.spatial,
                dopplerFactor_.load(std::memory_order_relaxed),
                speedOfSound_.load(std::memory_order_relaxed)
                    / metresPerUnit_.load(std::memory_order_relaxed));
            voice.spatial.lastDopplerRatio.store(dop, std::memory_order_relaxed);
            if (dop != 1.0f)
                pitchBendSemitones += 12.0f * std::log2(dop);
        }

        bool filterStateChanged = false;
        float filterBaseCutoff = 1000.0f;
        float filterBaseQ = 1.0f;
        {
            uint32_t fv = voice.filterVersion.load(std::memory_order_acquire);
            if (fv != voice.filterVersionSeen) {
                voice.filterVersionSeen = fv;
                bool wasEnabled = voice.filter.enabled;
                voice.filter.enabled = voice.filterEnabled.load(std::memory_order_relaxed);
                voice.filter.type = static_cast<BiquadFilter::Type>(
                    voice.filterType.load(std::memory_order_relaxed));
                filterStateChanged = true;
                if (voice.filter.enabled && !wasEnabled) {
                    voice.filter.reset();
                    voice.filter.primed = false;
                }
            }
            filterBaseCutoff = voice.filterFrequency.load(std::memory_order_relaxed);
            filterBaseQ = voice.filterQ.load(std::memory_order_relaxed);
        }

        for (int i = 0; i < numFrames; i++) {
            double t = baseTime + i * sampleDt;
            if (t < startTime) continue;

            if (t >= voice.pendingReleaseAt) {
                voice.pendingReleaseAt = std::numeric_limits<double>::infinity();
                if (voice.envStage == EnvStage::Attack || voice.envStage == EnvStage::Decay
                    || voice.envStage == EnvStage::Sustain) {
                    voice.envStage = EnvStage::Release;
                }
            }

            switch (voice.envStage) {
                case EnvStage::Attack:
                    voice.envLevel += attRate;
                    if (voice.envLevel >= 1.0f) {
                        voice.envLevel = 1.0f;
                        voice.envStage = EnvStage::Decay;
                    }
                    break;
                case EnvStage::Decay:
                    voice.envLevel = susLevel + (voice.envLevel - susLevel) * decCoeff;
                    if (voice.envLevel - susLevel < 0.001f) {
                        voice.envLevel = susLevel;
                        voice.envStage = EnvStage::Sustain;
                    }
                    break;
                case EnvStage::Sustain:
                    voice.envLevel = susLevel;
                    if (susLevel < 0.0001f) voice.finish();
                    break;
                case EnvStage::Release:
                    voice.envLevel *= relCoeff;
                    if (voice.envLevel < 0.0001f) voice.finish();
                    break;
                case EnvStage::Done:
                case EnvStage::Idle:
                    break;
            }

            if (voice.envStage == EnvStage::Done) break;

            ModValues mod;
            modMatrix_.process(mod, voice.modState, voice.envLevel, sampleRate_);

            float baseFreq = voice.smoothFreq.next();
            float gain = voice.smoothGain.next();
            float basePan = voice.smoothPan.next();

            float totalPitchSemitones = pitchBendSemitones + mod.pitch;
            float freq = baseFreq * std::exp2(totalPitchSemitones / 12.0f);

            float finalGain = gain * voice.envLevel * mod.gain;
            float finalPan = std::clamp(basePan + mod.pan, -1.0f, 1.0f);

            if (voiceSpatialActive) {
                finalGain *= voiceSpatialGain;
                finalPan = 0.0f;
            }

            float sumL = 0.0f, sumR = 0.0f;
            float monoSum = 0.0f;

            if (isNoise) {
                float s = generateNoise(wf, voice.noiseState);
                monoSum = s;
                float panL, panR;
                panGains(finalPan, panL, panR);
                sumL = s * panL;
                sumR = s * panR;
            } else {
                for (int u = 0; u < unisonN; u++) {
                    float uFreq = freq * std::exp2(voice.unisonDetunes[u] / 12.0f);
                    float uPhaseInc = uFreq / static_cast<float>(sampleRate_);

                    float s;
                    if (wf == Waveform::Wavetable) {
                        s = wtBank->sample(voice.phases[u], uPhaseInc);
                    } else {
                        s = generateSample(wf, voice.phases[u], uPhaseInc);
                    }

                    s *= unisonGainNorm;
                    monoSum += s;

                    float uPan = std::clamp(finalPan + voice.unisonPans[u], -1.0f, 1.0f);
                    float panL, panR;
                    panGains(uPan, panL, panR);
                    sumL += s * panL;
                    sumR += s * panR;

                    voice.phases[u] += std::isfinite(uPhaseInc) ? uPhaseInc : 0.0f;
                    if (!std::isfinite(voice.phases[u])) voice.phases[u] = 0.0f;
                    else voice.phases[u] -= std::floor(voice.phases[u]);
                }
            }

            if (voice.filter.enabled) {
                if (i == 0 || filterStateChanged) {
                    voice.filter.frequency = std::clamp(filterBaseCutoff * mod.filterFreq, 20.0f, 20000.0f);
                    voice.filter.Q = std::clamp(filterBaseQ * mod.filterQ, 0.1f, 30.0f);
                    voice.filter.computeCoefficients(sampleRate_);
                    voice.filter.prepareSmoothing(numFrames);
                    filterStateChanged = false;
                }
                float filteredMono = voice.filter.process(monoSum, 0);
                voice.filter.stepSmoothing();
                float ratio = (monoSum != 0.0f) ? filteredMono / monoSum : 0.0f;
                sumL *= ratio;
                sumR *= ratio;
            }

            float outL = sumL * finalGain;
            float outR = sumR * finalGain;

            if (voiceSpatialActive)
                voice.spatialFilter.process(outL, outR, voiceHeadParams);

            buf[i * 2]     += outL;
            buf[i * 2 + 1] += outR;

            if (sendBuf) {
                float sendLevel = std::clamp(baseSendAmt + mod.delaySend, 0.0f, 1.0f);
                float sendGain = gain * voice.envLevel * sendLevel;
                sendBuf[i * 2]     += sumL * sendGain;
                sendBuf[i * 2 + 1] += sumR * sendGain;
            }
        }
    }

    if (!voiceCleanupNeeded_.load(std::memory_order_relaxed)) {
        for (auto& v : *currentVoices) {
            if (v->started && (v->envStage == EnvStage::Done || !v->active)
                && !v->persistent.load(std::memory_order_relaxed)) {
                voiceCleanupNeeded_.store(true, std::memory_order_release);
                break;
            }
        }
    }

    samplesGenerated_.fetch_add(static_cast<uint64_t>(numFrames), std::memory_order_relaxed);
}

void Engine::reapFinishedVoicesLocked()
{
    auto current = voices_.load();
    bool needRebuild = false;
    for (auto& v : *current) {
        if (!v->triggerStart.load(std::memory_order_acquire)
            && v->over.load(std::memory_order_acquire)
            && !v->persistent.load(std::memory_order_relaxed)) {
            needRebuild = true;
            break;
        }
    }
    if (!needRebuild) return;

    auto newList = std::make_shared<VoiceList>();
    newList->reserve(current->size());
    for (auto& v : *current) {
        bool finished = !v->triggerStart.load(std::memory_order_acquire)
                        && v->over.load(std::memory_order_acquire);
        bool persistent = v->persistent.load(std::memory_order_relaxed);
        if (!finished || persistent) newList->push_back(v);
    }
    voices_.store(std::move(newList));
}

} // namespace broaudio
