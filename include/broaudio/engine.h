#pragma once

#include <condition_variable>
#include <span>

#include "broaudio/graph_source.h"
#include "broaudio/engine_types.h"
#include "broaudio/mix/output_stage.h"

namespace broaudio {

class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Opens the output through an AudioSystem (audio_system.h). A missing
    // device is no failure: the engine runs on a timer until there is one.
    // Returns false, leaving the engine uninitialised, when
    // AudioDeviceConfig::backend names an API that is not there; callers fall
    // back to initHeadless().
    bool init();
    bool init(const AudioDeviceConfig& config);
    bool initHeadless();
    void shutdown();

    // Non-realtime maintenance — reaps finished voices, reclaims RCU
    // snapshots and delivers device events (setAudioDeviceEventCallback).
    // Call from a non-audio thread (e.g., UI tick). Safe to call frequently;
    // each call is cheap when no work is pending.
    void update();

    double currentTime() const;
    int sampleRate() const { return sampleRate_; }

    // From a frame being rendered to its being heard, in seconds, as the device
    // tells it now. 0.0 in headless mode (no device).
    double outputLatencySeconds() const;
    // Internal master limiter lookahead delay (seconds; 0 when limiter disabled).
    double limiterLookaheadSeconds() const;
    int limiterLookaheadFrames() const;
    // User-configured AV-sync output latency offset (e.g., virtual audio cables / Bluetooth).
    void setOutputLatencyOffsetSeconds(double seconds);
    double outputLatencyOffsetSeconds() const {
        return outputLatencyOffsetSec_.load(std::memory_order_relaxed);
    }
    // End-to-end playout latency: device + limiter lookahead + user offset.
    double totalPlayoutLatencySeconds() const;
    // Torn-free correlation between samplesGenerated_ and steady_clock ms.
    PlayoutClockSnapshot playoutClockSnapshot() const;
    // From a sound at the microphone to the engine having it; 0.0 when the mic
    // is not capturing.
    double inputLatencySeconds() const;

    // --- Audio devices ---

    // The backend in use: "pipewire", "wasapi", "coreaudio", "null", or "none" (headless).
    const char* audioBackendName() const;
    // Devices the backend sees; empty in headless mode.
    std::vector<DeviceInfo> audioDevices(DeviceFlow flow) const;
    // The connection to the devices, for streams beside the engine's own; null
    // in headless mode.
    const std::shared_ptr<AudioSystem>& audioSystem() const { return system_; }
    // Playback / mic stream state: rate, period, latency, current device.
    // Default-constructed when that stream is not open.
    // Moves the playback to a device by its DeviceInfo id; empty: the default,
    // followed as it changes. Main thread.
    void setOutputDevice(const std::string& id)
    {
        deviceConfig_.outputDevice = id;
        if (stream_) stream_->setOutput(StreamOutput{.device = id, .periodSeconds = outputPeriodSeconds_});
    }
    // How often the device asks for sound (a wish); 0: AudioDeviceConfig's.
    void setOutputPeriodSeconds(double seconds)
    {
        if (seconds == outputPeriodSeconds_) return;
        outputPeriodSeconds_ = seconds;
        if (stream_) stream_->setOutput(StreamOutput{.device = deviceConfig_.outputDevice, .periodSeconds = seconds});
    }
    const std::string& outputDevice() const { return deviceConfig_.outputDevice; }
    StreamSideInfo outputStreamInfo() const;
    StreamSideInfo inputStreamInfo() const;
    DeviceStreamStats outputStreamStats() const;
    // Device hotplug, default-device changes and our streams moving between
    // devices. Delivered from update(), on its thread. Streams opened on the
    // default device follow the default by themselves; this is for UI and
    // logging.
    void setAudioDeviceEventCallback(std::function<void(const DeviceEvent&)> fn);

    // --- Voices (synthesis) ---

    int createVoice();
    void removeVoice(int id);
    void setWaveform(int id, Waveform wf);
    void setFrequency(int id, float freq);
    void setGain(int id, float gain);
    void setVoicePan(int id, float pan);
    void setVoicePitchBend(int id, float semitones);
    void setVoiceWavetable(int id, std::shared_ptr<const WavetableBank> bank);
    void setAttackTime(int id, float seconds);
    void setDecayTime(int id, float seconds);
    void setSustainLevel(int id, float level);
    void setReleaseTime(int id, float seconds);
    void setVoiceNote(int id, int noteNumber, float velocity);
    void setVoicePersistent(int id, bool persistent);
    void setVoiceFilterEnabled(int id, bool enabled);
    void setVoiceFilterType(int id, BiquadFilter::Type type);
    void setVoiceFilterFrequency(int id, float freq);
    void setVoiceFilterQ(int id, float q);
    void setVoiceUnisonCount(int id, int count);
    void setVoiceUnisonDetune(int id, float semitones);
    void setVoiceUnisonStereoWidth(int id, float width);
    void startVoice(int id, double when);
    void stopVoice(int id, double when);
    /// Whether a started voice has sounded to its end, or is gone.
    bool voiceOver(int id);

    // --- Modulation ---

    ModMatrix& modMatrix() { return modMatrix_; }

    // --- Mix buses ---

    static constexpr int MASTER_BUS_ID = 0;

    /// Master bus mapping table helper: bus 0 is master
    Bus* masterBus() const { return findBus(MASTER_BUS_ID).get(); }

    // Returns the bus id; feeds into master, or, with `tap`, that ring alone (Bus::tap).
    int createBus(std::shared_ptr<RingBuffer<float>> tap = nullptr);
    void deleteBus(int busId);                     // cannot delete master
    // rampSeconds > 0: linear ramp from the current gain, landing on `gain`
    // exactly rampSeconds later (sample-accurate on the audio clock). 0: a
    // ~5 ms de-zipper, so moving it every frame is click-free. The bus's aux
    // send follows the same per-sample gain.
    void setBusGain(int busId, float gain, float rampSeconds = 0.0f);
    float getBusGain(int busId) const;
    void setBusPan(int busId, float pan);
    float getBusPan(int busId) const;
    void setBusMuted(int busId, bool muted);
    bool getBusMuted(int busId) const;

    // Bus solo. While at least one bus is soloed, a bus only reaches the mix
    // if it is soloed itself, feeds a soloed bus (descendant subtree of a
    // soloed group bus stays audible), or carries a soloed bus's audio toward
    // master (ancestors keep mixing — audio must still flow through parents).
    // Everything else renders silent, including its aux sends. Sources routed
    // DIRECTLY to an audible ancestor (e.g. straight to master) are not
    // silenced — solo operates on bus outputs, matching Godot's semantics.
    // Mute still wins: a muted+soloed bus is silent. RT-safe: the audio
    // thread does an allocation-free parent-chain walk per bus per block,
    // and only when any solo is active.
    void setBusSolo(int busId, bool solo);
    bool getBusSolo(int busId) const;

    // Per-bus filter control
    int allocateBusFilterSlot(int busId);
    void releaseBusFilterSlot(int busId, int slot);
    void setBusFilterEnabled(int busId, int slot, bool enabled);
    bool getBusFilterEnabled(int busId, int slot) const;
    void setBusFilterType(int busId, int slot, BiquadFilter::Type type);
    BiquadFilter::Type getBusFilterType(int busId, int slot) const;
    void setBusFilterFrequency(int busId, int slot, float freq);
    float getBusFilterFrequency(int busId, int slot) const;
    void setBusFilterQ(int busId, int slot, float q);
    float getBusFilterQ(int busId, int slot) const;
    void setBusFilterGain(int busId, int slot, float gainDB);
    float getBusFilterGain(int busId, int slot) const;

    // Per-bus delay control
    void setBusDelayEnabled(int busId, bool enabled);
    bool getBusDelayEnabled(int busId) const;
    void setBusDelayTime(int busId, float seconds);
    float getBusDelayTime(int busId) const;
    void setBusDelayFeedback(int busId, float fb);
    float getBusDelayFeedback(int busId) const;
    void setBusDelayMix(int busId, float mix);
    float getBusDelayMix(int busId) const;

    // Per-bus compressor control
    void setBusCompressorEnabled(int busId, bool enabled);
    bool getBusCompressorEnabled(int busId) const;
    void setBusCompressorThreshold(int busId, float threshold);
    float getBusCompressorThreshold(int busId) const;
    void setBusCompressorRatio(int busId, float ratio);
    float getBusCompressorRatio(int busId) const;
    void setBusCompressorAttack(int busId, float ms);
    float getBusCompressorAttack(int busId) const;
    void setBusCompressorRelease(int busId, float ms);
    float getBusCompressorRelease(int busId) const;
    void setBusCompressorSidechain(int busId, int sidechainBusId);
    int getBusCompressorSidechain(int busId) const;

    // Per-bus reverb control
    void setBusReverbEnabled(int busId, bool enabled);
    bool getBusReverbEnabled(int busId) const;
    void setBusReverbRoomSize(int busId, float size);
    float getBusReverbRoomSize(int busId) const;
    void setBusReverbDamping(int busId, float damping);
    float getBusReverbDamping(int busId) const;
    void setBusReverbMix(int busId, float mix);
    float getBusReverbMix(int busId) const;

    // Per-bus equalizer control
    void setBusEqEnabled(int busId, bool enabled);
    bool getBusEqEnabled(int busId) const;
    void setBusEqBandGain(int busId, int band, float gainDB);
    float getBusEqBandGain(int busId, int band) const;
    void setBusEqMasterGain(int busId, float gainDB);
    float getBusEqMasterGain(int busId) const;

    // Per-bus convolution reverb: uniformly partitioned FFT convolution
    // (dsp/partitioned_convolver.h), fed by whatever reaches the bus — the
    // natural use is a return bus fed by playback/voice/bus sends, mix 1.
    //
    // setBusConvolutionImpulse copies the clip's frames (mono or stereo, at
    // the engine rate like every clip) and prepares the partition spectra on
    // the calling thread — never the audio thread; a 3 s stereo IR takes a
    // few ms — then publishes the convolver lock-free. The clip may be deleted
    // afterwards. clipId -1 clears the IR. Returns false for an unknown bus or
    // clip, a streaming clip, or an allocation failure. Swapping IRs starts
    // the new one with an empty history (the old tail stops).
    // Latency is PartitionedConvolver::kDefaultBlock frames (5.8 ms).
    // The IR is not normalised. Mix: 0 dry .. 1 fully wet (default 1),
    // de-zippered per sample. The slot is EffectSlot::Convolution, last in the
    // default order. A bus with convolution enabled runs the interpreted
    // effect chain (the JIT pipeline does not fuse it).
    // Spread (0 default .. 1): how much of each side of what comes in is heard
    // by the IR's other channel. At 0 a source at the left echoes at the left
    // alone; at 1 a room's echo reaches both ears, wherever its source is.
    bool setBusConvolutionImpulse(int busId, int clipId);
    int getBusConvolutionImpulse(int busId) const;
    void setBusConvolutionSpread(int busId, float spread);
    float getBusConvolutionSpread(int busId) const;
    void setBusConvolutionMix(int busId, float mix);
    float getBusConvolutionMix(int busId) const;
    void setBusConvolutionEnabled(int busId, bool enabled);
    bool getBusConvolutionEnabled(int busId) const;

    // Per-bus effect chain order. Positions past `count` are refilled with
    // the slots the list did not name, in default order, so a partial order
    // never runs an effect twice or drops one.
    void setBusEffectOrder(int busId, const EffectSlot* order, int count);

    // Per-bus JIT pipeline control
    void setBusJitEnabled(int busId, bool enabled);
    bool isBusJitEnabled(int busId) const;
    bool isBusJitActive(int busId) const;
    JitCompiler& jitCompiler() noexcept { return jitCompiler_; }

    // Per-bus distortion/waveshaper control
    void setBusDistortionEnabled(int busId, bool enabled);
    bool getBusDistortionEnabled(int busId) const;
    void setBusDistortionMode(int busId, DistortionMode mode);
    DistortionMode getBusDistortionMode(int busId) const;
    void setBusDistortionDrive(int busId, float drive);
    float getBusDistortionDrive(int busId) const;
    void setBusDistortionMix(int busId, float mix);
    float getBusDistortionMix(int busId) const;
    void setBusDistortionOutputGain(int busId, float gain);
    float getBusDistortionOutputGain(int busId) const;
    void setBusDistortionCrushBits(int busId, float bits);
    float getBusDistortionCrushBits(int busId) const;
    void setBusDistortionCrushRate(int busId, float rate);
    float getBusDistortionCrushRate(int busId) const;

    // Per-bus chorus/flanger control
    void setBusChorusEnabled(int busId, bool enabled);
    bool getBusChorusEnabled(int busId) const;
    void setBusChorusRate(int busId, float hz);
    float getBusChorusRate(int busId) const;
    void setBusChorusDepth(int busId, float seconds);
    float getBusChorusDepth(int busId) const;
    void setBusChorusMix(int busId, float mix);
    float getBusChorusMix(int busId) const;
    void setBusChorusFeedback(int busId, float fb);
    float getBusChorusFeedback(int busId) const;
    void setBusChorusBaseDelay(int busId, float seconds);
    float getBusChorusBaseDelay(int busId) const;

    // Per-bus metering (read from main thread, written by audio thread)
    float getBusPeakL(int busId) const;
    float getBusPeakR(int busId) const;
    float getBusRmsL(int busId) const;
    float getBusRmsR(int busId) const;

    // Voice/clip bus routing
    void setVoiceBus(int voiceId, int busId);
    void setPlaybackBus(int instanceId, int busId);

    // Aux sends (voice, clip, and bus)
    void setVoiceSend(int voiceId, int sendBusId, float amount);
    // Playback sends are post-fader, post-spatial (the send carries the air,
    // delay and head colouring). rampSeconds as setBusGain; the amount is
    // de-zippered without one. Changing the target bus switches at once.
    void setPlaybackSend(int instanceId, int sendBusId, float amount, float rampSeconds = 0.0f);
    void setBusSend(int busId, int sendBusId, float amount);

    // --- Master output ---

    void setMasterGain(float gain);
    float masterGain() const { return masterGain_.load(std::memory_order_relaxed); }

    // --- Master pause ---
    // Suspends the engine's output clock: the realtime callback feeds silence
    // to the device without processing the graph, and renderBlock() becomes a
    // no-op — so voices, clip playback, scheduled events, and currentTime()
    // all freeze in place and resume exactly where they stopped. This is a
    // transport suspend, not a mute: nothing advances, nothing is dropped,
    // and playback rate/pitch are untouched on resume. RT-safe (one relaxed
    // atomic read on the audio thread).
    void setMasterPaused(bool paused) { masterPaused_.store(paused, std::memory_order_relaxed); }
    bool masterPaused() const { return masterPaused_.load(std::memory_order_relaxed); }

    // --- Master limiter (the app's part of OutputConfig::limiter) ---
    void setLimiterEnabled(bool enabled);
    void setLimiterThreshold(float thresholdDb);
    void setLimiterRelease(float releaseMs);
    LimiterStats limiterStats() const;
    void resetLimiterStats();

    // --- Output stage: the listener's part of the output (mix/output_stage.h) ---
    OutputStage& output() { return output_; }
    const OutputStage& output() const { return output_; }
    // Groups: a bus's counts where it feeds master, a sound's going straight there.
    void setBusGroup(int busId, SoundGroup group);
    void setVoiceGroup(int voiceId, SoundGroup group);
    void setPlaybackGroup(int instanceId, SoundGroup group);

    // --- Filters (master bus shortcuts) ---

    static constexpr int MAX_FILTERS = Bus::MAX_FILTERS;

    int allocateFilterSlot();
    void releaseFilterSlot(int slot);
    void setFilterEnabled(int slot, bool enabled);
    void setFilterType(int slot, BiquadFilter::Type type);
    void setFilterFrequency(int slot, float freq);
    void setFilterQ(int slot, float q);
    void setFilterGain(int slot, float gainDB);

    // --- Delay (master bus shortcuts) ---

    void setDelayEnabled(bool enabled);
    void setDelayTime(float seconds);
    void setDelayFeedback(float fb);
    void setDelayMix(float mix);

    // --- Analysis ---

    AnalysisBuffer& outputBuffer() { return outputBuffer_; }
    const AnalysisBuffer& outputBuffer() const { return outputBuffer_; }
    AnalysisBuffer& micBuffer() { return micBuffer_; }
    const AnalysisBuffer& micBuffer() const { return micBuffer_; }

    // Get spectrum magnitudes from the output analysis buffer.
    // Returns `numBins` magnitude values (linear scale).
    // numBins should be a power of 2 (max 8192).
    std::vector<float> getSpectrum(int numBins) const;

    // --- Microphone ---

    // The microphone, mono at the engine rate, handled in the same callback as
    // the output. Returns false after initHeadless() (a headless engine has no
    // device and never opens the mic; drive taps with injectMicSamples()), when
    // the host refuses it, or when there is no microphone.
    //
    // The microphone is open from startMicCapture() to stopMicCapture(), and
    // while there is a live tap (MicTapConfig::live), whichever is longer:
    // whoever stops listening never closes it for another, and the last one
    // does close it.
    bool startMicCapture();
    // Which microphone, which of its channels, and how it is processed. Raw is
    // the least delay, for hearing yourself. Applies now if capturing.
    void setMicInput(const StreamInput& input);
    const StreamInput& micInput() const { return micInput_; }
    void stopMicCapture();
    bool isMicCapturing() const { return micCapturing_; }
    void setMicMuted(bool muted) { micMuted_.store(muted, std::memory_order_relaxed); }
    bool isMicMuted() const { return micMuted_.load(std::memory_order_relaxed); }
    void setMicMonitorGain(float g) { micMonitorGain_.store(g, std::memory_order_relaxed); }
    float micMonitorGain() const { return micMonitorGain_.load(std::memory_order_relaxed); }
    void setMicBus(int busId) { micBusId_.store(busId, std::memory_order_relaxed); }
    int micBus() const { return micBusId_.load(std::memory_order_relaxed); }

    // Multi-consumer mic-frame dispatch. Each tap describes the rate, frame
    // size, and AGC it wants; the audio thread fans the raw mic chunk out to
    // every active tap (each resampling / AGC-ing / chunking as configured)
    // before the samples reach the analysis ring and the mix.
    // This is the sole audio-thread mic hook — very-low-latency consumers
    // (wake-word detectors, ASR frontends, level meters) attach a tap and do
    // real-time-safe work directly in the callback (no allocations after
    // addMicTap, no locks, no blocking).
    //
    // addMicTap / removeMicTap / getMicTapStats are safe to call from any
    // single thread (typically the main thread) but must NOT be called
    // concurrently with each other — the registry is single-writer + multi-
    // reader (RCU). The audio thread reads via a wait-free snapshot.
    //
    // Returns an opaque id; kInvalidMicTapId on failure (callback is null,
    // targetRate < 0, chunkFrames < 0, or the resampler stream could not be
    // created). Pass the id to removeMicTap when the consumer goes away.
    MicTapId addMicTap(const MicTapConfig& cfg, MicTapCallback cb);
    void     removeMicTap(MicTapId id);
    MicTapStats getMicTapStats(MicTapId id) const;

    // Offline / headless seam — fan `numSamples` of mono FP32 audio out to the
    // active mic taps exactly as the recording callback would, but WITHOUT
    // touching the analysis ring (so it never races that
    // publication). Lets a headless script or unit test drive
    // tap consumers (resample → AGC → chunk → callback) with synthetic audio.
    //
    // MUST NOT be called concurrently with live capture: it mutates the same
    // per-tap resampler / AGC / chunk-buffer state the audio thread owns. Use
    // it only when no recording device is open (the headless default) or while
    // capture is stopped.
    void injectMicSamples(const float* samples, int numSamples);

    // --- Sample-accurate event scheduling ---

    // Schedule a noteOn/noteOff to be dispatched sample-accurately in the audio callback.
    // `when` is engine time in seconds (from currentTime()).
    void scheduleNoteOn(int voiceId, double when);
    void scheduleNoteOff(int voiceId, double when);

    // --- Offline processing ---

    // Render numFrames of audio without outputting to any device.
    // Drives the full pipeline (voices, clips, bus effects, mix, limiter)
    // and updates metering, analysis buffers, and recording.
    // Use in headless mode (after initHeadless()) to pump the audio engine.
    // A no-op while an output device stream is open: its callback drives the
    // pipeline, and a second driver would race it.
    void renderBlock(int numFrames);
    // A source whose sound is made elsewhere (graph_source.h). One removed may
    // still be asked for the block being rendered now.
    void addGraphSource(std::shared_ptr<GraphSource> source);
    void removeGraphSource(const GraphSource* source);

    // Process mono samples through a bus's effect chain offline (non-realtime).
    // Creates a temporary bus with cloned params, processes in chunks, returns mono output.
    // Safe to call from the main thread. Does not affect live audio.
    std::vector<float> processEffectsOffline(int busId, const float* monoInput, int numSamples);

    // --- Recording ---

    void startRecording(int channels = 1, double maxSeconds = 60.0);
    void stopRecording();
    bool isRecording() const { return recording_.load(std::memory_order_relaxed); }
    std::vector<float> getRecordBuffer() const { return recordOutput_; }
    int recordChannels() const { return recordOutputChannels_; }
    static constexpr size_t MAX_RECORD_SAMPLES = size_t(1) << 27;

    // Non-intrusive post-limiter playout monitor tap (for AV-sync recording).
    void startMonitorTap(double maxSeconds = 60.0);
    bool stopMonitorTap(MonitorCapture& out);
    bool isMonitorTapActive() const { return monitorActive_.load(std::memory_order_relaxed); }

    // --- Audio Clips ---

    int createClip(const float* samples, int numSamples, int channels = 1);
    void deleteClip(int clipId);
    int getClipSampleCount(int clipId) const;   // returns frame count
    int getClipChannels(int clipId) const;
    std::vector<float> getClipWaveform(int clipId, int numBins) const;

    // --- Clip Playback ---

    int playClip(int clipId, float gain = 1.0f, bool loop = false);
    // Sample-accurate scheduled playback: begin the clip when the audio clock
    // reaches `when` seconds (engine time, from currentTime()). A `when` at or
    // before now plays immediately. Use this to queue streamed chunks so they
    // join on the audio thread without main-thread setTimeout jitter or drift.
    int playClipAt(int clipId, double when, float gain = 1.0f, bool loop = false);

    using ClipPlayOptions = EngineClipPlayOptions;
    int playClip(int clipId, const ClipPlayOptions& opts);

    using SynthPlayOptions = EngineSynthPlayOptions;
    int playSynth(std::shared_ptr<const SynthGraph> graph, const SynthPlayOptions& opts);
    // Plays a program's own stereo source (clip/playback_source.h) from the next block.
    int playSource(std::shared_ptr<PlaybackSource> source, float gain = 1.0f, int busId = MASTER_BUS_ID);
    // Note-off: the voice's holding envelopes move on to their release (a
    // looping voice crossfades into its release tail).
    void releaseSynth(int instanceId);
    // Queue a sample-timed excitation onto a live synth playback (lock-free).
    bool exciteSynth(int instanceId, const SynthExcitation& ev);
    // Inject mid-ring excitation energy onto a persistent synth playback.
    bool seedSynthEnergy(int instanceId, uint8_t channel, float energy);
    // Hot-update per-layer parameters on a persistent synth playback without resetting state.
    bool reconfigureSynth(int instanceId, const SynthTrigger& trigger);
    // Set some of its parameters, (index, value), the others staying as they
    // are. False when it has ended, or is a loop, whose sound is rendered already.
    bool setSynthParams(int instanceId, std::span<const std::pair<int, float>> changed);
    // The voice of a synth playback; null for any other id.
    std::shared_ptr<const SynthVoice> synthVoice(int instanceId) const;
    // Per-shape measured CPU cost across all interned synth layer shapes.
    std::vector<SynthShapeCost> synthShapeStats() const { return synthShapeCosts(); }

    // Move a playback's loop window while it plays (Web Audio lets loopStart /
    // loopEnd change mid-playback). Frames relative to the region start; an
    // invalid window loops the whole region. No-op for unknown ids.
    void setPlaybackLoopPoints(int instanceId, int loopStartFrame, int loopEndFrame);

    // What a playback id is doing right now, answered from the playback's own
    // state rather than inferred from its cursor:
    //   Invalid    never existed, or stopped/finished and already dropped
    //   Scheduled  started with a `when` the audio clock has not reached yet
    //   Playing    producing audio (a streaming playback counts while open)
    //   Paused     setPlaybackPlaying(false)
    //   Finished   played to its end (or its duration) and is waiting to be
    //              dropped
    // Main-thread query; reads atomics only.
    enum class PlaybackState : uint8_t { Invalid, Scheduled, Playing, Paused, Finished };
    PlaybackState getPlaybackState(int instanceId) const;
    bool isPlaybackPlaying(int instanceId) const {
        return getPlaybackState(instanceId) == PlaybackState::Playing;
    }

    void stopPlayback(int instanceId);

    // Stop a clip playback at engine time `when` (seconds), sample-accurately
    // on the audio clock like ClipPlayOptions::when: the playback mixes up to
    // that sample and then reports Finished. A `when` at or before now stops
    // at once (stopPlayback). Calling again moves the stop. A stop at or
    // before the scheduled start finishes the playback without sounding it.
    // Streams are not affected by a scheduled stop; close them instead.
    void stopPlaybackAt(int instanceId, double when);

    // --- Streaming PCM source (live voice / network audio) ---
    //
    // A persistent, spatializable playback fed PCM frame-by-frame instead of
    // from a fixed clip. Returns a playback instance id usable with every
    // setPlayback*/setPlaybackSpatial* method (gain, pan, bus, sends, 3D
    // position). The audio thread reads a ring the producer appends to, so a
    // continuous stream plays click-free without per-frame clip churn.
    //
    //   int s = createStream(1);                  // mono voice source
    //   setPlaybackSpatialEnabled(s, true);
    //   setPlaybackSpatialPosition(s, x, y, z);
    //   pushStreamSamples(s, pcm, n);             // per received packet
    //   ...
    //   closeStream(s);
    //
    // ringFrames 0 selects a ~2 s default at the engine rate. Returns -1 on bad
    // args. pushStreamSamples is single-producer (call from one thread); samples
    // must be at the engine sample rate (resample on the producer side).
    int  createStream(int channels = 1, int ringFrames = 0);
    // `numSamples` is the total interleaved sample count (frames * channels).
    // Returns frames written.
    int  pushStreamSamples(int instanceId, const float* samples, int numSamples);
    void closeStream(int instanceId);

    // --- Disk-streamed file playback ---
    //
    // Play a large audio file WITHOUT decoding it into RAM: a cold worker
    // thread decodes the file incrementally (WAV, FLAC, MP3, Ogg Vorbis, and
    // Ogg Opus when built with libopus), resamples to the engine rate, and
    // feeds the same streaming ring a live PCM stream uses. The returned
    // playback instance id works with every setPlayback* control (gain, pan,
    // bus, sends, rate, spatial) and with seekPlayback. Playback starts
    // automatically once the prebuffer is decoded. Looping follows
    // setPlaybackLoop live: the worker rewinds the decoder at EOF, so loops
    // are seamless. A non-looping stream that has played its last frame
    // reports PlaybackState::Finished (it stays open until closeStream). On
    // ring underrun the mixer emits silence and counts it (getStreamStats).
    //
    // Returns the playback instance id, or -1 on failure with *outError set
    // to an actionable message (unreadable file, unsupported codec, >2
    // channels). Close with closeStream (also stops + joins the worker).
    int createStreamFromFile(const char* path, std::string* outError = nullptr);
    int createStreamFromFile(const char* path, const FileStreamOptions& opts,
                             std::string* outError = nullptr);

    // Ring/underrun statistics for a streaming playback (disk or live PCM).
    // stats.valid is false when the id is not an active streaming playback.
    StreamStats getStreamStats(int instanceId) const;

    // A disk stream's file length in seconds: exact from the container for
    // WAV, FLAC, Ogg Vorbis and Ogg Opus, from a frame-header scan at open
    // for MP3. 0 for live PCM streams, clips and unknown ids.
    double getStreamDuration(int instanceId) const;

    // rampSeconds as setBusGain. A ramp set before the playback's first mixed
    // block starts from the gain it replaced (play at 0, ramp to 1 = fade-in).
    void setPlaybackGain(int instanceId, float gain, float rampSeconds = 0.0f);
    void setPlaybackLoop(int instanceId, bool loop);
    void setPlaybackRegion(int instanceId, int start, int end);
    void setPlaybackPlaying(int instanceId, bool playing);
    void setPlaybackRate(int instanceId, float rate);
    void setPlaybackPan(int instanceId, float pan);
    // Normalized 0..1 position: clips within the region (wraps when
    // looping); disk streams getPlaybackPositionSeconds / getStreamDuration
    // (0 while the duration is unknown); live PCM streams 0.
    float getPlaybackPosition(int instanceId) const;

    // Jump the playback cursor to `seconds`.
    //  - Clip playbacks: seconds are measured from the playback region start
    //    (the whole clip unless setPlaybackRegion narrowed it); clamped to
    //    the region. Takes effect at the next mixed block (within a few ms).
    //  - Disk-streamed playbacks (createStreamFromFile): seconds are file
    //    time; the decode worker seeks the codec, already-buffered audio is
    //    skipped via a lock-free fence, and playback resumes once the worker
    //    has refilled from the new position (silence in between, counted as
    //    underrun). Seeking a finished stream restarts it.
    //  - Live PCM streams (createStream): no backing store — no-op.
    void seekPlayback(int instanceId, double seconds);

    // Playback position in seconds — the seconds-domain counterpart of the
    // normalized getPlaybackPosition. Clip playbacks: seconds from the region
    // start (wraps when looping). Disk streams: current file time (seek-
    // aware), in [0, duration] — a looping stream wraps back to 0 at each
    // pass, a finished one reads its duration. Live PCM streams: seconds of
    // audio consumed since the stream opened. Returns 0 for unknown handles.
    double getPlaybackPositionSeconds(int instanceId) const;

    // --- Spatial (listener) ---

    void setListenerPosition(float x, float y, float z);
    void setListenerOrientation(float fx, float fy, float fz, float ux, float uy, float uz);
    void setListenerVelocity(float x, float y, float z);
    const Listener& listener() const { return listener_; }

    // --- Doppler ---
    //
    // Global pitch-shift from relative listener/source motion, applied to
    // spatialized sources on the render thread: clip playbacks compose the
    // ratio into their resampling rate (multiplies setPlaybackRate), voices
    // fold it into pitch (12·log2(ratio) semitones on top of pitch bend).
    // Model + clamps: see computeDopplerRatio in spatial/listener.h — ratio
    // is clamped to [0.5, 2.0]. factor 0 (or all-zero velocities, the
    // default) disables; 1 is physical; >1 exaggerates. Applies to streaming
    // playbacks too — their ring mixer interpolates, same as clip playback.
    void setDopplerFactor(float factor);
    float dopplerFactor() const { return dopplerFactor_.load(std::memory_order_relaxed); }

    // Last Doppler ratio the mixer applied to a spatialized source (1.0
    // until one has been mixed with doppler active). Introspection/testing.
    float getPlaybackDopplerRatio(int instanceId) const;
    float getVoiceDopplerRatio(int voiceId) const;

    // --- Head model (spatial filtering) ---

    HeadModel& headModel() { return headModel_; }
    const HeadModel& headModel() const { return headModel_; }
    void setHeadModelEnabled(bool enabled);
    void setHeadModelIldStrength(float strength);
    void setHeadModelBehindAttenuation(float atten);
    void setHeadModelNearCutoff(float front, float behind);
    void setHeadModelFarCutoffRatio(float ratio);
    void setHeadModelElevation(float nearHz, float farHz);
    void setHeadModelCutoffRange(float minHz, float maxHz);

    // --- Spatial sources (voice) ---

    void setVoiceSpatialEnabled(int voiceId, bool enabled);
    void setVoiceSpatialPosition(int voiceId, float x, float y, float z);
    void setVoiceSpatialVelocity(int voiceId, float x, float y, float z);
    void setVoiceSpatialRefDistance(int voiceId, float dist);
    void setVoiceSpatialMaxDistance(int voiceId, float dist);
    void setVoiceSpatialRolloff(int voiceId, float rolloff);
    void setVoiceSpatialDistanceModel(int voiceId, DistanceModel model);
    void setVoiceSpatialOcclusion(int voiceId, float occlusion);

    // --- Spatial sources (clip playback) ---

    void setPlaybackSpatialEnabled(int instanceId, bool enabled);
    void setPlaybackSpatialPosition(int instanceId, float x, float y, float z);
    void setPlaybackSpatialVelocity(int instanceId, float x, float y, float z);
    void setPlaybackSpatialRefDistance(int instanceId, float dist);
    void setPlaybackSpatialMaxDistance(int instanceId, float dist);
    void setPlaybackSpatialRolloff(int instanceId, float rolloff);
    void setPlaybackSpatialDistanceModel(int instanceId, DistanceModel model);
    void setPlaybackSpatialOcclusion(int instanceId, float occlusion);

    // --- Physical distance (clip playbacks and streams) ---
    //
    // World scale: metres per position unit (default 1). Air absorption and
    // propagation delay measure the true source-listener distance in metres;
    // the Doppler model's speed of sound is converted to units with it.
    // Distance gain (refDistance / maxDistance / rolloff) stays in units:
    // loudness is the caller's decision, these only shape the character.
    void setSpatialMetresPerUnit(float metres);
    float spatialMetresPerUnit() const { return metresPerUnit_.load(std::memory_order_relaxed); }

    // Air absorption (ISO 9613-1, see spatial/air_absorption.h). The
    // spatializer looks up, each block, the air filter for the playback's
    // current distance x strength and moves its seven section poles and mixes
    // linearly across the block, so a moving source darkens smoothly. Separate from
    // occlusion, which keeps its own lowpass in the head stage.
    //   setSpatialAirConditions: temperature °C (clamped -20..50) and relative
    //     humidity % (clamped 1..100); defaults 20 / 50. Refits the filter
    //     table (tens of ms) and publishes it lock-free.
    //     The first setPlaybackSpatialAirAbsorption(true) fits the default
    //     table the same way, so engines that never use air never pay for it.
    //     Fitted tables are kept for the process, by sample rate and
    //     conditions, so a second engine reuses the first's.
    //     With waitForTable false it does not wait for the fit: the playback
    //     is heard without air until the table is published.
    //   prepareAirTable: start fitting the current conditions' table on a
    //     thread if none is published; publish it once fitted. Never waits;
    //     true once a table is published. Call it each frame to publish.
    //   setSpatialAirAbsorptionStrength: multiplies the absorbing distance
    //     (0 = none, 1 = physical, 2 = twice the air); default 1.
    //   setPlaybackSpatialAirAbsorption: per playback, default off. Applies
    //     while the playback is spatialized.
    void setSpatialAirConditions(float temperatureC, float relativeHumidityPct);
    void setSpatialAirAbsorptionStrength(float strength);
    float spatialAirAbsorptionStrength() const { return airStrength_.load(std::memory_order_relaxed); }
    void setPlaybackSpatialAirAbsorption(int instanceId, bool enabled, bool waitForTable = true);
    bool prepareAirTable();
    std::shared_ptr<const AirFilterTable> airFilterTable() const {
        RcuDomain::ReadScope rcuScope(rcu_);
        return airTable_.load();
    }

    // Propagation delay: a spatialized playback with it on is heard
    // distance / speedOfSound later, capped at the max delay.
    //  - A one-shot's onset lands exactly at that delay (the line snaps to the
    //    distance on the first block), and a finished one-shot keeps playing
    //    until its delayed tail has arrived.
    //  - Loops, streams and moving sources run a continuous 4-point
    //    interpolated delay line whose delay follows the distance through two
    //    cascaded one-poles (~20 ms), so steps in position at the caller's
    //    frame rate never click.
    //  - Doppler falls out of the delay line (the read cursor speeds up while
    //    the path shortens): with the delay on, the rate-based Doppler of
    //    setDopplerFactor is NOT applied to that playback, so nothing is
    //    counted twice, and getPlaybackDopplerRatio reports the delay line's
    //    effective ratio. The line's slew is clamped to a ratio in [0.5, 2].
    //  - Enable it before the playback starts sounding: switching it on
    //    mid-play restarts the line (a gap of the current delay), and off
    //    jumps to the undelayed signal.
    //  setSpatialSpeedOfSound: metres per second, default 343 (clamped >= 1).
    //  setSpatialMaxPropagationDelay: seconds, default 0.5, clamped 0..10.
    //    Raising it reallocates the lines of playbacks that have the delay on
    //    (restarting them); memory is capacity x channels floats each.
    //  setPlaybackSpatialPropagationDelay: default off; allocates the line on
    //    the calling thread.
    void setSpatialSpeedOfSound(float metresPerSecond);
    float spatialSpeedOfSound() const { return speedOfSound_.load(std::memory_order_relaxed); }
    void setSpatialMaxPropagationDelay(float seconds);
    float spatialMaxPropagationDelay() const { return maxPropagationDelay_.load(std::memory_order_relaxed); }
    void setPlaybackSpatialPropagationDelay(int instanceId, bool enabled);
    // Reset per-voice spatial chain (delay, air, HRTF, gain/pan ramps) and
    // optionally SynthVoice resonator state when reusing a pooled playback slot.
    void resetPlaybackSpatialState(int instanceId, bool clearSynthState = true);
    void setPlaybackEarlyReflections(int instanceId, const EarlyReflectionTap* taps, int count);
    void setSpatialPanningModel(bool hrtf) { spatialHrtf_.store(hrtf, std::memory_order_relaxed); }
    bool spatialHrtfEnabled() const { return spatialHrtf_.load(std::memory_order_relaxed); }
    void setPlaybackSpatialHrtf(int instanceId, int mode);

    // Lock-free snapshot of all active spatialized clip/stream/synth playbacks
    // (used by world acoustics occlusion bridging and 4D audio-visual critics).
    std::vector<SpatialPlaybackInfo> activeSpatialPlaybacks() const;

    // Compiled voice chains (spatial/voice_jit.h). Each playback's per-voice
    // chain runs through a brass kernel shared by every voice of its shape
    // once that kernel is compiled (off the audio thread, requested the first
    // time the mixer meets the shape), and interpreted until then or when the
    // build has no brass backend. Both paths produce identical samples.
    //  setVoiceJitEnabled: default on; off forces the interpreted chain (A/B).
    //  isVoiceJitAvailable: the build can compile kernels at all.
    //  voiceJitActiveVoices: voices the last mixed block ran compiled.
    //  precompileVoiceJit: compile and publish every shape now, blocking
    //    (tens of ms per shape the process has not compiled before; kernels
    //    are shared by all engines). Returns the number published. Optional:
    //    for deterministic offline renders, benches and tests.
    void setVoiceJitEnabled(bool enabled) { voiceJitEnabled_.store(enabled, std::memory_order_relaxed); }
    bool isVoiceJitEnabled() const { return voiceJitEnabled_.load(std::memory_order_relaxed); }
    bool isVoiceJitAvailable() const { return voiceJitBackendAvailable(); }
    int voiceJitActiveVoices() const { return voiceJitVoices_.load(std::memory_order_relaxed); }
    int precompileVoiceJit() { return voiceJit_.compileAllSync(); }

    // --- Audio file I/O ---

    // Create a clip by loading an audio file (WAV, FLAC, MP3, Ogg Vorbis;
    // Ogg Opus when built with libopus). Returns clip id on success, -1 on failure.
    int createClipFromFile(const char* path);

    // As createClipFromFile, but on failure *outError receives an actionable
    // message (decode error, size cap, resample failure) instead of only a
    // log line. Safe to call from a non-audio background thread — bindings
    // use this to reject an async load with the real reason.
    int createClipFromFileEx(const char* path, std::string* outError);

    // Async version — decodes and resamples on a background thread.
    // Returns a future that resolves to the clip id (-1 on failure).
    std::future<int> createClipFromFileAsync(const char* path);

    // Maximum decoded clip size in bytes. Files exceeding this after decode
    // are rejected (createClipFromFile returns -1). Default ~200 MB.
    // Set to 0 to disable the limit.
    void setMaxClipDecodedBytes(size_t bytes) { maxClipDecodedBytes_ = bytes; }
    size_t maxClipDecodedBytes() const { return maxClipDecodedBytes_; }

    // Export the current recording buffer to a WAV file.
    // Returns true on success. Call after stopRecording().
    bool exportRecordingToWav(const char* path);

    // --- Preset application ---

    void applyVoicePreset(int voiceId, const VoicePreset& preset);
    void applyBusPreset(int busId, const BusPreset& preset);
    void applyModPreset(const ModPreset& preset);
    void applyEnginePreset(const EnginePreset& preset);

private:
    // Type aliases (must precede method declarations that use them)
    using VoiceList = std::vector<std::shared_ptr<Voice>>;
    using ClipList = std::vector<std::shared_ptr<AudioClip>>;
    using PlaybackList = std::vector<std::shared_ptr<ClipPlayback>>;
    using BusList = std::vector<std::shared_ptr<Bus>>;
    using GraphSourceList = std::vector<std::shared_ptr<GraphSource>>;

    // The device callback (AudioBlockFn), on its realtime thread.
    static void deviceCallback(void* userdata, const AudioBlock& block);
    void mixMic(float* stereo, int numFrames) const;
    // One block of the whole pipeline: into `out` for the device's callback;
    // null for renderBlock(), which has no microphone and no one listening.
    void renderChunk(float* out, int numFrames);
    void mixGraphSources(float* masterBuf, int numFrames);
    void generateSamples(int numFrames, const BusList& buses);
    void processBusEffects(Bus& bus, int numFrames);
    void processBusFilters(Bus& bus, float* buf, int numFrames);
    void processBusDelay(Bus& bus, float* buf, int numFrames);
    void processBusCompressor(Bus& bus, float* buf, int numFrames);
    void processBusChorus(Bus& bus, float* buf, int numFrames);
    void processBusDistortion(Bus& bus, float* buf, int numFrames);
    void processBusReverb(Bus& bus, float* buf, int numFrames);
    void processBusEqualizer(Bus& bus, float* buf, int numFrames);
    void processBusConvolution(Bus& bus, float* buf, int numFrames);
    void updateBusMeters(Bus& bus, int numFrames);
    // Advance a bus's gain ramp over the block into bus.gainBlock (once per
    // block, before the parent mix and the aux send read it).
    void advanceBusGain(Bus& bus, int numFrames);
    void mixBusIntoParent(Bus& child, Bus& parent, int numFrames);
    void mixBusInto(Bus& child, float* dst, int numFrames);
    // A child bus into its parent (or its group's sum), then its aux send.
    void mixChildBus(const BusList& buses, Bus& bus, int numFrames);
    // Where sound bound for master goes: its group's sum while routed.
    float* masterTarget(int group, float* masterBuf) {
        return output_.routing() ? output_.groupBuffer(group) : masterBuf;
    }
    void mixBusSend(Bus& bus, Bus& target, float amount, int numFrames);

    // Clip playback mixing (engine_playback_mix.cpp): for each playback the
    // source stage reads the clip or stream into planar scratch, the
    // spatializer fills a VoiceChainParams, and runVoiceChain does the rest.
    // Shared by the headless and realtime paths.
    void mixPlaybacks(int numFrames, const BusList& buses);
    // Source stages. Write `numFrames` raw (pre-gain) frames per channel into
    // L/R (R only for stereo), zero where silent. Return true when the source
    // has ended (content, duration or scheduled stop); they never deactivate
    // the playback themselves.
    bool sourceClip(ClipPlayback* pb, AudioClip* clip, float rate, int numFrames,
                    uint64_t blockStart, float* L, float* R);
    void sourceStream(ClipPlayback* pb, AudioClip* clip, float rate, int numFrames,
                      float* L, float* R);
    // Allocate (or grow) a playback's propagation delay line. Control thread.
    void ensureDelayBuffer(ClipPlayback& pb, int channels);
    // Chain scratch; called by init / initHeadless.
    void initDistanceState(int maxFrames);
    // Fit the air table for the current conditions if none is published yet.
    void ensureAirTable();

    void processMicSamples(const float* samples, int numSamples);

    // RCU reclamation domain — must be declared before any AtomicSharedPtr
    // member so the slots can bind to it in their initializers.
    mutable RcuDomain rcu_;

    // RCU voice list
    AtomicSharedPtr<const VoiceList> voices_{rcu_, std::make_shared<const VoiceList>()};
    std::mutex voiceWriteMutex_;
    int nextVoiceId_ = 1;
    // Set by audio thread when one-shot voices finish; cleared by update().
    std::atomic<bool> voiceCleanupNeeded_{false};
    void reapFinishedVoicesLocked();

    std::shared_ptr<Voice> findVoice(int id);

    // RCU clip list
    AtomicSharedPtr<const ClipList> clips_{rcu_, std::make_shared<const ClipList>()};
    std::mutex mediaWriteMutex_;

    // RCU playback list
    AtomicSharedPtr<const PlaybackList> playbacks_{rcu_, std::make_shared<const PlaybackList>()};

    int nextClipId_ = 1;
    int nextPlaybackId_ = 1;

    std::shared_ptr<AudioClip> findClip(int clipId) const;
    std::shared_ptr<ClipPlayback> findPlayback(int instanceId) const;

    // Create a streaming clip + persistent playback pair (shared by
    // createStream and createStreamFromFile). Returns the playback id.
    int createStreamPlayback(int channels, int ringFrames, bool startPlaying,
                             bool startPending, float gain, bool loop,
                             std::shared_ptr<AudioClip>& outClip,
                             std::shared_ptr<ClipPlayback>& outPb);

    // Disk-stream workers, keyed by playback id. Control plane only
    // (create/close/shutdown on the main thread) — the audio thread never
    // touches this list; it sees only the clip ring.
    std::vector<std::unique_ptr<FileStreamRunner>> fileStreams_;
    mutable std::mutex fileStreamsMutex_;
    void stopFileStream(int instanceId);   // stop + join + erase, if present
    void stopAllFileStreams();

    // RCU bus list — master bus is always id 0
    AtomicSharedPtr<const BusList> buses_{rcu_, std::make_shared<const BusList>()};
    std::mutex busWriteMutex_;
    int nextBusId_ = 1;   // 0 is reserved for master

    AtomicSharedPtr<const GraphSourceList> graphSources_{rcu_, std::make_shared<const GraphSourceList>()};
    std::mutex graphSourceMutex_;

    std::shared_ptr<Bus> findBus(int busId) const;

    // JIT compilation service and topology sync
    JitCompiler jitCompiler_;
    void syncBusJitTopology(Bus& bus);

    // Number of currently-soloed buses. Maintained by setBusSolo/deleteBus
    // under busWriteMutex_; read (relaxed) by the audio thread as the fast
    // "any solo active?" gate.
    std::atomic<int> soloCount_{0};

    // True when `bus` may mix into its parent under the current solo state:
    // no solo active, bus soloed, soloed ancestor (subtree of a soloed group
    // stays audible), or soloed descendant (ancestors carry solo audio to
    // master). Audio-thread safe: bounded loops over the RCU snapshot, no
    // allocation, no locks.
    bool busAudibleUnderSolo(const BusList& buses, const Bus& bus) const;

    // Modulation
    ModMatrix modMatrix_;

    // Spatial
    Listener listener_;
    HeadModel headModel_;
    std::atomic<float> dopplerFactor_{1.0f};
    std::atomic<float> metresPerUnit_{1.0f};
    std::atomic<float> speedOfSound_{343.0f};
    std::atomic<float> maxPropagationDelay_{0.5f};
    std::atomic<float> airStrength_{1.0f};
    std::atomic<float> airTemperature_{20.0f};
    std::atomic<float> airHumidity_{50.0f};
    std::atomic<bool> spatialHrtf_{false};
    AtomicSharedPtr<const AirFilterTable> airTable_{rcu_};
    std::mutex airWriteMutex_;   // serialises air-table publishes
    // Planar source scratch (2 x MAX) and the chain's stereo scratch (2 x MAX),
    // pre-sized at init; audio thread only.
    std::vector<float> chainScratch_;
    // Compiled voice chains: per-shape kernel slots + their compile worker.
    VoiceJitCache voiceJit_;
    std::atomic<bool> voiceJitEnabled_{true};
    std::atomic<int> voiceJitVoices_{0};

    // Device I/O.
    AudioDeviceConfig deviceConfig_;
    double outputPeriodSeconds_ = 0.0;   // 0: deviceConfig_'s
    std::shared_ptr<AudioSystem> system_;
    std::unique_ptr<DeviceStream> stream_;
    std::function<void(const DeviceEvent&)> deviceEventFn_;
    StreamInput micInput_;
    // The realtime thread's: this block's microphone (null: none), and when the
    // end of what is rendered so far is heard (0: not known).
    const float* micBlock_ = nullptr;
    int64_t heardNs_ = 0;
    std::atomic<uint64_t> samplesGenerated_{0};
    int sampleRate_ = 48000;
    std::atomic<bool> initialized_{false};
    std::atomic<bool> micCapturing_{false};
    std::atomic<bool> micStarted_{false};   // startMicCapture() without its stopMicCapture()
    bool openMic();
    void closeMic();
    void closeMicIfUnused();
    std::atomic<double> outputLatencyOffsetSec_{0.0};
    // Seq-lock playout clock snapshot published after each rendered chunk.
    // Atomic fields make concurrent seqlock reads/writes C++20 data-race-free.
    struct AtomicPlayoutClock {
        std::atomic<uint64_t> samplePos{0};
        std::atomic<int> sampleRate{48000};
        std::atomic<double> steadyTimeMs{0.0};
        std::atomic<double> totalLatencySeconds{0.0};
        std::atomic<bool> realtime{false};
    };
    mutable std::atomic<uint32_t> clockSeq_{0};
    AtomicPlayoutClock clockSnap_{};
    double secondsUntilHeard() const noexcept;   // of heardNs_, from now
    void publishPlayoutClock(bool realtime) noexcept;

    AnalysisBuffer outputBuffer_{16384};
    AnalysisBuffer micBuffer_{16384};
    // micBuffer_ uses AnalysisBuffer's atomic writePos_ (acquire/release) for
    // SPSC publication; no lock is required between the device callback
    // (writer) and the analysis readers on the main thread.

    using MicTap = EngineMicTap;
    using MicTapList = std::vector<std::shared_ptr<MicTap>>;
    AtomicSharedPtr<const MicTapList> micTaps_{rcu_, std::make_shared<const MicTapList>()};
    // Serialises addMicTap / removeMicTap COW publishes and nextMicTapId_.
    std::mutex micTapWriteMutex_;
    MicTapId nextMicTapId_ = 1;
    // What the host's capture holder holds of each tap, by id (capture_gate.h).
    // The microphone itself is held by the AudioSystem.
    struct MicTapGate {
        std::mutex mu;
        std::condition_variable cv;
        Engine* owner = nullptr;
        bool shuttingDown = false;
        int inFlight = 0;
        explicit MicTapGate(Engine* e) : owner(e) {}
    };
    std::shared_ptr<MicTapGate> micTapGate_{std::make_shared<MicTapGate>(this)};
    std::mutex tapHoldsMu_;
    std::vector<std::pair<MicTapId, uint64_t>> tapHolds_;
    void revokeMicTap(MicTapId id, const std::string& refusal);

    // Dispatch a raw mic chunk to every active tap. Called by processMicSamples
    // on the audio thread, before the ring write.
    void dispatchMicTaps(const float* samples, int numSamples);
    void deliverTapChunk(MicTap& tap, const float* samples, int numSamples);

    std::atomic<float> masterGain_{0.5f};
    std::atomic<bool> masterPaused_{false};
    Smoother smoothMasterGain_;
    OutputStage output_;
    std::atomic<bool> micMuted_{true};
    std::atomic<float> micMonitorGain_{0.5f};
    std::atomic<int> micBusId_{-1};  // -1 = straight to the output, >= 0 = route through bus

    using RecordTap = EngineRecordTap;
    void tapRecord(const float* stereo, int numFrames);
    AtomicSharedPtr<RecordTap> recordTap_{rcu_};
    std::atomic<uint64_t> recordWritePos_{0};
    std::atomic<uint64_t> recordStartPos_{0};
    std::atomic<bool> recording_{false};
    std::vector<float> recordOutput_;
    int recordOutputChannels_ = 1;

    void tapMonitor(const float* stereo, int numFrames, uint64_t blockStart);
    AtomicSharedPtr<EngineMonitorTap> monitorTap_{rcu_};
    std::atomic<uint64_t> monitorStartSample_{0};
    std::atomic<uint64_t> monitorEndSample_{0};
    std::atomic<bool> monitorActive_{false};

    // Sample-accurate scheduled events (main thread writes, audio thread reads)
    using ScheduledEvent = EngineScheduledEvent;
    static constexpr int EVENT_RING_SIZE = 4096;
    ScheduledEvent eventRing_[EVENT_RING_SIZE];
    alignas(64) std::atomic<uint32_t> eventWrite_{0};
    alignas(64) std::atomic<uint32_t> eventRead_{0};

    // Pre-allocated scratch buffer for the output callback (avoids heap
    // allocs on the audio thread).
    std::vector<float> outputScratch_;

    // Max decoded clip size (bytes). 0 = unlimited.
    size_t maxClipDecodedBytes_ = 200 * 1024 * 1024;  // 200 MB
};

} // namespace broaudio
