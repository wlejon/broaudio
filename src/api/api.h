#pragma once

#include "broaudio/engine.h"
#include "broaudio/media_element_output.h"
#include "broaudio/synth/synth_graph.h"

#include <functional>
#include <memory>
#include <string>

namespace bronze { class Value; }

namespace broaudio::api {

/// Unwrap a JS `SynthGraph` instance, plain descriptor object, or JSON string.
std::shared_ptr<const broaudio::SynthGraph> synthGraphFromValue(bronze::Value v);

/// Mount Web Audio API constructors and globals (AudioContext, AudioNode, GainNode,
/// OscillatorNode, BiquadFilterNode, AnalyserNode, AudioBuffer, PannerNode, DelayNode, etc.)
/// into the current Bronze realm.
void installAudio();

/// Mount the `bro.mic` live audio streaming API into the current Bronze realm.
void installMic();

/// Mount `bro.ear` (measure / compare / spectrogram: offline analysis of a
/// finished clip, include/broaudio/ear/ear.h; fit: a SynthGraph parameter
/// search against them, ear/fit.h) into the current Bronze realm.
/// Creates `bro` and `bro.ear` when absent and otherwise adds to them, so
/// another library's members of `bro.ear` (brosoundml's `loadClap`) survive
/// in either install order. Needs no audio engine: pure computation, safe in
/// a worker realm. File paths resolve through setPathResolver below.
void installEar();

/// Mount the global `SynthGraph` class (synthesis graphs: construct from a
/// plain-object description, render offline to an AudioBuffer). installAudio
/// calls it; it needs no engine, so a worker realm may call it alone.
/// AudioContext's createSynthGraph / playSynth / releaseSynth come with
/// installAudio.
void installSynthGraph();

/// Drain pending microphone audio chunks into JS onChunk callback, and settle
/// the background work the AudioContext started (tickAsyncJobs below).
/// Safe and recommended to invoke once per frame / tick from the main JS thread.
void drainMicChunks();

/// Settle background work the JS API started on worker threads —
/// `createClipFromFileAsync`, which decodes and resamples off the JS thread
/// and resolves its promise here, and the async `bro.ear.fit`, whose scorer
/// calls, onProgress and onDone run here. Also the control-rate tick of AudioParam
/// automation: scheduled ramps and curves are evaluated here and written to
/// the sources already playing, and a finished AudioBufferSourceNode's
/// `onended` handler runs here. Joins the finished jobs and resolves or
/// rejects their promises on the calling (JS) thread; never blocks on work
/// still running. drainMicChunks() calls it, so a host that already pumps
/// the mic once per frame gets it for free; a host that does not calls this
/// once per frame itself. Settling runs promise reactions only when the
/// host next drains microtasks.
void tickAsyncJobs();

/// Settle thread-local audio work (such as `bro.ear.fit` jobs) on a Worker
/// thread without touching main-thread live AudioContext or AudioWorklet state.
void tickWorkerAudio();

/// Join and release thread-local Worker audio jobs (`bro.ear.fit`) before a
/// Worker thread tears down its Bronze heap.
void shutdownWorkerAudio();

/// Tear down live audio contexts, worklets, mic/loopback captures, media
/// element sources, and async jobs on hot reload while preserving the
/// configured audio engine / provider for the reloaded page.
void shutdownForReload();

/// How a path handed to the file loaders and savers (`createClipFromFile`,
/// `createClipFromFileAsync`, `createStreamFromFile`, `decodeAudioFile`,
/// `saveWav`, `exportRecordingToWav`, `savePreset`, `loadPreset`, and
/// `bro.ear`'s clip paths and spectrogram PNG) becomes a
/// filesystem path. Unset, the path is used as given; a host sets its `fs`
/// resolver so a relative path or a mount path ("/app/assets/hit.ogg") means
/// what it means to the app. A path about to be WRITTEN resolves through its
/// parent directory (which exists) so the file lands beside it. Process-wide:
/// every realm shares the host's filesystem.
void setPathResolver(std::function<std::string(const std::string&)> resolver);

/// What createMediaElementSource asks the host for: the output of an <audio>
/// or <video> element's JS value, null for anything else. The element holds
/// it; the node goes when the element does. Unset, there are no such elements.
void setMediaElementOutput(std::function<std::shared_ptr<MediaElementOutput>(bronze::Value element)> of);

/// The same for createMediaStreamSource and a MediaStream that the host plays.
/// Null for the microphone's stream, which the engine has itself.
void setMediaStreamOutput(std::function<std::shared_ptr<MediaElementOutput>(bronze::Value stream)> of);

// ---- Access -----------------------------------------------------------------
//
// Which files a program may touch is the host's decision, not broaudio's:
// every loader and saver asks the host's one access gate,
// bronze::embed::checkAccess (embed/embed_access.h), with the path resolved
// (setPathResolver; a saver's through its parent directory), absolute and
// lexically normal (UTF-8), on the JS thread that made the call, before the
// file is opened or any work is queued. With no gate installed every path is
// allowed and nothing below changes. (Capture, the microphone and loopback,
// asks its own question: AccessKind::Capture.)
//
// What each native asks:
///   createClipFromFile, createClipFromFileAsync, createStreamFromFile,
///   decodeAudioFile, loadPreset, bro.ear's clip paths (measure, compare,
///   spectrogram, fit's reference)                    the path Read
///   saveWav, exportRecordingToWav, savePreset,
///   bro.ear.spectrogram's `path` PNG                 the path Write
///   (written through bro.image.encodePngFile when the realm has it, which asks)
//
// A refusal is bronze::embed::newAccessError: an Error whose `message` is the
// gate's sentence (named PermissionRevoked for a grant taken back), `code` is
// "EACCES" and `path` the absolute path asked about. A synchronous native
// throws it; createClipFromFileAsync returns a promise rejected with it and
// starts no worker. Nothing is read or written.

/// Retrieve the active broaudio::Engine pointer.
/// If no engine has been set via setAudioEngine, lazily creates and initializes
/// a shared default engine instance (trying device output first, falling back to headless).
broaudio::Engine* getAudioEngine();

/// Explicitly provide an external broaudio::Engine to back the Web Audio and Mic APIs.
/// Contexts open on the one before are closed: call this while that one still lives
/// (with null, before the host replaces it).
void setAudioEngine(broaudio::Engine* engine);

/// As setAudioEngine, but the host's engine is asked for only when a script
/// first needs one (an AudioContext, a clip, the mic): a page that never
/// plays a sound never opens the audio device. The provider runs on the JS
/// thread and its answer is kept; setAudioEngine clears it.
void setAudioEngineProvider(std::function<broaudio::Engine*()> provider);

/// Shut down and reset the default engine instance if created.
void shutdownAudio();

} // namespace broaudio::api

// Global namespace aliases for compatibility
using broaudio::api::installAudio;
using broaudio::api::installMic;
using broaudio::api::installEar;
using broaudio::api::shutdownAudio;
