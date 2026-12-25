#pragma once

// What an AudioWorklet needs of the program that hosts broaudio. broaudio owns
// the audio half (src/api/host_audio_worklet*.cpp): the thread, the graph, the
// processors and their ports. Reading a module's file, mounting the web APIs a
// worklet realm has, compiling the module and cloning messages are the host's.

#include "embed/embed.h"

#include <memory>
#include <span>
#include <string>

namespace broaudio::api {

// A message cloned for the other side of a worklet port: the host's own type.
struct WorkletMessage {
    virtual ~WorkletMessage() = default;
};

struct WorkletModule {
    std::string path;           // UTF-8: what its imports resolve against, and its name in reports
    std::string code;
    bool inlineSource = false;  // a blob: or data: URL's, or broaudio's own: there is no file at `path`
};

class AudioWorkletHost {
public:
    virtual ~AudioWorkletHost() = default;

    // ---- on the JS thread that owns the AudioContext ----

    // Reads the module `url` names for the calling page. False with `error`
    // set when it may not be read or is not there.
    virtual bool load(const std::string& url, WorkletModule& out, std::string& error) = 0;
    // Whatever enterRealm needs of the calling page.
    virtual std::shared_ptr<void> page() = 0;

    // ---- on the worklet's own thread ----

    // Mounts the web APIs of an AudioWorkletGlobalScope: a console, URL, text
    // encoding, structuredClone, EventTarget, MessagePort. No timers.
    virtual void enterRealm(const std::shared_ptr<void>& page) = 0;
    // Compiles and runs a module in that realm.
    virtual bronze::embed::CallResult run(const WorkletModule& module) = 0;
    virtual void leaveRealm() = 0;

    // ---- on either ----

    // Structured clone, both halves. Each throws into the program what
    // postMessage throws (a DataCloneError).
    virtual std::shared_ptr<WorkletMessage> serialize(bronze::Value value,
                                                      std::span<const bronze::Value> transfers) = 0;
    virtual bronze::Value deserialize(const WorkletMessage& message) = 0;
    // An exception nothing in the program caught.
    virtual void report(bronze::Value thrown, const char* where) = 0;
    // From any thread: have the JS thread tick soon (tickAsyncJobs).
    virtual void wake() = 0;
};

// Process-wide. Until it is set, audioWorklet.addModule() rejects with a
// NotSupportedError.
void setAudioWorkletHost(std::shared_ptr<AudioWorkletHost> host);
std::shared_ptr<AudioWorkletHost> audioWorkletHost();

// Ends every worklet the calling thread's contexts have and joins its thread:
// before the page's code or the engine goes away. shutdownAudio() calls it.
void stopAudioWorklets();

}  // namespace broaudio::api
