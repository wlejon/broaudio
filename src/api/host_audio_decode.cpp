// decodeAudioData's work, off the JS thread.
//
// The call copies the file's bytes and returns a pending promise. Two threads
// take the files in the order asked, decode and resample each and lay its
// channels apart; tickAsyncJobs() then makes the AudioBuffer, calls the
// callbacks and settles the promise on the JS thread. A worker holds a plain
// DecodeWork and nothing of the script's: the promise and the callbacks stay
// with the thread that asked.

#include "host_audio_internal.h"

#include <broaudio/dsp/resampler.h>
#include <broaudio/io/audio_file.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace broaudio::api {

namespace {

constexpr size_t kDecodeThreads = 2;
// What makeAudioBufferValue takes at most.
constexpr int64_t kMostSamples = int64_t{1} << 28;

struct DecodeWork {
    std::vector<uint8_t> bytes;
    int rate = 0;                               // the context's
    std::vector<std::vector<float>> channels;   // the worker's answer, or
    std::string error;                          // why there is none
    std::atomic<bool> done{false};
};

void decode(DecodeWork& w) {
    broaudio::AudioFileData data = broaudio::loadAudioFileFromMemory(w.bytes.data(), w.bytes.size());
    std::vector<uint8_t>().swap(w.bytes);
    if (!data.valid()) {
        w.error = data.error.empty() ? "decodeAudioData: failed to decode audio" : data.error;
        return;
    }
    const size_t n = static_cast<size_t>(data.channels);
    std::vector<float> samples = data.sampleRate > 0 && data.sampleRate != w.rate
        ? broaudio::resample(data.samples.data(), data.numFrames, data.channels, data.sampleRate, w.rate)
        : std::move(data.samples);
    const size_t frames = samples.size() / n;
    if (static_cast<int64_t>(frames * n) > kMostSamples) {
        w.error = "decodeAudioData: longer than an AudioBuffer can hold";
        return;
    }
    w.channels.assign(n, std::vector<float>(frames));
    for (size_t c = 0; c < n; ++c) {
        for (size_t i = 0; i < frames; ++i) w.channels[c][i] = samples[i * n + c];
    }
}

// The threads, started by the first file and joined at shutdown.
class Decoders {
public:
    ~Decoders() { stop(); }

    void add(std::shared_ptr<DecodeWork> work) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = false;
            waiting_.push_back(std::move(work));
        }
        if (threads_.size() < kDecodeThreads) threads_.emplace_back([this] { run(); });
        wake_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            waiting_.clear();
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
        threads_.clear();
    }

private:
    void run() {
        for (;;) {
            std::shared_ptr<DecodeWork> work;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [this] { return stopping_ || !waiting_.empty(); });
                if (stopping_) return;
                work = std::move(waiting_.front());
                waiting_.pop_front();
            }
            try {
                decode(*work);
            } catch (const std::exception&) {
                work->channels.clear();
                work->error = "decodeAudioData: out of memory";
            }
            work->done.store(true, std::memory_order_release);
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::shared_ptr<DecodeWork>> waiting_;
    bool stopping_ = false;
    std::vector<std::thread> threads_;
};

struct DecodeJob {
    std::shared_ptr<DecodeWork> work;
    ev::Persistent promise, onSuccess, onError;
};

// Per thread, like the Persistent slots a job holds.
struct Decoding {
    std::vector<std::unique_ptr<DecodeJob>> jobs;
    Decoders decoders;
};
Decoding& decoding() {
    static thread_local Decoding d;
    return d;
}

void callWith(const ev::Persistent& fn, Value arg) {
    if (ev::isFunction(fn.get())) ev::call(fn.get(), ev::undefined(), std::span<const Value>(&arg, 1));
}

void settle(DecodeJob& job) {
    DecodeWork& w = *job.work;
    if (!w.error.empty()) {
        ev::Persistent err(hostMakeDomError("EncodingError", w.error));
        callWith(job.onError, err.get());
        ev::rejectPromise(job.promise.get(), err.get());
        return;
    }
    // (Made empty: the channels are handed over, not copied into it.)
    ev::Persistent buffer(makeAudioBufferValue(static_cast<int>(w.channels.size()), 0, w.rate));
    HostAudioBuffer* host = hostAudioBufferOf(buffer.get());
    host->length = static_cast<int>(w.channels[0].size());
    host->channels = std::move(w.channels);
    callWith(job.onSuccess, buffer.get());
    ev::resolvePromise(job.promise.get(), buffer.get());
}

}  // namespace

Value launchDecode(std::vector<uint8_t> bytes, int rate, Value onSuccess, Value onError) {
    auto job = std::make_unique<DecodeJob>();
    job->onSuccess = ev::Persistent(onSuccess);
    job->onError = ev::Persistent(onError);
    job->promise = ev::Persistent(ev::createPromise());
    job->work = std::make_shared<DecodeWork>();
    job->work->bytes = std::move(bytes);
    job->work->rate = rate;
    Decoding& d = decoding();
    d.decoders.add(job->work);
    d.jobs.push_back(std::move(job));
    return d.jobs.back()->promise.get();
}

void tickDecodes() {
    auto& v = decoding().jobs;
    // Taken out before they are settled: a callback may ask for another.
    std::vector<std::unique_ptr<DecodeJob>> finished;
    std::erase_if(v, [&](std::unique_ptr<DecodeJob>& job) {
        if (!job->work->done.load(std::memory_order_acquire)) return false;
        finished.push_back(std::move(job));
        return true;
    });
    for (auto& job : finished) settle(*job);
}

void shutdownDecodes() {
    Decoding& d = decoding();
    d.decoders.stop();
    d.jobs.clear();
}

}  // namespace broaudio::api
