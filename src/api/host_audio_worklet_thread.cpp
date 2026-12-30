// A WorkletScope's thread: its realm, the jobs the JS thread posts, and the
// pacing of the live quanta. Jobs run one at a time in the order posted, each
// in the realm's compartment, so a processor stuck in a loop ends with the
// scope. While the scope plays, the thread looks at how far ahead it is every
// couple of milliseconds; the audio callback never signals it.

#include "host_audio_worklet.h"

#include <chrono>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace broaudio::api {

namespace {

constexpr auto kLivePoll = std::chrono::milliseconds(2);
constexpr auto kIdlePoll = std::chrono::milliseconds(500);

// (Windows wakes an ordinary sleep only every 15.6 ms.)
class LiveSleep {
public:
#ifdef _WIN32
    LiveSleep()
        : timer_(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)) {}
    ~LiveSleep() {
        if (timer_) CloseHandle(timer_);
    }
    void operator()() {
        LARGE_INTEGER due;
        due.QuadPart = -std::chrono::duration_cast<std::chrono::nanoseconds>(kLivePoll).count() / 100;
        if (timer_ && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_, INFINITE);
        else std::this_thread::sleep_for(kLivePoll);
    }

private:
    HANDLE timer_;
#else
    void operator()() { std::this_thread::sleep_for(kLivePoll); }
#endif
public:
    LiveSleep(const LiveSleep&) = delete;
    LiveSleep& operator=(const LiveSleep&) = delete;
#ifndef _WIN32
    LiveSleep() = default;
#endif
};

}  // namespace

WorkletScope::WorkletScope(std::shared_ptr<AudioWorkletHost> host, double sampleRate, bool live)
    : host_(std::move(host)), page_(host_->page()), sampleRate_(sampleRate), live_(live) {
    thread_ = std::thread([this] { threadMain(); });
}

WorkletScope::~WorkletScope() { stop(); }

void WorkletScope::post(Job job) {
    auto task = std::make_shared<Task>();
    task->job = std::move(job);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (exited_ || stopping_.load(std::memory_order_relaxed)) return;
        tasks_.push_back(std::move(task));
    }
    wake_.notify_one();
}

bool WorkletScope::runSync(Job job) {
    auto task = std::make_shared<Task>();
    task->job = std::move(job);
    std::unique_lock<std::mutex> lock(mutex_);
    if (exited_ || stopping_.load(std::memory_order_relaxed)) return false;
    tasks_.push_back(task);
    wake_.notify_one();
    done_.wait(lock, [&] { return task->finished; });
    return task->completed;
}

void WorkletScope::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_.store(true, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lock(compartmentMutex_);
        if (compartment_) ev::requestCompartmentTerminate(compartment_, "AudioWorklet closed");
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

std::vector<WorkletEvent> WorkletScope::takeEvents() {
    std::lock_guard<std::mutex> lock(eventMutex_);
    return std::exchange(events_, {});
}

bool WorkletScope::settled() {
    std::lock_guard<std::mutex> lock(mutex_);
    return tasks_.empty() && !busy_;
}

void WorkletScope::drive(std::shared_ptr<LiveOutput> output) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        output_ = std::move(output);
    }
    wake_.notify_one();
}

void WorkletScope::emit(WorkletEvent event) {
    {
        std::lock_guard<std::mutex> lock(eventMutex_);
        events_.push_back(std::move(event));
    }
    host_->wake();
}

// Runs `fn` in the realm's compartment. False when the compartment was ended,
// by `fn` or before it.
bool WorkletScope::guarded(const std::function<void()>& fn) {
    if (dead_.load(std::memory_order_relaxed)) return false;
    if (!compartment_) {
        fn();
        return true;
    }
    const ev::CompartmentStatus s = ev::runInCompartment(compartment_, fn);
    if (s.state != ev::CompartmentState::Terminated) return true;
    dead_.store(true, std::memory_order_relaxed);
    if (!stopping_.load(std::memory_order_acquire)) {
        WorkletEvent e;
        e.kind = WorkletEvent::Kind::Dead;
        e.text = s.terminationReason;
        emit(std::move(e));
    }
    return false;
}

void WorkletScope::threadMain() {
#ifdef _WIN32
    if (live_) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    host_->enterRealm(page_);
    {
        auto realm = std::make_unique<WorkletRealm>(*this);
        realm->install();

        ev::CompartmentOptions options;
        options.sliceMs = 0.0;  // no time slices; it can still be ended
        options.stackBytes = size_t{8} << 20;
        options.name = "AudioWorklet";
        ev::Compartment* compartment = ev::createCompartment(ev::currentRealm(), options);
        {
            std::lock_guard<std::mutex> lock(compartmentMutex_);
            compartment_ = compartment;
        }

        LiveSleep liveSleep;
        for (;;) {
            std::deque<std::shared_ptr<Task>> batch;
            std::shared_ptr<LiveOutput> output;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                output = output_;
                batch.swap(tasks_);
                busy_ = !batch.empty();
            }
            if (!batch.empty() && output && output->ahead() && !dead_.load(std::memory_order_relaxed) &&
                !stopping_.load(std::memory_order_acquire)) {
                // Top up the live ring with the current plan before potentially slow JS tasks
                // (createProcessor, postMessage), without pulling a newly published plan ahead of them.
                guarded([&] { output->renderAhead(*realm, /*applyPublished=*/false); });
            }
            for (auto& task : batch) {
                bool completed = false;
                if (!stopping_.load(std::memory_order_acquire)) {
                    guarded([&] {
                        const ev::CallResult r = ev::catchThrow([&]() -> Value {
                            task->job(*realm);
                            realm->flushPorts();
                            return ev::undefined();
                        });
                        if (r.thrown) host_->report(r.value, "AudioWorklet");
                        completed = !r.thrown;
                    });
                }
                task->job = nullptr;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    task->completed = completed;
                    task->finished = true;
                }
                done_.notify_all();
            }
            if (stopping_.load(std::memory_order_acquire)) break;

            const bool playing = output && output->ahead() && !dead_.load(std::memory_order_relaxed);
            guarded([&] {
                if (playing) output->renderAhead(*realm);
                // Also what runs the finalizers that free the blocks behind
                // collected arrays.
                ev::drainMicrotasks();
            });
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_ = false;
            }
            if (playing) {
                liveSleep();
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait_for(lock, kIdlePoll,
                           [&] { return !tasks_.empty() || output_ != output || stopping_.load(std::memory_order_acquire); });
        }

        {
            std::lock_guard<std::mutex> lock(compartmentMutex_);
            compartment_ = nullptr;
        }
        if (compartment) ev::destroyCompartment(compartment);
    }
    host_->leaveRealm();

    std::lock_guard<std::mutex> lock(mutex_);
    exited_ = true;
    busy_ = false;
    for (auto& task : tasks_) task->finished = true;
    tasks_.clear();
    done_.notify_all();
}

}  // namespace broaudio::api
