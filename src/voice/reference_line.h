#pragma once

// What the speakers played, to be read by the time it was played at.
//
// The far sound comes from another device than the microphone's: on a clock of
// its own, in blocks of its own, and on some systems not at all while nothing
// plays. It is laid out here by the times of its blocks, gaps as silence, and
// read at the microphone's times, very slightly fast or slow to stay on them.
// So the canceller sees one fixed delay, not one that starts anew with every
// pause. 48 kHz, one channel; one thread.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace broaudio::voice {

class ReferenceLine {
public:
    ReferenceLine() : ring_(kFrames, 0.0f) {}

    void push(const float* in, int frames, int64_t timeNs)
    {
        if (written_ == 0) endNs_ = timeNs;
        const int64_t off = timeNs - endNs_;
        if (off > kGapNs || off < -kGapNs) {
            // Nothing was played meanwhile (or the clock was set: then what is
            // there stands at the wrong time, which reading takes care of).
            if (off > 0) silence(std::min<int64_t>(off * 48 / 1000000, kFrames));
            endNs_ = timeNs;
        } else {
            endNs_ += off / 16;
        }
        for (int i = 0; i < frames; ++i) ring_[index(written_ + i)] = in[i];
        written_ += frames;
        endNs_ += frames * int64_t{1000000} / 48;
    }

    // Always fills `out`; false when there was nothing for that time.
    bool read(float* out, int frames, int64_t timeNs)
    {
        const double wanted = static_cast<double>(written_) - static_cast<double>(endNs_ - timeNs) * 48e-6;
        const double off = wanted - at_;
        if (std::fabs(off) > kJump) at_ = wanted;
        const double step = 1.0 + (std::fabs(off) > kJump ? 0.0 : std::clamp(off * 0.01 / frames, -0.002, 0.002));
        bool any = false;
        for (int i = 0; i < frames; ++i, at_ += step) {
            const double whole = std::floor(at_);
            const auto n = static_cast<int64_t>(whole);
            if (n < 1 || n + 2 >= written_ || written_ - n >= kFrames - 2) {
                out[i] = 0.0f;
                continue;
            }
            any = true;
            const float t = static_cast<float>(at_ - whole);
            const float a = ring_[index(n - 1)], b = ring_[index(n)], c = ring_[index(n + 1)], d = ring_[index(n + 2)];
            // Catmull-Rom.
            out[i] = b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d + t * (3.0f * (b - c) + d - a)));
        }
        return any;
    }

    void clear()
    {
        written_ = 0;
        at_ = 0.0;
    }

private:
    static constexpr int64_t kFrames = 1 << 16;         // 1.4 s
    static constexpr int64_t kGapNs = 8'000'000;
    static constexpr double kJump = 384.0;              // 8 ms

    static size_t index(int64_t n) { return static_cast<size_t>(n & (kFrames - 1)); }
    void silence(int64_t frames)
    {
        for (int64_t i = 0; i < frames; ++i) ring_[index(written_ + i)] = 0.0f;
        written_ += frames;
    }

    std::vector<float> ring_;
    int64_t written_ = 0;       // frames laid down so far
    int64_t endNs_ = 0;         // when the next one is played
    double at_ = 0.0;           // the next to be read
};

} // namespace broaudio::voice
