#include "broaudio/voice_playout.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <vector>

namespace broaudio {

namespace {

constexpr int kStep = VoicePlayout::kStep;
constexpr int kSlots = 128;
constexpr int kLeastPeriod = 120, kMostPeriod = 720;    // 2.5 to 15 ms: 400 to 67 Hz
constexpr int kLikeFrames = 480;                        // compared to find a period
constexpr int kHistory = 2400;                          // frames kept after they were played
constexpr int kTail = 240;                              // of a bridge, to be faded into what comes
constexpr int kFadeFrom = 1920, kFadeEnd = 5760;        // a bridge is let go from 40 ms to 120
constexpr int kMostLost = 5;                            // packets in a row that are filled in
constexpr int kGap = 960;                               // frames between timestamps that are a silence
constexpr int kLine = 3 * PacketDecoder::kMostFrames;

constexpr int64_t kBinUs = 1'000;
constexpr int kBins = 640;
// How fast a bad stretch of the network is forgotten: in some 10 s.
constexpr float kFade = 0.995f, kOnTime = 0.985f;
constexpr float kLossy = 1.5f;                          // packets lost of late: the next ones are waited for, which know them
constexpr int64_t kWindowUs = 5'000'000;
constexpr int64_t kStepUs = 5'000;
constexpr int64_t kNearUs = 5'000;                       // of its aim the wait is let be
constexpr int64_t kFarBehindUs = 500'000;
constexpr int kAllFarBehind = 10;                       // packets in a row: the network is slower now
constexpr int64_t kNone = std::numeric_limits<int64_t>::min();

int64_t usOf(int64_t frames) { return frames * 125 / 6; }

} // namespace

struct VoicePlayout::Impl {
    struct Slot {
        int64_t sequence = kNone, timestamp = 0;
        size_t size = 0;
        uint8_t bytes[kMostBytes];
    };

    Impl(PacketDecoder& d, const VoicePlayoutConfig& c)
        : decoder(d), channels(std::clamp(c.channels, 1, 2))
        , leastUs(static_cast<int64_t>(1e6 * std::clamp(c.leastDelaySeconds, 0.01, 1.0)))
        , mostUs(std::max(leastUs, static_cast<int64_t>(1e6 * std::min(c.mostDelaySeconds, 2.0))))
        , slots(kSlots), line(static_cast<size_t>(kLine) * channels), decoded(static_cast<size_t>(PacketDecoder::kMostFrames) * channels)
        , loop(static_cast<size_t>(2 * kMostPeriod) * channels), targetUs(leastUs)
    {
        forget();
    }

    PacketDecoder& decoder;
    const int channels;
    const int64_t leastUs, mostUs;
    std::vector<Slot> slots;            // by sequence number
    int held = 0;

    // Interleaved: what was played, for the length of a period or two; then
    // what is to be.
    std::vector<float> line;
    int played = kHistory, end = kHistory;
    std::vector<float> decoded;

    // A bridge: the last periods, round and round.
    std::vector<float> loop;
    int loopFrames = 0, loopAt = 0;
    int bridged = 0;                    // frames since there was sound
    int tail = 0;                       // of it at the line's end, not to be played but faded
    float step[2] = {};                 // from the last sample to the loop's first, fading

    bool resting = true;                // nothing plays
    bool fadeIn = false;
    bool restarted = false;             // the sender's numbers begin anew after this
    int64_t expected = kNone;           // the sequence number after the line's end
    int64_t lineEnd = 0;                // its timestamp
    int frame = 960;                    // of a packet
    int untilNext = 0;                  // frames before the length may change again
    int64_t now = 0;

    // The network.
    int64_t lastSequence = kNone, lastTimestamp = 0;
    int64_t base = 0, least = 0, leastWas = 0, windowStart = kNone;     // arrival less timestamp, at the least
    float lateness[kBins] = {};
    float losses = 0.0f;                // of late
    int farBehind = 0;                  // packets in a row that came too late to be played
    int64_t targetUs;
    int64_t networkUs = leastUs, extraUs = 0;   // what the network asks for, and the owner beside it

    VoicePlayoutStats stats;

    float* at(int frameIndex) { return line.data() + static_cast<ptrdiff_t>(frameIndex) * channels; }
    int ahead() const { return end - played; }
    int playable() const { return end - played - tail; }
    int64_t behindUs(int64_t timestamp) const { return now - base - usOf(timestamp); }
    float mono(int frameIndex) { const float* s = at(frameIndex); return channels == 2 ? s[0] + s[1] : 2.0f * s[0]; }

    // ---- arriving ---------------------------------------------------------

    void forget()
    {
        for (Slot& s : slots) s.sequence = kNone;
        held = 0;
        lastSequence = windowStart = kNone;
        std::fill(std::begin(lateness), std::end(lateness), 0.0f);
        networkUs = leastUs;
        targetUs = networkUs + extraUs;
    }

    void measure(int64_t timestamp)
    {
        const int64_t transit = now - usOf(timestamp);
        farBehind = windowStart != kNone && transit - base > targetUs + kFarBehindUs ? farBehind + 1 : 0;
        if (farBehind >= kAllFarBehind) {
            // By the wait of before there would be no sound until it is forgotten.
            windowStart = kNone;
            farBehind = 0;
            std::fill(std::begin(lateness), std::end(lateness), 0.0f);
        }
        if (windowStart == kNone) {
            windowStart = now;
            least = leastWas = transit;
        } else if (now - windowStart > kWindowUs) {
            // Two windows, so that clocks which drift apart are followed.
            windowStart = now;
            leastWas = least;
            least = transit;
        }
        least = std::min(least, transit);
        base = std::min(least, leastWas);

        for (float& n : lateness) n *= kFade;
        lateness[std::clamp<int64_t>((transit - base) / kBinUs, 0, kBins - 1)] += 1.0f;
        float all = 0.0f, below = 0.0f;
        for (float n : lateness) all += n;
        int enough = 0;
        while (enough + 1 < kBins && (below += lateness[enough]) < all * kOnTime) ++enough;
        // (What is played now has to be there to its last frame.)
        losses *= kFade;
        const int64_t repair = losses > kLossy ? usOf(frame) : 0;
        networkUs = std::clamp((enough + 1) * kBinUs + kStepUs + repair, leastUs, mostUs);
        targetUs = networkUs + extraUs;
    }

    void insert(uint16_t sequence16, uint32_t timestamp32, const uint8_t* packet, size_t size)
    {
        int64_t sequence = sequence16, timestamp = timestamp32;
        if (lastSequence != kNone) {
            sequence = lastSequence + static_cast<int16_t>(static_cast<uint16_t>(sequence16 - static_cast<uint16_t>(lastSequence)));
            timestamp = lastTimestamp + static_cast<int32_t>(timestamp32 - static_cast<uint32_t>(lastTimestamp));
            if (std::abs(sequence - lastSequence) > 1000 || std::abs(timestamp - lastTimestamp) > 30 * kSampleRate) {
                forget();
                restarted = true;
                sequence = sequence16;
                timestamp = timestamp32;
            }
        }
        if (lastSequence == kNone || sequence > lastSequence) {
            lastSequence = sequence;
            lastTimestamp = timestamp;
        }
        measure(timestamp);
        if (!restarted && expected != kNone && sequence < expected) {
            ++stats.late;
            return;
        }
        Slot& s = slots[static_cast<size_t>(sequence & (kSlots - 1))];
        if (s.sequence == sequence) {
            ++stats.repeated;
            return;
        }
        if (s.sequence != kNone) {
            // Nobody takes them: the newer is worth more.
            if (s.sequence > sequence) return;
            ++stats.lost;
        } else {
            ++held;
        }
        s.sequence = sequence;
        s.timestamp = timestamp;
        s.size = size;
        std::copy_n(packet, size, s.bytes);
    }

    Slot* first()
    {
        if (held == 0) return nullptr;
        Slot* found = nullptr;
        for (Slot& s : slots)
            if (s.sequence != kNone && (!found || s.sequence < found->sequence)) found = &s;
        return found;
    }
    void release(Slot& s)
    {
        s.sequence = kNone;
        --held;
    }

    // ---- likeness ---------------------------------------------------------

    // How far from `from` the sound is most like that at `from`, `least` to
    // `most` frames on (`way` 1) or back (-1), and how alike it is there: 1 for
    // the same.
    int likeness(const float* a, const float* b, int way, int leastLag, int mostLag, int frames, float* alike) const
    {
        const auto one = [&](const float* s, int i) { s += static_cast<ptrdiff_t>(i) * channels; return channels == 2 ? s[0] + s[1] : 2.0f * s[0]; };
        const auto score = [&](int lag, int by) {
            float cross = 0.0f, ea = 1e-9f, eb = 1e-9f;
            for (int i = 0; i < frames; i += by) {
                const float x = one(a, i), y = one(b, i + way * lag);
                cross += x * y;
                ea += x * x;
                eb += y * y;
            }
            return cross / std::sqrt(ea * eb);
        };
        int best = leastLag;
        float bestScore = -2.0f;
        for (int lag = leastLag; lag <= mostLag; lag += 4) {
            const float s = score(lag, 4);
            if (s > bestScore) {
                bestScore = s;
                best = lag;
            }
        }
        const int around = best;
        bestScore = -2.0f;
        for (int lag = std::max(leastLag, around - 3); lag <= std::min(mostLag, around + 3); ++lag) {
            const float s = score(lag, 2);
            if (s > bestScore) {
                bestScore = s;
                best = lag;
            }
        }
        *alike = bestScore;
        return best;
    }

    // ---- the line ---------------------------------------------------------

    void compact()
    {
        const int by = played - kHistory;
        if (by <= 0) return;
        std::copy(at(by), at(end), at(0));
        played -= by;
        end -= by;
    }

    // Sound at the line's end, faded into a bridge if there is one.
    void append(const float* s, int frames)
    {
        if (tail > 0) {
            const int n = std::min(tail, frames);
            // Begun where it goes on as the bridge does: what is left out is
            // of the time the bridge took.
            int skip = 0;
            if (frames - n > 4) {
                float alike;
                skip = likeness(at(end - tail), s, 1, 0, std::min(kMostPeriod, frames - n), n, &alike);
            }
            s += static_cast<ptrdiff_t>(skip) * channels;
            float* to = at(end - tail);
            for (int i = 0; i < n; ++i) {
                const float w = static_cast<float>(i + 1) / static_cast<float>(n);
                for (int c = 0; c < channels; ++c) to[i * channels + c] += w * (s[i * channels + c] - to[i * channels + c]);
            }
            end += n - tail;
            s += static_cast<ptrdiff_t>(n) * channels;
            frames -= n + skip;
            tail = 0;
        }
        const int at0 = end;
        std::copy_n(s, static_cast<size_t>(std::max(frames, 0)) * channels, at(end));
        end += std::max(frames, 0);
        if (fadeIn) {
            const int n = std::min(kTail, end - at0);
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < channels; ++c) at(at0 + i)[c] *= static_cast<float>(i + 1) / static_cast<float>(n);
            fadeIn = false;
        }
        bridged = 0;
    }

    // Goes on with the sound there was, `frames` more that can be played.
    void bridge(int frames)
    {
        if (bridged == 0) {
            ++stats.bridges;
            float alike;
            const int from = end - kLikeFrames;
            const int period = likeness(at(from), at(from), -1, kLeastPeriod, kMostPeriod, kLikeFrames, &alike);
            // Several periods, or a single one is heard as a buzz.
            loopFrames = period;
            while (loopFrames < kMostPeriod && loopFrames + period <= 2 * kMostPeriod) loopFrames += period;
            std::copy(at(end - loopFrames), at(end), loop.data());
            // Its end leads into its beginning.
            const int join = std::min(period / 2, kHistory - loopFrames);
            for (int i = 0; i < join; ++i) {
                const float w = static_cast<float>(i + 1) / static_cast<float>(join + 1);
                const float* before = at(end - loopFrames - join + i);
                float* l = loop.data() + static_cast<ptrdiff_t>(loopFrames - join + i) * channels;
                for (int c = 0; c < channels; ++c) l[c] += w * (before[c] - l[c]);
            }
            for (int c = 0; c < channels; ++c) step[c] = at(end - 1)[c] - at(end - loopFrames - 1)[c];
            loopAt = 0;
        }
        for (int n = frames + kTail - tail; n > 0; --n, ++end, ++bridged) {
            const float g = std::clamp(static_cast<float>(kFadeEnd - bridged) / (kFadeEnd - kFadeFrom), 0.0f, 1.0f);
            for (int c = 0; c < channels; ++c) {
                at(end)[c] = g * (loop[static_cast<size_t>(loopAt) * channels + c] + step[c]);
                step[c] *= 0.95f;
            }
            loopAt = (loopAt + 1) % loopFrames;
        }
        tail = kTail;
        stats.concealed += static_cast<uint64_t>(frames);
    }

    // The next packet at the line's end, or what stands for it when it is lost.
    // False when there is nothing to go on with yet.
    bool more()
    {
        if (restarted) return false;
        Slot* next = first();
        if (!next) return false;
        if (next->sequence - expected > kMostLost) {
            stats.lost += static_cast<uint64_t>(next->sequence - expected);
            expected = next->sequence;
        }
        if (next->sequence == expected) {
            // (The sender was silent, or much was lost: at its time.)
            if (next->timestamp - lineEnd > kGap && behindUs(next->timestamp) < targetUs) return false;
            const int n = std::min(decoder.decode(next->bytes, next->size, decoded.data()), PacketDecoder::kMostFrames);
            lineEnd = next->timestamp + std::max(n, 0);
            release(*next);
            ++expected;
            ++stats.played;
            if (n > 0) {
                frame = n;
                append(decoded.data(), n);
            } else {
                bridge(frame);
                lineEnd += frame;
            }
            return true;
        }
        int n = 0;
        if (next->sequence == expected + 1) n = decoder.recover(next->bytes, next->size, frame, decoded.data());
        const bool recovered = n > 0;
        if (n <= 0) n = decoder.conceal(frame, decoded.data());
        ++expected;
        ++stats.lost;
        losses += 1.0f;
        if (n > 0) {
            n = std::min(n, PacketDecoder::kMostFrames);
            append(decoded.data(), n);
            if (!recovered) {
                stats.concealed += static_cast<uint64_t>(n);
                ++stats.bridges;
            }
            lineEnd += n;
        } else {
            bridge(frame);
            lineEnd += frame;
        }
        return true;
    }

    // ---- longer and shorter -----------------------------------------------

    void adjust()
    {
        untilNext = std::max(untilNext - kStep, 0);
        if (tail > 0 || resting) return;
        const int64_t off = behindUs(lineEnd - ahead()) - targetUs;
        const bool shorter = off > std::max(kNearUs, targetUs / 4), longer = off < -kNearUs;
        if ((!shorter && !longer) || untilNext > 0) return;
        const bool soon = off > 100'000;

        if (shorter)
            while (ahead() < 2 * kMostPeriod) {
                const Slot* next = first();
                if (!next || next->sequence != expected || restarted || !more()) break;
            }
        if (tail > 0) return;
        const int there = ahead();
        // (No more than leaves it as near on the other side.)
        const int over = shorter ? static_cast<int>(std::min<int64_t>((off + kNearUs) * 6 / 125, kMostPeriod)) : kMostPeriod;
        const int most = std::min({over, there / 2, shorter ? there - kStep : kMostPeriod});
        const int frames = std::min(kLikeFrames, there - most);
        if (most < kLeastPeriod) return;

        float loud = 0.0f;
        for (int i = 0; i < 2 * most; ++i) loud += mono(played + i) * mono(played + i);
        const bool quiet = loud < 2.0f * static_cast<float>(most) * 1e-5f;       // -56 dBFS
        float alike;
        int period = likeness(at(played), at(played), 1, kLeastPeriod, most, frames, &alike);
        if (quiet) period = most;
        else if (alike < (soon ? 0.5f : 0.85f)) return;

        float* const x = at(played);
        const ptrdiff_t p = static_cast<ptrdiff_t>(period) * channels;
        if (shorter) {
            // One period becomes the next while it is played; the next is left out.
            for (ptrdiff_t i = 0; i < p; ++i) x[i] += static_cast<float>(i / channels + 1) / static_cast<float>(period + 1) * (x[p + i] - x[i]);
            std::copy(x + 2 * p, at(end), x + p);
            end -= period;
            stats.shortened += static_cast<uint64_t>(period);
            untilNext = (soon ? 2 : 4) * period;
        } else {
            // After one period it comes again, becoming the next on its way.
            std::copy_backward(x + p, at(end), at(end) + p);
            for (ptrdiff_t i = 0; i < p; ++i) {
                const float w = static_cast<float>(i / channels + 1) / static_cast<float>(period + 1);
                x[p + i] = x[2 * p + i] + w * (x[i] - x[2 * p + i]);
            }
            end += period;
            stats.stretched += static_cast<uint64_t>(period);
            untilNext = 4 * period;
        }
    }

    // ---- playing ----------------------------------------------------------

    bool pull(float* out)
    {
        std::fill_n(out, static_cast<size_t>(kStep) * channels, 0.0f);
        stats.targetSeconds = 1e-6 * static_cast<double>(targetUs);
        // Nobody pulled for a while, or a burst: on from what is due now.
        for (Slot* s = first(); s && behindUs(s->timestamp) > targetUs + kFarBehindUs; s = first()) {
            expected = s->sequence + 1;
            lineEnd = s->timestamp + frame;
            release(*s);
            ++stats.lost;
            if (!resting && tail == 0) bridge(0);
        }
        if (resting) {
            const Slot* s = first();
            if (!s || behindUs(s->timestamp) < targetUs) return false;
            if (expected != kNone && !restarted && s->sequence > expected) stats.lost += static_cast<uint64_t>(s->sequence - expected);
            expected = s->sequence;
            lineEnd = s->timestamp;
            resting = restarted = false;
            fadeIn = true;
            tail = bridged = 0;
            std::fill(line.begin(), line.end(), 0.0f);
            played = end = kHistory;
        }

        compact();
        while (playable() < kStep && more()) {}
        if (playable() < kStep) bridge(kStep - playable());
        adjust();

        std::copy_n(at(played), static_cast<size_t>(kStep) * channels, out);
        played += kStep;
        stats.made += kStep;
        // (A bridge has no time of its own: after the last packet it would only count up.)
        if (bridged == 0) stats.delaySeconds = 1e-6 * static_cast<double>(behindUs(lineEnd - playable() - kStep));
        if (bridged >= kFadeEnd + kTail) {
            resting = true;
            tail = 0;
        }
        return true;
    }
};

VoicePlayout::VoicePlayout(PacketDecoder& decoder, const VoicePlayoutConfig& config)
    : impl_(std::make_unique<Impl>(decoder, config))
{
}

VoicePlayout::~VoicePlayout() = default;

void VoicePlayout::insert(uint16_t sequence, uint32_t timestamp, const uint8_t* packet, size_t size, int64_t nowUs)
{
    if (!packet || size == 0 || size > kMostBytes) return;
    impl_->now = nowUs;
    impl_->insert(sequence, timestamp, packet, size);
}

bool VoicePlayout::pull(float* out, int64_t nowUs)
{
    impl_->now = nowUs;
    return impl_->pull(out);
}

void VoicePlayout::waitLonger(double seconds)
{
    impl_->extraUs = static_cast<int64_t>(1e6 * std::clamp(seconds, 0.0, 0.8));
    impl_->targetUs = impl_->networkUs + impl_->extraUs;
}

int64_t VoicePlayout::dueUs(uint32_t* timestamp) const
{
    const Impl& p = *impl_;
    if (p.windowStart == kNone) return 0;
    *timestamp = static_cast<uint32_t>(p.lastTimestamp);
    return p.base + usOf(p.lastTimestamp) + p.networkUs;
}

bool VoicePlayout::idle() const { return impl_->resting && impl_->held == 0; }
const VoicePlayoutStats& VoicePlayout::stats() const { return impl_->stats; }

} // namespace broaudio
