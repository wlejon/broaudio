#pragma once

// The receiving end of a call: packets that come unevenly, late or not at all
// go in, sound without a gap comes out, 10 ms at a time.
//
// How long it waits follows the network: as long as 97 of 100 packets need.
// To wait longer or shorter the sound is stretched or shortened by whole
// periods of the voice, joined where it is most like itself (WSOLA), so neither
// a gap nor a change of pitch is heard. A packet that is late is bridged by
// going on with the last periods; one that is lost by what the next packet
// holds of it, by what the decoder makes up, or else in the same way. A
// silence of the sender's is a silence here.
//
// One thread at a time. After it is made it does not allocate (the decoder may).

#include <cstddef>
#include <cstdint>
#include <memory>

namespace broaudio {

// Packets into 48 kHz sound, interleaved, `channels` of the playout.
class PacketDecoder {
public:
    static constexpr int kMostFrames = 5760;    // 120 ms

    virtual ~PacketDecoder() = default;
    // Each returns the frames written, at most kMostFrames; 0 when it cannot.
    virtual int decode(const uint8_t* packet, size_t size, float* out) = 0;
    // The packet before `next`, which is lost, from what `next` holds of it.
    virtual int recover(const uint8_t* next, size_t size, int frames, float* out)
    {
        (void)next, (void)size, (void)frames, (void)out;
        return 0;
    }
    // Something in the place of a lost packet.
    virtual int conceal(int frames, float* out)
    {
        (void)frames, (void)out;
        return 0;
    }
};

struct VoicePlayoutConfig {
    int channels = 2;                   // 1 or 2
    double leastDelaySeconds = 0.02;
    double mostDelaySeconds = 0.4;
};

struct VoicePlayoutStats {
    // Packets.
    uint64_t played = 0;
    uint64_t lost = 0;                  // not there when their time came
    uint64_t late = 0;                  // came after that
    uint64_t repeated = 0;
    // Frames.
    uint64_t made = 0;                  // all that came out while something played
    uint64_t concealed = 0;             // in place of sound that was not there
    uint64_t stretched = 0, shortened = 0;  // put in to wait longer, taken out to wait shorter
    uint64_t bridges = 0;               // times it had to conceal
    double targetSeconds = 0.0;         // the wait it wants,
    double delaySeconds = 0.0;          // and the one the last sound had, beside the quickest packet
};

class VoicePlayout {
public:
    static constexpr int kSampleRate = 48000;
    static constexpr int kStep = 480;           // frames pull() gives: 10 ms
    static constexpr size_t kMostBytes = 1500;  // of a packet

    // The decoder must outlive it.
    explicit VoicePlayout(PacketDecoder& decoder, const VoicePlayoutConfig& config = {});
    ~VoicePlayout();
    VoicePlayout(const VoicePlayout&) = delete;
    VoicePlayout& operator=(const VoicePlayout&) = delete;

    // As it arrives, by RTP's numbers; `timestamp` counts at 48 kHz.
    void insert(uint16_t sequence, uint32_t timestamp, const uint8_t* packet, size_t size, int64_t nowUs);

    // To be called every 10 ms by the same clock. False: nothing plays, and
    // `out` is silence.
    bool pull(float* out, int64_t nowUs);

    // To play together with something that takes longer: so much more than the
    // network asks for. 0 for that alone.
    void waitLonger(double seconds);
    // When the newest packet is due by what the network asks for, and its
    // timestamp. 0 before there is one.
    int64_t dueUs(uint32_t* timestamp) const;

    // Nothing plays and nothing waits to.
    bool idle() const;
    const VoicePlayoutStats& stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace broaudio
