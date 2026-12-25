#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace broaudio {

/// Sound to AAC-LC packets, which every phone, television and player takes,
/// after ISO/IEC 14496-3. Noise goes where the ear does not hear it, as far as
/// the bits allow; a sudden sound is coded in short windows; what two
/// channels share is coded once.
///
/// One owner at a time; it may move between threads.
class AacEncoder {
public:
    struct Settings {
        int rate = 48000;       // 7350 to 96000, one of AAC's own
        int channels = 2;       // 1 or 2
        int bitrate = 160000;   // bits a second, on average
    };
    /// Null for what is none of the above, with *error saying so.
    static std::unique_ptr<AacEncoder> create(const Settings& settings, std::string* error = nullptr);

    virtual ~AacEncoder() = default;

    /// Each packet stands for this many frames, and the first sound comes this
    /// many after the beginning of what a decoder gives.
    static constexpr int kFrames = 1024, kDelay = 1024;

    /// The stream's AudioSpecificConfig.
    virtual const std::vector<uint8_t>& config() const = 0;

    /// Interleaved, full scale at 1. The packets that are ready are appended.
    virtual void add(const float* samples, size_t frames, std::vector<std::vector<uint8_t>>& packets) = 0;

    /// The rest. Returns how many frames at the end of the last packet are not
    /// of the sound that was put in.
    virtual int finish(std::vector<std::vector<uint8_t>>& packets) = 0;

    /// Whether a rate is one of AAC's.
    static bool takes(int rate);
};

} // namespace broaudio
