#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace broaudio {

/// AAC packets to sound: AAC-LC, HE-AAC (spectral band replication) and
/// HE-AAC v2 (parametric stereo), after ISO/IEC 14496-3.
///
/// Not here, and refused with a reason: the Main, LTP, SSR, low delay and USAC
/// (xHE-AAC) profiles, and frames of 960 samples.
///
/// A mono stream with band replication comes as two channels unless it says
/// that it has no parametric stereo: the stereo may begin later.
///
/// One owner at a time; it may move between threads.
class AacDecoder {
public:
    /// For the stream an AudioSpecificConfig describes (an MP4's esds, a
    /// Matroska track's CodecPrivate). Null when it is none of the above,
    /// with *error saying so.
    static std::unique_ptr<AacDecoder> create(const uint8_t* config, size_t size, std::string* error = nullptr);

    virtual ~AacDecoder() = default;

    /// Decodes one packet as a container holds it, without an ADTS header, and
    /// appends its sound to `out`: 1024 frames, or 2048 with band replication,
    /// interleaved, full scale at 1, in the order left, right, centre, low,
    /// back or side pair, further ones. False, appending nothing, when the
    /// packet is damaged; the next may be fine.
    virtual bool decode(const uint8_t* packet, size_t size, std::vector<float>& out) = 0;

    /// Forget what came before: the next packet is from elsewhere.
    virtual void reset() = 0;

    /// Of what decode() gives. A stream may double its rate, or make two
    /// channels of one, and say so only in its first packet: ask after that.
    virtual int sampleRate() const = 0;
    virtual int channels() const = 0;
};

} // namespace broaudio
