#include "broaudio/io/audio_file.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// ---------------------------------------------------------------------------
// dr_libs decoders — declarations only. The single-header implementations are
// compiled in their own translation unit (src/codec/dr_libs_impl.cpp, target
// broaudio_codecs) so CodeQL's manual build can exclude them by build order.
// ---------------------------------------------------------------------------

#include "dr_wav.h"
#include "dr_flac.h"
#include "dr_mp3.h"

// Ogg Vorbis via stb_vorbis. Declarations only — the implementation is a
// separate C translation unit (src/codec/stb_vorbis_impl.c) because
// stb_vorbis.c does not compile as C++.
#define STB_VORBIS_HEADER_ONLY
#include "stb_vorbis/stb_vorbis.c"
#undef STB_VORBIS_HEADER_ONLY

// ---------------------------------------------------------------------------
// Ogg Opus via broaudio's own Ogg demuxer over libopus (when linked)
// ---------------------------------------------------------------------------

#if defined(BROAUDIO_HAS_OPUS) && BROAUDIO_HAS_OPUS
#include "../codec/ogg_opus.h"
#endif
#include "../codec/mp4_aac.h"

namespace broaudio {

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

// Sane cap for whole-file in-memory decode (~1 GiB of float32 samples).
static constexpr uint64_t kMaxDecodedSamples = 256ull * 1024ull * 1024ull;
static constexpr unsigned int kMaxAudioChannels = 64u;

static bool validDecodedShape(uint64_t frames, unsigned int channels)
{
    if (channels == 0 || channels > kMaxAudioChannels || frames == 0) return false;
    if (frames > kMaxDecodedSamples / channels) return false;
    if (frames > static_cast<uint64_t>(std::numeric_limits<int>::max())) return false;
    return true;
}

static AudioFileData makeResult(float* data, drwav_uint64 frames, unsigned int channels, unsigned int sampleRate)
{
    if (!data) return {};
    if (!validDecodedShape(frames, channels)) {
        drwav_free(data, nullptr);
        AudioFileData err;
        err.error = "audio file exceeds maximum decoded size or channel count";
        return err;
    }

    AudioFileData result;
    result.channels = static_cast<int>(channels);
    result.sampleRate = static_cast<int>(sampleRate);
    result.numFrames = static_cast<int>(frames);
    result.samples.assign(data, data + frames * channels);
    drwav_free(data, nullptr);
    return result;
}

static std::string extensionLower(const char* path)
{
    std::string p(path);
    auto dot = p.rfind('.');
    if (dot == std::string::npos) return {};
    std::string ext = p.substr(dot);
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

// ---------------------------------------------------------------------------
// WAV
// ---------------------------------------------------------------------------

static AudioFileData loadWav(const char* path)
{
    unsigned int channels, sampleRate;
    drwav_uint64 totalFrames;
    float* data = drwav_open_file_and_read_pcm_frames_f32(path, &channels, &sampleRate, &totalFrames, nullptr);
    return makeResult(data, totalFrames, channels, sampleRate);
}

static AudioFileData loadWavMemory(const uint8_t* data, size_t size)
{
    unsigned int channels, sampleRate;
    drwav_uint64 totalFrames;
    float* pcm = drwav_open_memory_and_read_pcm_frames_f32(data, size, &channels, &sampleRate, &totalFrames, nullptr);
    return makeResult(pcm, totalFrames, channels, sampleRate);
}

// ---------------------------------------------------------------------------
// FLAC
// ---------------------------------------------------------------------------

static AudioFileData loadFlac(const char* path)
{
    unsigned int channels, sampleRate;
    drflac_uint64 totalFrames;
    float* data = drflac_open_file_and_read_pcm_frames_f32(path, &channels, &sampleRate, &totalFrames, nullptr);
    if (!data) return {};
    if (!validDecodedShape(totalFrames, channels)) {
        drflac_free(data, nullptr);
        AudioFileData err;
        err.error = "FLAC file exceeds maximum decoded size or channel count";
        return err;
    }

    AudioFileData result;
    result.channels = static_cast<int>(channels);
    result.sampleRate = static_cast<int>(sampleRate);
    result.numFrames = static_cast<int>(totalFrames);
    result.samples.assign(data, data + totalFrames * channels);
    drflac_free(data, nullptr);
    return result;
}

static AudioFileData loadFlacMemory(const uint8_t* data, size_t size)
{
    unsigned int channels, sampleRate;
    drflac_uint64 totalFrames;
    float* pcm = drflac_open_memory_and_read_pcm_frames_f32(data, size, &channels, &sampleRate, &totalFrames, nullptr);
    if (!pcm) return {};
    if (!validDecodedShape(totalFrames, channels)) {
        drflac_free(pcm, nullptr);
        AudioFileData err;
        err.error = "FLAC file exceeds maximum decoded size or channel count";
        return err;
    }

    AudioFileData result;
    result.channels = static_cast<int>(channels);
    result.sampleRate = static_cast<int>(sampleRate);
    result.numFrames = static_cast<int>(totalFrames);
    result.samples.assign(pcm, pcm + totalFrames * channels);
    drflac_free(pcm, nullptr);
    return result;
}

// ---------------------------------------------------------------------------
// MP3
// ---------------------------------------------------------------------------

static AudioFileData loadMp3(const char* path)
{
    drmp3_config config;
    drmp3_uint64 totalFrames;
    float* data = drmp3_open_file_and_read_pcm_frames_f32(path, &config, &totalFrames, nullptr);
    if (!data) return {};
    if (!validDecodedShape(totalFrames, config.channels)) {
        drmp3_free(data, nullptr);
        AudioFileData err;
        err.error = "MP3 file exceeds maximum decoded size or channel count";
        return err;
    }

    AudioFileData result;
    result.channels = static_cast<int>(config.channels);
    result.sampleRate = static_cast<int>(config.sampleRate);
    result.numFrames = static_cast<int>(totalFrames);
    result.samples.assign(data, data + totalFrames * config.channels);
    drmp3_free(data, nullptr);
    return result;
}

static AudioFileData loadMp3Memory(const uint8_t* data, size_t size)
{
    drmp3_config config;
    drmp3_uint64 totalFrames;
    float* pcm = drmp3_open_memory_and_read_pcm_frames_f32(data, size, &config, &totalFrames, nullptr);
    if (!pcm) return {};
    if (!validDecodedShape(totalFrames, config.channels)) {
        drmp3_free(pcm, nullptr);
        AudioFileData err;
        err.error = "MP3 file exceeds maximum decoded size or channel count";
        return err;
    }

    AudioFileData result;
    result.channels = static_cast<int>(config.channels);
    result.sampleRate = static_cast<int>(config.sampleRate);
    result.numFrames = static_cast<int>(totalFrames);
    result.samples.assign(pcm, pcm + totalFrames * config.channels);
    drmp3_free(pcm, nullptr);
    return result;
}

// ---------------------------------------------------------------------------
// Ogg Vorbis (stb_vorbis)
// ---------------------------------------------------------------------------

// Actionable message for an stb_vorbis open/decode failure.
static std::string vorbisErrorString(int code)
{
    switch (code) {
        case VORBIS_outofmem:
            return "out of memory while decoding Ogg Vorbis file";
        case VORBIS_feature_not_supported:
            return "Ogg Vorbis file uses floor 0 (pre-2004 encoder), which is not "
                   "supported; re-encode the file with a modern Vorbis encoder";
        case VORBIS_too_many_channels:
            return "Ogg Vorbis file has too many channels (max 16)";
        case VORBIS_unexpected_eof:
            return "corrupt or truncated Ogg Vorbis file (unexpected end of file)";
        case VORBIS_invalid_setup:
        case VORBIS_invalid_stream:
        case VORBIS_invalid_stream_structure_version:
        case VORBIS_continued_packet_flag_invalid:
        case VORBIS_incorrect_stream_serial_number:
        case VORBIS_invalid_first_page:
        case VORBIS_bad_packet_type:
        case VORBIS_missing_capture_pattern:
            return "corrupt Ogg Vorbis file (invalid stream data)";
        default:
            return "failed to decode Ogg Vorbis file (stb_vorbis error "
                   + std::to_string(code) + ")";
    }
}

// Decode a whole opened stb_vorbis stream to interleaved float32.
static AudioFileData decodeVorbis(stb_vorbis* v)
{
    AudioFileData result;
    stb_vorbis_info info = stb_vorbis_get_info(v);
    if (info.channels <= 0 || info.sample_rate == 0) {
        stb_vorbis_close(v);
        result.error = "corrupt Ogg Vorbis file (invalid stream parameters)";
        return result;
    }

    const int channels = info.channels;
    if (channels > static_cast<int>(kMaxAudioChannels)) {
        stb_vorbis_close(v);
        result.error = "Ogg Vorbis file has too many channels";
        return result;
    }
    const uint64_t maxFrames = std::min<uint64_t>(
        kMaxDecodedSamples / static_cast<uint64_t>(channels),
        static_cast<uint64_t>(std::numeric_limits<int>::max()));
    const unsigned int totalFrames = stb_vorbis_stream_length_in_samples(v);
    if (totalFrames > 0) {
        const uint64_t reserveFrames = std::min<uint64_t>(totalFrames, maxFrames);
        result.samples.reserve(static_cast<size_t>(reserveFrames) * static_cast<size_t>(channels));
    }

    std::vector<float> chunk(static_cast<size_t>(4096) * channels);
    uint64_t frames = 0;
    for (;;) {
        int got = stb_vorbis_get_samples_float_interleaved(
            v, channels, chunk.data(), static_cast<int>(chunk.size()));
        if (got <= 0) break;
        if (static_cast<uint64_t>(got) > maxFrames - frames) {
            stb_vorbis_close(v);
            result.samples.clear();
            result.error = "Ogg Vorbis file exceeds maximum decoded size";
            return result;
        }
        result.samples.insert(result.samples.end(), chunk.begin(),
                              chunk.begin() + static_cast<size_t>(got) * channels);
        frames += static_cast<uint64_t>(got);
    }
    stb_vorbis_close(v);

    if (frames == 0) {
        result.samples.clear();
        result.error = "corrupt Ogg Vorbis file (no decodable audio)";
        return result;
    }

    result.channels = channels;
    result.sampleRate = static_cast<int>(info.sample_rate);
    result.numFrames = static_cast<int>(frames);
    return result;
}

static AudioFileData loadVorbis(const char* path)
{
    int error = VORBIS__no_error;
    stb_vorbis* v = stb_vorbis_open_filename(path, &error, nullptr);
    if (!v) {
        AudioFileData r;
        // Unreadable file stays a silent failure, matching the other formats.
        if (error != VORBIS_file_open_failure)
            r.error = vorbisErrorString(error);
        return r;
    }
    return decodeVorbis(v);
}

static AudioFileData loadVorbisMemory(const uint8_t* data, size_t size)
{
    int error = VORBIS__no_error;
    stb_vorbis* v = stb_vorbis_open_memory(data, static_cast<int>(size), &error, nullptr);
    if (!v) {
        AudioFileData r;
        r.error = vorbisErrorString(error);
        return r;
    }
    return decodeVorbis(v);
}

// ---------------------------------------------------------------------------
// OGG Opus (optional)
// ---------------------------------------------------------------------------

#if defined(BROAUDIO_HAS_OPUS) && BROAUDIO_HAS_OPUS

// Decode a whole opened Ogg Opus stream (48 kHz interleaved float32).
static AudioFileData decodeOpus(OggOpusDecoder& dec, bool opened, const std::string& err)
{
    AudioFileData result;
    if (!opened) {
        result.error = err.empty() ? "corrupt or unsupported Ogg Opus file" : err;
        return result;
    }
    const int channels = dec.channels();
    if (channels <= 0 || channels > static_cast<int>(kMaxAudioChannels)) {
        result.error = "corrupt Ogg Opus file (invalid channel count)";
        return result;
    }
    const uint64_t maxFrames = std::min<uint64_t>(
        kMaxDecodedSamples / static_cast<uint64_t>(channels),
        static_cast<uint64_t>(std::numeric_limits<int>::max()));
    if (dec.totalFrames() > 0) {
        const uint64_t reserveFrames = std::min<uint64_t>(dec.totalFrames(), maxFrames);
        result.samples.reserve(static_cast<size_t>(reserveFrames) * static_cast<size_t>(channels));
    }

    std::vector<float> chunk(static_cast<size_t>(4096) * channels);
    uint64_t frames = 0;
    for (;;) {
        int got = dec.readFrames(chunk.data(), 4096);
        if (got <= 0) break;
        if (static_cast<uint64_t>(got) > maxFrames - frames) {
            result.samples.clear();
            result.error = "Ogg Opus file exceeds maximum decoded size";
            return result;
        }
        result.samples.insert(result.samples.end(), chunk.begin(),
                              chunk.begin() + static_cast<size_t>(got) * channels);
        frames += static_cast<uint64_t>(got);
    }
    if (frames == 0) {
        result.samples.clear();
        result.error = "corrupt Ogg Opus file (no decodable audio)";
        return result;
    }
    result.channels = channels;
    result.sampleRate = OggOpusDecoder::sampleRate();
    result.numFrames = static_cast<int>(frames);
    return result;
}

static AudioFileData loadOpus(const char* path)
{
    OggOpusDecoder dec;
    std::string err;
    bool ok = dec.openFile(path, &err);
    return decodeOpus(dec, ok, err);
}

static AudioFileData loadOpusMemory(const uint8_t* data, size_t size)
{
    OggOpusDecoder dec;
    std::string err;
    bool ok = dec.openMemory(data, size, &err);
    return decodeOpus(dec, ok, err);
}

#endif // BROAUDIO_HAS_OPUS

// ---------------------------------------------------------------------------
// MP4 / M4A (AAC through the platform decoder)
// ---------------------------------------------------------------------------

static AudioFileData decodeMp4(Mp4AacDecoder& dec, bool opened, const std::string& err)
{
    AudioFileData result;
    if (!opened) {
        result.error = err.empty() ? "corrupt or unsupported MP4 file" : err;
        return result;
    }
    const int channels = dec.channels();
    if (!validDecodedShape(dec.totalFrames(), static_cast<unsigned int>(std::max(channels, 0)))) {
        result.error = "MP4 file exceeds maximum decoded size or channel count";
        return result;
    }
    result.samples.resize(static_cast<size_t>(dec.totalFrames()) * channels);
    uint64_t frames = 0;
    while (frames < dec.totalFrames()) {
        const int want = static_cast<int>(std::min<uint64_t>(4096, dec.totalFrames() - frames));
        const int got = dec.readFrames(result.samples.data() + frames * channels, want);
        if (got <= 0) break;
        frames += static_cast<uint64_t>(got);
    }
    result.samples.resize(static_cast<size_t>(frames) * channels);
    if (frames == 0) {
        result.samples.clear();
        result.error = "corrupt MP4 file (no decodable audio)";
        return result;
    }
    result.channels = channels;
    result.sampleRate = dec.sampleRate();
    result.numFrames = static_cast<int>(frames);
    return result;
}

static AudioFileData loadMp4(const char* path)
{
    Mp4AacDecoder dec;
    std::string err;
    const bool ok = dec.openFile(path, &err);
    return decodeMp4(dec, ok, err);
}

static AudioFileData loadMp4Memory(const uint8_t* data, size_t size)
{
    Mp4AacDecoder dec;
    std::string err;
    const bool ok = dec.openMemory(data, size, &err);
    return decodeMp4(dec, ok, err);
}

// ---------------------------------------------------------------------------
// Format detection from memory (magic bytes)
// ---------------------------------------------------------------------------

enum class AudioFormat { Unknown, Wav, Flac, Mp3, Opus, Vorbis, OggOther, Mp4 };

// Sniff the codec inside an Ogg container. The first Ogg page carries the
// codec's identification header as its first packet: page = 27-byte header,
// byte 26 = segment count, segment table, then packet data. Opus starts
// "OpusHead"; Vorbis starts "\x01vorbis".
static AudioFormat sniffOggCodec(const uint8_t* data, size_t size)
{
    if (size < 28) return AudioFormat::OggOther;
    const size_t packetStart = 27 + data[26];
    if (size < packetStart + 8) return AudioFormat::OggOther;
    const uint8_t* p = data + packetStart;
    if (std::memcmp(p, "OpusHead", 8) == 0) return AudioFormat::Opus;
    if (p[0] == 0x01 && std::memcmp(p + 1, "vorbis", 6) == 0) return AudioFormat::Vorbis;
    return AudioFormat::OggOther;
}

static AudioFormat detectFormat(const uint8_t* data, size_t size)
{
    if (size < 4) return AudioFormat::Unknown;

    // RIFF....WAVE
    if (size >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F'
        && data[8] == 'W' && data[9] == 'A' && data[10] == 'V' && data[11] == 'E')
        return AudioFormat::Wav;

    // fLaC
    if (data[0] == 'f' && data[1] == 'L' && data[2] == 'a' && data[3] == 'C')
        return AudioFormat::Flac;

    // OggS (OGG container) — distinguish the codec, don't assume Opus
    if (data[0] == 'O' && data[1] == 'g' && data[2] == 'g' && data[3] == 'S')
        return sniffOggCodec(data, size);

    // ....ftyp: an ISO media file (M4A, MP4)
    if (looksLikeMp4(data, size))
        return AudioFormat::Mp4;

    // MP3: ID3 tag or sync word (0xFF 0xFB/0xFA/0xF3/0xF2/0xE3/0xE2)
    if (data[0] == 'I' && data[1] == 'D' && data[2] == '3')
        return AudioFormat::Mp3;
    if (size >= 2 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0)
        return AudioFormat::Mp3;

    return AudioFormat::Unknown;
}

// Shared error strings for the Ogg codec cases so file-path and memory loads
// report identically.
static AudioFileData oggError(AudioFormat fmt)
{
    AudioFileData r;
    switch (fmt) {
        case AudioFormat::Opus:
            r.error = "Ogg Opus support is not compiled in (broaudio was built without "
                      "libopus); re-encode the file as WAV, FLAC, MP3, or Ogg Vorbis";
            break;
        default:
            r.error = "unrecognized Ogg codec (supported formats: WAV, FLAC, MP3, Ogg Vorbis"
#if defined(BROAUDIO_HAS_OPUS) && BROAUDIO_HAS_OPUS
                      ", Ogg Opus"
#endif
                      ")";
            break;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

#ifdef _WIN32
// Paths are UTF-8; the C runtime's narrow opens (and dr_libs' / stb_vorbis's,
// built on them) read them in the ANSI code page, so a song title like
// "云朵时光" names a different file. Such a path is opened wide here.
static bool nonAscii(const char* s)
{
    for (; *s; ++s)
        if (static_cast<unsigned char>(*s) >= 0x80) return true;
    return false;
}

static std::wstring widen(const char* s)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

static bool readWholeFileWide(const char* path, std::vector<uint8_t>& out)
{
    FILE* f = _wfopen(widen(path).c_str(), L"rb");
    if (!f) return false;
    uint8_t buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + got);
    fclose(f);
    return true;
}
#endif

AudioFileData loadAudioFile(const char* path)
{
    if (!path) return {};
#ifdef _WIN32
    if (nonAscii(path)) {
        std::vector<uint8_t> bytes;
        if (!readWholeFileWide(path, bytes) || bytes.empty()) return {};
        return loadAudioFileFromMemory(bytes.data(), bytes.size());
    }
#endif

    std::string ext = extensionLower(path);

    if (ext == ".wav")
        return loadWav(path);
    if (ext == ".flac")
        return loadFlac(path);
    if (ext == ".mp3")
        return loadMp3(path);
    if (ext == ".ogg" || ext == ".opus") {
        // Sniff the codec inside the container: .ogg is commonly Vorbis but the
        // container also carries Opus (and others) — route on the first packet.
        AudioFormat fmt = AudioFormat::OggOther;
        if (FILE* f = fopen(path, "rb")) {
            uint8_t head[512];
            size_t got = fread(head, 1, sizeof(head), f);
            fclose(f);
            if (got >= 4 && head[0] == 'O' && head[1] == 'g' && head[2] == 'g' && head[3] == 'S')
                fmt = sniffOggCodec(head, got);
        } else {
            return {};  // unreadable file — same silent failure as other formats
        }
        if (fmt == AudioFormat::Vorbis)
            return loadVorbis(path);
#if defined(BROAUDIO_HAS_OPUS) && BROAUDIO_HAS_OPUS
        if (fmt == AudioFormat::Opus)
            return loadOpus(path);
#endif
        return oggError(fmt);
    }
    if (ext == ".m4a" || ext == ".m4b" || ext == ".mp4")
        return loadMp4(path);

    return {};
}

AudioFileData loadAudioFileFromMemory(const uint8_t* data, size_t size)
{
    if (!data || size == 0) return {};

    AudioFormat fmt = detectFormat(data, size);
    switch (fmt) {
        case AudioFormat::Wav:  return loadWavMemory(data, size);
        case AudioFormat::Flac: return loadFlacMemory(data, size);
        case AudioFormat::Mp3:  return loadMp3Memory(data, size);
        case AudioFormat::Opus:
#if defined(BROAUDIO_HAS_OPUS) && BROAUDIO_HAS_OPUS
            return loadOpusMemory(data, size);
#else
            return oggError(fmt);
#endif
        case AudioFormat::Vorbis:
            return loadVorbisMemory(data, size);
        case AudioFormat::OggOther:
            return oggError(fmt);
        case AudioFormat::Mp4:
            return loadMp4Memory(data, size);
        default: return {};
    }
}

bool saveWav(const char* path, const float* samples, int numFrames, int channels, int sampleRate)
{
    if (!path || !samples || numFrames <= 0 || channels < 1 || sampleRate <= 0)
        return false;

    drwav wav;
    drwav_data_format format;
    format.container = drwav_container_riff;
    format.format = DR_WAVE_FORMAT_IEEE_FLOAT;
    format.channels = static_cast<unsigned int>(channels);
    format.sampleRate = static_cast<unsigned int>(sampleRate);
    format.bitsPerSample = 32;

#ifdef _WIN32
    const bool opened = nonAscii(path) ? drwav_init_file_write_w(&wav, widen(path).c_str(), &format, nullptr)
                                       : drwav_init_file_write(&wav, path, &format, nullptr);
#else
    const bool opened = drwav_init_file_write(&wav, path, &format, nullptr);
#endif
    if (!opened)
        return false;

    drwav_uint64 written = drwav_write_pcm_frames(&wav, static_cast<drwav_uint64>(numFrames), samples);
    drwav_uninit(&wav);

    return written == static_cast<drwav_uint64>(numFrames);
}

} // namespace broaudio
