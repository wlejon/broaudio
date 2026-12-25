// AudioBuffer: its host copy, the Float32Arrays getChannelData() hands out, and
// its contents as a node takes them.

#include "host_audio_internal.h"

#include <cstring>
#include <new>

namespace broaudio::api {

HostClass g_audioBufferClass;

void hostAudioBufferDtor(void* p) {
    delete static_cast<HostAudioBufferHandle*>(p);
}

static HostAudioBufferHandle* bufferHandleOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* h = static_cast<HostAudioBufferHandle*>(g_audioBufferClass.unwrap(v));
    if (!h || h->tag != kHostAudioBufferTag) return nullptr;
    return h;
}

HostAudioBuffer* hostAudioBufferOf(Value v) {
    HostAudioBufferHandle* h = bufferHandleOf(v);
    return h ? h->buffer.get() : nullptr;
}

Value audioBufferChannelView(Value v, int ch) {
    HostAudioBufferHandle* h = bufferHandleOf(v);
    if (!h || ch < 0 || ch >= static_cast<int>(h->channelViews.size())) return ev::undefined();
    return h->channelViews[ch].get();
}

BufferRef hostAudioBufferRef(Value v) {
    HostAudioBufferHandle* h = bufferHandleOf(v);
    return h ? h->buffer : nullptr;
}

std::shared_ptr<const PcmData> bufferPcm(Value v) {
    HostAudioBuffer* buf = hostAudioBufferOf(v);
    if (!buf) return nullptr;
    const size_t frames = static_cast<size_t>(std::max(buf->length, 0));
    // Each channel is the view the script may have written into, or the host's
    // copy when it never asked for one.
    struct Channel {
        const float* data = nullptr;
        size_t count = 0;
    };
    std::vector<Channel> channels(static_cast<size_t>(std::max(buf->numberOfChannels, 0)));
    // One transferred away takes the contents of all of them with it.
    for (size_t c = 0; c < channels.size(); ++c) {
        if (!isDetachedBuffer(audioBufferChannelView(v, static_cast<int>(c)))) continue;
        auto silence = std::make_shared<PcmData>();
        silence->rate = buf->sampleRate;
        silence->frames = frames;
        silence->channels.assign(channels.size(), std::vector<float>(frames, 0.0f));
        return silence;
    }
    for (size_t c = 0; c < channels.size(); ++c) {
        const Value view = audioBufferChannelView(v, static_cast<int>(c));
        const ev::TypedArrayInfo info = isFloat32Array(view) ? ev::typedArrayInfo(view) : ev::TypedArrayInfo{};
        if (info && info.data) {
            channels[c] = {reinterpret_cast<const float*>(info.data), std::min<size_t>(info.elementCount, frames)};
        } else if (c < buf->channels.size()) {
            channels[c] = {buf->channels[c].data(), std::min(buf->channels[c].size(), frames)};
        }
    }
    const auto unchanged = [&] {
        for (size_t c = 0; c < channels.size(); ++c)
            if (channels[c].count != frames ||
                (frames > 0 && std::memcmp(buf->pcm->channels[c].data(), channels[c].data, frames * sizeof(float)) != 0))
                return false;
        return true;
    };
    if (buf->pcm && unchanged()) return buf->pcm;
    auto pcm = std::make_shared<PcmData>();
    pcm->rate = buf->sampleRate;
    pcm->frames = frames;
    for (const Channel& c : channels) {
        std::vector<float>& out = pcm->channels.emplace_back(frames, 0.0f);
        std::copy_n(c.data, c.count, out.begin());
    }
    buf->pcm = std::move(pcm);
    return buf->pcm;
}

void decorateAudioBufferProto(ObjectBuilder& b) {
    b.accessor("numberOfChannels", [](Value self_, std::span<const Value>) {
        HostAudioBuffer* buf = hostAudioBufferOf(self_);
        if (!buf) return ev::undefined();
        return ev::fromDouble(buf->numberOfChannels);
    }, nullptr);

    b.accessor("length", [](Value self_, std::span<const Value>) {
        HostAudioBuffer* buf = hostAudioBufferOf(self_);
        if (!buf) return ev::undefined();
        return ev::fromDouble(buf->length);
    }, nullptr);

    b.accessor("sampleRate", [](Value self_, std::span<const Value>) {
        HostAudioBuffer* buf = hostAudioBufferOf(self_);
        if (!buf) return ev::undefined();
        return ev::fromDouble(buf->sampleRate);
    }, nullptr);

    b.accessor("duration", [](Value self_, std::span<const Value>) {
        HostAudioBuffer* buf = hostAudioBufferOf(self_);
        if (!buf) return ev::undefined();
        return ev::fromDouble(buf->sampleRate > 0 ? static_cast<double>(buf->length) / buf->sampleRate : 0.0);
    }, nullptr);

    b.def("getChannelData", 1, [](Value thisValue, std::span<const Value> a) -> Value {
        HostAudioBuffer* buf = hostAudioBufferOf(thisValue);
        if (!buf) return ev::undefined();
        int ch = i32At(a, 0);
        if (ch < 0 || ch >= buf->numberOfChannels) {
            return throwDomException("IndexSizeError", "AudioBuffer.getChannelData: channel index out of range");
        }
        // The cached view, unless its buffer was detached (transferred):
        // then a fresh view is made from the host copy.
        Value arr = audioBufferChannelView(thisValue, ch);
        if (isFloat32Array(arr)) return arr;

        // The payload is native, so the handle pointer survives the
        // allocation below (thisValue itself does not).
        HostAudioBufferHandle* h = bufferHandleOf(thisValue);
        ev::Persistent newArr(ev::createTypedArray(ev::elements::Float32, buf->length));
        if (ch < static_cast<int>(buf->channels.size()) && !buf->channels[ch].empty()) {
            std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(buf->channels[ch].data()),
                                           buf->channels[ch].size() * sizeof(float));
            ev::fillTypedArray(newArr.get(), bytes);
        }
        if (h->channelViews.size() < static_cast<size_t>(buf->numberOfChannels))
            h->channelViews.resize(static_cast<size_t>(buf->numberOfChannels));
        h->channelViews[ch] = newArr;
        return newArr.get();
    });

    b.def("copyFromChannel", 3, [](Value thisValue, std::span<const Value> a) -> Value {
        HostAudioBuffer* buf = hostAudioBufferOf(thisValue);
        if (!buf) return ev::undefined();
        if (a.size() < 2) return ev::throwTypeError("AudioBuffer.copyFromChannel: 2 arguments required");
        if (!isFloat32Array(a[0])) {
            throwArrayTypeError(a[0], "AudioBuffer.copyFromChannel: destination", "a Float32Array");
            return ev::undefined();
        }
        refuseShared(a[0], "AudioBuffer.copyFromChannel: destination");
        const int ch = i32At(a, 1);
        if (ch < 0 || ch >= buf->numberOfChannels) {
            return throwDomException("IndexSizeError", "AudioBuffer: channel index out of range");
        }
        // (An unsigned long: a negative one is far past the end.)
        const int startInChannel = a.size() >= 3 ? i32At(a, 2) : 0;
        if (startInChannel < 0 || startInChannel >= buf->length) return ev::undefined();

        // A getChannelData() view is the channel's live storage (the script
        // may have written into it); fold it into the host copy first.
        {
            Value cached = audioBufferChannelView(thisValue, ch);
            ev::TypedArrayInfo cachedInfo =
                isFloat32Array(cached) ? ev::typedArrayInfo(cached) : ev::TypedArrayInfo{};
            if (cachedInfo && ch < static_cast<int>(buf->channels.size())) {
                auto& chan = buf->channels[ch];
                size_t n = std::min(chan.size(), static_cast<size_t>(cachedInfo.elementCount));
                if (n > 0) std::memcpy(chan.data(), cachedInfo.data, n * sizeof(float));
            }
        }

        if (ev::isTypedArray(a[0])) {
            ev::TypedArrayInfo info = ev::typedArrayInfo(a[0]);
            if (info && info.data) {
                float* dst = reinterpret_cast<float*>(info.data);
                size_t toCopy = std::min(static_cast<size_t>(info.elementCount),
                                         static_cast<size_t>(buf->length - startInChannel));
                if (ch < static_cast<int>(buf->channels.size()) && !buf->channels[ch].empty()) {
                    std::memcpy(dst, buf->channels[ch].data() + startInChannel, toCopy * sizeof(float));
                }
            }
        }
        return ev::undefined();
    });

    b.def("copyToChannel", 3, [](Value thisValue, std::span<const Value> a) -> Value {
        HostAudioBuffer* buf = hostAudioBufferOf(thisValue);
        if (!buf) return ev::undefined();
        if (a.size() < 2) return ev::throwTypeError("AudioBuffer.copyToChannel: 2 arguments required");
        if (!isFloat32Array(a[0])) {
            throwArrayTypeError(a[0], "AudioBuffer.copyToChannel: source", "a Float32Array");
            return ev::undefined();
        }
        refuseShared(a[0], "AudioBuffer.copyToChannel: source");
        const int ch = i32At(a, 1);
        if (ch < 0 || ch >= buf->numberOfChannels) {
            return throwDomException("IndexSizeError", "AudioBuffer: channel index out of range");
        }
        // (An unsigned long: a negative one is far past the end.)
        const int startInChannel = a.size() >= 3 ? i32At(a, 2) : 0;
        if (startInChannel < 0 || startInChannel >= buf->length) return ev::undefined();

        if (ev::isTypedArray(a[0])) {
            ev::TypedArrayInfo info = ev::typedArrayInfo(a[0]);
            if (info && info.data) {
                const float* srcPtr = reinterpret_cast<const float*>(info.data);
                size_t toCopy = std::min(static_cast<size_t>(info.elementCount),
                                         static_cast<size_t>(buf->length - startInChannel));
                if (ch >= static_cast<int>(buf->channels.size())) {
                    buf->channels.resize(buf->numberOfChannels, std::vector<float>(buf->length, 0.0f));
                }
                std::memcpy(buf->channels[ch].data() + startInChannel, srcPtr, toCopy * sizeof(float));

                // A getChannelData() view is refreshed from the host copy
                // just written (the source may be that view itself).
                Value cached = audioBufferChannelView(thisValue, ch);
                if (ev::isTypedArray(cached)) {
                    ev::TypedArrayInfo cachedInfo =
                        isFloat32Array(cached) ? ev::typedArrayInfo(cached) : ev::TypedArrayInfo{};
                    if (cachedInfo && cachedInfo.data) {
                        float* dstPtr = reinterpret_cast<float*>(cachedInfo.data);
                        size_t cachedLimit = cachedInfo.elementCount > static_cast<size_t>(startInChannel)
                                                 ? cachedInfo.elementCount - startInChannel
                                                 : 0;
                        size_t toWrite = std::min(toCopy, cachedLimit);
                        if (toWrite > 0) {
                            std::memcpy(dstPtr + startInChannel,
                                        buf->channels[ch].data() + startInChannel,
                                        toWrite * sizeof(float));
                        }
                    } else if (HostAudioBufferHandle* h = bufferHandleOf(thisValue)) {
                        // Detached: getChannelData makes a fresh view.
                        h->channelViews[ch] = ev::Persistent();
                    }
                }
            }
        }
        return ev::undefined();
    });
}

void requireBufferShape(double channels, double length, double sampleRate) {
    if (!(channels >= 1.0 && channels <= 32.0)) throwNotSupportedError("AudioBuffer: numberOfChannels must be in 1..32");
    if (!(length >= 1.0)) throwNotSupportedError("AudioBuffer: length must be positive");
    if (!(length <= INT32_MAX)) ev::throwRangeError("AudioBuffer: that length is over the limit");
    if (!(sampleRate >= 3000.0 && sampleRate <= 768000.0)) {
        throwNotSupportedError("AudioBuffer: sampleRate must be in 3000..768000");
    }
}

Value makeAudioBufferValue(int channels, int length, int sampleRate) {
    if (channels <= 0) channels = 1;
    if (channels > 32) channels = 32;
    if (length < 0) length = 0;
    if (sampleRate <= 0) sampleRate = 48000;

    // 2^28 samples (1 GiB of float) across all channels: past it the length
    // is a RangeError rather than an allocation sized by a script's number.
    constexpr int64_t kMaxBufferSamples = int64_t{1} << 28;
    if (static_cast<int64_t>(channels) * length > kMaxBufferSamples) {
        return ev::throwRangeError("AudioBuffer: " + std::to_string(channels) + " x " +
                                   std::to_string(length) + " frames is over the " +
                                   std::to_string(kMaxBufferSamples) + "-sample limit");
    }
    auto buffer = std::make_shared<HostAudioBuffer>();
    buffer->numberOfChannels = channels;
    buffer->length = length;
    buffer->sampleRate = sampleRate;
    // The length comes from script: a size that cannot be allocated is a
    // RangeError, not a std::bad_alloc thrown out of the binding.
    try {
        buffer->channels.resize(channels, std::vector<float>(length, 0.0f));
    } catch (const std::bad_alloc&) {
        return ev::throwRangeError("AudioBuffer: cannot allocate " + std::to_string(channels) +
                                   " x " + std::to_string(length) + " frames");
    }

    if (!g_audioBufferClass.installed()) installAudioBufferClass();
    auto* h = new HostAudioBufferHandle();
    h->buffer = std::move(buffer);
    // Deferred: the payload owns Persistents (channelViews).
    return g_audioBufferClass.make(h, hostAudioBufferDtor, ev::Finalize::Deferred);
}

void installAudioBufferClass() {
    g_audioBufferClass.install(
        "AudioBuffer", 1,
        [](Value, std::span<const Value> a) -> Value {
            if (a.empty() || !ev::isObject(a[0])) return ev::throwTypeError("AudioBuffer: options are required");
            for (const char* needed : {"length", "sampleRate"})
                if (ev::isUndefined(ev::getProperty(a[0], needed))) {
                    return ev::throwTypeError(std::string("AudioBuffer: options.") + needed + " is required");
                }
            const double length = integerOption(a[0], "length", 0.0), channels = integerOption(a[0], "numberOfChannels", 1.0),
                         sampleRate = numberOption(a[0], "sampleRate", 0.0);
            requireBufferShape(channels, length, sampleRate);
            return makeAudioBufferValue(static_cast<int>(channels), static_cast<int>(length), static_cast<int>(sampleRate));
        },
        decorateAudioBufferProto);
}

} // namespace broaudio::api
