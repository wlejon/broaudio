// What each kind of node does with one render quantum (host_audio_render.h), as
// the Web Audio specification defines it and Chromium computes it where the
// specification leaves room: band-limited oscillator tables (PeriodicWave),
// the cookbook biquads, a linearly interpolated delay line, the equal-power
// panners and the engine's own head, the WaveShaper curve, a normalized
// convolution and a soft-knee compressor. Nothing here allocates while it
// renders; the tables, the impulses and the storage are made on the JS thread.

#include "host_audio_render.h"

#include <broaudio/dsp/partitioned_convolver.h>
#include <broaudio/verified_dsp_kernel.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <utility>

namespace broaudio::api {

namespace {

// ---- FFT (double precision, radix 2) -----------------------------------------

void inverseFft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    std::vector<std::complex<double>> w(n / 2);
    for (size_t j = 0; j < n / 2; ++j)
        w[j] = std::polar(1.0, 2.0 * std::numbers::pi * static_cast<double>(j) / static_cast<double>(n));
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t stride = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * w[j * stride];
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
            }
        }
    }
    for (auto& x : a) x /= static_cast<double>(n);
}

}  // namespace

// ---- Oscillator: PeriodicWave tables -----------------------------------------
//
// As Chromium builds them: a table of `size` samples per range, three ranges
// an octave, range r keeping 2^(-r/3) of the size/2 partials, every table
// scaled by the peak of the fullest one (unless normalization is off). A
// frequency reads the two ranges around it and crossfades them.

struct WaveTables {
    int size = 4096;
    int ranges = 36;
    double lowestFundamental = 0.0;
    std::vector<std::vector<float>> tables;  // ranges x size
};

namespace {

int waveSizeFor(double sampleRate) {
    if (sampleRate <= 24000.0) return 2048;
    if (sampleRate <= 88200.0) return 4096;
    return 16384;
}

std::shared_ptr<const WaveTables> buildTables(const std::vector<float>& real, const std::vector<float>& imag,
                                              bool normalize, double sampleRate) {
    auto t = std::make_shared<WaveTables>();
    t->size = waveSizeFor(sampleRate);
    t->ranges = static_cast<int>(std::lround(3.0 * std::log2(static_cast<double>(t->size))));
    t->lowestFundamental = sampleRate / t->size;
    const int maxPartials = t->size / 2;
    t->tables.resize(static_cast<size_t>(t->ranges));
    double scale = 1.0;
    for (int r = 0; r < t->ranges; ++r) {
        const int partials = static_cast<int>(std::pow(2.0, -r / 3.0) * maxPartials);
        std::vector<std::complex<double>> spec(static_cast<size_t>(t->size));
        const int count = std::min<int>(std::min(real.size(), imag.size()), maxPartials);
        // table[n] = sum_k real[k] cos(2 pi k n / N) + imag[k] sin(2 pi k n / N),
        // DC dropped, the partials past this range's count culled (the
        // count itself kept, as Chromium's tables have it).
        for (int k = 1; k < count && k <= partials; ++k)
            spec[static_cast<size_t>(k)] = std::complex<double>(real[static_cast<size_t>(k)], -imag[static_cast<size_t>(k)]);
        inverseFft(spec);
        std::vector<float>& table = t->tables[static_cast<size_t>(r)];
        table.resize(static_cast<size_t>(t->size));
        for (int n = 0; n < t->size; ++n) table[static_cast<size_t>(n)] = static_cast<float>(spec[static_cast<size_t>(n)].real() * t->size);
        if (r == 0 && normalize) {
            float peak = 0.0f;
            for (float v : table) peak = std::max(peak, std::abs(v));
            scale = peak > 0.0f ? 1.0 / peak : 1.0;
        }
        if (normalize)
            for (float& v : table) v = static_cast<float>(v * scale);
    }
    return t;
}

}  // namespace

std::shared_ptr<const WaveTables> customWaveTables(const std::vector<float>& real, const std::vector<float>& imag,
                                                   bool normalize, double sampleRate) {
    return buildTables(real, imag, normalize, sampleRate);
}

// The built-in waves' coefficients (Web Audio, "Basic Waveform Phase").
std::shared_ptr<const WaveTables> builtinWaveTables(const std::string& type, double sampleRate) {
    static std::mutex mu;
    static std::map<std::pair<std::string, int>, std::shared_ptr<const WaveTables>> cache;
    const std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(type, static_cast<int>(sampleRate));
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    const int n = waveSizeFor(sampleRate) / 2;
    std::vector<float> real(static_cast<size_t>(n), 0.0f), imag(static_cast<size_t>(n), 0.0f);
    const double pi = std::numbers::pi;
    for (int k = 1; k < n; ++k) {
        double b = 0.0;
        if (type == "sine") {
            b = k == 1 ? 1.0 : 0.0;
        } else if (type == "square") {
            b = (k & 1) ? 4.0 / (k * pi) : 0.0;
        } else if (type == "sawtooth") {
            b = ((k & 1) ? 2.0 : -2.0) / (k * pi);
        } else {  // triangle
            b = (k & 1) ? 8.0 * std::sin(k * pi / 2.0) / ((k * pi) * (k * pi)) : 0.0;
        }
        imag[static_cast<size_t>(k)] = static_cast<float>(b);
    }
    auto t = buildTables(real, imag, true, sampleRate);
    cache[key] = t;
    return t;
}

namespace {

// The frame a scheduled time falls on: the first frame at or after it.
int64_t frameAt(double t, double sampleRate) {
    if (t <= 0.0) return 0;
    if (t >= 1e15) return INT64_MAX;
    return static_cast<int64_t>(std::ceil(t * sampleRate - 1e-9));
}

}  // namespace

void processOscillator(RenderNode& n, const float* freq, const float* detune, bool constant, const KernelContext& k,
                       AudioBus& out) {
    out.setSilent(1);
    const NodeSettings& s = *n.settings;
    if (s.startTime < 0.0) return;
    const int64_t start = frameAt(s.startTime, k.sampleRate);
    const int64_t stop = frameAt(s.stopTime, k.sampleRate);
    if (stop <= k.frame0) n.ended.store(true, std::memory_order_release);
    if (start >= k.frame0 + kRenderQuantum || stop <= k.frame0 || !s.tables) return;
    out.silent = false;
    const WaveTables& t = *s.tables;
    const double size = t.size;
    float* o = out.channel(0);
    // The ranges around the frequency (Chromium's PeriodicWave::WaveDataForFundamentalFrequency).
    double fundamental = 0.0, mixf = 0.0;
    const float *higher = nullptr, *lower = nullptr;
    auto tune = [&](int i) {
        fundamental = freq[i] * std::pow(2.0, detune[i] / 1200.0);
        const double ratio = fundamental > 0.0 ? std::abs(fundamental) / t.lowestFundamental : 0.5;
        const double range = std::clamp(1.0 + std::log2(ratio) * 1200.0 / 400.0, 0.0, static_cast<double>(t.ranges - 1));
        const int r1 = static_cast<int>(range);
        const int r2 = r1 < t.ranges - 1 ? r1 + 1 : r1;
        mixf = range - r1;
        higher = t.tables[static_cast<size_t>(r1)].data();
        lower = t.tables[static_cast<size_t>(r2)].data();
    };
    tune(0);
    for (int i = 0; i < kRenderQuantum; ++i) {
        const int64_t f = k.frame0 + i;
        if (f < start) continue;
        if (f >= stop) break;
        if (!constant) tune(i);
        if (!n.begun) {
            // Sub-sample accurate: the wave is where it would be had it begun
            // at the start time itself, between frames. One begun late starts
            // at its start.
            n.begun = true;
            n.phase = f == start ? (static_cast<double>(start) - s.startTime * k.sampleRate) * fundamental * size / k.sampleRate
                                 : 0.0;
        }
        double idx = n.phase;
        idx -= std::floor(idx / size) * size;
        if (idx >= size) idx = 0.0;  // a hair below 0 rounds up to it
        const int i0 = static_cast<int>(idx);
        const int i1 = i0 + 1 < t.size ? i0 + 1 : 0;
        const double frac = idx - i0;
        const double hi = (1.0 - frac) * higher[i0] + frac * higher[i1];
        const double lo = (1.0 - frac) * lower[i0] + frac * lower[i1];
        o[i] = static_cast<float>((1.0 - mixf) * hi + mixf * lo);
        n.phase = idx + fundamental * size / k.sampleRate;
    }
}

void processConstantSource(RenderNode& n, const float* offset, const KernelContext& k, AudioBus& out) {
    out.setSilent(1);
    const NodeSettings& s = *n.settings;
    if (s.startTime < 0.0) return;
    const int64_t start = frameAt(s.startTime, k.sampleRate);
    const int64_t stop = frameAt(s.stopTime, k.sampleRate);
    if (stop <= k.frame0) n.ended.store(true, std::memory_order_release);
    if (start >= k.frame0 + kRenderQuantum || stop <= k.frame0) return;
    out.silent = false;
    float* o = out.channel(0);
    for (int i = 0; i < kRenderQuantum; ++i) {
        const int64_t f = k.frame0 + i;
        if (f >= start && f < stop) o[i] = offset[i];
    }
}

void processBufferSource(RenderNode& n, float playbackRate, float detune, const KernelContext& k, AudioBus& out) {
    const NodeSettings& s = *n.settings;
    const int64_t start = s.startTime < 0.0 ? INT64_MAX : frameAt(s.startTime, k.sampleRate);
    const int64_t stop = frameAt(s.stopTime, k.sampleRate);
    if (!n.finished && start != INT64_MAX && stop <= k.frame0) n.finished = true;
    // Started without a buffer there is nothing to wait for.
    if (start < k.frame0 + kRenderQuantum && (!s.pcm || s.pcm->frames == 0)) n.finished = true;
    if (n.finished) n.ended.store(true, std::memory_order_release);
    if (start >= k.frame0 + kRenderQuantum || n.finished) return out.setSilent(1);
    const PcmData& data = *s.pcm;
    const int channels = static_cast<int>(data.channels.size());
    out.setSilent(channels);
    out.silent = false;
    const double len = static_cast<double>(data.frames);
    // The playhead moves this many buffer frames an output frame, backwards too.
    const double rate = std::clamp(playbackRate * std::pow(2.0, detune / 1200.0), -1024.0, 1024.0) * data.rate / k.sampleRate;
    double loopStart = 0.0, loopEnd = len;
    if (s.loop && s.loopStart >= 0.0 && s.loopEnd > 0.0 && s.loopStart < s.loopEnd) {
        loopStart = std::min(s.loopStart * data.rate, len);
        loopEnd = std::min(s.loopEnd * data.rate, len);
        if (loopStart >= loopEnd) loopStart = 0.0, loopEnd = len;
    }
    const double maxPlayed = s.startDuration >= 0.0 ? s.startDuration * data.rate : 1e300;
    // Where each output frame reads, then each channel.
    int64_t at[kRenderQuantum], next[kRenderQuantum];
    double frac[kRenderQuantum];
    int from = 0, to = 0;
    for (int i = 0; i < kRenderQuantum; ++i, to = i) {
        const int64_t f = k.frame0 + i;
        if (f < start) {
            from = i + 1;
            continue;
        }
        if (f >= stop || n.played >= maxPlayed) {
            n.finished = true;
            break;
        }
        if (!n.begun) {
            // Sub-sample accurate, as for the oscillator: the playhead is
            // where it would be had playback begun at the start time itself.
            n.begun = true;
            n.phase = std::min(s.startOffset * data.rate, len) +
                      (f == start ? std::max(0.0, static_cast<double>(start) - s.startTime * k.sampleRate) * rate : 0.0);
            if (s.loop && rate >= 0.0 && n.phase >= loopEnd) n.phase = loopStart;
        }
        double pos = n.phase;
        if (s.loop) {
            // It goes round once it is within the loop, from either side.
            n.looping = n.looping || (pos >= loopStart && pos < loopEnd) || (rate >= 0.0 ? pos >= loopEnd : pos < loopStart);
            if (n.looping && (pos < loopStart || pos >= loopEnd)) {
                const double around = loopEnd - loopStart;
                pos = std::max(loopStart, pos - std::floor((pos - loopStart) / around) * around);
                if (pos >= loopEnd) pos = loopStart;  // a hair below the start rounds up to the end
            }
        } else {
            n.looping = false;
            if (rate >= 0.0 ? pos >= len : pos < 0.0) {
                n.finished = true;
                break;
            }
        }
        at[i] = static_cast<int64_t>(pos);
        frac[i] = pos - static_cast<double>(at[i]);
        next[i] = at[i] + 1;
        if (s.loop && static_cast<double>(next[i]) >= loopEnd) next[i] = static_cast<int64_t>(loopStart);
        n.phase = pos + rate;
        n.played += std::abs(rate);
    }
    for (int c = 0; c < channels; ++c) {
        const std::vector<float>& ch = data.channels[static_cast<size_t>(c)];
        float* o = out.channel(c);
        for (int i = from; i < to; ++i) {
            const double a = at[i] < static_cast<int64_t>(data.frames) ? ch[static_cast<size_t>(at[i])] : 0.0;
            const double b = next[i] < static_cast<int64_t>(data.frames) ? ch[static_cast<size_t>(next[i])] : 0.0;
            o[i] = static_cast<float>(a + (b - a) * frac[i]);
        }
    }
}

// The microphone's or a media element's frames. The thread that brings them and
// the graph's quanta do not fall together, so some are always kept waiting;
// what begins or runs dry fades.
void processInput(RenderNode& n, const KernelContext& k, AudioBus& out) {
    if (!n.input) return out.setSilent(1);
    GraphInput& in = *n.input;
    const int stride = in.stride;
    out.setSilent(stride);
    float frames[kRenderQuantum * 2];
    int64_t available = static_cast<int64_t>(in.ring->availableRead()) / stride;
    // More than this over is what a stall left behind.
    constexpr int64_t kMostExtra = 4096;
    const int64_t waiting = std::max<int64_t>(k.inputWaiting, 2 * kRenderQuantum);
    bool begins = false;
    if (!in.primed || available > waiting + kMostExtra) {
        if (available < waiting) return;
        for (; available > waiting; available -= std::min<int64_t>(available - waiting, kRenderQuantum))
            in.ring->pop(frames, static_cast<size_t>(std::min<int64_t>(available - waiting, kRenderQuantum) * stride));
        in.primed = begins = true;
    }
    if (available < kRenderQuantum) {
        in.primed = false;
        return;
    }
    in.ring->pop(frames, static_cast<size_t>(kRenderQuantum) * static_cast<size_t>(stride));
    // Not another quantum behind this one: it may be the last.
    const bool ends = available < 2 * kRenderQuantum;
    in.primed = !ends;
    for (int c = 0; c < stride; ++c) {
        float* o = out.channel(c);
        for (int i = 0; i < kRenderQuantum; ++i) {
            const float at = (static_cast<float>(i) + 0.5f) / kRenderQuantum;
            o[i] = frames[i * stride + c] * (begins ? at : 1.0f) * (ends ? 1.0f - at : 1.0f);
            out.silent = out.silent && o[i] == 0.0f;
        }
    }
}

void processGain(const AudioBus& in, const float* gain, AudioBus& out) {
    out.setSilent(in.channels);
    if (in.silent) return;
    out.silent = false;
    for (int c = 0; c < in.channels; ++c) {
        const float* x = in.channel(c);
        float* y = out.channel(c);
        for (int i = 0; i < kRenderQuantum; ++i) y[i] = x[i] * gain[i];
    }
}

// ---- Biquad ---------------------------------------------------------------------

// Web Audio's BiquadFilterNode formulas (the Audio EQ Cookbook).
BiquadCoefs biquadCoefs(BiquadType type, double f, double Q, double G, double sampleRate) {
    BiquadCoefs c;
    const double nyquist = sampleRate / 2.0;
    const double fn = std::clamp(f / nyquist, 0.0, 1.0);
    const double w0 = std::numbers::pi * fn;
    const double A = std::pow(10.0, G / 40.0);
    const double cw = std::cos(w0), sw = std::sin(w0);
    const double alphaQ = sw / (2.0 * Q);
    const double alphaQdB = sw / (2.0 * std::pow(10.0, Q / 20.0));
    const double alphaS = sw / 2.0 * std::sqrt((A + 1.0 / A) * (1.0 / 1.0 - 1.0) + 2.0);
    double b0 = 1, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0;
    if (type == BiquadType::Lowpass) {
        if (fn >= 1.0) return c;              // passes everything
        if (fn <= 0.0) { c.b0 = 0; return c; }  // passes nothing
        b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2;
        a0 = 1 + alphaQdB; a1 = -2 * cw; a2 = 1 - alphaQdB;
    } else if (type == BiquadType::Highpass) {
        if (fn >= 1.0) { c.b0 = 0; return c; }
        if (fn <= 0.0) return c;
        b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2;
        a0 = 1 + alphaQdB; a1 = -2 * cw; a2 = 1 - alphaQdB;
    } else if (type == BiquadType::Bandpass) {
        if (fn <= 0.0 || fn >= 1.0) { c.b0 = 0; return c; }
        if (Q <= 0.0) return c;
        b0 = alphaQ; b1 = 0; b2 = -alphaQ;
        a0 = 1 + alphaQ; a1 = -2 * cw; a2 = 1 - alphaQ;
    } else if (type == BiquadType::Notch) {
        if (fn <= 0.0 || fn >= 1.0) return c;
        if (Q <= 0.0) { c.b0 = 0; return c; }
        b0 = 1; b1 = -2 * cw; b2 = 1;
        a0 = 1 + alphaQ; a1 = -2 * cw; a2 = 1 - alphaQ;
    } else if (type == BiquadType::Allpass) {
        if (fn <= 0.0 || fn >= 1.0) return c;
        if (Q <= 0.0) { c.b0 = -1; return c; }
        b0 = 1 - alphaQ; b1 = -2 * cw; b2 = 1 + alphaQ;
        a0 = 1 + alphaQ; a1 = -2 * cw; a2 = 1 - alphaQ;
    } else if (type == BiquadType::Peaking) {
        if (fn <= 0.0 || fn >= 1.0) return c;
        if (Q <= 0.0) { c.b0 = A * A; return c; }
        b0 = 1 + alphaQ * A; b1 = -2 * cw; b2 = 1 - alphaQ * A;
        a0 = 1 + alphaQ / A; a1 = -2 * cw; a2 = 1 - alphaQ / A;
    } else if (type == BiquadType::Lowshelf) {
        if (fn >= 1.0) { c.b0 = A * A; return c; }
        if (fn <= 0.0) return c;
        const double sa = 2 * alphaS * std::sqrt(A);
        b0 = A * ((A + 1) - (A - 1) * cw + sa);
        b1 = 2 * A * ((A - 1) - (A + 1) * cw);
        b2 = A * ((A + 1) - (A - 1) * cw - sa);
        a0 = (A + 1) + (A - 1) * cw + sa;
        a1 = -2 * ((A - 1) + (A + 1) * cw);
        a2 = (A + 1) + (A - 1) * cw - sa;
    } else if (type == BiquadType::Highshelf) {
        if (fn >= 1.0) return c;
        if (fn <= 0.0) { c.b0 = A * A; return c; }
        const double sa = 2 * alphaS * std::sqrt(A);
        b0 = A * ((A + 1) + (A - 1) * cw + sa);
        b1 = -2 * A * ((A - 1) + (A + 1) * cw);
        b2 = A * ((A + 1) + (A - 1) * cw - sa);
        a0 = (A + 1) - (A - 1) * cw + sa;
        a1 = 2 * ((A - 1) - (A + 1) * cw);
        a2 = (A + 1) - (A - 1) * cw - sa;
    }
    c.b0 = b0 / a0; c.b1 = b1 / a0; c.b2 = b2 / a0; c.a1 = a1 / a0; c.a2 = a2 / a0;
    return c;
}

void processBiquad(RenderNode& n, const AudioBus& in, const float* freq, const float* detune, const float* q,
                   const float* gain, bool constant, const KernelContext& k, AudioBus& out) {
    out.setSilent(in.channels);
    out.silent = false;
    const BiquadType type = n.settings->biquad;
    std::array<BiquadCoefs, kRenderQuantum> coefs;
    const int distinct = constant ? 1 : kRenderQuantum;
    for (int i = 0; i < distinct; ++i)
        coefs[static_cast<size_t>(i)] =
            biquadCoefs(type, freq[i] * std::pow(2.0, detune[i] / 1200.0), q[i], gain[i], k.sampleRate);
    n.channelsSeen = std::max(n.channelsSeen, in.channels);
    // A channel that was there goes on ringing while a narrower input comes in.
    for (int ch = 0; ch < in.channels; ++ch) {
        double* m = n.storage.mem.data() + static_cast<size_t>(ch) * 4;
        const float* x = in.channel(ch);
        float* y = out.channel(ch);
        for (int i = 0; i < kRenderQuantum; ++i) {
            const BiquadCoefs& c = coefs[static_cast<size_t>(constant ? 0 : i)];
            const double v = c.b0 * x[i] + c.b1 * m[0] + c.b2 * m[1] - c.a1 * m[2] - c.a2 * m[3];
            m[1] = m[0];
            m[0] = x[i];
            m[3] = m[2];
            m[2] = std::abs(v) < 1e-30 ? 0.0 : v;  // no denormals
            y[i] = static_cast<float>(v);
        }
    }
}

void processIIR(RenderNode& n, const AudioBus& in, AudioBus& out) {
    out.setSilent(in.channels);
    const std::vector<double>&feedforward = *n.settings->feedforward, &feedback = *n.settings->feedback;
    const size_t nf = feedforward.size(), nb = feedback.size();
    if (nb == 0 || feedback[0] == 0.0) return;
    out.silent = false;
    const size_t order = std::max(nf, nb);
    // Per channel: the last `order` inputs, then the last `order` outputs.
    const size_t per = order * 2;
    const double a0 = feedback[0];
    for (int ch = 0; ch < in.channels; ++ch) {
        double* xm = n.storage.mem.data() + per * static_cast<size_t>(ch);
        double* ym = xm + order;
        const float* x = in.channel(ch);
        float* y = out.channel(ch);
        for (int i = 0; i < kRenderQuantum; ++i) {
            double acc = feedforward.empty() ? 0.0 : feedforward[0] * x[i];
            for (size_t j = 1; j < nf; ++j) acc += feedforward[j] * xm[j - 1];
            for (size_t j = 1; j < nb; ++j) acc -= feedback[j] * ym[j - 1];
            acc /= a0;
            if (std::abs(acc) < 1e-30) acc = 0.0;
            for (size_t j = order - 1; j > 0; --j) {
                xm[j] = xm[j - 1];
                ym[j] = ym[j - 1];
            }
            xm[0] = x[i];
            ym[0] = acc;
            y[i] = static_cast<float>(acc);
        }
    }
}

// ---- Delay ------------------------------------------------------------------------

// The quantum's input goes into the line, then the output is read (a delay in a
// cycle holds at least a quantum).
void processDelay(RenderNode& n, const AudioBus& in, const float* delayTime, bool inCycle, const KernelContext& k,
                  AudioBus& out) {
    n.channelsSeen = std::min(std::max(n.channelsSeen, in.channels), static_cast<int>(n.storage.line.size()));
    const int channels = n.channelsSeen;
    out.setSilent(channels);
    out.silent = false;
    const int64_t size = static_cast<int64_t>(n.storage.line[0].size());
    const int64_t base = n.written;
    const int64_t head = base % size;
    const int64_t first = std::min<int64_t>(kRenderQuantum, size - head);
    for (int c = 0; c < channels; ++c) {
        float* l = n.storage.line[static_cast<size_t>(c)].data();
        if (c < in.channels) {
            const float* x = in.channel(c);
            std::copy(x, x + first, l + head);
            std::copy(x + first, x + kRenderQuantum, l);
        } else {
            std::fill(l + head, l + head + first, 0.0f);
            std::fill(l, l + (kRenderQuantum - first), 0.0f);
        }
    }
    n.written += kRenderQuantum;

    const double maxFrames = n.settings->maxDelayTime * k.sampleRate;
    int64_t at[kRenderQuantum];
    double frac[kRenderQuantum];
    int from = 0;
    for (int i = 0; i < kRenderQuantum; ++i) {
        double d = std::clamp(static_cast<double>(delayTime[i]) * k.sampleRate, 0.0, maxFrames);
        if (inCycle) d = std::max(d, static_cast<double>(kRenderQuantum));
        const double pos = static_cast<double>(base + i) - d;
        at[i] = -1;
        if (pos < 0.0) {
            if (from == i) from = i + 1;
            continue;
        }
        const int64_t p0 = static_cast<int64_t>(pos);
        frac[i] = pos - static_cast<double>(p0);
        at[i] = p0 % size;
    }
    for (int c = 0; c < channels; ++c) {
        const float* l = n.storage.line[static_cast<size_t>(c)].data();
        float* o = out.channel(c);
        for (int i = from; i < kRenderQuantum; ++i) {
            if (at[i] < 0) continue;
            const double a = l[at[i]];
            const double b = l[at[i] + 1 < size ? at[i] + 1 : 0];
            o[i] = static_cast<float>(a + (b - a) * frac[i]);
        }
    }
}

// ---- Panners ------------------------------------------------------------------------

void processStereoPanner(const AudioBus& in, const float* pan, AudioBus& out) {
    out.setSilent(2);
    if (in.silent) return;
    out.silent = false;
    const double halfPi = std::numbers::pi / 2.0;
    float* l = out.channel(0);
    float* r = out.channel(1);
    if (in.channels == 1) {
        const float* m = in.channel(0);
        for (int i = 0; i < kRenderQuantum; ++i) {
            const double x = (std::clamp(static_cast<double>(pan[i]), -1.0, 1.0) + 1.0) / 2.0;
            l[i] = static_cast<float>(m[i] * std::cos(x * halfPi));
            r[i] = static_cast<float>(m[i] * std::sin(x * halfPi));
        }
        return;
    }
    const float* il = in.channel(0);
    const float* ir = in.channel(1);
    for (int i = 0; i < kRenderQuantum; ++i) {
        const double p = std::clamp(static_cast<double>(pan[i]), -1.0, 1.0);
        const double x = p <= 0.0 ? p + 1.0 : p;
        const double gl = std::cos(x * halfPi), gr = std::sin(x * halfPi);
        if (p <= 0.0) {
            l[i] = static_cast<float>(il[i] + ir[i] * gl);
            r[i] = static_cast<float>(ir[i] * gr);
        } else {
            l[i] = static_cast<float>(il[i] * gl);
            r[i] = static_cast<float>(ir[i] + il[i] * gr);
        }
    }
}

namespace {

void normalize3(double v[3]) {
    const double m = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (m > 0.0) {
        v[0] /= m;
        v[1] /= m;
        v[2] /= m;
    }
}

void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// PannerNode with panningModel 'HRTF': the engine's own head (spatial/listener.h),
// each side of a stereo input to its own ear.
void processHrtfPanner(RenderNode& n, const AudioBus& in, const SpatialResult& where, double gain,
                       const KernelContext& k, AudioBus& out) {
    if (!n.panned) n.headGain = gain;
    n.panned = true;
    float* l = out.channel(0);
    float* r = out.channel(1);
    const float* il = in.channel(0);
    const float* ir = in.channel(in.channels > 1 ? 1 : 0);
    const double step = (gain - n.headGain) / kRenderQuantum;
    for (int i = 0; i < kRenderQuantum; ++i) {
        const double g = n.headGain + step * (i + 1);
        l[i] = static_cast<float>(il[i] * g);
        r[i] = static_cast<float>(ir[i] * g);
    }
    n.headGain = gain;
    chainHrtf(computeHrtfParams(where, static_cast<int>(std::lround(k.sampleRate))), n.head, l, r, kRenderQuantum);
}

}  // namespace

void processPanner(RenderNode& n, const AudioBus& in, const double src[3], const double orient[3],
                   const KernelContext& k, AudioBus& out) {
    out.setSilent(2);
    const NodeSettings& s = *n.settings;
    if (in.silent && !s.hrtf) {
        n.panned = false;
        return;
    }
    out.silent = false;
    const ListenerState& listener = k.listener;
    // Azimuth (Web Audio, "Azimuth and Elevation").
    double rel[3] = {src[0] - listener.pos[0], src[1] - listener.pos[1], src[2] - listener.pos[2]};
    const double distance = std::sqrt(dot3(rel, rel));
    double azimuth = 0.0;
    SpatialResult where;  // straight ahead, for a source at the listener
    if (distance > 0.0) {
        double dir[3] = {rel[0], rel[1], rel[2]};
        normalize3(dir);
        double front[3] = {listener.forward[0], listener.forward[1], listener.forward[2]};
        double up[3] = {listener.up[0], listener.up[1], listener.up[2]};
        double right[3];
        cross3(front, up, right);
        normalize3(right);
        double upn[3];
        cross3(right, front, upn);
        normalize3(upn);
        const double upProj = dot3(dir, upn);
        double frontn[3] = {front[0], front[1], front[2]};
        normalize3(frontn);
        where.pan = static_cast<float>(dot3(dir, right));
        where.frontBack = static_cast<float>(dot3(dir, frontn));
        where.elevation = static_cast<float>(upProj);
        double proj[3] = {dir[0] - upProj * upn[0], dir[1] - upProj * upn[1], dir[2] - upProj * upn[2]};
        normalize3(proj);
        azimuth = std::acos(std::clamp(dot3(proj, right), -1.0, 1.0)) * 180.0 / std::numbers::pi;
        if (dot3(proj, front) < 0.0) azimuth = 360.0 - azimuth;
        azimuth = (azimuth >= 0.0 && azimuth <= 270.0) ? 90.0 - azimuth : 450.0 - azimuth;
    }
    if (azimuth < -90.0) azimuth = -180.0 - azimuth;
    else if (azimuth > 90.0) azimuth = 180.0 - azimuth;

    // Distance gain.
    double dg = 1.0;
    const double ref = s.refDistance, maxd = s.maxDistance, roll = s.rolloffFactor;
    if (s.distance == PannerDistance::Linear) {
        const double dd = std::clamp(distance, ref, maxd);
        dg = maxd > ref ? 1.0 - std::min(roll, 1.0) * (dd - ref) / (maxd - ref) : 1.0;
    } else if (s.distance == PannerDistance::Exponential) {
        dg = ref > 0.0 ? std::pow(std::max(distance, ref) / ref, -roll) : 1.0;
    } else {
        dg = ref > 0.0 ? ref / (ref + roll * (std::max(distance, ref) - ref)) : 1.0;
    }
    // Cone gain.
    double cg = 1.0;
    if (!(s.coneInnerAngle >= 360.0 && s.coneOuterAngle >= 360.0) && distance > 0.0) {
        double o[3] = {orient[0], orient[1], orient[2]};
        normalize3(o);
        if (dot3(o, o) > 0.0) {
            double toListener[3] = {-rel[0], -rel[1], -rel[2]};
            normalize3(toListener);
            const double angle = std::acos(std::clamp(dot3(toListener, o), -1.0, 1.0)) * 180.0 / std::numbers::pi;
            const double absAngle = std::abs(angle);
            const double inner = std::abs(s.coneInnerAngle) / 2.0, outer = std::abs(s.coneOuterAngle) / 2.0;
            if (absAngle <= inner) cg = 1.0;
            else if (absAngle >= outer) cg = s.coneOuterGain;
            else cg = 1.0 + (s.coneOuterGain - 1.0) * (absAngle - inner) / (outer - inner);
        }
    }
    const double g = dg * cg;
    if (s.hrtf) return processHrtfPanner(n, in, where, g, k, out);
    // Left from left and right, right from left and right.
    const double halfPi = std::numbers::pi / 2.0;
    double to[4] = {};
    if (in.channels == 1) {
        const double x = (azimuth + 90.0) / 180.0;
        to[0] = std::cos(x * halfPi) * g;
        to[2] = std::sin(x * halfPi) * g;
    } else {
        const double x = azimuth <= 0.0 ? (azimuth + 90.0) / 90.0 : azimuth / 90.0;
        const double gl = std::cos(x * halfPi), gr = std::sin(x * halfPi);
        if (azimuth <= 0.0) to[0] = g, to[1] = gl * g, to[3] = gr * g;
        else to[0] = gl * g, to[2] = gr * g, to[3] = g;
    }
    // Live, a source that moves glides there over the quantum.
    double from[4], step[4];
    for (int i = 0; i < 4; ++i) {
        from[i] = k.live && n.panned ? n.panGains[i] : to[i];
        step[i] = (to[i] - from[i]) / kRenderQuantum;
        n.panGains[i] = to[i];
    }
    n.panned = true;
    const float* il = in.channel(0);
    const float* ir = in.channels > 1 ? in.channel(1) : nullptr;
    float* l = out.channel(0);
    float* r = out.channel(1);
    for (int i = 0; i < kRenderQuantum; ++i) {
        double m[4];
        for (int j = 0; j < 4; ++j) m[j] = from[j] + step[j] * (i + 1);
        const double a = il[i], b = ir ? ir[i] : 0.0;
        l[i] = static_cast<float>(a * m[0] + b * m[1]);
        r[i] = static_cast<float>(a * m[2] + b * m[3]);
    }
}

// ---- WaveShaper -----------------------------------------------------------------------

void processVerifiedDsp(const RenderNode& n, const AudioBus& in, const KernelContext& k, AudioBus& out) {
    // Even of silence: a kernel is of the time as well.
    out.setSilent(in.channels);
    out.silent = false;
    for (int c = 0; c < in.channels; ++c)
        n.dsp->processBlock(in.channel(c), out.channel(c), kRenderQuantum, k.time0, k.sampleRate);
}

void processWaveShaper(const RenderNode& n, const AudioBus& in, AudioBus& out) {
    if (!n.settings->curve || n.settings->curve->empty()) return out.copy(in);
    const std::vector<float>& curve = *n.settings->curve;
    const size_t len = curve.size();
    out.setSilent(in.channels);
    // A curve may make something of nothing.
    out.silent = false;
    for (int c = 0; c < in.channels; ++c) {
        const float* x = in.channel(c);
        float* y = out.channel(c);
        for (int i = 0; i < kRenderQuantum; ++i) {
            const double v = (static_cast<double>(len) - 1.0) / 2.0 * (static_cast<double>(x[i]) + 1.0);
            if (v < 0.0) {
                y[i] = curve[0];
            } else if (v >= static_cast<double>(len) - 1.0) {
                y[i] = curve[len - 1];
            } else {
                const size_t k0 = static_cast<size_t>(v);
                const double f = v - static_cast<double>(k0);
                y[i] = static_cast<float>((1.0 - f) * curve[k0] + f * curve[k0 + 1]);
            }
        }
    }
}

// ---- Convolver -----------------------------------------------------------------------
//
// Uniformly partitioned (128-frame partitions), overlap-save: a quantum in, its
// answer out, no latency. The impulse is scaled as Web Audio's "normalize" says
// (its RMS power, calibrated to -58 dB at 44.1 kHz).

std::shared_ptr<NodeConvolver> makeNodeConvolver(const PcmData& impulse, bool normalize) {
    const int channels = static_cast<int>(impulse.channels.size());
    if (channels == 0 || impulse.frames == 0) return nullptr;
    double scale = 1.0;
    if (normalize) {
        double power = 0.0;
        for (const auto& ch : impulse.channels)
            for (float v : ch) power += static_cast<double>(v) * v;
        power = std::sqrt(power / static_cast<double>(impulse.frames * impulse.channels.size()));
        scale = 0.00125 / std::max(power, 0.000125);
        if (impulse.rate > 0.0) scale *= 44100.0 / impulse.rate;
        if (channels == 4) scale *= 0.5;
    }
    auto pairOf = [&](int left, int right) {
        const int n = left == right ? 1 : 2;
        std::vector<float> both(impulse.frames * static_cast<size_t>(n));
        for (size_t i = 0; i < impulse.frames; ++i) {
            both[i * static_cast<size_t>(n)] = static_cast<float>(impulse.channels[static_cast<size_t>(left)][i] * scale);
            if (n == 2) both[i * 2 + 1] = static_cast<float>(impulse.channels[static_cast<size_t>(right)][i] * scale);
        }
        return PartitionedConvolver::create(both.data(), static_cast<int>(impulse.frames), n, kRenderQuantum);
    };
    auto c = std::make_shared<NodeConvolver>();
    c->impulseChannels = channels;
    c->frames = impulse.frames;
    c->pair = pairOf(0, channels >= 2 ? 1 : 0);
    // Four channels: left to left and right, then right to left and right.
    if (channels >= 4) c->cross = pairOf(2, 3);
    return c->pair && (channels < 4 || c->cross) ? c : nullptr;
}

void processConvolver(RenderNode& n, const AudioBus& in, AudioBus& out) {
    if (!n.settings->convolver) return out.copy(in);
    NodeConvolver& c = *n.settings->convolver;
    const bool stereoIn = in.channels >= 2;
    out.setSilent(stereoIn || c.impulseChannels > 1 ? 2 : 1);
    out.silent = false;
    float l[kRenderQuantum], r[kRenderQuantum];
    const float* il = in.channel(0);
    const float* ir = stereoIn ? in.channel(1) : il;
    if (c.cross) {
        c.pair->processBlock(il, il, l, r);
        std::copy(l, l + kRenderQuantum, out.channel(0));
        std::copy(r, r + kRenderQuantum, out.channel(1));
        c.cross->processBlock(ir, ir, l, r);
        for (int i = 0; i < kRenderQuantum; ++i) {
            out.channel(0)[i] += l[i];
            out.channel(1)[i] += r[i];
        }
        return;
    }
    c.pair->processBlock(il, ir, l, r);
    std::copy(l, l + kRenderQuantum, out.channel(0));
    if (out.channels == 2) std::copy(r, r + kRenderQuantum, out.channel(1));
}

// ---- DynamicsCompressor -------------------------------------------------------------
//
// A soft-knee compressor on the loudest channel with Web Audio's 6 ms
// lookahead and its makeup gain ((1 / curve(1))^0.6). Its parameters are
// k-rate. Chromium's kernel differs in its adaptive release, so its output
// is close to, not the same as, Chromium's.

void processCompressor(RenderNode& n, const AudioBus& in, const float params[5], const KernelContext& k, AudioBus& out) {
    const double threshold = params[0];
    const double knee = params[1];
    const double ratio = std::max(1.0, static_cast<double>(params[2]));
    const double attack = std::max(0.0001, static_cast<double>(params[3]));
    const double release = std::max(0.0001, static_cast<double>(params[4]));
    out.setSilent(in.channels);
    out.silent = false;
    std::vector<std::vector<float>>& lines = n.storage.line;
    if (n.channelsSeen != in.channels) {
        n.channelsSeen = in.channels;
        for (auto& l : lines) std::fill(l.begin(), l.end(), 0.0f);
        n.linePos = 0;
    }
    auto curveDb = [&](double xDb) {
        // Gain computer with a knee of `knee` dB centred on the threshold.
        if (knee > 0.0 && 2.0 * std::abs(xDb - threshold) <= knee) {
            const double d = xDb - threshold + knee / 2.0;
            return xDb + (1.0 / ratio - 1.0) * d * d / (2.0 * knee);
        }
        if (xDb > threshold) return threshold + (xDb - threshold) / ratio;
        return xDb;
    };
    const double makeup = std::pow(1.0 / std::pow(10.0, curveDb(0.0) / 20.0), 0.6);
    const double att = std::exp(-1.0 / (attack * k.sampleRate));
    const double rel = std::exp(-1.0 / (release * k.sampleRate));
    for (int i = 0; i < kRenderQuantum; ++i) {
        double peak = 0.0;
        for (int c = 0; c < in.channels; ++c) peak = std::max(peak, static_cast<double>(std::abs(in.channel(c)[i])));
        const double xDb = peak > 1e-9 ? 20.0 * std::log10(peak) : -180.0;
        const double target = curveDb(xDb) - xDb;  // <= 0
        const double coef = target < n.gainDb ? att : rel;
        n.gainDb = target + coef * (n.gainDb - target);
        const double g = std::pow(10.0, n.gainDb / 20.0) * makeup;
        for (int c = 0; c < in.channels; ++c) {
            auto& line = lines[static_cast<size_t>(c)];
            const float delayed = line[static_cast<size_t>(n.linePos)];
            line[static_cast<size_t>(n.linePos)] = in.channel(c)[i];
            out.channel(c)[i] = static_cast<float>(delayed * g);
        }
        n.linePos = (n.linePos + 1) % static_cast<int>(lines[0].size());
    }
    n.reduction.store(static_cast<float>(n.gainDb), std::memory_order_relaxed);
}

// ---- Storage --------------------------------------------------------------------------

std::unique_ptr<NodeStorage> makeNodeStorage(AudioNodeType kind, const NodeSettings& s, int channels, double sampleRate) {
    const size_t n = static_cast<size_t>(channels);
    auto out = std::make_unique<NodeStorage>();
    switch (kind) {
    case AudioNodeType::BiquadFilter:
        out->mem.assign(n * 4, 0.0);
        break;
    case AudioNodeType::IIRFilter:
        out->mem.assign(n * 2 * std::max(s.feedforward->size(), s.feedback->size()), 0.0);
        break;
    case AudioNodeType::Delay:
        out->line.assign(n, std::vector<float>(
                                static_cast<size_t>(std::ceil(s.maxDelayTime * sampleRate)) + 2 * kRenderQuantum + 2, 0.0f));
        break;
    case AudioNodeType::DynamicsCompressor:
        out->line.assign(n, std::vector<float>(static_cast<size_t>(0.006 * sampleRate) + 1, 0.0f));
        break;
    default:
        return nullptr;
    }
    return out;
}

int64_t tailFrames(AudioNodeType kind, const NodeSettings& s, double sampleRate) {
    switch (kind) {
    case AudioNodeType::BiquadFilter:
    case AudioNodeType::IIRFilter:
        return 1024;
    case AudioNodeType::Delay:
        return static_cast<int64_t>(s.maxDelayTime * sampleRate) + 2 * kRenderQuantum;
    case AudioNodeType::DynamicsCompressor:
        return static_cast<int64_t>(0.006 * sampleRate) + kRenderQuantum;
    case AudioNodeType::Convolver:
        return s.convolver ? static_cast<int64_t>(s.convolver->frames) + kRenderQuantum : 0;
    case AudioNodeType::Panner:
        return s.hrtf ? 1024 : 0;
    default:
        return 0;
    }
}

}  // namespace broaudio::api
