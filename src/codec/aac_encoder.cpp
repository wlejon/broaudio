#include "broaudio/codec/aac_encoder.h"

#include "aac_hearing.h"
#include "aac_writer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace broaudio {

namespace {

using namespace aac;

constexpr int kRates[13] = {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350};
constexpr size_t kBlock = 1024;

int indexOf(int rate)
{
    const int* at = std::find(kRates, kRates + 13, rate);
    return at == kRates + 13 ? -1 : static_cast<int>(at - kRates);
}

/// How high sound is kept, by the bits a channel has: too few for all of it
/// are better spent below.
double highest(int perChannel, int rate)
{
    const double kbps = perChannel / 1000.0 * std::min(1.0, 48000.0 / rate);
    const double hz = kbps < 24 ? 7000 : kbps < 40 ? 11000 : kbps < 56 ? 14000 : kbps < 72 ? 16000 : kbps < 88 ? 17500 : 20000;
    return std::min(hz, rate / 2.0);
}

float power43(int q)
{
    static const auto table = [] {
        std::array<float, 8192> t{};
        for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3));
        return t;
    }();
    return table[static_cast<size_t>(q)];
}

struct Voice {
    std::vector<float> time = std::vector<float>(3 * kBlock, 0.0f);   // what is over, this and what comes
    float spectrum[1024];
    float root[1024];           // |spectrum|^(3/4)
    float energy[8][64], noise[8][64];
    float before[64];           // the most noise there might be in the last long frame
    bool hasBefore = false;
    Coded coded;
};

class Encoder final : public AacEncoder {
public:
    Encoder(const Settings& s, int index)
        : settings_(s), index_(index), long_(kLongBands[index], 1024, s.rate), short_(kShortBands[index], 128, s.rate),
          voices_(static_cast<size_t>(s.channels)), mean_(static_cast<double>(s.bitrate) * kFrames / s.rate), bank_(2 * mean_)
    {
        const double line = s.rate / 2.0 / 1024, top = highest(s.bitrate / s.channels, s.rate);
        const auto bandsTo = [&](const Bands& bands, double hz) {
            int n = 1;
            while (n < bands.count && bands.edge[n] * hz < top) ++n;
            return n;
        };
        longBands_ = bandsTo(kLongBands[index], line);
        shortBands_ = bandsTo(kShortBands[index], line * 8);
        // AAC-LC, the rate, the channels, frames of 1024.
        const int bits = 2 << 11 | index << 7 | s.channels << 3;
        config_ = {static_cast<uint8_t>(bits >> 8), static_cast<uint8_t>(bits)};
    }

    const std::vector<uint8_t>& config() const override { return config_; }

    void add(const float* samples, size_t frames, std::vector<std::vector<uint8_t>>& packets) override
    {
        const size_t channels = voices_.size();
        while (frames > 0) {
            const size_t n = std::min(frames, kBlock - filled_);
            for (size_t c = 0; c < channels; ++c)
                for (size_t i = 0; i < n; ++i) {
                    const float v = samples[i * channels + c];
                    voices_[c].time[2 * kBlock + filled_ + i] = std::isfinite(v) ? std::clamp(v, -4.0f, 4.0f) * 32768.0f : 0.0f;
                }
            filled_ += n;
            samples += n * channels;
            frames -= n;
            if (filled_ == kBlock) block(packets);
        }
    }

    int finish(std::vector<std::vector<uint8_t>>& packets) override
    {
        const int over = filled_ ? static_cast<int>(kBlock - filled_) : 0;
        if (filled_) silence(packets);
        if (blocks_ == 0) return 0;
        silence(packets);
        silence(packets);
        return over;
    }

private:
    Settings settings_;
    int index_;
    Hearing long_, short_;
    std::vector<Voice> voices_;
    std::vector<uint8_t> config_;
    double mean_, bank_;         // bits a frame has, and what was saved
    int longBands_ = 0, shortBands_ = 0;
    size_t filled_ = 0;
    int64_t blocks_ = 0;
    bool sudden_ = false, wasShort_ = false;
    Layout layout_;
    bool shared_[8][64] = {};
    bool anyShared_ = false;

    void silence(std::vector<std::vector<uint8_t>>& packets)
    {
        for (Voice& v : voices_) std::fill(v.time.begin() + static_cast<std::ptrdiff_t>(2 * kBlock + filled_), v.time.end(), 0.0f);
        block(packets);
    }

    /// A block has come: the frame that ends where it begins can be coded.
    void block(std::vector<std::vector<uint8_t>>& packets)
    {
        const bool next = std::any_of(voices_.begin(), voices_.end(), [](const Voice& v) { return attack(v.time.data() + kBlock); });
        if (blocks_ > 0) packets.push_back(frame(next));
        sudden_ = next;
        for (Voice& v : voices_) std::copy(v.time.begin() + kBlock, v.time.end(), v.time.begin());
        filled_ = 0;
        ++blocks_;
    }

    /// Whether something sets in where a frame's short windows would lie: a
    /// long one would spread its noise over the quiet before it.
    static bool attack(const float* window)
    {
        float before = 0;
        int n = 0;
        for (int k = -3; k < 9; ++k) {
            const float* x = window + 448 + 128 * k;
            float e = 0;
            for (int i = 0; i < 128; ++i) {
                const float d = x[i] - x[i - 1];
                e += d * d;
            }
            if (n >= 3 && e > 1e5f && e > 10 * before) return true;
            before = n == 0 ? e : 0.6f * before + 0.4f * e;
            ++n;
        }
        return false;
    }

    std::vector<uint8_t> frame(bool next)
    {
        const bool isShort = sudden_ || (wasShort_ && next);
        layout_ = {};
        layout_.sequence = isShort ? kEightShort : next ? kLongStart : wasShort_ ? kLongStop : kLong;
        layout_.bands = isShort ? &kShortBands[index_] : &kLongBands[index_];
        layout_.maxBand = isShort ? shortBands_ : longBands_;
        layout_.windows = isShort ? 8 : 1;
        for (Voice& v : voices_) analyze(v.time.data(), layout_.sequence, v.spectrum);
        if (isShort) group();
        for (Voice& v : voices_) listen(v);
        share();
        for (Voice& v : voices_)
            for (int i = 0; i < 1024; ++i) {
                const float r = std::sqrt(std::abs(v.spectrum[i]));
                v.root[i] = r * std::sqrt(r);
            }

        const double most = std::min(mean_ + bank_ * (isShort ? 0.8 : 0.4), 6144.0 * static_cast<double>(voices_.size()) - 16);
        int bits = code(0, true);
        if (bits > most) {
            float high = 1;
            for (const Voice& v : voices_)
                for (int g = 0; g < layout_.groups; ++g)
                    for (int b = 0; b < layout_.maxBand; ++b) high = std::max(high, v.energy[g][b]);
            high = std::sqrt(std::sqrt(high));
            // Every band keeps something as long as that can be paid for.
            const bool all = code(high, true) <= most;
            float low = 0;
            for (int i = 0; i < 10; ++i) {
                const float middle = low + (high - low) * (i < 4 ? 0.25f : 0.5f);
                (code(middle, all) > most ? low : high) = middle;
            }
            bits = code(high, all);
        }
        bank_ = std::min(4 * mean_, bank_ + mean_ - bits);
        wasShort_ = isShort;
        return write();
    }

    /// Short windows that sound alike have their steps in common.
    void group()
    {
        float energy[8] = {};
        for (const Voice& v : voices_)
            for (int w = 0; w < 8; ++w)
                for (int i = 4; i < 128; ++i) energy[w] += v.spectrum[128 * w + i] * v.spectrum[128 * w + i];
        layout_.groups = 1;
        layout_.groupLength[0] = 1;
        float of = energy[0];
        for (int w = 1; w < 8; ++w) {
            int& length = layout_.groupLength[layout_.groups - 1];
            const float each = of / static_cast<float>(length);
            if (energy[w] < 3 * each + 1e4f && each < 3 * energy[w] + 1e4f) {
                ++length;
                of += energy[w];
            } else {
                layout_.groupLength[layout_.groups++] = 1;
                of = energy[w];
            }
        }
    }

    /// The energy of each band, and the noise it hides.
    void listen(Voice& v)
    {
        const bool isShort = layout_.sequence == kEightShort;
        int w = 0;
        for (int g = 0; g < layout_.groups; ++g) {
            std::fill(v.energy[g], v.energy[g] + 64, 0.0f);
            std::fill(v.noise[g], v.noise[g] + 64, 1e30f);
            for (int k = 0; k < layout_.groupLength[g]; ++k, ++w) {
                float energy[64] = {}, noise[64] = {};
                for (int b = 0; b < layout_.bands->count; ++b)
                    for (int i = layout_.bands->edge[b]; i < layout_.bands->edge[b + 1]; ++i) energy[b] += v.spectrum[128 * w + i] * v.spectrum[128 * w + i];
                (isShort ? short_ : long_).allow(energy, noise);
                for (int b = 0; b < layout_.bands->count; ++b) {
                    v.energy[g][b] += energy[b];
                    v.noise[g][b] = std::min(v.noise[g][b], noise[b]);
                }
            }
            for (int b = 0; b < 64; ++b) v.noise[g][b] *= static_cast<float>(layout_.groupLength[g]);
        }
        if (isShort) {
            v.hasBefore = false;
            return;
        }
        // Noise much above what the last frame let pass would be heard before
        // what hides it.
        for (int b = 0; b < layout_.bands->count; ++b) {
            const float now = v.noise[0][b];
            if (v.hasBefore) v.noise[0][b] = std::max(0.01f * now, std::min(now, 2 * v.before[b]));
            v.before[b] = now;
        }
        v.hasBefore = true;
    }

    /// Where two channels are nearly one, their middle and side take fewer bits.
    void share()
    {
        anyShared_ = false;
        std::memset(shared_, 0, sizeof shared_);
        if (voices_.size() < 2) return;
        Voice &l = voices_[0], &r = voices_[1];
        int w = 0;
        for (int g = 0; g < layout_.groups; w += layout_.groupLength[g], ++g)
            for (int b = 0; b < layout_.maxBand; ++b) {
                float middle = 0, side = 0;
                const auto each = [&](auto&& fn) {
                    for (int k = w; k < w + layout_.groupLength[g]; ++k)
                        for (int i = 128 * k + layout_.bands->edge[b]; i < 128 * k + layout_.bands->edge[b + 1]; ++i) fn(l.spectrum[i], r.spectrum[i]);
                };
                each([&](float x, float y) {
                    middle += (x + y) * (x + y) / 4;
                    side += (x - y) * (x - y) / 4;
                });
                const float noise = std::min(l.noise[g][b], r.noise[g][b]) / 2;
                const auto cost = [](float energy, float allowed) { return std::log2(std::max(1.0f, energy / std::max(allowed, 1e-9f))); };
                if (cost(middle, noise) + cost(side, noise) >= cost(l.energy[g][b], l.noise[g][b]) + cost(r.energy[g][b], r.noise[g][b])) continue;
                shared_[g][b] = anyShared_ = true;
                each([](float& x, float& y) {
                    const float m = (x + y) / 2, s = (x - y) / 2;
                    x = m;
                    y = s;
                });
                l.energy[g][b] = middle;
                r.energy[g][b] = side;
                l.noise[g][b] = r.noise[g][b] = noise;
            }
    }

    /// Code all with the noise raised by `more` (in its fourth root, so that
    /// the quiet bands give most). `all`: no band that is heard falls silent.
    /// Returns the frame's bits.
    int code(float more, bool all)
    {
        int bits = 3 + 7;
        for (Voice& v : voices_) bits += 7 + code(v, more, all);
        const int layoutBits = layout_.sequence == kEightShort ? 15 : 11;
        return bits + layoutBits + (voices_.size() > 1 ? 1 + 2 + (anyShared_ ? layout_.groups * layout_.maxBand : 0) - 7 : 0);
    }

    int code(Voice& v, float more, bool all)
    {
        Coded& to = v.coded;
        std::fill(to.number, to.number + 1024, 0);
        int highest = -1, w = 0;
        for (int g = 0; g < layout_.groups; w += layout_.groupLength[g], ++g)
            for (int b = 0; b < layout_.maxBand; ++b) {
                to.step[g][b] = -1;
                const float energy = v.energy[g][b];
                float noise = v.noise[g][b];
                if (energy <= noise) continue;
                if (more > 0) {
                    const float root = std::sqrt(std::sqrt(noise)) + more;
                    noise = std::max(noise, root * root * root * root);
                    if (all) noise = std::min(noise, std::max(v.noise[g][b], 0.7f * energy));
                    if (energy <= noise) continue;
                }
                to.step[g][b] = fit(v, w, g, b, noise);
                highest = std::max(highest, to.step[g][b]);
            }
        // Two steps after each other are at most 60 apart.
        w = 0;
        for (int g = 0; g < layout_.groups; w += layout_.groupLength[g], ++g)
            for (int b = 0; b < layout_.maxBand; ++b) {
                int& step = to.step[g][b];
                if (step < 0) step = std::max(highest, 0);
                else if (step < highest - 60) quantize(v, w, g, b, step = highest - 60);
            }
        return to.choose(layout_);
    }

    /// The largest step whose noise in a band is no more than `noise`.
    int fit(Voice& v, int window, int g, int b, float noise)
    {
        const int from = layout_.bands->edge[b], to = layout_.bands->edge[b + 1];
        float roots = 0, largest = 0;
        for (int w = window; w < window + layout_.groupLength[g]; ++w)
            for (int i = 128 * w + from; i < 128 * w + to; ++i) {
                roots += std::sqrt(std::abs(v.spectrum[i]));
                largest = std::max(largest, v.root[i]);
            }
        const int least = std::clamp(100 + static_cast<int>(std::ceil(16.0f / 3 * std::log2(std::max(largest, 1e-9f) / 8190))), 0, 255);
        int step = std::clamp(100 + static_cast<int>(std::floor(8.0f / 3 * std::log2(6.75f * noise / roots))), least, 255);
        bool fits = quantize(v, window, g, b, step) <= noise;
        if (fits) {
            for (int i = 0; i < 6 && step < 255; ++i) {
                if (quantize(v, window, g, b, step + 1) > noise) break;
                ++step;
            }
        } else {
            for (int i = 0; i < 12 && !fits && step > least; ++i) fits = quantize(v, window, g, b, --step) <= noise;
        }
        quantize(v, window, g, b, step);
        return step;
    }

    /// Returns the noise it makes.
    float quantize(Voice& v, int window, int g, int b, int step)
    {
        const float down = std::exp2(-3.0f / 16 * static_cast<float>(step - 100)), up = std::exp2(0.25f * static_cast<float>(step - 100));
        float noise = 0;
        for (int w = window; w < window + layout_.groupLength[g]; ++w)
            for (int i = 128 * w + layout_.bands->edge[b]; i < 128 * w + layout_.bands->edge[b + 1]; ++i) {
                const int q = std::min(8191, static_cast<int>(v.root[i] * down + 0.4054f));
                const float off = std::abs(v.spectrum[i]) - power43(q) * up;
                v.coded.number[i] = v.spectrum[i] < 0 ? -q : q;
                noise += off * off;
            }
        return noise;
    }

    std::vector<uint8_t> write()
    {
        BitWriter out;
        if (voices_.size() == 1) {
            out.put(0, 3);   // one channel
            out.put(0, 4);
            voices_[0].coded.write(out, layout_, false);
        } else {
            out.put(1, 3);   // a pair, cut the same way
            out.put(0, 4);
            out.put(1, 1);
            writeLayout(out, layout_);
            out.put(anyShared_ ? 1 : 0, 2);
            if (anyShared_)
                for (int g = 0; g < layout_.groups; ++g)
                    for (int b = 0; b < layout_.maxBand; ++b) out.put(shared_[g][b], 1);
            for (const Voice& v : voices_) v.coded.write(out, layout_, true);
        }
        out.put(7, 3);
        return out.take();
    }
};

} // namespace

bool AacEncoder::takes(int rate) { return indexOf(rate) >= 0; }

std::unique_ptr<AacEncoder> AacEncoder::create(const Settings& settings, std::string* error)
{
    const auto no = [&](const char* why) {
        if (error) *error = why;
        return nullptr;
    };
    const int index = indexOf(settings.rate);
    if (index < 0) return no("AAC has no such sample rate");
    if (settings.channels < 1 || settings.channels > 2) return no("AAC is written with one channel or two");
    if (settings.bitrate < 8000 * settings.channels || settings.bitrate > 6 * settings.rate * settings.channels)
        return no("AAC has no such bitrate");
    return std::make_unique<Encoder>(settings, index);
}

} // namespace broaudio
