#include "aac_channel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numbers>

namespace broaudio::aac {

namespace {

/// |q|^(4/3), by a table as far as one is worth having.
float power43(int q)
{
    static const auto table = [] {
        std::array<float, 1024> t{};
        for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3));
        return t;
    }();
    const int a = std::abs(q);
    const float v = a < 1024 ? table[static_cast<size_t>(a)] : std::pow(static_cast<float>(a), 4.0f / 3);
    return q < 0 ? -v : v;
}

/// Numbers of random sign whose squares add up to 1, times `level`.
void noise(float* to, int n, float level, uint32_t& seed)
{
    float energy = 0;
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        to[i] = static_cast<float>(static_cast<int32_t>(seed)) * (1.0f / 2147483648.0f);
        energy += to[i] * to[i];
    }
    const float scale = energy > 0 ? level / std::sqrt(energy) : 0;
    for (int i = 0; i < n; ++i) to[i] *= scale;
}

} // namespace

bool Layout::parse(Bits& in, int rateIndex)
{
    in.skip(1);
    sequence = static_cast<WindowSequence>(in.get(2));
    shape = static_cast<int>(in.get(1));
    groups = 1;
    groupLength[0] = 1;
    if (sequence == kEightShort) {
        windows = 8;
        maxBand = static_cast<int>(in.get(4));
        for (int i = 0; i < 7; ++i) {
            if (in.flag()) ++groupLength[groups - 1];
            else groupLength[groups++] = 1;
        }
        bands = &kShortBands[rateIndex];
    } else {
        windows = 1;
        maxBand = static_cast<int>(in.get(6));
        bands = &kLongBands[rateIndex];
        if (in.flag()) return false;   // prediction: the Main and LTP profiles'
    }
    return maxBand <= bands->count;
}

bool Channel::sections(Bits& in)
{
    const int bits = layout.sequence == kEightShort ? 3 : 5, more = (1 << bits) - 1;
    for (int g = 0; g < layout.groups; ++g)
        for (int band = 0; band < layout.maxBand;) {
            const auto book = static_cast<uint8_t>(in.get(4));
            if (book == 12) return false;
            int length = 0, n = 0;
            do {
                n = static_cast<int>(in.get(bits));
                length += n;
            } while (n == more && !in.over());
            if (in.over() || band + length > layout.maxBand) return false;
            std::fill_n(kind[g] + band, length, book);
            band += length;
        }
    return true;
}

bool Channel::gains(Bits& in, int global)
{
    int step = global, noiseLevel = global - 90, place = 0;
    bool first = true;
    const Codes& codes = coreCodes(0);
    for (int g = 0; g < layout.groups; ++g)
        for (int band = 0; band < layout.maxBand; ++band) {
            float& to = gain[g][band];
            const uint8_t k = kind[g][band];
            if (k == kZero) {
                to = 0;
                continue;
            }
            int change = 0;
            if (k == kNoise && first) {
                change = static_cast<int>(in.get(9)) - 256;
                first = false;
            } else {
                change = codes.read(in);
                if (change == Codes::none) return false;
                change -= 60;
            }
            if (k == kNoise) {
                noiseLevel = std::clamp(noiseLevel + change, -300, 300);
                to = std::exp2(0.25f * static_cast<float>(noiseLevel));
            } else if (k == kIntensityIn || k == kIntensityOut) {
                place = std::clamp(place + change, -300, 300);
                to = std::exp2(-0.25f * static_cast<float>(place));
            } else {
                step += change;
                if (step < 0 || step > 255) return false;
                to = std::exp2(0.25f * static_cast<float>(step - 100));
            }
        }
    return true;
}

bool Channel::shapings(Bits& in)
{
    const bool isShort = layout.sequence == kEightShort;
    for (int w = 0; w < layout.windows; ++w) {
        shapings_[w] = static_cast<int>(in.get(isShort ? 1 : 2));
        const int resolution = shapings_[w] ? 3 + static_cast<int>(in.get(1)) : 3;
        for (int f = 0; f < shapings_[w]; ++f) {
            Shaping& s = shaping_[w][f];
            s.length = static_cast<int>(in.get(isShort ? 4 : 6));
            s.order = static_cast<int>(in.get(isShort ? 3 : 5));
            if (s.order > (isShort ? 7 : 12)) return false;
            if (!s.order) continue;
            s.down = in.flag();
            const int bits = resolution - static_cast<int>(in.get(1));
            // Reflections, as they come, into the predictor they make.
            std::fill(s.predictor, s.predictor + 21, 0.0f);
            for (int m = 0; m < s.order; ++m) {
                int c = static_cast<int>(in.get(bits));
                if (c >= 1 << (bits - 1)) c -= 1 << bits;
                const float half = static_cast<float>(1 << (resolution - 1)) + (c >= 0 ? -0.5f : 0.5f);
                const float r = std::sin(static_cast<float>(c) * static_cast<float>(std::numbers::pi / 2) / half);
                float before[21];
                std::copy(s.predictor, s.predictor + 21, before);
                for (int i = 0; i < m; ++i) s.predictor[i] = before[i] + r * before[m - 1 - i];
                s.predictor[m] = r;
            }
        }
    }
    return true;
}

bool Channel::numbers(Bits& in, int* q)
{
    std::fill(q, q + 1024, 0);
    int base = 0;   // the group's first window
    for (int g = 0; g < layout.groups; ++g) {
        for (int band = 0; band < layout.maxBand; ++band) {
            const int book = kind[g][band];
            if (book == kZero || book > kEscape) continue;
            const Codes& codes = coreCodes(book);
            const int from = layout.bands->edge[band], to = layout.bands->edge[band + 1];
            const bool isSigned = book == 1 || book == 2 || book == 5 || book == 6;
            static constexpr int kSide[12] = {0, 3, 3, 3, 3, 9, 9, 8, 8, 13, 13, 17};
            const int side = kSide[book], n = book <= 4 ? 4 : 2, middle = isSigned ? side / 2 : 0;
            for (int w = 0; w < layout.groupLength[g]; ++w) {
                int* at = q + 128 * (base + w) + from;
                for (int k = from; k < to; k += n, at += n) {
                    int code = codes.read(in);
                    if (code == Codes::none) return false;
                    for (int i = n - 1; i >= 0; --i) {
                        at[i] = code % side - middle;
                        code /= side;
                    }
                    if (isSigned) continue;
                    bool minus[4];
                    for (int i = 0; i < n; ++i) minus[i] = at[i] && in.flag();
                    for (int i = 0; i < n; ++i) {
                        if (book == kEscape && at[i] == 16) {
                            int bits = 4;
                            while (in.flag())
                                if (++bits > 12) return false;
                            at[i] = (1 << bits) + static_cast<int>(in.get(bits));
                        }
                        if (minus[i]) at[i] = -at[i];
                    }
                }
            }
            if (in.over()) return false;
        }
        base += layout.groupLength[g];
    }
    return true;
}

bool Channel::parse(Bits& in, int rateIndex, bool common)
{
    const int global = static_cast<int>(in.get(8));
    if (!common && !layout.parse(in, rateIndex)) return false;
    if (!sections(in) || !gains(in, global)) return false;

    int pulses = 0, pulseAt[4] = {}, pulseBy[4] = {};
    if (in.flag()) {
        if (layout.sequence == kEightShort) return false;
        pulses = static_cast<int>(in.get(2)) + 1;
        const int band = static_cast<int>(in.get(6));
        if (band >= layout.bands->count) return false;
        int at = layout.bands->edge[band];
        for (int i = 0; i < pulses; ++i) {
            at += static_cast<int>(in.get(5));
            pulseAt[i] = at;
            pulseBy[i] = static_cast<int>(in.get(4));
            if (at > 1023) return false;
        }
    }
    clearShaping();
    if (in.flag() && !shapings(in)) return false;
    if (in.flag()) return false;   // gain control: the SSR profile's

    int q[1024];
    if (!numbers(in, q)) return false;
    for (int i = 0; i < pulses; ++i) q[pulseAt[i]] += q[pulseAt[i]] > 0 ? pulseBy[i] : -pulseBy[i];

    std::fill(spectrum, spectrum + 1024, 0.0f);
    int base = 0;
    for (int g = 0; g < layout.groups; ++g) {
        for (int band = 0; band < layout.maxBand; ++band) {
            if (kind[g][band] == kZero || kind[g][band] > kEscape) continue;
            const float step = gain[g][band];
            for (int w = 0; w < layout.groupLength[g]; ++w)
                for (int k = layout.bands->edge[band]; k < layout.bands->edge[band + 1]; ++k)
                    if (const int v = q[128 * (base + w) + k]) spectrum[128 * (base + w) + k] = step * power43(v);
        }
        base += layout.groupLength[g];
    }
    return true;
}

void Channel::fillNoise(uint32_t& seed)
{
    int base = 0;
    for (int g = 0; g < layout.groups; ++g) {
        for (int band = 0; band < layout.maxBand; ++band) {
            if (kind[g][band] != kNoise) continue;
            const int from = layout.bands->edge[band], n = layout.bands->edge[band + 1] - from;
            for (int w = 0; w < layout.groupLength[g]; ++w)
                noise(spectrum + 128 * (base + w) + from, n, gain[g][band], seed);
        }
        base += layout.groupLength[g];
    }
}

void Channel::shape()
{
    const int most = std::min(layout.bands->tns, layout.maxBand);
    for (int w = 0; w < layout.windows; ++w) {
        int top = layout.bands->count;
        for (int f = 0; f < shapings_[w]; ++f) {
            const Shaping& s = shaping_[w][f];
            const int bottom = std::max(0, top - s.length);
            const int from = layout.bands->edge[std::min(bottom, most)], to = layout.bands->edge[std::min(top, most)];
            top = bottom;
            if (!s.order || from >= to) continue;
            float* x = spectrum + 128 * w + (s.down ? to - 1 : from);
            const int way = s.down ? -1 : 1;
            for (int i = 0; i < to - from; ++i, x += way)
                for (int k = 1; k <= std::min(i, s.order); ++k) *x -= s.predictor[k - 1] * x[-k * way];
        }
    }
}

void part(Channel& left, Channel& right, const bool mask[8][64], bool all, uint32_t& seed)
{
    const Layout& layout = left.layout;
    int base = 0;
    for (int g = 0; g < layout.groups; ++g) {
        for (int band = 0; band < layout.maxBand; ++band) {
            const int from = layout.bands->edge[band], n = layout.bands->edge[band + 1] - from;
            const uint8_t a = left.kind[g][band], b = right.kind[g][band];
            const bool shared = all || mask[g][band];
            for (int w = 0; w < layout.groupLength[g]; ++w) {
                float *l = left.spectrum + 128 * (base + w) + from, *r = right.spectrum + 128 * (base + w) + from;
                if (b == kIntensityIn || b == kIntensityOut) {
                    // What fills the left one is not here yet if it is noise.
                    if (a == kNoise) noise(l, n, left.gain[g][band], seed);
                    float level = right.gain[g][band] * (b == kIntensityIn ? 1.0f : -1.0f);
                    if (!all && shared) level = -level;
                    for (int i = 0; i < n; ++i) r[i] = l[i] * level;
                } else if (a == kNoise && b == kNoise) {
                    noise(l, n, left.gain[g][band], seed);
                    if (shared) {   // the same noise in both
                        const float ratio = right.gain[g][band] / left.gain[g][band];
                        for (int i = 0; i < n; ++i) r[i] = l[i] * ratio;
                    } else {
                        noise(r, n, right.gain[g][band], seed);
                    }
                } else if (a == kNoise || b == kNoise) {
                    if (a == kNoise) noise(l, n, left.gain[g][band], seed);
                    else noise(r, n, right.gain[g][band], seed);
                } else if (shared) {
                    for (int i = 0; i < n; ++i) {
                        const float m = l[i], side = r[i];
                        l[i] = m + side;
                        r[i] = m - side;
                    }
                }
            }
        }
        base += layout.groupLength[g];
    }
}

} // namespace broaudio::aac
