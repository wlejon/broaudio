#include "aac_writer.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace broaudio::aac {

namespace {

constexpr int kSide[12] = {0, 3, 3, 3, 3, 9, 9, 8, 8, 13, 13, 17};
constexpr int kLargest[12] = {0, 1, 1, 2, 2, 4, 4, 7, 7, 12, 12, 8191};
constexpr bool hasSigns(int book) { return book == 1 || book == 2 || book == 5 || book == 6; }

int widthOf(int v)
{
    int bits = 0;
    while (v >> (bits + 1)) ++bits;
    return bits;
}

/// The code of the numbers at `q`, 4 of them or 2.
uint32_t codeOf(int book, const int* q)
{
    const int side = kSide[book], n = book <= 4 ? 4 : 2, middle = hasSigns(book) ? side / 2 : 0;
    int symbol = 0;
    for (int i = 0; i < n; ++i) symbol = symbol * side + (middle ? q[i] + middle : std::min(std::abs(q[i]), 16));
    return kBooks[book].codes[symbol];
}

/// Bits of a band's numbers in a book that has room for them.
int bitsIn(int book, const int* q, int count)
{
    int bits = 0;
    const int n = book <= 4 ? 4 : 2;
    for (int i = 0; i < count; i += n) bits += static_cast<int>(codeOf(book, q + i) & 31);
    if (!hasSigns(book))
        for (int i = 0; i < count; ++i) {
            bits += q[i] != 0;
            if (book == kEscape && std::abs(q[i]) >= 16) bits += 2 * widthOf(std::abs(q[i])) - 3;
        }
    return bits;
}

int changeBits(int change) { return static_cast<int>(kBooks[0].codes[change + 60] & 31); }

} // namespace

int Coded::choose(const Layout& layout)
{
    const int lengthBits = layout.sequence == kEightShort ? 3 : 5;
    int total = 8 + 3;   // the first step; no pulses, no shaping, no gain control
    int base = 0, before = -1;
    for (int g = 0; g < layout.groups; ++g) {
        constexpr int kNever = 1 << 28;
        int best[12], cost[64][12];
        uint8_t from[64][12];   // the book of the band before, or this one's own when it goes on
        std::fill(best, best + 12, kNever);
        int cheapest = 0, cheapestBook = -1;
        for (int band = 0; band < layout.maxBand; ++band) {
            const int at = layout.bands->edge[band], n = layout.bands->edge[band + 1] - at;
            int most = 0;
            for (int w = 0; w < layout.groupLength[g]; ++w)
                for (int k = 0; k < n; ++k) most = std::max(most, std::abs(number[128 * (base + w) + at + k]));
            for (int b = 0; b < 12; ++b) {
                int& c = cost[band][b];
                c = most > kLargest[b] || (most == 0 && b != 0) ? kNever : 0;
                if (c == 0 && b != 0)
                    for (int w = 0; w < layout.groupLength[g]; ++w) c += bitsIn(b, number + 128 * (base + w) + at, n);
            }
            // Nothing in it: it may lie in any section that is going on.
            if (most == 0)
                for (int b = 1; b < 12; ++b) {
                    int c = 0;
                    for (int w = 0; w < layout.groupLength[g]; ++w) c += bitsIn(b, number + 128 * (base + w) + at, n);
                    cost[band][b] = c + 1;   // and its step is told, by one bit
                }
            int next[12];
            for (int b = 0; b < 12; ++b) {
                const int anew = cheapest + 4 + lengthBits;
                const bool on = best[b] <= anew;
                next[b] = cost[band][b] >= kNever ? kNever : (on ? best[b] : anew) + cost[band][b];
                from[band][b] = on ? static_cast<uint8_t>(b) : static_cast<uint8_t>(cheapestBook < 0 ? 255 : cheapestBook | 64);
            }
            std::copy(next, next + 12, best);
            cheapestBook = static_cast<int>(std::min_element(best, best + 12) - best);
            cheapest = best[cheapestBook];
        }
        for (int band = layout.maxBand - 1, b = cheapestBook; band >= 0; --band) {
            book[g][band] = static_cast<uint8_t>(b);
            const uint8_t was = from[band][b];
            starts[g][band] = was & 64 || band == 0;
            b = was & 63;
        }
        // Counted as they will be written, with the lengths and the steps.
        const int more = (1 << lengthBits) - 1;
        for (int band = 0; band < layout.maxBand;) {
            int length = 1;
            while (band + length < layout.maxBand && !starts[g][band + length]) ++length;
            total += 4 + lengthBits * (length / more + 1);
            band += length;
        }
        for (int band = 0; band < layout.maxBand; ++band) {
            const int b = book[g][band], at = layout.bands->edge[band], n = layout.bands->edge[band + 1] - at;
            if (!b) continue;
            bool any = false;
            for (int w = 0; w < layout.groupLength[g]; ++w) {
                const int* q = number + 128 * (base + w) + at;
                total += bitsIn(b, q, n);
                any = any || std::any_of(q, q + n, [](int v) { return v != 0; });
            }
            if (!any && before >= 0) step[g][band] = before;
            if (before >= 0) total += changeBits(step[g][band] - before);
            else total += 1;
            before = step[g][band];
        }
        base += layout.groupLength[g];
    }
    return total;
}

void writeLayout(BitWriter& out, const Layout& layout)
{
    out.put(0, 1);
    out.put(static_cast<uint32_t>(layout.sequence), 2);
    out.put(static_cast<uint32_t>(layout.shape), 1);
    if (layout.sequence != kEightShort) {
        out.put(static_cast<uint32_t>(layout.maxBand), 6);
        out.put(0, 1);   // no prediction
        return;
    }
    out.put(static_cast<uint32_t>(layout.maxBand), 4);
    for (int g = 0; g < layout.groups; ++g)
        for (int w = 0; w < layout.groupLength[g]; ++w)
            if (g + w > 0) out.put(w > 0, 1);
}

void Coded::write(BitWriter& out, const Layout& layout, bool common) const
{
    int before = -1;
    for (int g = 0; g < layout.groups && before < 0; ++g)
        for (int band = 0; band < layout.maxBand && before < 0; ++band)
            if (book[g][band]) before = step[g][band];
    before = std::max(before, 0);
    out.put(static_cast<uint32_t>(before), 8);
    if (!common) writeLayout(out, layout);

    const int lengthBits = layout.sequence == kEightShort ? 3 : 5, more = (1 << lengthBits) - 1;
    for (int g = 0; g < layout.groups; ++g)
        for (int band = 0; band < layout.maxBand;) {
            int length = 1;
            while (band + length < layout.maxBand && !starts[g][band + length]) ++length;
            out.put(book[g][band], 4);
            band += length;
            for (; length >= more; length -= more) out.put(static_cast<uint32_t>(more), lengthBits);
            out.put(static_cast<uint32_t>(length), lengthBits);
        }
    const auto put = [&](uint32_t code) { out.put(code >> 5, static_cast<int>(code & 31)); };
    for (int g = 0; g < layout.groups; ++g)
        for (int band = 0; band < layout.maxBand; ++band) {
            if (!book[g][band]) continue;
            put(kBooks[0].codes[step[g][band] - before + 60]);
            before = step[g][band];
        }
    out.put(0, 3);   // no pulses, no shaping, no gain control

    int base = 0;
    for (int g = 0; g < layout.groups; ++g) {
        for (int band = 0; band < layout.maxBand; ++band) {
            const int b = book[g][band], at = layout.bands->edge[band], count = layout.bands->edge[band + 1] - at;
            if (!b) continue;
            const int n = b <= 4 ? 4 : 2;
            for (int w = 0; w < layout.groupLength[g]; ++w) {
                const int* q = number + 128 * (base + w) + at;
                for (int i = 0; i < count; i += n) {
                    put(codeOf(b, q + i));
                    if (hasSigns(b)) continue;
                    for (int k = i; k < i + n; ++k)
                        if (q[k]) out.put(q[k] < 0, 1);
                    if (b != kEscape) continue;
                    for (int k = i; k < i + n; ++k) {
                        const int v = std::abs(q[k]);
                        if (v < 16) continue;
                        const int bits = widthOf(v);
                        out.put((1u << (bits - 4)) - 1, bits - 4);
                        out.put(0, 1);
                        out.put(static_cast<uint32_t>(v - (1 << bits)), bits);
                    }
                }
            }
        }
        base += layout.groupLength[g];
    }
}

} // namespace broaudio::aac
