#include "aac_bits.h"

#include <array>
#include <memory>

namespace broaudio::aac {

Codes::Codes(const Book& book)
{
    for (int i = 0; i < book.count; ++i) add(book.codes[i] >> 5, static_cast<int>(book.codes[i] & 31), i);
    finish();
}

Codes::Codes(const Listed& book)
{
    uint32_t next = 0;   // the code, from the top of its 32 bits
    for (int i = 0; i < book.count; ++i) {
        const int length = book.pairs[2 * i + 1];
        add(next >> (32 - length), length, book.pairs[2 * i] + book.offset);
        next += 1u << (32 - length);
    }
    finish();
}

void Codes::add(uint32_t code, int length, int symbol)
{
    size_t at = 0;
    for (int bit = length - 1; bit >= 0; --bit) {
        const int side = code >> bit & 1;
        if (!nodes_[at].child[side]) {
            nodes_[at].child[side] = static_cast<int16_t>(nodes_.size());
            nodes_.push_back({});
        }
        at = static_cast<size_t>(nodes_[at].child[side]);
    }
    nodes_[at].symbol = static_cast<int16_t>(symbol);
}

void Codes::finish()
{
    for (int bits = 0; bits < 256; ++bits) {
        int16_t at = 0;
        uint8_t used = 0;
        while (used < 8) {
            at = nodes_[static_cast<size_t>(at)].child[bits >> (7 - used) & 1];
            ++used;
            if (!at || nodes_[static_cast<size_t>(at)].symbol != none) break;
        }
        const bool whole = !at || nodes_[static_cast<size_t>(at)].symbol != none;
        quick_[bits] = {at, whole ? used : uint8_t{0}};
    }
}

int Codes::read(Bits& in) const
{
    const Quick q = quick_[in.peek(8)];
    if (q.length) {
        in.skip(q.length);
        return q.node ? nodes_[static_cast<size_t>(q.node)].symbol : none;
    }
    in.skip(8);
    for (int16_t at = q.node;;) {
        at = nodes_[static_cast<size_t>(at)].child[in.get(1)];
        if (!at) return none;
        if (nodes_[static_cast<size_t>(at)].symbol != none) return nodes_[static_cast<size_t>(at)].symbol;
    }
}

namespace {

template <size_t N, class B>
std::array<std::unique_ptr<const Codes>, N> all(const B (&books)[N])
{
    std::array<std::unique_ptr<const Codes>, N> made;
    for (size_t i = 0; i < N; ++i) made[i] = std::make_unique<const Codes>(books[i]);
    return made;
}

} // namespace

const Codes& coreCodes(int book)
{
    static const auto codes = all(kBooks);
    return *codes[static_cast<size_t>(book)];
}
const Codes& sbrCodes(SbrBook book)
{
    static const auto codes = all(kSbrBooks);
    return *codes[book];
}
const Codes& psCodes(PsBook book)
{
    static const auto codes = all(kPsBooks);
    return *codes[book];
}

} // namespace broaudio::aac
