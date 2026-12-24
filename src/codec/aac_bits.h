#pragma once

#include "aac_tables.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace broaudio::aac {

/// Bits of a packet, first to last. Past the end it reads zeros and is `over`.
class Bits {
public:
    Bits(const uint8_t* data, size_t size) : data_(data), end_(size * 8) {}

    uint32_t get(int n)
    {
        const uint32_t v = peek(n);
        at_ += static_cast<size_t>(n);
        return v;
    }
    bool flag() { return get(1) != 0; }

    /// Up to 24 bits.
    uint32_t peek(int n) const
    {
        if (n == 0) return 0;
        const size_t byte = at_ >> 3;
        uint32_t v = 0;
        for (size_t i = 0; i < 4; ++i) v = v << 8 | (byte + i < end_ / 8 ? data_[byte + i] : 0u);
        return v << (at_ & 7) >> (32 - n);
    }
    void skip(size_t n) { at_ += n; }
    void align() { at_ = (at_ + 7) & ~size_t{7}; }
    size_t at() const { return at_; }
    size_t left() const { return over() ? 0 : end_ - at_; }
    bool over() const { return at_ > end_; }

private:
    const uint8_t* data_;
    size_t end_, at_ = 0;
};

/// A code book to read with: the first eight bits by a table, the rest by a tree.
class Codes {
public:
    explicit Codes(const Book& book);
    explicit Codes(const Listed& book);

    /// The next symbol, with a Listed book's offset; `none` for bits that are no code.
    int read(Bits& in) const;
    static constexpr int none = -1000;

private:
    void add(uint32_t code, int length, int symbol);
    void finish();

    struct Node {
        int16_t child[2] = {0, 0};   // 0: none
        int16_t symbol = none;
    };
    struct Quick {
        int16_t node = 0;
        uint8_t length = 0;          // 0: past the table, at `node`
    };
    std::vector<Node> nodes_{Node{}};
    Quick quick_[256];
};

/// The scalefactors' book, and the spectrum's by their numbers, 1 to 11.
const Codes& coreCodes(int book);
const Codes& sbrCodes(SbrBook book);
const Codes& psCodes(PsBook book);

} // namespace broaudio::aac
