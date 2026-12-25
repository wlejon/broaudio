#pragma once

#include "aac_channel.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace broaudio::aac {

/// Bits into bytes, first to last.
class BitWriter {
public:
    void put(uint32_t value, int n)
    {
        for (int i = n - 1; i >= 0; --i) {
            if (at_ == 0) bytes_.push_back(0);
            bytes_.back() = static_cast<uint8_t>(bytes_.back() | ((value >> i & 1) << (7 - at_)));
            at_ = (at_ + 1) & 7;
        }
    }
    void align() { at_ = 0; }
    std::vector<uint8_t> take()
    {
        at_ = 0;
        return std::move(bytes_);
    }

private:
    std::vector<uint8_t> bytes_;
    int at_ = 0;
};

/// A channel's frame as it is to be written: its numbers, and by group and band
/// the step they are multiples of and the code book they are in.
struct Coded {
    int number[1024];
    int step[8][64];
    uint8_t book[8][64];
    bool starts[8][64];   // a new section

    /// Choose the books and sections that take the fewest bits. Returns the
    /// bits of the whole channel, the layout's not among them.
    int choose(const Layout& layout);
    void write(BitWriter& out, const Layout& layout, bool common) const;
};

/// ics_info.
void writeLayout(BitWriter& out, const Layout& layout);

} // namespace broaudio::aac
