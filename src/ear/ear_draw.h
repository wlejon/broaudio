#pragma once

// Drawing helpers for the ear's pictures (the cochleagram): an RGBA canvas
// with filled rectangles and the 5x7 bitmap font (ear_font.cpp), the magma
// colour map, and axis-number formatting. Internal.

#include "ear_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace broaudio::ear::draw {

struct Rgb {
    uint8_t r, g, b;
};

inline constexpr Rgb kBackground{18, 18, 22};
inline constexpr Rgb kText{224, 224, 228};
inline constexpr Rgb kTick{190, 190, 198};
inline constexpr Rgb kBorder{96, 96, 108};
inline constexpr Rgb kPastEnd{34, 34, 42};
inline constexpr Rgb kHatch{64, 64, 76};

// Magma, v in [0, 1].
inline Rgb magma(double v) {
    static constexpr Rgb stops[] = {
        {0, 0, 4},      {28, 16, 68},   {79, 18, 123},   {129, 37, 129},  {181, 54, 122},
        {229, 80, 100}, {251, 135, 97}, {254, 194, 135}, {252, 253, 191},
    };
    constexpr int n = static_cast<int>(sizeof(stops) / sizeof(stops[0]));
    v = std::clamp(std::isnan(v) ? 0.0 : v, 0.0, 1.0) * (n - 1);
    const int i = std::min(n - 2, static_cast<int>(v));
    const double f = v - i;
    auto mix = [f](uint8_t a, uint8_t b) {
        return static_cast<uint8_t>(std::lround(a + (static_cast<double>(b) - a) * f));
    };
    return {mix(stops[i].r, stops[i + 1].r), mix(stops[i].g, stops[i + 1].g), mix(stops[i].b, stops[i + 1].b)};
}

struct Canvas {
    int w = 0, h = 0;
    std::vector<uint8_t>& px;
    void set(int x, int y, Rgb c) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        uint8_t* p = px.data() + (static_cast<size_t>(y) * w + x) * 4;
        p[0] = c.r;
        p[1] = c.g;
        p[2] = c.b;
        p[3] = 255;
    }
    void fill(int x0, int y0, int x1, int y1, Rgb c) {
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) set(x, y, c);
    }
    void frame(int x, int y, int width, int height, Rgb c) {
        for (int i = x - 1; i <= x + width; ++i) {
            set(i, y - 1, c);
            set(i, y + height, c);
        }
        for (int j = y - 1; j <= y + height; ++j) {
            set(x - 1, j, c);
            set(x + width, j, c);
        }
    }
    static int textWidth(const std::string& s, int scale) {
        return s.empty() ? 0 : static_cast<int>(s.size()) * 6 * scale - scale;
    }
    void text(int x, int y, const std::string& s, int scale, Rgb c) {
        for (char ch : s) {
            const uint8_t* rows = detail::glyph5x7(ch);
            for (int r = 0; r < 7; ++r)
                for (int col = 0; col < 5; ++col)
                    if (rows[r] & (1u << (4 - col)))
                        fill(x + col * scale, y + r * scale, x + (col + 1) * scale, y + (r + 1) * scale, c);
            x += 6 * scale;
        }
    }
};

// Shortest decimal for `v` with at most `maxDecimals` places.
inline std::string formatNumber(double v, int maxDecimals) {
    char buf[64];
    for (int d = 0; d <= maxDecimals; ++d) {
        const double p = std::pow(10.0, d);
        if (std::fabs(std::round(v * p) - v * p) < 1e-6 || d == maxDecimals) {
            std::snprintf(buf, sizeof(buf), "%.*f", d, v);
            std::string s = buf;
            if (s == "-0") s = "0";
            return s;
        }
    }
    return "0";
}

inline std::string formatHz(double hz) {
    return hz >= 1000.0 ? formatNumber(hz / 1000.0, 1) + "k" : formatNumber(hz, 0);
}

// A 1-2-2.5-5 step giving at most `maxTicks` ticks over `span`.
inline double niceStep(double span, int maxTicks) {
    const double raw = span / std::max(1, maxTicks);
    if (!(raw > 0)) return 1.0;
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    for (double m : {1.0, 2.0, 2.5, 5.0, 10.0}) {
        if (m * mag >= raw - 1e-12) return m * mag;
    }
    return 10.0 * mag;
}

} // namespace broaudio::ear::draw
