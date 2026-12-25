#include "aac_hearing.h"

#include <algorithm>
#include <cmath>

namespace broaudio::aac {

namespace {

/// Critical bands up to a frequency (Zwicker and Terhardt).
double bark(double hz)
{
    const double k = hz / 7500;
    return 13 * std::atan(0.00076 * hz) + 3.5 * std::atan(k * k);
}

/// The threshold in quiet in dB (Terhardt).
double quiet(double hz)
{
    const double k = std::max(hz, 20.0) / 1000;
    return 3.64 * std::pow(k, -0.8) - 6.5 * std::exp(-0.6 * (k - 3.3) * (k - 3.3)) + 0.001 * k * k * k * k;
}

} // namespace

Hearing::Hearing(const Bands& bands, int lines, int rate)
    : count_(bands.count), up_(static_cast<size_t>(count_)), down_(static_cast<size_t>(count_)), quiet_(static_cast<size_t>(count_))
{
    const double line = rate / 2.0 / lines;
    double before = 0;
    for (int b = 0; b < count_; ++b) {
        const auto i = static_cast<size_t>(b);
        const double middle = (bands.edge[b] + bands.edge[b + 1]) / 2.0 * line, at = bark(middle);
        // A sound hides what is above it further than what is below it.
        up_[i] = static_cast<float>(std::pow(10.0, -1.5 * (at - before)));
        down_[i] = static_cast<float>(std::pow(10.0, -3.0 * (at - before)));
        before = at;
        // A tone one step of 16 bits high is taken to be at 0 dB; its energy
        // here goes with the square of the lines.
        double least = 1e9;
        for (double f = bands.edge[b] * line; f <= bands.edge[b + 1] * line; f += line) least = std::min(least, quiet(f));
        quiet_[i] = static_cast<float>(0.1 * lines * lines * std::pow(10.0, std::min(least, 60.0) / 10));
    }
}

void Hearing::allow(const float* energy, float* noise) const
{
    constexpr float kUnder = 0.001258925f;   // 29 dB under what hides it
    for (int b = 0; b < count_; ++b) noise[b] = energy[b] * kUnder;
    for (int b = 1; b < count_; ++b) noise[b] = std::max(noise[b], noise[b - 1] * up_[static_cast<size_t>(b)]);
    for (int b = count_ - 2; b >= 0; --b) noise[b] = std::max(noise[b], noise[b + 1] * down_[static_cast<size_t>(b) + 1]);
    for (int b = 0; b < count_; ++b) noise[b] = std::max(noise[b], quiet_[static_cast<size_t>(b)]);
}

} // namespace broaudio::aac
