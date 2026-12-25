#include "voice_hum.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::voice {

namespace {

constexpr int kSure = 8, kMostSure = 14;        // tenths of a second
constexpr double kWidth = 1.0 - std::numbers::pi * 3.0 / 48000.0;     // the pole of a notch of 3 Hz

} // namespace

HumRemover::HumRemover() { reset(); }

void HumRemover::reset()
{
    for (int n = 0; n < kLines; ++n) {
        const double hz = n < kOf50 ? 50.0 * (n + 1) : 60.0 * (n - kOf50 + 1);
        const double w = 2.0 * std::numbers::pi * hz / 48000.0;
        Line& l = lines_[n];
        l = {};
        l.turnRe = static_cast<float>(std::cos(w * kDecimate));
        l.turnIm = static_cast<float>(-std::sin(w * kDecimate));
        l.twoCos = 2.0 * std::cos(w);
        l.re = 1.0f;
    }
    held_ = 0.0f;
    inHeld_ = inWindow_ = hz_ = 0;
}

void HumRemover::process(float* x)
{
    for (int i = 0; i < kBlock; ++i) {
        held_ += x[i];
        if (++inHeld_ < kDecimate) continue;
        const float v = held_ / kDecimate;
        held_ = 0.0f;
        inHeld_ = 0;
        for (Line& l : lines_) {
            l.sumRe += v * l.re;
            l.sumIm += v * l.im;
            const float re = l.re * l.turnRe - l.im * l.turnIm;
            l.im = l.re * l.turnIm + l.im * l.turnRe;
            l.re = re;
        }
        if (++inWindow_ == kWindow) judge();
    }

    for (int n = 0; n < kLines; ++n) {
        Line& l = lines_[n];
        const bool wanted = l.there && hz_ == (n < kOf50 ? 50 : 60);
        if (!wanted && l.mix == 0.0f) continue;
        if (l.mix == 0.0f) l.x1 = l.x2 = l.y1 = l.y2 = 0.0;
        const float to = std::clamp(l.mix + (wanted ? 0.02f : -0.02f), 0.0f, 1.0f);
        const float step = (to - l.mix) / kBlock;
        for (int i = 0; i < kBlock; ++i) {
            const double in = x[i];
            const double y = in - l.twoCos * l.x1 + l.x2 + kWidth * l.twoCos * l.y1 - kWidth * kWidth * l.y2;
            l.x2 = l.x1;
            l.x1 = in;
            l.y2 = l.y1;
            l.y1 = y;
            l.mix += step;
            x[i] = static_cast<float>(in + l.mix * (y - in));
        }
        l.mix = to;
    }
}

void HumRemover::judge()
{
    inWindow_ = 0;
    for (int n = 0; n < kLines; ++n) {
        Line& l = lines_[n];
        const float re = l.sumRe * (2.0f / kWindow), im = l.sumIm * (2.0f / kWindow);
        // A window is whole cycles: the phase begins anew, and errors with it.
        l.sumRe = l.sumIm = l.im = 0.0f;
        l.re = 1.0f;
        l.meanRe += 0.12f * (re - l.meanRe);
        l.meanIm += 0.12f * (im - l.meanIm);
        l.power += 0.12f * (re * re + im * im - l.power);

        const float steady = l.meanRe * l.meanRe + l.meanIm * l.meanIm;
        if (steady > 1e-9f && steady > 0.6f * l.power) {
            l.level = steady;
            l.sure = std::min(l.sure + 1, kMostSure);
        } else if (!l.there || steady < 0.2f * l.level) {
            // (A voice over it makes it less plain, not less there.)
            l.sure = std::max(l.sure - 1, 0);
        }
        if (l.sure >= kSure) l.there = true;
        else if (l.sure == 0) l.there = false;
    }

    // Mains is never at 50 or 60 to the hair, so a little of each of its lines
    // is found, just as steady, at those of the other: the loudness decides.
    // 300, 600 and 900 Hz are of both and say nothing.
    float loud[2] = {}, loudest = 0.0f;
    const auto counts = [&](int n) {
        const int hz = n < kOf50 ? 50 * (n + 1) : 60 * (n - kOf50 + 1);
        return lines_[n].there && hz % 300 != 0;
    };
    for (int n = 0; n < kLines; ++n) {
        if (!counts(n)) continue;
        loud[n < kOf50 ? 0 : 1] += lines_[n].level;
        loudest = std::max(loudest, lines_[n].level);
    }
    const bool of50 = loud[0] >= loud[1];
    // One steady line can be anything: mains has more.
    int plain = 0;
    for (int n = of50 ? 0 : kOf50; n < (of50 ? kOf50 : kLines); ++n)
        if (counts(n) && lines_[n].level > 1e-3f * loudest) ++plain;
    hz_ = plain < 2 ? 0 : of50 ? 50 : 60;
}

} // namespace broaudio::voice
