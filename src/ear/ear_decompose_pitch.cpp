// decompose()'s pitch per frame (ear_decompose_internal.h): a harmonic sieve
// over the whitened spectrum, followed through the frames.

#include "ear_decompose_internal.h"

#include <algorithm>
#include <cmath>

namespace broaudio::ear::detail {

namespace {

constexpr double kLowHz = 50, kHighHz = 1000;
constexpr double kStep = 1.01;           // candidates 1% apart
constexpr double kSieveTopHz = 4000;     // harmonics counted up to here
constexpr double kJump = 4.0;            // path cost per octave of change between frames (in score units)
constexpr int kKeep = 8;                 // candidates kept per frame for the path

} // namespace

std::vector<double> sievePitch(const Stft& s, const std::vector<char>& voiced) {
    const int F = s.frames, K = s.bins;
    std::vector<double> cand;
    for (double hz = kLowHz; hz <= kHighHz; hz *= kStep) cand.push_back(hz);
    const int C = static_cast<int>(cand.size());
    // Per frame, the best few candidates and their scores.
    std::vector<std::vector<std::pair<int, double>>> top(F);
    std::vector<double> mag(K), env(K), w(K), sum(K + 1);
    for (int f = 0; f < F; ++f) {
        if (!voiced[f]) continue;
        const float* p = s.frame(f);
        for (int k = 0; k < K; ++k) mag[k] = std::sqrt(std::max(0.0f, p[k]));
        // Whitened: each bin over the mean magnitude within +-150 Hz (at
        // least 3 bins), so a loud formant counts no more than a quiet
        // harmonic; less 1, so a candidate landing between harmonics loses.
        sum[0] = 0;
        for (int k = 0; k < K; ++k) sum[k + 1] = sum[k] + mag[k];
        const int R = std::max(3, static_cast<int>(std::lround(150.0 / s.binHz)));
        for (int k = 0; k < K; ++k) {
            const int a = std::max(0, k - R), b = std::min(K, k + R + 1);
            env[k] = (sum[b] - sum[a]) / (b - a);
            w[k] = env[k] > 0 ? std::min(4.0, mag[k] / env[k]) - 1 : 0;
        }
        auto at = [&](double hz) {
            // The better of the two bins either side (a harmonic a little off).
            const double pos = hz / s.binHz;
            const int k = static_cast<int>(pos);
            if (k + 1 >= K) return 0.0;
            return std::max(w[k], w[k + 1]);
        };
        std::vector<std::pair<int, double>> sc;
        for (int c = 0; c < C; ++c) {
            double v = 0;
            int n = 0;
            for (int h = 1; h * cand[c] <= kSieveTopHz && h * cand[c] < 0.9 * (K - 1) * s.binHz; ++h, ++n) v += at(h * cand[c]);
            sc.push_back({c, n > 0 ? v / std::sqrt(n) : 0.0});
        }
        std::partial_sort(sc.begin(), sc.begin() + std::min(kKeep, C), sc.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
        sc.resize(std::min(kKeep, C));
        top[f] = std::move(sc);
    }
    // The path through each voiced stretch: the sum of scores less kJump per
    // octave moved between neighbouring frames.
    std::vector<double> out(F, NAN);
    const double perStep = std::log2(kStep);
    for (int f = 0; f < F;) {
        if (top[f].empty()) { ++f; continue; }
        int g = f;
        while (g < F && !top[g].empty()) ++g;
        const int L = g - f;
        std::vector<std::vector<double>> best(L);
        std::vector<std::vector<int>> from(L);
        for (int i = 0; i < L; ++i) {
            const auto& cur = top[f + i];
            best[i].assign(cur.size(), -1e300);
            from[i].assign(cur.size(), -1);
            for (size_t a = 0; a < cur.size(); ++a) {
                if (i == 0) { best[i][a] = cur[a].second; continue; }
                const auto& prev = top[f + i - 1];
                for (size_t q = 0; q < prev.size(); ++q) {
                    const double oct = std::abs(cur[a].first - prev[q].first) * perStep;
                    const double v = best[i - 1][q] + cur[a].second - kJump * oct;
                    if (v > best[i][a]) { best[i][a] = v; from[i][a] = static_cast<int>(q); }
                }
            }
        }
        int a = 0;
        for (size_t q = 1; q < best[L - 1].size(); ++q) if (best[L - 1][q] > best[L - 1][a]) a = static_cast<int>(q);
        for (int i = L - 1; i >= 0; --i) {
            out[f + i] = cand[top[f + i][a].first];
            if (i > 0) a = from[i][a];
        }
        f = g;
    }
    return out;
}

} // namespace broaudio::ear::detail
