#include "aac_ps.h"

#include "aac_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace broaudio::aac {

namespace {

constexpr int kSlots = 32;
constexpr float kPi = static_cast<float>(std::numbers::pi);

/// The two ways the bands are cut: into 20 that have parameters, or 34.
struct Cut {
    int parameters, phases;      // bands with levels, and with phases
    int bands;                   // hybrid ones
    int split, splitInto;        // QMF bands cut finer, and into how many
    int allPass, longDelay;      // where the all-pass filters end, and the long delay
    int decay;                   // where the all-pass filters begin to fade
    const int8_t* parameter;     // which parameter band each hybrid band is in
    int conjugate[2];            // bands of negative frequency, whose phases turn the other way
};
constexpr Cut kCuts[2] = {
    {20, 11, 71, 3, 10, 30, 42, 10, kPsBand20, {0, 2}},
    {34, 17, 91, 5, 32, 50, 62, 32, kPsBand34, {9, 14}},
};

constexpr int kLinks = 3, kLinkDelay[kLinks] = {3, 4, 5};
constexpr float kLinkGain[kLinks] = {0.65143905753106f, 0.56471812200776f, 0.48954165955695f};

/// How a band's sound is shared out: left and right of the sound itself, and
/// of the sound made unlike it.
struct Mix {
    Complex left, right, leftOther, rightOther;
};

struct Tables {
    Complex twelve[12][13], eight[2][8][13], four[4][13];   // the finer filters: eight with two prototypes
    float two[13];
    Complex turn[2][50], linkTurn[2][50][kLinks];           // the all-pass filters' part of a slot's delay

    Tables()
    {
        // Prototypes to their middle; the rest mirrors it.
        static constexpr float k20[7] = {0.00746082949812f, 0.02270420949825f, 0.04546865930473f, 0.07266113929591f,
                                         0.09885108575264f, 0.11793710567217f, 0.125f};
        static constexpr float k20Two[7] = {0.0f, 0.01899487526049f, 0.0f, -0.07293139167538f, 0.0f, 0.30596630545168f, 0.5f};
        static constexpr float k34Twelve[7] = {0.04081179924692f, 0.03812810994926f, 0.05144908135699f, 0.06399831151592f,
                                               0.07428313801106f, 0.08100347892914f, 0.08333333333333f};
        static constexpr float k34Eight[7] = {0.01565675600122f, 0.03752716391991f, 0.05417891378782f, 0.08417044116767f,
                                              0.10307344158036f, 0.12222452249753f, 0.125f};
        static constexpr float k34Four[7] = {-0.05908211155639f, -0.04871498374946f, 0.0f, 0.07778723915851f,
                                             0.16486303567403f, 0.23279856662996f, 0.25f};
        const auto make = [](Complex (*to)[13], const float* half, int n) {
            for (int q = 0; q < n; ++q)
                for (int i = 0; i < 13; ++i) {
                    const double a = 2 * std::numbers::pi / n * (q + 0.5) * (i - 6);
                    const float g = half[i <= 6 ? i : 12 - i];
                    to[q][i] = {g * static_cast<float>(std::cos(a)), g * static_cast<float>(std::sin(a))};
                }
        };
        make(eight[0], k20, 8);
        make(twelve, k34Twelve, 12);
        make(eight[1], k34Eight, 8);
        make(four, k34Four, 4);
        for (int i = 0; i < 13; ++i) two[i] = k20Two[i <= 6 ? i : 12 - i];

        static constexpr float kCentre20[10] = {-3, -1, 1, 3, 5, 7, 10, 14, 18, 22};   // in eighths of a band
        static constexpr float kCentre34[32] = {2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21,
                                                27, 33, 39, 45, 54, 66, 78, 42, 102, 66, 78, 90, 102, 114, 126, 90};   // in 24ths
        static constexpr float kPart[kLinks] = {0.43f, 0.75f, 0.347f};
        const auto turned = [](float by) { return Complex{std::cos(-kPi * by), std::sin(-kPi * by)}; };
        for (int cut = 0; cut < 2; ++cut)
            for (int k = 0; k < kCuts[cut].allPass; ++k) {
                const float centre = cut ? (k < 32 ? kCentre34[k] / 24 : static_cast<float>(k) - 26.5f)
                                         : (k < 10 ? kCentre20[k] / 8 : static_cast<float>(k) - 6.5f);
                turn[cut][k] = turned(0.39f * centre);
                for (int link = 0; link < kLinks; ++link) linkTurn[cut][k][link] = turned(kPart[link] * centre);
            }
    }
};

const Tables& tables()
{
    static const Tables t;
    return t;
}

/// Values of 10 or 20 bands spread over 20 or 34, and 34 gathered into 20.
template <class T>
void spread10(const T* from, T* to)
{
    for (int b = 0; b < 20; ++b) to[b] = from[b / 2];
}
constexpr int8_t kFrom20[34] = {0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 18, 18, 19, 19};

Mix between(const Mix& a, const Mix& b)
{
    return {(a.left + b.left) * 0.5f, (a.right + b.right) * 0.5f, (a.leftOther + b.leftOther) * 0.5f, (a.rightOther + b.rightOther) * 0.5f};
}
void spread20(const int* from, int* to)
{
    for (int b = 0; b < 34; ++b) to[b] = from[kFrom20[b]];
    to[1] = (from[0] + from[1]) / 2;
    to[4] = (from[2] + from[3]) / 2;
}

} // namespace

struct ParametricStereo::State {
    // What was read, as numbers of steps. [0] is the last of the frame before.
    bool headed = false;   // there has been a header
    bool known = false;    // the last frame's are known
    bool levels = false, likeness = false, more = false, phases = false;
    int levelMode = 0, likenessMode = 0;
    bool counts = false;   // the last frame's may be counted from
    int envelopes = 0, end[6] = {};
    int level[6][34] = {}, alike[6][34] = {}, inner[6][17] = {}, outer[6][17] = {};

    int cut = 0;
    Mix mix[34];                                  // at the end of the frame before
    int innerWas[2][17] = {}, outerWas[2][17] = {};   // phases, one and two envelopes ago
    Complex past[5][6];                           // of the QMF bands cut finer
    Complex delay[91][14 + kSlots];
    Complex linkPast[50][kLinks][5 + kSlots];
    float peak[34] = {}, smooth[34] = {}, smoothFall[34] = {};
    Complex sound[91][kSlots], other[91][kSlots];

    template <size_t N>
    bool numbers(Bits& in, int (*to)[N], int e, int count, PsBook freq, PsBook time, int low, int high, bool wraps);
    void split(Complex (*slots)[64]);
    void unlike();
    void share(Complex (*left)[64], Complex (*right)[64]);
    Mix mixOf(int level, int alike) const;
};

template <size_t N>
bool ParametricStereo::State::numbers(Bits& in, int (*to)[N], int e, int count, PsBook freq, PsBook time, int low, int high, bool wraps)
{
    const bool overTime = in.flag();
    if (overTime && e == 0 && !counts) return false;
    const Codes& codes = psCodes(overTime ? time : freq);
    for (int b = 0; b < count; ++b) {
        const int d = codes.read(in);
        if (d == Codes::none) return false;
        int v = d + (overTime ? to[e][b] : b ? to[e + 1][b - 1] : 0);
        if (wraps) v &= 7;
        if (v < low || v > high) return false;
        to[e + 1][b] = v;
    }
    return true;
}

ParametricStereo::ParametricStereo() : state_(std::make_unique<State>()) {}
ParametricStereo::~ParametricStereo() = default;
ParametricStereo& ParametricStereo::operator=(ParametricStereo&&) noexcept = default;

void ParametricStereo::startLike(const ParametricStereo& other)
{
    const State& from = *other.state_;
    state_->headed = from.headed;
    state_->levels = from.levels;
    state_->likeness = from.likeness;
    state_->more = from.more;
    state_->levelMode = from.levelMode;
    state_->likenessMode = from.likenessMode;
}

bool ParametricStereo::read(Bits& in, size_t end)
{
    State& s = *state_;
    static constexpr int kBands[3] = {10, 20, 34}, kPhases[3] = {5, 11, 17};
    s.counts = s.known;
    s.known = false;   // until this is read whole
    if (in.flag()) {
        s.levels = in.flag();
        if (s.levels) s.levelMode = static_cast<int>(in.get(3));
        s.likeness = in.flag();
        if (s.likeness) s.likenessMode = static_cast<int>(in.get(3));
        s.more = in.flag();
        s.headed = s.levelMode <= 5 && s.likenessMode <= 5;
    }
    if (!s.headed) return false;
    // The last there was is what this frame's first counts from.
    if (s.envelopes) {
        std::memcpy(s.level[0], s.level[s.envelopes], sizeof s.level[0]);
        std::memcpy(s.alike[0], s.alike[s.envelopes], sizeof s.alike[0]);
        std::memcpy(s.inner[0], s.inner[s.envelopes], sizeof s.inner[0]);
        std::memcpy(s.outer[0], s.outer[s.envelopes], sizeof s.outer[0]);
    }
    const bool uneven = in.flag();
    static constexpr int kCounts[2][4] = {{0, 1, 2, 4}, {1, 2, 3, 4}};
    int count = kCounts[uneven][in.get(2)];
    for (int e = 1; e <= count; ++e) s.end[e] = uneven ? static_cast<int>(in.get(5)) : 32 * e / count - 1;
    s.end[0] = -1;
    for (int e = 1; e <= count; ++e)
        if (s.end[e] <= s.end[e - 1]) return false;

    const bool fine = s.levelMode > 2;
    const int most = fine ? 15 : 7;
    if (!s.levels) std::fill(s.level[0], s.level[0] + 34, 0);
    else for (int b = 0; b < 34; ++b) s.level[0][b] = std::clamp(s.level[0][b], -most, most);
    for (int e = 0; e < count; ++e) {
        if (!s.levels) std::fill(s.level[e + 1], s.level[e + 1] + 34, 0);
        else if (!s.numbers(in, s.level, e, kBands[s.levelMode % 3], fine ? kIidFreqFine : kIidFreq, fine ? kIidTimeFine : kIidTime, -most, most, false))
            return false;
    }
    for (int e = 0; e < count; ++e) {
        if (!s.likeness) std::fill(s.alike[e + 1], s.alike[e + 1] + 34, 0);
        else if (!s.numbers(in, s.alike, e, kBands[s.likenessMode % 3], kIccFreq, kIccTime, 0, 7, false)) return false;
    }
    s.phases = false;
    for (int e = 0; e < count; ++e) {
        std::fill(s.inner[e + 1], s.inner[e + 1] + 17, 0);
        std::fill(s.outer[e + 1], s.outer[e + 1] + 17, 0);
    }
    if (s.more) {
        size_t size = in.get(4);
        if (size == 15) size += in.get(8);
        const size_t stop = in.at() + 8 * size;
        if (stop > end) return false;
        if (size && in.get(2) == 0) {
            s.phases = in.flag();
            for (int e = 0; s.phases && e < count; ++e) {
                const int n = kPhases[s.levelMode % 3];
                if (!s.numbers(in, s.inner, e, n, kIpdFreq, kIpdTime, 0, 7, true) || !s.numbers(in, s.outer, e, n, kOpdFreq, kOpdTime, 0, 7, true))
                    return false;
            }
        }
        if (in.at() > stop) return false;
        in.skip(stop - in.at());
    }
    // What was last said holds to the end of the frame.
    if (count == 0 || s.end[count] < kSlots - 1) {
        std::memcpy(s.level[count + 1], s.level[count], sizeof s.level[0]);
        std::memcpy(s.alike[count + 1], s.alike[count], sizeof s.alike[0]);
        std::memcpy(s.inner[count + 1], s.inner[count], sizeof s.inner[0]);
        std::memcpy(s.outer[count + 1], s.outer[count], sizeof s.outer[0]);
        s.end[++count] = kSlots - 1;
    }
    s.envelopes = count;
    s.known = !in.over() && in.at() <= end;
    return s.known;
}

/// The lowest QMF bands cut finer; the rest as they are, six slots of which
/// are to come yet for the filters to be in time with them.
void ParametricStereo::State::split(Complex (*slots)[64])
{
    const Tables& t = tables();
    const Cut& c = kCuts[cut];
    Complex line[5][6 + kSlots + 6];
    for (int q = 0; q < 5; ++q) {
        std::copy(past[q], past[q] + 6, line[q]);
        for (int n = 0; n < kSlots + 6; ++n) line[q][6 + n] = slots[n][q];
        std::copy(line[q] + kSlots, line[q] + kSlots + 6, past[q]);
    }
    const auto filter = [](const Complex* h, const Complex* x) {
        Complex sum;
        for (int i = 0; i < 13; ++i) sum += h[i] * x[12 - i];
        return sum;
    };
    for (int n = 0; n < kSlots; ++n) {
        if (cut) {
            for (int q = 0; q < 12; ++q) sound[q][n] = filter(t.twelve[q], line[0] + n);
            for (int q = 0; q < 8; ++q) sound[12 + q][n] = filter(t.eight[1][q], line[1] + n);
            for (int b = 0; b < 3; ++b)
                for (int q = 0; q < 4; ++q) sound[20 + 4 * b + q][n] = filter(t.four[q], line[2 + b] + n);
        } else {
            Complex eight[8];
            for (int q = 0; q < 8; ++q) eight[q] = filter(t.eight[0][q], line[0] + n);
            sound[0][n] = eight[6];
            sound[1][n] = eight[7];
            sound[2][n] = eight[0];
            sound[3][n] = eight[1];
            sound[4][n] = eight[2] + eight[5];
            sound[5][n] = eight[3] + eight[4];
            for (int b = 0; b < 2; ++b) {
                const Complex* x = line[1 + b] + n;
                const Complex middle = x[6] * t.two[6];
                Complex sides;
                for (int i = 1; i < 12; i += 2) sides += x[12 - i] * t.two[i];
                const Complex low = middle + sides, high = middle - sides;
                sound[6 + 2 * b][n] = b ? low : high;   // the odd band lies the other way up
                sound[7 + 2 * b][n] = b ? high : low;
            }
        }
        for (int q = c.split; q < 64; ++q) sound[c.splitInto + q - c.split][n] = slots[n][q];
    }
}

/// The same sound made unlike itself, by delays and all-pass filters, and
/// held down where it starts suddenly.
void ParametricStereo::State::unlike()
{
    const Tables& t = tables();
    const Cut& c = kCuts[cut];
    float power[34][kSlots] = {}, hold[34][kSlots];
    for (int k = 0; k < c.bands; ++k)
        for (int n = 0; n < kSlots; ++n) power[c.parameter[k]][n] += sound[k][n].power();
    for (int b = 0; b < c.parameters; ++b)
        for (int n = 0; n < kSlots; ++n) {
            peak[b] = std::max(0.76592833836465f * peak[b], power[b][n]);
            smooth[b] += 0.25f * (power[b][n] - smooth[b]);
            smoothFall[b] += 0.25f * (peak[b] - power[b][n] - smoothFall[b]);
            const float fall = 1.5f * smoothFall[b];
            hold[b][n] = fall > smooth[b] ? smooth[b] / fall : 1.0f;
        }
    for (int k = 0; k < c.bands; ++k) {
        Complex* line = delay[k];
        std::copy(line + kSlots, line + kSlots + 14, line);
        std::copy(sound[k], sound[k] + kSlots, line + 14);
        const float* g = hold[c.parameter[k]];
        if (k >= c.allPass) {
            const int late = k < c.longDelay ? 14 : 1;
            for (int n = 0; n < kSlots; ++n) other[k][n] = line[14 + n - late] * g[n];
            continue;
        }
        const float slope = std::clamp(1 - 0.05f * static_cast<float>(k - c.decay), 0.0f, 1.0f);
        for (Complex(&link)[5 + kSlots] : linkPast[k]) std::copy(link + kSlots, link + kSlots + 5, link);
        for (int n = 0; n < kSlots; ++n) {
            Complex x = line[14 + n - 2] * t.turn[cut][k];
            for (int m = 0; m < kLinks; ++m) {
                const float a = kLinkGain[m] * slope;
                const Complex was = linkPast[k][m][5 + n - kLinkDelay[m]] * t.linkTurn[cut][k][m];
                const Complex y = was - x * a;
                linkPast[k][m][5 + n] = x + y * a;
                x = y;
            }
            other[k][n] = x * g[n];
        }
    }
}

Mix ParametricStereo::State::mixOf(int levelStep, int alikeStep) const
{
    static constexpr float kSteps[8] = {0, 2, 4, 7, 10, 14, 18, 25};
    static constexpr float kFine[16] = {0, 2, 4, 6, 8, 10, 13, 16, 19, 22, 25, 30, 35, 40, 45, 50};
    static constexpr float kAlike[8] = {1, 0.937f, 0.84118f, 0.60092f, 0.36764f, 0, -0.589f, -1};
    const int a = std::abs(levelStep);
    const int al = std::clamp(alikeStep, 0, 7);
    const float db = levelMode > 2 ? kFine[std::min(a, 15)] : kSteps[std::min(a, 7)], root2 = std::numbers::sqrt2_v<float>;
    const float c = std::pow(10.0f, (levelStep < 0 ? -db : db) / 20);   // the left over the right
    const float right = root2 / std::sqrt(1 + c * c), left = c * right;
    if (likenessMode < 3) {
        const float alpha = 0.5f * std::acos(kAlike[al]), beta = alpha * (right - left) / root2;
        return {{left * std::cos(beta + alpha), 0}, {right * std::cos(beta - alpha), 0},
                {left * std::sin(beta + alpha), 0}, {right * std::sin(beta - alpha), 0}};
    }
    const float rho = std::max(kAlike[al], 0.05f);
    const float alpha = 0.5f * std::atan2(2 * c * rho, c * c - 1), sum = c + 1 / c;
    const float mu = std::sqrt(1 + (4 * rho * rho - 4) / (sum * sum));
    const float gamma = std::atan(std::sqrt((1 - mu) / (1 + mu)));
    return {{root2 * std::cos(alpha) * std::cos(gamma), 0}, {root2 * std::sin(alpha) * std::cos(gamma), 0},
            {-root2 * std::sin(alpha) * std::sin(gamma), 0}, {root2 * std::cos(alpha) * std::sin(gamma), 0}};
}

void ParametricStereo::State::share(Complex (*left)[64], Complex (*right)[64])
{
    const Cut& c = kCuts[cut];
    const auto spread = [&](const int* from, int mode, int* to) {
        const int size = mode % 3;
        int twenty[34];
        if (size == 2) {
            std::copy(from, from + 34, to);
            return;
        }
        if (size == 0) spread10(from, twenty);
        else std::copy(from, from + 20, twenty);
        if (cut) spread20(twenty, to);
        else std::copy(twenty, twenty + 20, to);
    };
    for (int e = 0; e < envelopes; ++e) {
        int levelOf[34], alikeOf[34], innerOf[34] = {}, outerOf[34] = {};
        spread(level[e + 1], levelMode, levelOf);
        spread(alike[e + 1], likenessMode, alikeOf);
        // Phases reach only so far up; what is past them stays at none.
        int wide[34] = {};
        const int reach = levelMode % 3 == 0 ? 5 : levelMode % 3 == 1 ? 11 : 17;
        std::copy(inner[e + 1], inner[e + 1] + reach, wide);
        spread(wide, levelMode, innerOf);
        std::copy(outer[e + 1], outer[e + 1] + reach, wide);
        spread(wide, levelMode, outerOf);

        Mix next[34];
        for (int b = 0; b < c.parameters; ++b) {
            Mix& x = next[b];
            x = mixOf(levelOf[b], alikeOf[b]);
            if (b >= c.phases) continue;
            if (phases) {
                const auto phase = [](int now, const int* one, const int* two, int band) {
                    const auto at = [](int step) { return Complex{std::cos(kPi / 4 * static_cast<float>(step)), std::sin(kPi / 4 * static_cast<float>(step))}; };
                    const Complex sum = at(now) + at(one[band]) * 0.5f + at(two[band]) * 0.25f;
                    return sum * (1 / std::sqrt(sum.power()));
                };
                const Complex whole = phase(outerOf[b], outerWas[0], outerWas[1], b);
                const Complex apart = whole * phase(innerOf[b], innerWas[0], innerWas[1], b).conjugate();
                x.left = whole * x.left.re;
                x.right = apart * x.right.re;
                x.leftOther = whole * x.leftOther.re;
                x.rightOther = apart * x.rightOther.re;
                innerWas[1][b] = innerWas[0][b];
                innerWas[0][b] = innerOf[b];
                outerWas[1][b] = outerWas[0][b];
                outerWas[0][b] = outerOf[b];
            } else {
                innerWas[0][b] = innerWas[1][b] = outerWas[0][b] = outerWas[1][b] = 0;
            }
        }
        const int from = end[e] + 1, to = end[e + 1];
        const float each = 1.0f / static_cast<float>(to - end[e]);
        for (int k = 0; k < c.bands; ++k) {
            const int b = c.parameter[k];
            Mix a = mix[b], z = next[b];
            if (k >= c.conjugate[0] && k < c.conjugate[1])
                for (Mix* m : {&a, &z}) *m = {m->left.conjugate(), m->right.conjugate(), m->leftOther.conjugate(), m->rightOther.conjugate()};
            for (int n = from; n <= to; ++n) {
                const float t = static_cast<float>(n - end[e]) * each;
                const auto at = [&](Complex p, Complex q) { return p + (q - p) * t; };
                const Complex x = sound[k][n], y = other[k][n];
                sound[k][n] = x * at(a.left, z.left) + y * at(a.leftOther, z.leftOther);
                other[k][n] = x * at(a.right, z.right) + y * at(a.rightOther, z.rightOther);
            }
        }
        std::copy(next, next + c.parameters, mix);
    }
    // The fine bands back into the QMF's.
    static constexpr int kInto[2][6] = {{0, 6, 8, 10, 10, 10}, {0, 12, 20, 24, 28, 32}};
    for (int n = 0; n < kSlots; ++n) {
        for (int q = 0; q < c.split; ++q) {
            Complex l, r;
            for (int k = kInto[cut][q]; k < kInto[cut][q + 1]; ++k) {
                l += sound[k][n];
                r += other[k][n];
            }
            left[n][q] = l;
            right[n][q] = r;
        }
        for (int q = c.split; q < 64; ++q) {
            left[n][q] = sound[c.splitInto + q - c.split][n];
            right[n][q] = other[c.splitInto + q - c.split][n];
        }
    }
}

void ParametricStereo::apply(Complex (*left)[64], Complex (*right)[64], int top)
{
    State& s = *state_;
    if (!s.known) {
        std::memcpy(right, left, kSlots * sizeof left[0]);
        return;
    }
    const int cut = (s.levels && s.levelMode % 3 == 2) || (s.likeness && s.likenessMode % 3 == 2) ? 1 : 0;
    if (cut != s.cut) {
        // The bands are others now: what was in the filters is of no use, but the mix is.
        Mix was[34];
        std::copy(s.mix, s.mix + 34, was);
        if (cut) {
            for (int b = 0; b < 34; ++b) s.mix[b] = was[kFrom20[b]];
            s.mix[1] = between(was[0], was[1]);
            s.mix[4] = between(was[2], was[3]);
        } else {
            for (int b = 33; b >= 0; --b) s.mix[kFrom20[b]] = was[b];
        }
        for (auto& line : s.delay) std::fill(std::begin(line), std::end(line), Complex{});
        for (auto& band : s.linkPast)
            for (auto& line : band) std::fill(std::begin(line), std::end(line), Complex{});
        std::fill(s.peak, s.peak + 34, 0.0f);
        std::fill(s.smooth, s.smooth + 34, 0.0f);
        std::fill(s.smoothFall, s.smoothFall + 34, 0.0f);
        s.cut = cut;
    }
    s.split(left);
    // Bands that have gone quiet leave nothing in the delays to come back later.
    const Cut& c = kCuts[cut];
    for (int k = std::max(0, c.splitInto + top - c.split); k < c.bands; ++k) {
        std::fill(std::begin(s.delay[k]), std::end(s.delay[k]), Complex{});
        if (k < c.allPass)
            for (auto& line : s.linkPast[k]) std::fill(std::begin(line), std::end(line), Complex{});
    }
    s.unlike();
    s.share(left, right);
}

} // namespace broaudio::aac
