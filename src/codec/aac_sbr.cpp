// Spectral band replication, ISO/IEC 14496-3 4.6.18. The names in comments are
// the standard's.

#include "aac_sbr.h"

#include "aac_ps.h"
#include "aac_qmf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace broaudio::aac {

namespace {

constexpr int kSlots = 32;                 // of the filter bank, a frame
constexpr int kReach = 40;                 // slots at hand: 8 of the last frame's, and this one's
constexpr int kMostBands = 48;

struct Header {
    int start = 0, stop = 0, crossover = 0;
    int scale = 2, alter = 1, noiseBands = 2;
    bool operator==(const Header&) const = default;
};

/// What of the frequencies the header settles.
struct Regions {
    int master[65], masters = 0;
    int edge[2][kMostBands + 2], count[2] = {0, 0};   // the envelope's bands: [0] coarse, [1] fine
    int noise[6], noises = 0;
    int limit[kMostBands + 8], limits = 0;
    int patchFrom[6], patchSize[6], patches = 0;
    int kx = 32, m = 0;                               // the first band made, and how many

    bool make(const Header& h, int rate);
    void makeLimits(int perOctave);

private:
    bool makeMaster(const Header& h, int k0, int k2);
};

int rounded(double x) { return static_cast<int>(std::lround(x)); }

/// n widths that grow by one ratio from a to b, in rising order.
void widths(int a, int b, int n, int* to)
{
    int last = a;
    for (int i = 1; i <= n; ++i) {
        const int at = rounded(a * std::pow(static_cast<double>(b) / a, static_cast<double>(i) / n));
        to[i - 1] = at - last;
        last = at;
    }
    std::sort(to, to + n);
}

bool Regions::makeMaster(const Header& h, int k0, int k2)
{
    if (h.scale == 0) {
        const int step = h.alter ? 2 : 1;
        masters = h.alter ? 2 * ((k2 - k0 + 2) / 4) : 2 * ((k2 - k0) / 2);
        if (masters < 1 || masters > 63) return false;
        int width[64];
        std::fill(width, width + masters, step);
        int off = k2 - (k0 + masters * step);
        for (int i = off < 0 ? 0 : masters - 1; off != 0; off += off < 0 ? 1 : -1, i += off < 0 ? 1 : -1) {
            if (i < 0 || i >= masters) return false;
            width[i] += off < 0 ? -1 : 1;
        }
        master[0] = k0;
        for (int i = 0; i < masters; ++i) master[i + 1] = master[i] + width[i];
        return true;
    }
    static constexpr int kPerOctave[3] = {12, 10, 8};
    const int bands = kPerOctave[h.scale - 1];
    const bool two = static_cast<double>(k2) / k0 > 2.2449;
    const int k1 = two ? 2 * k0 : k2;
    const int n0 = 2 * rounded(bands * std::log2(static_cast<double>(k1) / k0) / 2);
    if (n0 < 1 || n0 > 63) return false;
    int width[128];
    widths(k0, k1, n0, width);
    if (width[0] <= 0) return false;
    masters = n0;
    if (two) {
        const double warp = h.alter ? 1.3 : 1.0;
        const int n1 = 2 * rounded(bands * std::log2(static_cast<double>(k2) / k1) / (2 * warp));
        if (n1 < 1 || n0 + n1 > 63) return false;
        int* upper = width + n0;
        widths(k1, k2, n1, upper);
        if (upper[0] < width[n0 - 1]) {
            const int change = std::min(width[n0 - 1] - upper[0], (upper[n1 - 1] - upper[0]) / 2);
            upper[0] += change;
            upper[n1 - 1] -= change;
            std::sort(upper, upper + n1);
        }
        if (upper[0] <= 0) return false;
        masters += n1;
    }
    master[0] = k0;
    for (int i = 0; i < masters; ++i) master[i + 1] = master[i] + width[i];
    return true;
}

bool Regions::make(const Header& h, int rate)
{
    static constexpr int8_t kStart[6][16] = {
        {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7},
        {-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13},
        {-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16},
        {-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16},
        {-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20},
        {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24},
    };
    const int row = rate <= 16000 ? 0 : rate <= 22050 ? 1 : rate <= 24000 ? 2 : rate <= 32000 ? 3 : rate <= 64000 ? 4 : 5;
    const int lowest = rate < 32000 ? 3000 : rate < 64000 ? 4000 : 5000;
    const int k0 = rounded(128.0 * lowest / rate) + kStart[row][h.start];
    int k2 = 0;
    if (h.stop < 14) {
        const int from = rounded(128.0 * 2 * lowest / rate);
        if (from < 1 || from >= 64) return false;
        int width[13];
        widths(from, 64, 13, width);
        k2 = from;
        for (int i = 0; i < h.stop; ++i) k2 += width[i];
    } else {
        k2 = (h.stop == 14 ? 2 : 3) * k0;
    }
    k2 = std::min(k2, 64);
    const int most = rate <= 32000 ? 48 : rate <= 44100 ? 35 : 32;
    if (k0 < 1 || k2 <= k0 || k2 - k0 > most) return false;
    if (!makeMaster(h, k0, k2) || h.crossover >= masters) return false;

    count[1] = masters - h.crossover;
    if (count[1] > kMostBands) return false;
    std::copy(master + h.crossover, master + masters + 1, edge[1]);
    kx = edge[1][0];
    m = edge[1][count[1]] - kx;
    if (kx > 32 || kx + m > 64) return false;
    count[0] = (count[1] + 1) / 2;
    edge[0][0] = edge[1][0];
    for (int i = 1; i <= count[0]; ++i) edge[0][i] = edge[1][2 * i - (count[1] & 1)];

    noises = std::max(1, rounded(h.noiseBands * std::log2(static_cast<double>(k2) / kx)));
    if (noises > 5) return false;
    noise[0] = edge[0][0];
    for (int i = 1, at = 0; i <= noises; ++i) {
        at += (count[0] - at) / (noises + 1 - i);
        noise[i] = edge[0][at];
    }

    // Which bands are lifted to where.
    const int goal = rounded(2.048e6 / rate);
    int k = 0, msb = k0, usb = kx, sb = 0;
    patches = 0;
    if (goal < kx + m) while (master[k] < goal) ++k;
    else k = masters;
    do {
        int odd = 0, j = k;
        for (;; --j) {
            if (j < 0) return false;
            sb = master[j];
            odd = (sb - 2 + k0) & 1;
            if (sb <= k0 - 1 + msb - odd) break;
        }
        if (patches > 5) return false;
        const int size = std::max(sb - usb, 0);
        patchSize[patches] = size;
        patchFrom[patches] = k0 - odd - size;
        if (size > 0) {
            if (patchFrom[patches] < 0) return false;
            usb = msb = sb;
            ++patches;
        } else {
            if (msb == kx) return false;   // nowhere to go
            msb = kx;
        }
        if (master[k] - sb < 3) k = masters;
    } while (sb != kx + m);
    if (patches > 1 && patchSize[patches - 1] < 3) --patches;
    return patches > 0;
}

void Regions::makeLimits(int perOctave)
{
    if (m == 0) return;
    if (perOctave == 0) {
        limit[0] = edge[0][0];
        limit[1] = edge[0][count[0]];
        limits = 1;
        return;
    }
    static constexpr double kPer[4] = {0, 1.2, 2, 3};
    int border[7], at = kx;
    for (int i = 0; i < patches; ++i) {
        border[i] = at;
        at += patchSize[i];
    }
    border[patches] = at;
    const auto isBorder = [&](int k) { return std::find(border, border + patches + 1, k) != border + patches + 1; };
    int n = count[0] + 1;
    std::copy(edge[0], edge[0] + n, limit);
    for (int i = 1; i < patches; ++i) limit[n++] = border[i];
    std::sort(limit, limit + n);
    const auto remove = [&](int i) { std::copy(limit + i + 1, limit + n--, limit + i); };
    for (int k = 1; k < n;) {
        if (limit[k] == limit[k - 1]) remove(k);
        else if (std::log2(static_cast<double>(limit[k]) / limit[k - 1]) * kPer[perOctave] >= 0.49) ++k;
        else if (!isBorder(limit[k])) remove(k);
        else if (!isBorder(limit[k - 1])) remove(k - 1);
        else ++k;
    }
    limits = n - 1;
}

/// How a frame is cut in time.
struct Grid {
    int envelopes = 0, noises = 0;
    int edge[6] = {};        // in pairs of slots
    int noiseEdge[3] = {};
    int fine[5] = {};
    int transient = -1;      // the envelope that begins with one
    bool coarse = false;     // levels in steps of 3 dB, not 1.5
};

struct Side {
    Grid grid;
    int8_t envelope[6][kMostBands] = {};   // [0]: the last of the frame before
    int8_t noise[3][5] = {};
    int fineBefore = 0;
    int invert[2][5] = {};                 // inverse filtering: now, and before
    float bandwidth[5] = {};
    bool harmonic[kMostBands] = {};
    bool toned[64] = {};                   // bands with a sine at the end of the frame before
    int before = 0;                        // where the last frame's envelopes ended, in this one's pairs of slots
    bool transientBefore = false;          // the first envelope begins with a transient
    int kxBefore = 32, mBefore = 0;
    int noiseAt = 0, sineAt = 0;
    float gains[4][kMostBands] = {}, noiseGains[4][kMostBands] = {};   // the last four slots'
    bool gainsKnown = false;
    QmfAnalysis analysis;
    Complex low[kReach][32] = {};
    Complex high[kReach][64] = {};
    Complex whole[kReach - 2][64];

    float level[5][kMostBands], noiseLevel[2][5];
};

} // namespace

struct Sbr::State {
    State(int coreRate, bool isPair, bool isHalved) : rate(2 * coreRate), pair(isPair), halved(isHalved) {}

    int rate;
    bool pair, halved;
    bool ready = false;      // there has been a header
    bool anchored = false;   // the numbers of the last payload are known, for this one's to count from
    bool fresh = false;      // this frame has data
    Header header;
    bool coarse = true;
    int perOctave = 2, limiter = 2;
    bool interpolate = true, smooth = false;
    Regions regions;
    bool coupled = false;
    Side side[2];
    QmfSynthesis synthesis[2];
    ParametricStereo stereo;

    void readHeader(Bits& in);
    bool readData(Bits& in);
    bool readGrid(Bits& in, Grid& g);
    bool readEnvelopes(Bits& in, Side& s, const bool* overTime, bool balance);
    bool readNoise(Bits& in, Side& s, const bool* overTime, bool balance);
    void levels();
    void lift(Side& s);
    void adjust(Side& s);
    void run(Side& s, const float* core);
};

void Sbr::State::readHeader(Bits& in)
{
    Header h;
    coarse = in.flag();
    h.start = static_cast<int>(in.get(4));
    h.stop = static_cast<int>(in.get(4));
    h.crossover = static_cast<int>(in.get(3));
    in.skip(2);
    const bool more = in.flag(), limits = in.flag();
    if (more) {
        h.scale = static_cast<int>(in.get(2));
        h.alter = static_cast<int>(in.get(1));
        h.noiseBands = static_cast<int>(in.get(2));
    }
    perOctave = 2;
    limiter = 2;
    interpolate = true;
    smooth = false;
    if (limits) {
        perOctave = static_cast<int>(in.get(2));
        limiter = static_cast<int>(in.get(2));
        interpolate = in.flag();
        smooth = !in.flag();
    }
    if (!ready || !(h == header)) {
        header = h;
        ready = regions.make(h, rate);
        if (!ready) {
            regions.kx = 32;
            regions.m = 0;
        }
        for (Side& s : side) {
            s.noiseAt = 0;
            s.gainsKnown = false;
        }
    }
    regions.makeLimits(perOctave);
}

bool Sbr::State::readGrid(Bits& in, Grid& g)
{
    g.coarse = coarse;
    const int kind = static_cast<int>(in.get(2));   // FIXFIX, FIXVAR, VARFIX, VARVAR
    int pointer = 0;
    if (kind == 0) {
        g.envelopes = 1 << in.get(2);
        if (g.envelopes > 4) return false;
        if (g.envelopes == 1) g.coarse = false;
        const int fine = static_cast<int>(in.get(1));
        std::fill(g.fine, g.fine + g.envelopes, fine);
        for (int i = 0; i <= g.envelopes; ++i) g.edge[i] = 16 * i / g.envelopes;
    } else {
        const int first = kind & 2 ? static_cast<int>(in.get(2)) : 0;
        const int last = 16 + (kind & 1 ? static_cast<int>(in.get(2)) : 0);
        const int leading = kind & 2 ? static_cast<int>(in.get(2)) : 0, trailing = kind & 1 ? static_cast<int>(in.get(2)) : 0;
        g.envelopes = leading + trailing + 1;
        if (g.envelopes > 5) return false;
        g.edge[0] = first;
        g.edge[g.envelopes] = last;
        for (int i = 1; i <= leading; ++i) g.edge[i] = g.edge[i - 1] + 2 * static_cast<int>(in.get(2)) + 2;
        for (int i = g.envelopes - 1; i > leading; --i) g.edge[i] = g.edge[i + 1] - 2 * static_cast<int>(in.get(2)) - 2;
        static constexpr int kBits[6] = {0, 1, 2, 2, 3, 3};
        pointer = static_cast<int>(in.get(kBits[g.envelopes]));
        if (pointer > g.envelopes + 1) return false;
        for (int i = 0; i < g.envelopes; ++i) g.fine[kind == 1 ? g.envelopes - 1 - i : i] = static_cast<int>(in.get(1));
    }
    for (int i = 0; i < g.envelopes; ++i)
        if (g.edge[i] >= g.edge[i + 1]) return false;

    int middle = 0;
    if (kind == 0) {
        g.transient = -1;
        middle = g.envelopes / 2;
    } else if (kind == 2) {
        g.transient = pointer > 1 ? pointer - 1 : -1;
        middle = pointer == 0 ? 1 : pointer == 1 ? g.envelopes - 1 : pointer - 1;
    } else {
        g.transient = pointer == 0 ? -1 : g.envelopes + 1 - pointer;
        middle = pointer > 1 ? g.envelopes + 1 - pointer : g.envelopes - 1;
    }
    g.noises = g.envelopes > 1 ? 2 : 1;
    g.noiseEdge[0] = g.edge[0];
    g.noiseEdge[g.noises] = g.edge[g.envelopes];
    if (g.noises == 2) g.noiseEdge[1] = g.edge[std::clamp(middle, 0, g.envelopes)];
    return true;
}

bool Sbr::State::readEnvelopes(Bits& in, Side& s, const bool* overTime, bool balance)
{
    const Grid& g = s.grid;
    const int each = balance ? 2 : 1;
    const Codes& freq = sbrCodes(g.coarse ? (balance ? kBalFreq30 : kEnvFreq30) : balance ? kBalFreq15 : kEnvFreq15);
    const Codes& time = sbrCodes(g.coarse ? (balance ? kBalTime30 : kEnvTime30) : balance ? kBalTime15 : kEnvTime15);
    const int first = (balance ? 5 : 6) + (g.coarse ? 0 : 1);
    for (int e = 0; e < g.envelopes; ++e) {
        if (overTime[e] && e == 0 && !anchored) return false;
        const int fine = g.fine[e], was = e ? g.fine[e - 1] : s.fineBefore;
        const int* edge = regions.edge[fine];
        const int n = regions.count[fine];
        for (int b = 0; b < n; ++b) {
            int v = 0;
            if (!overTime[e] && b == 0) {
                v = each * static_cast<int>(in.get(first));
            } else {
                const int d = (overTime[e] ? time : freq).read(in);
                if (d == Codes::none) return false;
                if (!overTime[e]) {
                    v = s.envelope[e + 1][b - 1];
                } else {
                    // The band of the envelope before that this one begins in.
                    int from = b;
                    if (was != fine) {
                        from = 0;
                        while (from + 1 < regions.count[was] && regions.edge[was][from + 1] <= edge[b]) ++from;
                    }
                    v = s.envelope[e][from];
                }
                v += each * d;
            }
            if (v < 0 || v > 127) return false;
            s.envelope[e + 1][b] = static_cast<int8_t>(v);
        }
    }
    return true;
}

bool Sbr::State::readNoise(Bits& in, Side& s, const bool* overTime, bool balance)
{
    const int each = balance ? 2 : 1;
    const Codes& freq = sbrCodes(balance ? kBalFreq30 : kEnvFreq30);
    const Codes& time = sbrCodes(balance ? kNoiseBalTime : kNoiseTime);
    if (overTime[0] && !anchored) return false;
    for (int e = 0; e < s.grid.noises; ++e)
        for (int b = 0; b < regions.noises; ++b) {
            int v = 0;
            if (!overTime[e] && b == 0) {
                v = each * static_cast<int>(in.get(5));
            } else {
                const int d = (overTime[e] ? time : freq).read(in);
                if (d == Codes::none) return false;
                v = (overTime[e] ? s.noise[e][b] : s.noise[e + 1][b - 1]) + each * d;
            }
            if (v < 0 || v > 30) return false;
            s.noise[e + 1][b] = static_cast<int8_t>(v);
        }
    return true;
}

bool Sbr::State::readData(Bits& in)
{
    const int count = pair ? 2 : 1;
    if (in.flag()) in.skip(pair ? 8 : 4);
    coupled = pair && in.flag();
    for (int c = 0; c < count; ++c) {
        Side& s = side[c];
        // The last of the frame before is what this one's first counts from.
        if (s.grid.envelopes) {
            std::memcpy(s.envelope[0], s.envelope[s.grid.envelopes], sizeof s.envelope[0]);
            std::memcpy(s.noise[0], s.noise[s.grid.noises], sizeof s.noise[0]);
            s.fineBefore = s.grid.fine[s.grid.envelopes - 1];
            s.transientBefore = s.grid.transient == s.grid.envelopes;
        }
    }
    for (int c = 0; c < count; ++c) {
        Grid g;
        if (coupled && c) g = side[0].grid;
        else if (!readGrid(in, g)) return false;
        side[c].grid = g;
    }
    bool envelopeTime[2][5] = {}, noiseTime[2][2] = {};
    for (int c = 0; c < count; ++c) {
        for (int e = 0; e < side[c].grid.envelopes; ++e) envelopeTime[c][e] = in.flag();
        for (int e = 0; e < side[c].grid.noises; ++e) noiseTime[c][e] = in.flag();
    }
    for (int c = 0; c < count; ++c) {
        std::copy(side[c].invert[0], side[c].invert[0] + 5, side[c].invert[1]);
        for (int b = 0; b < regions.noises; ++b)
            side[c].invert[0][b] = coupled && c ? side[0].invert[0][b] : static_cast<int>(in.get(2));
    }
    if (coupled) {
        for (int c = 0; c < 2; ++c)
            if (!readEnvelopes(in, side[c], envelopeTime[c], c == 1) || !readNoise(in, side[c], noiseTime[c], c == 1)) return false;
    } else {
        for (int c = 0; c < count; ++c)
            if (!readEnvelopes(in, side[c], envelopeTime[c], false)) return false;
        for (int c = 0; c < count; ++c)
            if (!readNoise(in, side[c], noiseTime[c], false)) return false;
    }
    for (int c = 0; c < count; ++c) {
        const bool some = in.flag();
        for (int b = 0; b < regions.count[1]; ++b) side[c].harmonic[b] = some && in.flag();
    }
    if (in.flag()) {
        size_t size = in.get(4);
        if (size == 15) size += in.get(8);
        const size_t end = in.at() + 8 * size;
        while (!in.over() && end >= in.at() + 8) {
            if (in.get(2) != 2 || pair) break;   // parametric stereo is the only one there is
            if (!stereo.read(in, end)) break;
        }
        if (in.at() < end) in.skip(end - in.at());
    }
    return !in.over();
}

/// The numbers read, as energies.
void Sbr::State::levels()
{
    const auto energy = [](const Side& s, int v) { return 64.0f * std::exp2(static_cast<float>(v) / (s.grid.coarse ? 1.0f : 2.0f)); };
    if (coupled) {
        Side &a = side[0], &b = side[1];
        const float steps = a.grid.coarse ? 1.0f : 2.0f, centre = a.grid.coarse ? 12.0f : 24.0f;
        for (int e = 0; e < a.grid.envelopes; ++e)
            for (int k = 0; k < regions.count[a.grid.fine[e]]; ++k) {
                const float sum = 2 * energy(a, a.envelope[e + 1][k]);
                const float lean = std::exp2((centre - static_cast<float>(b.envelope[e + 1][k])) / steps);
                a.level[e][k] = sum / (1 + lean);
                b.level[e][k] = sum * lean / (1 + lean);
            }
        for (int e = 0; e < a.grid.noises; ++e)
            for (int k = 0; k < regions.noises; ++k) {
                const float sum = std::exp2(7.0f - static_cast<float>(a.noise[e + 1][k]));
                const float lean = std::exp2(12.0f - static_cast<float>(b.noise[e + 1][k]));
                a.noiseLevel[e][k] = sum / (1 + lean);
                b.noiseLevel[e][k] = sum * lean / (1 + lean);
            }
        return;
    }
    for (int c = 0; c < (pair ? 2 : 1); ++c) {
        Side& s = side[c];
        for (int e = 0; e < s.grid.envelopes; ++e)
            for (int k = 0; k < regions.count[s.grid.fine[e]]; ++k) s.level[e][k] = energy(s, s.envelope[e + 1][k]);
        for (int e = 0; e < s.grid.noises; ++e)
            for (int k = 0; k < regions.noises; ++k) s.noiseLevel[e][k] = std::exp2(6.0f - static_cast<float>(s.noise[e + 1][k]));
    }
}

/// The bands under the crossover, whitened as told, lifted above it.
void Sbr::State::lift(Side& s)
{
    for (int b = 0; b < regions.noises; ++b) {
        const int now = s.invert[0][b], was = s.invert[1][b];
        const float to = now == 3 ? 0.98f : now == 2 ? 0.9f : now == 1 ? (was == 0 ? 0.6f : 0.75f) : was == 1 ? 0.6f : 0.0f;
        const float had = s.bandwidth[b];
        const float v = to < had ? 0.75f * to + 0.25f * had : 0.90625f * to + 0.09375f * had;
        s.bandwidth[b] = v < 0.015625f ? 0.0f : std::min(v, 0.99609375f);
    }
    const int from = 2 * s.grid.edge[0], to = 2 * s.grid.edge[s.grid.envelopes];
    int k = regions.kx, band = 0;
    for (int p = 0; p < regions.patches; ++p)
        for (int i = 0; i < regions.patchSize[p]; ++i, ++k) {
            const int source = regions.patchFrom[p] + i;
            while (band + 1 < regions.noises && k >= regions.noise[band + 1]) ++band;
            // The two-step predictor of the source band.
            const auto x = [&](int l) { return s.low[l][source]; };
            Complex r01{}, r02{}, r12{};
            float r11 = 0, r22 = 0;
            for (int n = 0; n < 38; ++n) {
                r01 += x(n + 2) * x(n + 1).conjugate();
                r02 += x(n + 2) * x(n).conjugate();
                r12 += x(n + 1) * x(n).conjugate();
                r11 += x(n + 1).power();
                r22 += x(n).power();
            }
            Complex a0{}, a1{};
            const float d = r22 * r11 - r12.power() / (1 + 1e-6f);
            if (d != 0) a1 = (r01 * r12 - r02 * r11) * (1 / d);
            if (r11 != 0) a0 = (r01 + a1 * r12.conjugate()) * (-1 / r11);
            if (a0.power() >= 16 || a1.power() >= 16) a0 = a1 = {};
            const float bw = s.bandwidth[band];
            a0 = a0 * bw;
            a1 = a1 * (bw * bw);
            for (int l = from; l < to; ++l) s.high[l][k] = x(l + 2) + a0 * x(l + 1) + a1 * x(l);
        }
    for (; k < regions.kx + regions.m; ++k)
        for (int l = from; l < to; ++l) s.high[l][k] = {};
}

/// The lifted bands given the levels they should have, with noise and sines.
void Sbr::State::adjust(Side& s)
{
    const Grid& g = s.grid;
    const int kx = regions.kx, m = regions.m;
    bool toned[64] = {};
    const int first = 2 * g.edge[0], end = 2 * g.edge[g.envelopes];
    float gains[kReach + 4][kMostBands], noises[kReach + 4][kMostBands];   // four of the frame before, then from slot `first`
    if (s.gainsKnown) {
        std::memcpy(gains, s.gains, sizeof s.gains);
        std::memcpy(noises, s.noiseGains, sizeof s.noiseGains);
    }
    for (int e = 0, q = 0; e < g.envelopes; ++e) {
        while (q + 1 < g.noises && g.edge[e] >= g.noiseEdge[q + 1]) ++q;
        const int fine = g.fine[e], from = 2 * g.edge[e], to = 2 * g.edge[e + 1];
        const bool transient = e == g.transient || (e == 0 && s.transientBefore);

        float want[kMostBands], ratio[kMostBands], have[kMostBands], gain[kMostBands], hiss[kMostBands], tone[kMostBands];
        bool toneHere[kMostBands] = {}, toneBand[kMostBands] = {};
        for (int b = 0; b < regions.count[1]; ++b) {
            const int k = (regions.edge[1][b] + regions.edge[1][b + 1]) / 2;
            toneHere[k - kx] = s.harmonic[b] && (e >= g.transient || s.toned[k]);
        }
        std::fill(toned, toned + 64, false);
        for (int i = 0; i < m; ++i) toned[kx + i] = toneHere[i];
        for (int b = 0; b < regions.count[fine]; ++b) {
            const int lo = regions.edge[fine][b] - kx, hi = regions.edge[fine][b + 1] - kx;
            const bool any = std::any_of(toneHere + lo, toneHere + hi, [](bool t) { return t; });
            std::fill(toneBand + lo, toneBand + hi, any);
            std::fill(want + lo, want + hi, s.level[e][b]);
            float sum = 0;
            for (int i = lo; i < hi; ++i) {
                float own = 0;
                for (int l = from; l < to; ++l) own += s.high[l][kx + i].power();
                sum += own;
                have[i] = own / static_cast<float>(to - from);
            }
            if (!interpolate) std::fill(have + lo, have + hi, sum / static_cast<float>((to - from) * (hi - lo)));
        }
        for (int b = 0; b < regions.noises; ++b)
            std::fill(ratio + (regions.noise[b] - kx), ratio + (regions.noise[b + 1] - kx), s.noiseLevel[q][b]);

        for (int i = 0; i < m; ++i) {
            const float part = want[i] / (1 + ratio[i]);
            hiss[i] = std::sqrt(part * ratio[i]);
            tone[i] = toneHere[i] ? std::sqrt(part) : 0;
            gain[i] = std::sqrt(toneBand[i] ? part * ratio[i] / (1 + have[i]) : (transient ? want[i] : part) / (1 + have[i]));
        }
        // No band is raised far beyond what its neighbours are.
        static constexpr float kLimit[4] = {0.70795f, 1.0f, 1.41254f, 1e10f};
        for (int b = 0; b < regions.limits; ++b) {
            const int lo = regions.limit[b] - kx, hi = regions.limit[b + 1] - kx;
            float wanted = 1e-12f, had = 1e-12f;
            for (int i = lo; i < hi; ++i) {
                wanted += want[i];
                had += have[i];
            }
            const float most = std::min(1e5f, kLimit[limiter] * std::sqrt(wanted / had));
            float made = 1e-12f;
            for (int i = lo; i < hi; ++i) {
                if (gain[i] > most) {
                    hiss[i] *= most / gain[i];
                    gain[i] = most;
                }
                made += have[i] * gain[i] * gain[i] + tone[i] * tone[i];
                if (!toneHere[i] && !transient) made += hiss[i] * hiss[i];
            }
            const float boost = std::min(1.584893192f, std::sqrt(wanted / made));
            for (int i = lo; i < hi; ++i) {
                gain[i] *= boost;
                hiss[i] *= boost;
                tone[i] *= boost;
            }
        }

        if (!s.gainsKnown) {
            for (int l = 0; l < 4; ++l) {
                std::copy(gain, gain + m, gains[l]);
                std::copy(hiss, hiss + m, noises[l]);
            }
            s.gainsKnown = true;
        }
        for (int l = from; l < to; ++l) {
            const int at = l - first + 4;
            std::copy(gain, gain + m, gains[at]);
            std::copy(hiss, hiss + m, noises[at]);
            const float turn = s.sineAt & 1 ? 0.0f : s.sineAt ? -1.0f : 1.0f;            // cos, by quarters
            const float quarter = s.sineAt & 1 ? (s.sineAt == 1 ? 1.0f : -1.0f) : 0.0f;   // sin
            for (int i = 0; i < m; ++i) {
                float by = gain[i], with = transient ? 0.0f : hiss[i];
                if (smooth && !transient) {
                    static constexpr float kWeights[5] = {0.33333333f, 0.30150283f, 0.21816950f, 0.11516383f, 0.03183050f};
                    by = with = 0;
                    for (int n = 0; n < 5; ++n) {
                        by += kWeights[n] * gains[at - n][i];
                        with += kWeights[n] * noises[at - n][i];
                    }
                }
                Complex& y = s.high[l][kx + i];
                y = y * by;
                if (tone[i] != 0) {
                    y.re += tone[i] * turn;
                    y.im += tone[i] * ((kx + i) & 1 ? -quarter : quarter);
                } else {
                    const int n = (s.noiseAt + i + 1) & 511;
                    y.re += with * kSbrNoise[2 * n];
                    y.im += with * kSbrNoise[2 * n + 1];
                }
            }
            s.noiseAt = (s.noiseAt + m) & 511;
            s.sineAt = (s.sineAt + 1) & 3;
        }
    }
    std::memcpy(s.gains, gains[end - first], sizeof s.gains);
    std::memcpy(s.noiseGains, noises[end - first], sizeof s.noiseGains);
    std::copy(toned, toned + 64, s.toned);
}

/// One channel's bands for the frame, into s.whole.
void Sbr::State::run(Side& s, const float* core)
{
    std::memcpy(s.low[0], s.low[kSlots], 8 * sizeof s.low[0]);
    for (int l = 0; l < kSlots; ++l) s.analysis.slot(core + 32 * l, s.low[l + 8]);
    // What the last frame made beyond its end.
    std::memcpy(s.high[0], s.high[kSlots], (kReach - kSlots) * sizeof s.high[0]);
    const bool making = fresh && regions.m > 0;
    const int until = 2 * s.before;
    if (making) {
        lift(s);
        adjust(s);
    }
    for (int l = 0; l < kReach - 2; ++l) {
        const bool old = l < until;
        const int kx = old ? s.kxBefore : making ? regions.kx : 32, m = old ? s.mBefore : making ? regions.m : 0;
        for (int k = 0; k < 64; ++k)
            s.whole[l][k] = k < kx ? (k < 32 ? s.low[l + 2][k] : Complex{}) : k < kx + m ? s.high[l][k] : Complex{};
    }
    s.kxBefore = making ? regions.kx : 32;
    s.mBefore = making ? regions.m : 0;
    s.before = making ? s.grid.edge[s.grid.envelopes] - 16 : 0;
}

Sbr::Sbr(int coreRate, bool pair, bool halved) : state_(std::make_unique<State>(coreRate, pair, halved)) {}
Sbr::~Sbr() = default;

void Sbr::read(Bits& in, size_t size, bool checksum)
{
    State& s = *state_;
    const size_t start = in.at();
    if (checksum) in.skip(10);
    if (in.flag()) s.readHeader(in);
    if (!s.ready) return;
    s.fresh = s.readData(in) && in.at() <= start + size;
    s.anchored = s.fresh;
    if (s.fresh) s.levels();
}

void Sbr::reset()
{
    const State& was = *state_;
    auto next = std::make_unique<State>(was.rate / 2, was.pair, was.halved);
    next->ready = was.ready;
    next->header = was.header;
    next->coarse = was.coarse;
    next->perOctave = was.perOctave;
    next->limiter = was.limiter;
    next->interpolate = was.interpolate;
    next->smooth = was.smooth;
    next->regions = was.regions;
    next->stereo.startLike(was.stereo);
    state_ = std::move(next);
}

void Sbr::apply(const float* const core[2], float* left, float* right)
{
    State& s = *state_;
    const int count = s.pair ? 2 : 1;
    for (int c = 0; c < count; ++c) s.run(s.side[c], core[c]);
    s.fresh = false;
    Complex(*a)[64] = s.side[0].whole;
    Complex(*b)[64] = s.side[1].whole;
    if (count == 1 && right) {
        const int top = s.side[0].kxBefore + s.side[0].mBefore;
        s.stereo.apply(a, b, top);
    }
    for (int c = 0; c < (right ? 2 : 1); ++c) {
        float* to = c ? right : left;
        for (int l = 0; l < kSlots; ++l) {
            float samples[64];
            s.synthesis[c].slot((c ? b : a)[l], samples);
            const int step = s.halved ? 2 : 1;   // nothing is above the lower rate's reach then
            for (int i = 0; i < 64; i += step) *to++ = samples[i];
        }
    }
}

} // namespace broaudio::aac
