// The table-driven nodes' glue (partials, bank, track): their runs set up per voice,
// a bank's band coefficients, and the levels and slopes written at every
// sub-block (synth_plan.h's TableDef, synth_dsp_table.h).

#include "synth_voice_data.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace broaudio {

void computeTableConstants(const LayerData& L, double fs, std::vector<float>& outK)
{
    const LayerPlan& plan = L.shape->plan;
    for (const TableDef& t : L.tables) {
        // A bank's bands: the filter node's state-variable coefficients, for
        // each of a band's three bandpasses in cascade. Each has Q *
        // sqrt(cbrt 2 - 1), so the three's -3 dB width is the band's q's.
        const NodePlan& nd = plan.nodes[t.node];
        if (nd.kind != SynthKind::Bank) continue;
        for (size_t b = 0; b < t.bandHz.size(); ++b) {
            const double stageQ = t.q[b] * 0.50982551714380052;
            const double w = std::clamp(t.bandHz[b] / fs, 1e-5, 0.49);
            const double g = std::tan(3.14159265358979323846 * w);
            const double kk = 1.0 / stageQ;
            const double a1 = 1.0 / (1.0 + g * (g + kk));
            const int c = nd.kBase + 4 * static_cast<int>(b);
            outK[c] = static_cast<float>(kk);
            outK[c + 1] = static_cast<float>(a1);
            outK[c + 2] = static_cast<float>(g * a1);
            outK[c + 3] = static_cast<float>(g * g * a1);
            // Flat: the band's level follower, a one-pole at the band's width.
            if (nd.variant == 1) {
                const double width = std::max(t.bandHz[b] / t.q[b], 1.0);
                outK[nd.kBase + 5 * t.bandHz.size() + b] = static_cast<float>(1 - std::exp(-2 * 3.14159265358979323846 * width / fs));
            }
        }
    }
}

void initTableRuns(SynthLayerRun& lr)
{
    const LayerData& L = *lr.L;
    const LayerPlan& plan = lr.shape->plan;
    lr.tables.resize(L.tables.size());
    for (size_t q = 0; q < L.tables.size(); ++q) {
        const TableDef& d = L.tables[q];
        const NodePlan& nd = plan.nodes[d.node];
        SynthTableRun& t = lr.tables[q];
        t.def = &d;
        t.levelWord = nd.sBase + (nd.kind == SynthKind::Bank ? 6 * nd.count : nd.kind == SynthKind::Partials ? 1 : 0);
        t.slopeK = nd.kBase + (nd.kind == SynthKind::Bank ? 4 * nd.count : 0);
        t.next = 0;
        t.written = SIZE_MAX;
    }
}

int64_t SynthVoiceData::playTable(SynthLayerRun& lr, SynthTableRun& t, int64_t lt)
{
    constexpr int64_t kInf = INT64_MAX / 4;
    const TableDef& d = *t.def;
    const size_t F = d.times.size();
    const int C = d.columns;
    auto at = [&](size_t i) { return static_cast<int64_t>(std::llround(d.times[i] * fs)); };
    auto set = [&](int c, float v) { std::memcpy(&lr.words[t.levelWord + c], &v, sizeof v); };
    while (t.next < F && at(t.next) <= lt) ++t.next;
    const int64_t until = t.next == F ? kInf : at(t.next) - lt;
    // Levels are written once per segment, at its first sub-block; after
    // that the kernel's slope carries them, in memory across sub-blocks, so
    // the samples do not depend on how renders are sized.
    if (t.written == t.next) return until;
    t.written = t.next;
    if (t.next == 0 || t.next == F) {
        // Before the first frame or past the last: held.
        const size_t i = t.next == 0 ? 0 : F - 1;
        for (int c = 0; c < C; ++c) {
            set(c, d.amps[i * C + c]);
            lr.k[t.slopeK + c] = 0.0f;
        }
        return until;
    }
    const size_t i0 = t.next - 1, i1 = t.next;
    const int64_t p0 = at(i0), p1 = at(i1);
    const double span = static_cast<double>(std::max<int64_t>(1, p1 - p0));
    const double u = static_cast<double>(lt - p0) / span;
    for (int c = 0; c < C; ++c) {
        const double a0 = d.amps[i0 * C + c], a1 = d.amps[i1 * C + c];
        set(c, static_cast<float>(a0 + (a1 - a0) * u));
        lr.k[t.slopeK + c] = static_cast<float>((a1 - a0) / span);
    }
    return until;
}

} // namespace broaudio
