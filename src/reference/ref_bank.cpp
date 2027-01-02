// The reference bank of include/broaudio/reference/bank.h.

#include "broaudio/reference/bank.h"

#include "ref_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace broaudio::reference {

namespace {

using detail::cplx;
using detail::kPi;

constexpr double kBarkEdgesHz[kFeatureBands + 1] = {0,    100,  200,  300,  400,  510,  630,  770,  920,
                                                    1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700,
                                                    4400, 5300, 6400, 7700, 9500, 12000, 15500};
constexpr double kFrameEdgesMs[kFeatureFrames + 1] = {0,  0.5, 1,  2,  3,   5,   8,   12, 18,
                                                     27, 40,  60, 90, 135, 200, 300, 450};
constexpr double kFloorDb = -80.0;
constexpr const char* kMagic = "broaudio-reference-bank 1";

const char* const kLabelNames[kLabelCount] = {
    "logYoung", "poisson", "logDensity", "logLoss", "hasYield", "logYield", "logRadius", "logMassRatio", "logSpeed",
    "logMass", "logEnergy", "logContact", "logLowestMode", "logWaveSpeed", "restitution", "modalShare", "shape"};

double logUniform(std::mt19937_64& g, double lo, double hi) {
    return std::uniform_real_distribution<double>(std::log(lo), std::log(hi))(g);
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t i = static_cast<size_t>(pos);
    const double f = pos - static_cast<double>(i);
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

// The k nearest entries to `f` (excluding `self` when >= 0).
void nearest(const Bank& bank, const ImpactFeatures& f, int k, double levelWeight, int self, std::vector<int>& idx,
             std::vector<double>& dist) {
    std::vector<std::pair<double, int>> d;
    d.reserve(bank.entries.size());
    for (size_t j = 0; j < bank.entries.size(); ++j) {
        if (static_cast<int>(j) == self) continue;
        d.push_back({featureDistance(f, bank.entries[j].features, levelWeight), static_cast<int>(j)});
    }
    const size_t kk = std::min(d.size(), static_cast<size_t>(std::max(k, 1)));
    std::partial_sort(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(kk), d.end());
    idx.clear();
    dist.clear();
    for (size_t m = 0; m < kk; ++m) {
        idx.push_back(d[m].second);
        dist.push_back(d[m].first);
    }
}

} // namespace

const char* labelName(int label) { return label >= 0 && label < kLabelCount ? kLabelNames[label] : "?"; }

ImpactFeatures impactFeatures(const float* samples, size_t count, int sampleRate) {
    ImpactFeatures out;
    out.grid.assign(kFeatureCells, static_cast<float>(kFloorDb));
    if (!samples || count == 0 || sampleRate <= 0) return out;
    double peak = 0, energy = 0;
    for (size_t i = 0; i < count; ++i) {
        peak = std::max(peak, static_cast<double>(std::fabs(samples[i])));
        energy += static_cast<double>(samples[i]) * samples[i];
    }
    if (!(peak > 0)) return out;
    out.levelDb = 10.0 * std::log10(energy / sampleRate);
    size_t onset = 0;
    while (onset < count && std::fabs(samples[onset]) < 0.01 * peak) ++onset;
    const size_t pre = static_cast<size_t>(0.001 * sampleRate);
    onset = onset > pre ? onset - pre : 0;

    std::vector<double> cells(kFeatureCells, 0.0);
    std::vector<cplx> buf;
    for (int w = 0; w < kFeatureFrames; ++w) {
        const size_t a = onset + static_cast<size_t>(kFrameEdgesMs[w] * 1e-3 * sampleRate);
        const size_t b = std::min(count, onset + static_cast<size_t>(kFrameEdgesMs[w + 1] * 1e-3 * sampleRate));
        if (a >= b) continue;
        size_t n = 4096;
        while (n < b - a) n <<= 1;
        buf.assign(n, cplx(0, 0));
        for (size_t i = a; i < b; ++i) buf[i - a] = samples[i];
        detail::fft(buf, false);
        int band = 0;
        for (size_t k = 1; k < n / 2; ++k) {
            const double hz = static_cast<double>(k) * sampleRate / static_cast<double>(n);
            while (band < kFeatureBands && hz >= kBarkEdgesHz[band + 1]) ++band;
            if (band >= kFeatureBands) break;
            // Parseval: 2 |X|^2 / n per positive bin sums to the frame's energy in samples^2.
            cells[static_cast<size_t>(w * kFeatureBands + band)] += 2.0 * std::norm(buf[k]) / static_cast<double>(n);
        }
    }
    double mx = -1e300;
    for (double& c : cells) {
        c = 10.0 * std::log10(c / sampleRate + 1e-300);
        mx = std::max(mx, c);
    }
    for (int c = 0; c < kFeatureCells; ++c) {
        out.grid[static_cast<size_t>(c)] = static_cast<float>(std::max(cells[static_cast<size_t>(c)] - mx, kFloorDb));
    }
    out.ok = true;
    return out;
}

bool drawDrop(const BankPrior& p, uint64_t seed, int i, SphereDrop& d, float labels[kLabelCount]) {
    std::mt19937_64 g(seed ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1)));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const double logE = logUniform(g, p.youngMin, p.youngMax);
    const double nu = p.poissonMin + unit(g) * (p.poissonMax - p.poissonMin);
    const double logRho = logUniform(g, p.densityMin, p.densityMax);
    const double logEta = logUniform(g, p.lossMin, p.lossMax);
    const bool hasYield = unit(g) < p.yieldChance;
    const double logYield = logUniform(g, p.yieldMin, p.yieldMax);
    const double logR = logUniform(g, p.radiusMin, p.radiusMax);
    const double logMassRatio = logUniform(g, p.massRatioMin, p.massRatioMax);
    const double logV = logUniform(g, p.speedMin, p.speedMax);

    d = SphereDrop{};
    d.sphere.name = "drawn";
    d.sphere.youngPa = std::exp(logE);
    d.sphere.poisson = nu;
    d.sphere.density = std::exp(logRho);
    d.sphere.lossFactor = std::exp(logEta);
    d.sphere.yieldPa = hasYield ? std::exp(logYield) : 0.0;
    if (!namedMaterial(p.floor, d.floor)) return false;
    d.radius = std::exp(logR);
    const double materialMass = d.sphere.density * 4.0 / 3.0 * kPi * d.radius * d.radius * d.radius;
    d.mass = materialMass * std::exp(logMassRatio);
    d.speed = std::exp(logV);
    d.duration = p.duration;
    d.sampleRate = p.sampleRate;
    d.maxModeHz = std::min(20000.0, 0.45 * p.sampleRate);
    d.maxModes = p.maxModes;
    const double es = 1.0 / ((1 - nu * nu) / d.sphere.youngPa + (1 - d.floor.poisson * d.floor.poisson) / d.floor.youngPa);
    const double hertz = 2.868 * std::pow(d.mass * d.mass / (d.radius * es * es * d.speed), 0.2);
    if (hertz > p.maxContact) return false;

    labels[kLogYoung] = static_cast<float>(logE);
    labels[kPoisson] = static_cast<float>(nu);
    labels[kLogDensity] = static_cast<float>(logRho);
    labels[kLogLoss] = static_cast<float>(logEta);
    labels[kHasYield] = hasYield ? 1.0f : 0.0f;
    labels[kLogYield] = static_cast<float>(logYield);
    labels[kLogRadius] = static_cast<float>(logR);
    labels[kLogMassRatio] = static_cast<float>(logMassRatio);
    labels[kLogSpeed] = static_cast<float>(logV);
    labels[kLogMass] = static_cast<float>(std::log(d.mass));
    labels[kLogEnergy] = static_cast<float>(std::log(0.5 * d.mass * d.speed * d.speed));
    labels[kLogWaveSpeed] = static_cast<float>(0.5 * (logE - logRho));
    labels[kShape] = 0.0f;  // a sphere
    return true;
}

Bank generate(const BankPrior& prior, int count, uint64_t seed, int threads, const std::function<void(int)>& progress,
              const HeardOptions* heard, Bank* heardBank) {
    std::vector<BankEntry> slots(static_cast<size_t>(std::max(count, 0)));
    std::vector<char> ok(slots.size(), 0);
    const int variants = heard && heardBank ? std::max(heard->variants, 0) : 0;
    std::vector<BankEntry> heardSlots(slots.size() * static_cast<size_t>(variants));
    std::vector<char> heardOk(heardSlots.size(), 0);
    std::atomic<int> next{0}, done{0};
    auto work = [&] {
        for (int i; (i = next++) < count;) {
            BankEntry& e = slots[static_cast<size_t>(i)];
            SphereDrop d;
            ImpactReference r;
            if (drawDrop(prior, seed, i, d, e.labels) && sphereDrop(d, r) && !r.contacts.empty()) {
                e.labels[kLogContact] = static_cast<float>(std::log(r.contacts[0].duration));
                e.labels[kLogLowestMode] =
                    static_cast<float>(std::log(r.predictions.lowestModeHz > 0 ? r.predictions.lowestModeHz : 1e6));
                e.labels[kRestitution] = static_cast<float>(r.contacts[0].restitution);
                e.labels[kModalShare] = static_cast<float>(1.0 - r.rigidEnergyShare);
                e.features = impactFeatures(r.pressure.data(), r.pressure.size(), r.sampleRate);
                ok[static_cast<size_t>(i)] = e.features.ok ? 1 : 0;
                for (int v = 0; v < variants && e.features.ok; ++v) {
                    const int j = i * variants + v;
                    const HeardChain chain = drawChain(heard->prior, seed, j);
                    const std::vector<float> pcm = hear(chain, r.pressure.data(), r.pressure.size(), r.sampleRate);
                    BankEntry& h = heardSlots[static_cast<size_t>(j)];
                    std::copy(e.labels, e.labels + kLabelCount, h.labels);
                    h.features = impactFeatures(pcm.data(), pcm.size(), chain.outputRate);
                    heardOk[static_cast<size_t>(j)] = h.features.ok ? 1 : 0;
                }
            }
            const int n = ++done;
            if (progress) progress(n);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < std::max(threads, 1); ++t) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
    Bank bank;
    for (size_t i = 0; i < slots.size(); ++i) {
        if (ok[i]) bank.entries.push_back(std::move(slots[i]));
    }
    if (variants > 0) {
        *heardBank = Bank{};
        heardBank->heard = true;
        for (size_t i = 0; i < slots.size(); ++i) {
            for (int v = 0; v < variants && ok[i]; ++v) {
                const size_t j = i * static_cast<size_t>(variants) + static_cast<size_t>(v);
                if (heardOk[j]) heardBank->entries.push_back(std::move(heardSlots[j]));
            }
        }
    }
    return bank;
}

bool saveBank(const Bank& bank, const std::string& path, std::string* error) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    std::fprintf(f, "%s\nlabels", kMagic);
    for (int l = 0; l < kLabelCount; ++l) std::fprintf(f, " %s", kLabelNames[l]);
    std::fprintf(f, "\ncells %d bands %d frames %d\n%srows %zu\n", kFeatureCells, kFeatureBands, kFeatureFrames,
                 bank.heard ? "heard 1\n" : "", bank.entries.size());
    std::vector<float> row(kLabelCount + 1 + kFeatureCells);
    for (const BankEntry& e : bank.entries) {
        std::memcpy(row.data(), e.labels, sizeof e.labels);
        row[kLabelCount] = static_cast<float>(e.features.levelDb);
        std::memcpy(row.data() + kLabelCount + 1, e.features.grid.data(), kFeatureCells * sizeof(float));
        std::fwrite(row.data(), sizeof(float), row.size(), f);
    }
    const bool good = std::fclose(f) == 0;
    if (!good && error) *error = "write failed: " + path;
    return good;
}

bool loadBank(const std::string& path, Bank& bank, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot read " + path);
    char line[4096];
    if (!std::fgets(line, sizeof line, f) || std::strncmp(line, kMagic, std::strlen(kMagic)) != 0) {
        std::fclose(f);
        return fail(path + " is not a reference bank");
    }
    std::fgets(line, sizeof line, f);  // label names: this build's order is the file's
    int cells = 0, bands = 0, frames = 0, heard = 0;
    size_t rows = 0;
    bool good = std::fgets(line, sizeof line, f) &&
                std::sscanf(line, "cells %d bands %d frames %d", &cells, &bands, &frames) == 3 && cells == kFeatureCells &&
                std::fgets(line, sizeof line, f);
    if (good && std::sscanf(line, "heard %d", &heard) == 1) good = std::fgets(line, sizeof line, f) != nullptr;
    if (!good || std::sscanf(line, "rows %zu", &rows) != 1) {
        std::fclose(f);
        return fail(path + ": a different feature layout");
    }
    constexpr size_t kRowFloats = static_cast<size_t>(kLabelCount + 1 + kFeatureCells);
    constexpr size_t kRowBytes = kRowFloats * sizeof(float);
#ifdef _WIN32
    const int64_t pos = _ftelli64(f);
    bool sized = pos >= 0 && _fseeki64(f, 0, SEEK_END) == 0;
    const int64_t end = sized ? _ftelli64(f) : -1;
    if (sized) sized = _fseeki64(f, pos, SEEK_SET) == 0;
#else
    const off_t pos = ftello(f);
    bool sized = pos >= 0 && fseeko(f, 0, SEEK_END) == 0;
    const off_t end = sized ? ftello(f) : -1;
    if (sized) sized = fseeko(f, pos, SEEK_SET) == 0;
#endif
    const uint64_t rem = (sized && end >= pos) ? static_cast<uint64_t>(end - pos) : 0;
    if (!sized || rows > rem / kRowBytes) {
        std::fclose(f);
        return fail(path + " is truncated");
    }
    bank = Bank{};
    bank.heard = heard != 0;
    bank.entries.resize(rows);
    std::vector<float> row(kRowFloats);
    for (BankEntry& e : bank.entries) {
        if (std::fread(row.data(), sizeof(float), row.size(), f) != row.size()) {
            std::fclose(f);
            return fail(path + " is truncated");
        }
        std::memcpy(e.labels, row.data(), sizeof e.labels);
        e.features.levelDb = row[kLabelCount];
        e.features.grid.assign(row.begin() + kLabelCount + 1, row.end());
        e.features.ok = true;
    }
    std::fclose(f);
    return true;
}

double featureDistance(const ImpactFeatures& a, const ImpactFeatures& b, double levelWeight) {
    double s = 0;
    for (int c = 0; c < kFeatureCells; ++c) {
        const double x = a.grid[static_cast<size_t>(c)] - b.grid[static_cast<size_t>(c)];
        s += x * x;
    }
    s /= kFeatureCells;
    if (levelWeight > 0) {
        const double l = a.levelDb - b.levelDb;
        s += levelWeight * l * l;
    }
    return s;
}

BankReading query(Bank& bank, const ImpactFeatures& f, int k, double levelWeight) {
    BankReading r;
    if (bank.entries.size() < 2 || !f.ok) {
        r.text = "no reading: " + std::string(f.ok ? "the bank is empty" : "the clip is silent") + "\n";
        return r;
    }
    if (bank.selfNearest.empty()) {
        const size_t step = std::max<size_t>(1, bank.entries.size() / 1000);
        std::vector<int> idx;
        std::vector<double> dist;
        for (size_t i = 0; i < bank.entries.size(); i += step) {
            nearest(bank, bank.entries[i].features, 1, 0, static_cast<int>(i), idx, dist);
            bank.selfNearest.push_back(dist[0]);
        }
        std::sort(bank.selfNearest.begin(), bank.selfNearest.end());
    }
    nearest(bank, f, k, levelWeight, -1, r.nearest, r.distances);
    const double d0 = featureDistance(f, bank.entries[static_cast<size_t>(r.nearest[0])].features, 0);
    r.misfitPercentile = 100.0 *
        static_cast<double>(std::lower_bound(bank.selfNearest.begin(), bank.selfNearest.end(), d0) - bank.selfNearest.begin()) /
        static_cast<double>(bank.selfNearest.size());
    for (int l = 0; l < kLabelCount; ++l) {
        std::vector<double> v;
        for (int j : r.nearest) v.push_back(bank.entries[static_cast<size_t>(j)].labels[l]);
        r.labels.push_back({l, percentile(v, 0.5), percentile(v, 0.1), percentile(v, 0.9)});
    }

    char buf[256];
    std::snprintf(buf, sizeof buf, "nearest sphere drop %.1f dB rms away, a worse fit than %.0f%% of the bank's own nearest pairs\n",
                  std::sqrt(d0), r.misfitPercentile);
    r.text = buf;
    struct Shown { int label; const char* name; const char* unit; bool log; };
    const Shown shown[] = {{kLogYoung, "stiffness (Young's modulus)", "Pa", true}, {kLogLoss, "loss factor", "", true},
                           {kLogRadius, "radius", "m", true},          {kLogMass, "mass", "kg", true},
                           {kLogContact, "contact time", "s", true},   {kLogLowestMode, "lowest mode", "Hz", true},
                           {kLogWaveSpeed, "wave speed", "m/s", true}, {kRestitution, "restitution", "", false},
                           {kModalShare, "ringing share of energy", "", false}};
    for (const Shown& s : shown) {
        const LabelEstimate& e = r.labels[static_cast<size_t>(s.label)];
        auto val = [&](double x) { return s.log ? std::exp(x) : x; };
        std::snprintf(buf, sizeof buf, "  %-28s %10.3g %-4s (80%%: %.3g .. %.3g)\n", s.name, val(e.median), s.unit,
                      val(e.low), val(e.high));
        r.text += buf;
    }
    return r;
}

std::vector<Identifiability> identifiability(const Bank& bank, int k, double levelWeight, int sample) {
    std::vector<Identifiability> out;
    const size_t n = bank.entries.size();
    if (n < 3) return out;
    const size_t step = sample > 0 ? std::max<size_t>(1, n / static_cast<size_t>(sample)) : 1;
    std::vector<std::vector<int>> nn;
    std::vector<size_t> who;
    std::vector<int> idx;
    std::vector<double> dist;
    for (size_t i = 0; i < n; i += step) {
        nearest(bank, bank.entries[i].features, k, levelWeight, static_cast<int>(i), idx, dist);
        nn.push_back(idx);
        who.push_back(i);
    }
    for (int l = 0; l < kLabelCount; ++l) {
        double mean = 0, var = 0;
        for (const BankEntry& e : bank.entries) mean += e.labels[l];
        mean /= static_cast<double>(n);
        for (const BankEntry& e : bank.entries) var += (e.labels[l] - mean) * (e.labels[l] - mean);
        var /= static_cast<double>(n);
        Identifiability id;
        id.label = l;
        id.priorSd = std::sqrt(var);
        if (var <= 0) {
            out.push_back(id);
            continue;
        }
        std::vector<double> ratios;
        for (size_t q = 0; q < who.size(); ++q) {
            double s = 0;
            for (int j : nn[q]) {
                const double x = bank.entries[static_cast<size_t>(j)].labels[l] - bank.entries[who[q]].labels[l];
                s += x * x;
            }
            ratios.push_back(s / static_cast<double>(nn[q].size()) / (2.0 * var));
        }
        const double med = percentile(ratios, 0.5);
        id.score = 1.0 - med;
        id.neighbourRms = std::sqrt(med * 2.0 * var);
        out.push_back(id);
    }
    return out;
}

} // namespace broaudio::reference
