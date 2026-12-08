// The impact reader of include/broaudio/reference/reader.h.

#include "broaudio/reference/reader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace broaudio::reference {

namespace {

constexpr const char* kMagic = "broaudio-impact-reader 1";
constexpr double kZ80 = 1.2815515655446004;  // the standard normal's 90th percentile
constexpr float kLogVarMin = -14.0f, kLogVarMax = 8.0f;
constexpr double kShareEdge = 1e-4;  // a logit label's training clamp

float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalise
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rest = man & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rest = man & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;  // may carry into the exponent, which is right
    return static_cast<uint16_t>(sign | h);
}

bool readFloats(FILE* f, std::vector<float>& v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(float), n, f) == n;
}

void writeFloats(FILE* f, const std::vector<float>& v) { std::fwrite(v.data(), sizeof(float), v.size(), f); }

struct Shown {
    const char* label;
    const char* name;
    const char* unit;
    bool log;
};
constexpr Shown kShown[] = {
    {"logYoung", "stiffness (Young's modulus)", "Pa", true},
    {"logLoss", "loss factor", "", true},
    {"logRadius", "radius", "m", true},
    {"logMass", "mass", "kg", true},
    {"logContact", "contact time", "s", true},
    {"logLowestMode", "lowest mode", "Hz", true},
    {"logWaveSpeed", "wave speed", "m/s", true},
    {"restitution", "restitution", "", false},
    {"modalShare", "ringing share of energy", "", false},
    {"logSpeed", "impact speed", "m/s", true},
    {"logEnergy", "impact energy", "J", true},
};

} // namespace

bool saveImpactReader(const ImpactReader& r, const std::string& path, std::string* error) {
    const size_t n = r.layers.size() - 1;
    if (r.layers.size() < 3 || r.weights.size() != n || r.biases.size() != n ||
        static_cast<size_t>(r.layers.back()) != 2 * r.labels.size()) {
        if (error) *error = "an inconsistent reader";
        return false;
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    std::fprintf(f, "%s\ncells %d bands %d frames %d\nlayers %zu", kMagic, kFeatureCells, kFeatureBands, kFeatureFrames,
                 n);
    for (int s : r.layers) std::fprintf(f, " %d", s);
    std::fprintf(f, "\nlabels %zu", r.labels.size());
    for (const std::string& l : r.labels) std::fprintf(f, " %s", l.c_str());
    std::fprintf(f, "\nlevel %zu", r.labels.size());
    for (size_t l = 0; l < r.labels.size(); ++l) std::fprintf(f, " %d", l < r.needsLevel.size() && r.needsLevel[l] ? 1 : 0);
    std::fprintf(f, "\nlogit %zu", r.labels.size());
    for (size_t l = 0; l < r.labels.size(); ++l) std::fprintf(f, " %d", l < r.logit.size() && r.logit[l] ? 1 : 0);
    std::fprintf(f, "\nweights %s\nmisfit %zu\ninput %d %zu %zu\nend\n", r.halfWeights ? "f16" : "f32",
                 r.misfitTable.size(), r.inputComponents, r.inputTable.size(), r.combinedTable.size());
    writeFloats(f, r.inputMean);
    writeFloats(f, r.inputSd);
    writeFloats(f, r.labelMean);
    writeFloats(f, r.labelSd);
    writeFloats(f, r.intervalScale);
    for (size_t i = 0; i < n; ++i) {
        if (r.halfWeights) {
            std::vector<uint16_t> h(r.weights[i].size());
            for (size_t k = 0; k < h.size(); ++k) h[k] = floatToHalf(r.weights[i][k]);
            std::fwrite(h.data(), sizeof(uint16_t), h.size(), f);
        } else {
            writeFloats(f, r.weights[i]);
        }
        writeFloats(f, r.biases[i]);
    }
    writeFloats(f, r.embedMean);
    writeFloats(f, r.embedPrecision);
    writeFloats(f, r.misfitTable);
    if (r.inputComponents > 0) {
        writeFloats(f, r.inputCenter);
        writeFloats(f, r.inputBasis);
    }
    writeFloats(f, r.inputTable);
    writeFloats(f, r.combinedTable);
    const bool good = std::fclose(f) == 0;
    if (!good && error) *error = "write failed: " + path;
    return good;
}

bool loadImpactReader(const std::string& path, ImpactReader& out, std::string* error) {
    FILE* f = std::fopen(path.c_str(), "rb");
    auto fail = [&](const std::string& m) {
        if (f) std::fclose(f);
        if (error) *error = path + ": " + m;
        return false;
    };
    if (!f) return fail("cannot read");
    ImpactReader r;
    char line[8192];
    if (!std::fgets(line, sizeof line, f) || std::strncmp(line, kMagic, std::strlen(kMagic)) != 0) {
        return fail("not an impact reader");
    }
    size_t misfitCount = 0, inputCount = 0, combinedCount = 0;
    bool ended = false;
    while (!ended && std::fgets(line, sizeof line, f)) {
        std::istringstream s(line);
        std::string key;
        s >> key;
        size_t count = 0;
        if (key == "cells") {
            int cells = 0, bands = 0, frames = 0;
            std::string b, fr;
            s >> cells >> b >> bands >> fr >> frames;
            if (cells != kFeatureCells || bands != kFeatureBands || frames != kFeatureFrames) {
                return fail("a different feature layout");
            }
        } else if (key == "layers") {
            s >> count;
            r.layers.resize(count + 1);
            for (int& v : r.layers) s >> v;
        } else if (key == "labels") {
            s >> count;
            r.labels.resize(count);
            for (std::string& v : r.labels) s >> v;
        } else if (key == "level" || key == "logit") {
            std::vector<char>& flags = key == "level" ? r.needsLevel : r.logit;
            s >> count;
            flags.resize(count);
            for (char& v : flags) {
                int x = 0;
                s >> x;
                v = x ? 1 : 0;
            }
        } else if (key == "weights") {
            std::string t;
            s >> t;
            r.halfWeights = t == "f16";
        } else if (key == "misfit") {
            s >> misfitCount;
        } else if (key == "input") {
            s >> r.inputComponents >> inputCount >> combinedCount;
        } else if (key == "end") {
            ended = true;
        }
    }
    const size_t n = r.layers.size() > 0 ? r.layers.size() - 1 : 0;
    if (!ended || n < 2 || r.labels.empty() || static_cast<size_t>(r.layers.back()) != 2 * r.labels.size() ||
        r.layers.front() != kFeatureCells + 2 || r.needsLevel.size() != r.labels.size() ||
        r.logit.size() != r.labels.size()) {
        return fail("a malformed header");
    }
    for (int s : r.layers) {
        if (s <= 0 || s > 65536) return fail("a malformed header");
    }
    const size_t in = static_cast<size_t>(r.layers.front());
    const size_t L = r.labels.size();
    const size_t D = static_cast<size_t>(r.layers[n - 1]);
    bool ok = readFloats(f, r.inputMean, in) && readFloats(f, r.inputSd, in) && readFloats(f, r.labelMean, L) &&
              readFloats(f, r.labelSd, L) && readFloats(f, r.intervalScale, L);
    r.weights.resize(n);
    r.biases.resize(n);
    for (size_t i = 0; ok && i < n; ++i) {
        const size_t cnt = static_cast<size_t>(r.layers[i + 1]) * static_cast<size_t>(r.layers[i]);
        if (r.halfWeights) {
            std::vector<uint16_t> h(cnt);
            ok = std::fread(h.data(), sizeof(uint16_t), cnt, f) == cnt;
            r.weights[i].resize(cnt);
            for (size_t k = 0; k < cnt; ++k) r.weights[i][k] = halfToFloat(h[k]);
        } else {
            ok = readFloats(f, r.weights[i], cnt);
        }
        ok = ok && readFloats(f, r.biases[i], static_cast<size_t>(r.layers[i + 1]));
    }
    ok = ok && readFloats(f, r.embedMean, D) && readFloats(f, r.embedPrecision, D * D) &&
         readFloats(f, r.misfitTable, misfitCount);
    if (r.inputComponents < 0 || r.inputComponents > static_cast<int>(in)) return fail("a malformed header");
    const size_t K = static_cast<size_t>(r.inputComponents);
    if (K > 0) ok = ok && readFloats(f, r.inputCenter, in) && readFloats(f, r.inputBasis, K * in);
    ok = ok && readFloats(f, r.inputTable, inputCount) && readFloats(f, r.combinedTable, combinedCount);
    if (!ok) return fail("truncated");
    std::fclose(f);
    f = nullptr;
    out = std::move(r);
    return true;
}

void readerInput(const ImpactReader& r, const ImpactFeatures& f, bool levelTrusted, float* x) {
    for (int c = 0; c < kFeatureCells; ++c) {
        const float g = c < static_cast<int>(f.grid.size()) ? f.grid[static_cast<size_t>(c)] : -80.0f;
        x[c] = (g - r.inputMean[static_cast<size_t>(c)]) / r.inputSd[static_cast<size_t>(c)];
    }
    const bool level = levelTrusted && std::isfinite(f.levelDb) && f.levelDb > -290;
    x[kFeatureCells] = level ? static_cast<float>((f.levelDb - r.inputMean[kFeatureCells]) / r.inputSd[kFeatureCells]) : 0.0f;
    x[kFeatureCells + 1] = level ? 1.0f : 0.0f;
}

void readerForward(const ImpactReader& r, const float* x, float* out, float* embed) {
    std::vector<float> a(x, x + r.layers.front()), b;
    const size_t n = r.layers.size() - 1;
    for (size_t i = 0; i < n; ++i) {
        const size_t in = static_cast<size_t>(r.layers[i]), on = static_cast<size_t>(r.layers[i + 1]);
        b.assign(on, 0.0f);
        const float* W = r.weights[i].data();
        for (size_t o = 0; o < on; ++o) {
            float s = r.biases[i][o];
            const float* w = W + o * in;
            for (size_t k = 0; k < in; ++k) s += w[k] * a[k];
            b[o] = i + 1 < n ? std::max(s, 0.0f) : s;
        }
        if (i + 2 == n && embed) std::copy(b.begin(), b.end(), embed);
        a.swap(b);
    }
    std::copy(a.begin(), a.end(), out);
}

double readerEmbedDistance(const ImpactReader& r, const float* embed) {
    const size_t D = r.embedMean.size();
    std::vector<double> d(D);
    for (size_t i = 0; i < D; ++i) d[i] = static_cast<double>(embed[i]) - r.embedMean[i];
    double s = 0;
    for (size_t i = 0; i < D; ++i) {
        double row = 0;
        const float* p = r.embedPrecision.data() + i * D;
        for (size_t j = 0; j < D; ++j) row += p[j] * d[j];
        s += d[i] * row;
    }
    return s;
}

double readerInputResidual(const ImpactReader& r, const float* x) {
    if (r.inputComponents <= 0) return 0;
    // The grid part of the input only: the level entries depend on whether the level is trusted.
    const size_t in = r.inputCenter.size();
    std::vector<double> d(kFeatureCells);
    double total = 0;
    for (size_t i = 0; i < kFeatureCells; ++i) {
        d[i] = static_cast<double>(x[i]) - r.inputCenter[i];
        total += d[i] * d[i];
    }
    for (int k = 0; k < r.inputComponents; ++k) {
        const float* b = r.inputBasis.data() + static_cast<size_t>(k) * in;
        double c = 0;
        for (size_t i = 0; i < kFeatureCells; ++i) c += b[i] * d[i];
        total -= c * c;
    }
    return std::max(total, 0.0);
}

double tablePercentile(const std::vector<float>& table, double value) {
    if (table.empty()) return 0;
    const auto it = std::lower_bound(table.begin(), table.end(), static_cast<float>(value));
    return 100.0 * static_cast<double>(it - table.begin()) / static_cast<double>(table.size());
}

double readerMisfitPercentile(const ImpactReader& r, double embedDistance, double inputResidual) {
    const double pe = tablePercentile(r.misfitTable, embedDistance);
    if (r.inputComponents <= 0 || r.combinedTable.empty()) return pe;
    const double worst = std::max(pe, tablePercentile(r.inputTable, inputResidual));
    return tablePercentile(r.combinedTable, worst);
}

ImpactReading readImpact(const ImpactReader& r, const ImpactFeatures& f, bool levelTrusted) {
    ImpactReading out;
    if (!f.ok || r.layers.empty()) {
        out.text = std::string("no reading: ") + (f.ok ? "no reader loaded" : "the clip is silent") + "\n";
        return out;
    }
    std::vector<float> x(static_cast<size_t>(r.layers.front())), y(static_cast<size_t>(r.layers.back()));
    std::vector<float> e(r.embedMean.size());
    readerInput(r, f, levelTrusted, x.data());
    readerForward(r, x.data(), y.data(), e.data());
    out.levelUsed = x[kFeatureCells + 1] > 0.5f;
    out.embedDistance = readerEmbedDistance(r, e.data());
    out.inputResidual = readerInputResidual(r, x.data());
    out.misfitPercentile = readerMisfitPercentile(r, out.embedDistance, out.inputResidual);
    for (size_t l = 0; l < r.labels.size(); ++l) {
        ImpactEstimate est;
        est.label = r.labels[l];
        const float lv = std::clamp(y[2 * l + 1], kLogVarMin, kLogVarMax);
        est.mean = r.labelMean[l] + r.labelSd[l] * static_cast<double>(y[2 * l]);
        est.sd = r.labelSd[l] * std::exp(0.5 * lv) * r.intervalScale[l];
        est.low = est.mean - kZ80 * est.sd;
        est.high = est.mean + kZ80 * est.sd;
        if (r.logit[l]) {
            // Shares are trained clamped to kShareEdge .. 1 - kShareEdge: an end past that reads as 0 or 1.
            auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
            const double edge = std::log(kShareEdge / (1.0 - kShareEdge));
            est.mean = sig(est.mean);
            est.low = est.low <= edge ? 0.0 : sig(est.low);
            est.high = est.high >= -edge ? 1.0 : sig(est.high);
        }
        est.reported = !r.needsLevel[l] || out.levelUsed;
        out.labels.push_back(est);
    }

    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "impact reader: misfit %.0f%% (50 = a typical training drop; 99+ = no drop it was trained on sounds like this)\n",
                  out.misfitPercentile);
    out.text = buf;
    for (const Shown& s : kShown) {
        for (const ImpactEstimate& est : out.labels) {
            if (est.label != s.label || !est.reported) continue;
            auto val = [&](double v) { return s.log ? std::exp(v) : v; };
            std::snprintf(buf, sizeof buf, "  %-28s %10.3g %-4s (80%%: %.3g .. %.3g)\n", s.name, val(est.mean), s.unit,
                          val(est.low), val(est.high));
            out.text += buf;
        }
    }
    const bool anyLevel = std::any_of(r.needsLevel.begin(), r.needsLevel.end(), [](char c) { return c != 0; });
    if (!out.levelUsed && anyLevel) out.text +="  (impact speed and energy need a trusted level: pascals at 1 m)\n";
    return out;
}

} // namespace broaudio::reference
