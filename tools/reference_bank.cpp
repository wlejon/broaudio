// broaudio_reference_bank: builds a bank of reference sphere drops, reports
// what sounds can tell about the drops' physics, and reads WAV files against
// a bank (include/broaudio/reference/bank.h).
//
//   broaudio_reference_bank generate <out.bank> [--count N] [--threads T] [--seed S] [--max-contact s]
//   broaudio_reference_bank identify <bank> [--k K] [--level-weight w] [--sample N]
//   broaudio_reference_bank read <bank> <clip.wav>... [--k K]

#include <broaudio/reference/bank.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace broaudio::reference;

namespace {

// Mono (or the first channel of) a 16-bit PCM or 32-bit float WAV.
bool readWav(const std::string& path, std::vector<float>& out, int& rate) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<unsigned char> b;
    unsigned char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4)) return false;
    auto u32 = [&](size_t o) {
        return static_cast<uint32_t>(b[o] | (b[o + 1] << 8) | (b[o + 2] << 16)) | (static_cast<uint32_t>(b[o + 3]) << 24);
    };
    auto u16 = [&](size_t o) { return static_cast<uint16_t>(b[o] | (b[o + 1] << 8)); };
    int format = 0, channels = 1, bits = 16;
    for (size_t o = 12; o + 8 <= b.size();) {
        const uint32_t len = u32(o + 4);
        if (!std::memcmp(&b[o], "fmt ", 4) && o + 24 <= b.size()) {
            format = u16(o + 8);
            channels = std::max<int>(1, u16(o + 10));
            rate = static_cast<int>(u32(o + 12));
            bits = u16(o + 22);
        } else if (!std::memcmp(&b[o], "data", 4)) {
            const size_t bytes = std::min<size_t>(len, b.size() - o - 8);
            const size_t frames = bytes / (bits / 8) / static_cast<size_t>(channels);
            out.resize(frames);
            for (size_t i = 0; i < frames; ++i) {
                const size_t p = o + 8 + i * static_cast<size_t>(channels) * (bits / 8);
                if (format == 3 && bits == 32) {
                    float v;
                    std::memcpy(&v, &b[p], 4);
                    out[i] = v;
                } else if (bits == 16) {
                    out[i] = static_cast<float>(static_cast<int16_t>(u16(p))) / 32768.0f;
                } else {
                    return false;
                }
            }
            return true;
        }
        o += 8 + len + (len & 1);
    }
    return false;
}

const char* opt(int argc, char** argv, const char* name, const char* fallback) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    }
    return fallback;
}

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  broaudio_reference_bank generate <out.bank> [--count N] [--threads T] [--seed S] [--max-contact s]\n"
                 "  broaudio_reference_bank identify <bank> [--k K] [--level-weight w] [--sample N]\n"
                 "  broaudio_reference_bank read <bank> <clip.wav>... [--k K]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1];
    std::string error;
    if (cmd == "generate") {
        BankPrior prior;
        prior.maxContact = std::atof(opt(argc, argv, "--max-contact", "0.06"));
        const int count = std::atoi(opt(argc, argv, "--count", "2000"));
        const int threads = std::atoi(opt(argc, argv, "--threads", "4"));
        const uint64_t seed = std::strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10);
        const Bank bank = generate(prior, count, seed, threads, [count](int n) {
            if (n % 1000 == 0 || n == count) std::fprintf(stderr, "%d / %d\n", n, count);
        });
        if (!saveBank(bank, argv[2], &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        std::printf("%zu of %d drops kept in %s\n", bank.entries.size(), count, argv[2]);
        return 0;
    }
    Bank bank;
    if (!loadBank(argv[2], bank, &error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    const int k = std::atoi(opt(argc, argv, "--k", "10"));
    if (cmd == "identify") {
        const double w = std::atof(opt(argc, argv, "--level-weight", "0"));
        const int sample = std::atoi(opt(argc, argv, "--sample", "0"));
        std::printf("%zu drops, %d nearest, level weight %g\n", bank.entries.size(), k, w);
        for (const Identifiability& id : identifiability(bank, k, w, sample)) {
            std::printf("  %-14s %5.2f   (neighbour rms %.3g, prior sd %.3g)\n", labelName(id.label), id.score,
                        id.neighbourRms, id.priorSd);
        }
        return 0;
    }
    if (cmd == "read") {
        for (int i = 3; i < argc; ++i) {
            if (argv[i][0] == '-') {
                ++i;
                continue;
            }
            std::vector<float> pcm;
            int rate = 0;
            if (!readWav(argv[i], pcm, rate)) {
                std::printf("%s: not a WAV this reads (16-bit PCM or 32-bit float)\n", argv[i]);
                continue;
            }
            const ImpactFeatures f = impactFeatures(pcm.data(), pcm.size(), rate);
            std::printf("%s\n%s", argv[i], query(bank, f, k).text.c_str());
        }
        return 0;
    }
    return usage();
}
