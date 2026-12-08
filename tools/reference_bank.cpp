// broaudio_reference_bank: builds a bank of reference sphere drops, reports
// what sounds can tell about the drops' physics, reads clips against a bank
// (include/broaudio/reference/bank.h), and renders one drop, clean or heard
// through a listening chain (include/broaudio/reference/chain.h).
//
//   broaudio_reference_bank generate <out.bank> [--count N] [--threads T] [--seed S] [--max-contact s]
//       [--heard V --heard-out <heard.bank>]
//   broaudio_reference_bank identify <bank> [--k K] [--level-weight w] [--sample N]
//   broaudio_reference_bank read <bank> <clip>... [--k K]
//   broaudio_reference_bank drop <out.wav> [--material stone] [--floor concrete] [--radius m] [--mass kg]
//       [--speed m/s] [--chain-seed S --chain-index I]
//   broaudio_reference_bank features <clip>...
//
// Clips are mixed to mono as bro.ear does (ear::loadClip). generate --heard
// also hears every kept drop through V random chains and writes those to the
// heard bank, in drop order. drop prints the chain it used.

#include <broaudio/ear/ear.h>
#include <broaudio/io/audio_file.h>
#include <broaudio/reference/bank.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace broaudio::reference;

namespace {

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
                 "      [--heard V --heard-out <heard.bank>]\n"
                 "  broaudio_reference_bank identify <bank> [--k K] [--level-weight w] [--sample N]\n"
                 "  broaudio_reference_bank read <bank> <clip>... [--k K]\n"
                 "  broaudio_reference_bank drop <out.wav> [--material stone] [--floor concrete] [--radius m] [--mass kg]\n"
                 "      [--speed m/s] [--chain-seed S --chain-index I]\n"
                 "  broaudio_reference_bank features <clip>...\n");
    return 2;
}

bool loadMono(const char* path, std::vector<float>& pcm, int& rate) {
    broaudio::ear::Clip c;
    std::string err;
    if (!broaudio::ear::loadClip(path, c, &err)) {
        std::printf("%s: %s\n", path, err.c_str());
        return false;
    }
    pcm = std::move(c.samples);
    rate = c.sampleRate;
    return true;
}

void printChain(const HeardChain& c) {
    static const char* const kTail[] = {"none", "bus reverb", "noise tail"};
    static const char* const kHead[] = {"mono", "pan", "head shadow", "hrtf"};
    static const char* const kNoise[] = {"none", "white", "pink", "brown"};
    static const char* const kLimit[] = {"none", "master limiter", "soft limit", "hard clip"};
    std::printf("chain: %.1f m%s, %d reflections, tail %s", c.distance, c.air ? " (air)" : "", c.reflections,
                kTail[c.tail]);
    if (c.tail == HeardChain::kBusReverb) std::printf(" (send %.2f, room %.2f, damping %.2f)", c.reverbSend, c.roomSize, c.damping);
    if (c.tail == HeardChain::kNoiseTail) std::printf(" (RT60 %.2f s, highs x%.2f, DRR %.1f dB)", c.rt60, c.rt60HighRatio, c.drrDb);
    std::printf("\n  head %s (azimuth %.0f, elevation %.0f); tilt %.1f dB/oct, bell %.1f dB at %.0f Hz, hp %.0f, lp %.0f\n",
                kHead[c.head], c.azimuthDeg, c.elevationDeg, c.tiltDbPerOctave, c.bellDb, c.bellHz, c.highpassHz, c.lowpassHz);
    std::printf("  %d other impacts, noise %s at %.0f dB; peak %.0f dBFS, %s drive %.1f dB; lead %.0f ms, %d Hz%s\n", c.others,
                kNoise[c.noise], c.noiseDb, c.peakDbfs, kLimit[c.limit], c.driveDb, c.leadMs, c.outputRate,
                c.sixteenBit ? ", 16-bit" : "");
}

int cmdGenerate(int argc, char** argv) {
    std::string error;
    BankPrior prior;
    prior.maxContact = std::atof(opt(argc, argv, "--max-contact", "0.06"));
    const int count = std::atoi(opt(argc, argv, "--count", "2000"));
    const int threads = std::atoi(opt(argc, argv, "--threads", "4"));
    const uint64_t seed = std::strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10);
    HeardOptions heard;
    heard.variants = std::atoi(opt(argc, argv, "--heard", "0"));
    const std::string heardOut = opt(argc, argv, "--heard-out", "");
    if (heard.variants > 0 && heardOut.empty()) return usage();
    Bank heardBank;
    const Bank bank = generate(prior, count, seed, threads, [count](int n) {
        if (n % 1000 == 0 || n == count) std::fprintf(stderr, "%d / %d\n", n, count);
    }, &heard, &heardBank);
    if (!saveBank(bank, argv[2], &error) || (heard.variants > 0 && !saveBank(heardBank, heardOut, &error))) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    std::printf("%zu of %d drops kept in %s\n", bank.entries.size(), count, argv[2]);
    if (heard.variants > 0) std::printf("%zu heard drops in %s\n", heardBank.entries.size(), heardOut.c_str());
    return 0;
}

int cmdDrop(int argc, char** argv) {
    SphereDrop d;
    if (!namedMaterial(opt(argc, argv, "--material", "stone"), d.sphere) ||
        !namedMaterial(opt(argc, argv, "--floor", "concrete"), d.floor)) {
        std::fprintf(stderr, "unknown material\n");
        return 1;
    }
    d.radius = std::atof(opt(argc, argv, "--radius", "0.05"));
    d.mass = std::atof(opt(argc, argv, "--mass", "0"));
    d.speed = std::atof(opt(argc, argv, "--speed", "3"));
    d.duration = 0.5;
    d.maxModes = 40;
    d.maxModeHz = 20000;
    ImpactReference r;
    if (!sphereDrop(d, r)) {
        std::fprintf(stderr, "the drop did not run\n");
        return 1;
    }
    std::vector<float> pcm = r.pressure;
    int rate = r.sampleRate;
    if (const char* s = opt(argc, argv, "--chain-seed", nullptr)) {
        const HeardChain c = drawChain(ChainPrior{}, std::strtoull(s, nullptr, 10), std::atoi(opt(argc, argv, "--chain-index", "0")));
        printChain(c);
        pcm = hear(c, r.pressure.data(), r.pressure.size(), r.sampleRate);
        rate = c.outputRate;
    }
    if (!broaudio::saveWav(argv[2], pcm.data(), static_cast<int>(pcm.size()), 1, rate)) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::printf("wrote %s (%zu samples at %d Hz)\n", argv[2], pcm.size(), rate);
    return 0;
}

int cmdFeatures(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        std::vector<float> pcm;
        int rate = 0;
        if (!loadMono(argv[i], pcm, rate)) continue;
        const ImpactFeatures f = impactFeatures(pcm.data(), pcm.size(), rate);
        std::printf("%s: level %.1f dB; grid, dB under the largest cell (frames down, bands across)\n", argv[i], f.levelDb);
        for (int w = 0; w < kFeatureFrames; ++w) {
            for (int b = 0; b < kFeatureBands; ++b) std::printf(" %4.0f", f.grid[static_cast<size_t>(w * kFeatureBands + b)]);
            std::printf("\n");
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1];
    std::string error;
    if (cmd == "generate") return cmdGenerate(argc, argv);
    if (cmd == "drop") return cmdDrop(argc, argv);
    if (cmd == "features") return cmdFeatures(argc, argv);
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
            if (!loadMono(argv[i], pcm, rate)) continue;
            const ImpactFeatures f = impactFeatures(pcm.data(), pcm.size(), rate);
            std::printf("%s\n%s", argv[i], query(bank, f, k).text.c_str());
        }
        return 0;
    }
    return usage();
}
