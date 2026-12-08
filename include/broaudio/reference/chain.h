#pragma once

// A listening chain: what happens to a reference drop (impact.h) between the
// contact and a recording of a running game's mix, drawn at random so that a
// bank (bank.h) can hold drops as a game would let them be heard, not only as
// pressure at 1 m in free air. The stages, in order:
//
//   distance    the source moves out to 1 .. 15 m: 1/r spreading and ISO
//               9613-1 air absorption (spatial/air_absorption.h, the
//               spatializer's own filter table)
//   room        early reflections (image-source taps: a delay after the
//               direct sound, a gain, a wall lowpass) and a reverberant tail,
//               either broaudio's Reverb at bro's reverb-bus settings fed by
//               a send, or an exponentially decaying noise tail of a drawn
//               RT60 (0.2 .. 2 s, shorter in the highs) at a drawn
//               direct-to-reverberant ratio
//   head        mono; an equal-power pan; the spatializer's head shadow
//               (computeHeadParams); or its binaural HRTF (computeHrtfParams,
//               Woodworth ITD and pinna/concha filters). Stereo is averaged
//               to mono as the ear's clip loader does
//   EQ          a tilt about 1 kHz, a bell, a high-pass and a low-pass, each
//               sometimes
//   others      other impacts (a few damped modes and a click) before or
//               after the drop, and a white, pink or brown noise bed; those
//               before the drop stay under the onset detector's 1% of the
//               drop's peak as the output stage leaves it (impactFeatures()
//               aligns on the first sample past it), so the drop is still
//               the event the features read
//   output      a level in dBFS, broaudio's master Limiter, softLimit() or a
//               hard clip driven past their threshold, leading silence of up
//               to a few hundred ms, 48 or 44.1 kHz, float or 16-bit
//
// Pure computation on the calling thread; deterministic for a given chain.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace broaudio::reference {

constexpr int kChainMaxReflections = 6;
constexpr int kChainMaxOthers = 3;
constexpr int kChainOtherModes = 4;

struct ChainOther {
    double delayMs = 0;          // after the drop's onset (negative: before it)
    double peakDb = -40;         // peak under the drop's peak (after the distance and room stages)
    double modeHz[kChainOtherModes] = {};
    double decayMs[kChainOtherModes] = {};   // time for a mode to fall by 60 dB
    double clickShare = 0.3;     // of its peak in a 1 ms noise click
};

struct HeardChain {
    // distance
    double distance = 1;         // m; the reference is pressure at 1 m
    bool air = true;
    // room
    int reflections = 0;
    double reflectionDelayMs[kChainMaxReflections] = {};  // after the direct sound
    double reflectionGain[kChainMaxReflections] = {};     // amplitude, re the direct sound
    double reflectionLowpass[kChainMaxReflections] = {};  // one-pole pole, 0 .. 0.9
    enum Tail : int { kNoTail, kBusReverb, kNoiseTail };
    int tail = kNoTail;
    double reverbSend = 0.1;     // kBusReverb: send into Reverb (mix 1), bus gain 0.65 after it
    double roomSize = 0.78, damping = 0.45;
    double rt60 = 0.5;           // kNoiseTail: s, below ~1 kHz
    double rt60HighRatio = 0.6;  // the highs' RT60 over the lows'
    double drrDb = 10;           // kNoiseTail: direct over reverberant energy
    double preDelayMs = 5;       // the tail starts this long after the direct sound
    uint64_t noiseSeed = 1;
    // head
    enum Head : int { kMono, kPan, kShadow, kHrtf };
    int head = kMono;
    double azimuthDeg = 0;       // + to the right
    double elevationDeg = 0;
    // EQ
    double tiltDbPerOctave = 0;
    double bellHz = 1000, bellDb = 0, bellQ = 1;
    double highpassHz = 0;       // 0: none
    double lowpassHz = 0;        // 0: none
    // others
    int others = 0;
    ChainOther other[kChainMaxOthers];
    enum Noise : int { kNoNoise, kWhite, kPink, kBrown };
    int noise = kNoNoise;
    double noiseDb = -80;        // noise RMS under the drop's peak
    // output
    double peakDbfs = -12;       // the mix's peak before the limiter
    enum Limit : int { kNoLimit, kMasterLimiter, kSoftLimit, kHardClip };
    int limit = kNoLimit;
    double driveDb = 0;          // how far the peak is pushed past the limiter's threshold
    double leadMs = 0;           // silence (or noise) before the drop's first sample
    int outputRate = 48000;
    bool sixteenBit = false;
};

// The ranges chains are drawn from.
struct ChainPrior {
    double distanceMin = 1, distanceMax = 15;   // log-uniform
    double airChance = 0.8;
    double reflectionsChance = 0.6;
    double busReverbChance = 0.35, noiseTailChance = 0.4;   // else no tail
    double rt60Min = 0.2, rt60Max = 2.0;        // log-uniform
    double drrMinDb = -12, drrMaxDb = 25;
    double sendMin = 0.02, sendMax = 0.35;      // log-uniform
    double eqChance = 0.6;
    double tiltMaxDbPerOctave = 2.5;
    double bellMaxDb = 6;
    double othersChance = 0.35;
    double otherMinDb = -40, otherMaxDb = -12;   // peak of an impact after the drop, under the drop's
    double otherMaxDecayMs = 250;
    double noiseChance = 0.5;
    double noiseMinDb = -100, noiseMaxDb = -55;  // RMS under the drop's peak (peaks stay under -40 dB);
                                                 // both less the limiter's drive
    double limitChance = 0.5;
    double driveMaxDb = 15;
    double leadMaxMs = 300;
    double sixteenBitChance = 0.5;
    double rate44Chance = 0.5;
};

// The chain drawn for index `i` of a run seeded with `seed`.
HeardChain drawChain(const ChainPrior& prior, uint64_t seed, int i);

// `pressure` (mono, `sampleRate`, the drop's sound at 1 m) heard through
// `chain`: mono samples at chain.outputRate, as long as the input plus the
// lead and a 50 ms tail.
std::vector<float> hear(const HeardChain& chain, const float* pressure, size_t count, int sampleRate);

} // namespace broaudio::reference
