#include "broaudio/codec/aac_decoder.h"

#include "aac_channel.h"
#include "aac_sbr.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace broaudio {

namespace {

using namespace aac;

enum ElementType { kSingle, kPair, kCoupling, kLow, kData, kProgram, kFill, kEnd };

constexpr int kRates[13] = {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350};

/// Where an element's channels go. `tag` -1: the next of its type.
struct Slot {
    int type = kSingle, tag = -1;
    int to[2] = {0, 0};
};

struct Config {
    int object = 0, rate = 0, rateIndex = 4;
    std::vector<Slot> slots;
    int channels = 0;
    enum Said { kUnsaid, kNo, kYes };
    Said sbr = kUnsaid, ps = kUnsaid;
    bool halved = false;   // the bands SBR adds are within the rate there is
};

int readObject(Bits& in)
{
    const int type = static_cast<int>(in.get(5));
    return type == 31 ? 32 + static_cast<int>(in.get(6)) : type;
}

int readRate(Bits& in)
{
    const uint32_t i = in.get(4);
    return i == 15 ? static_cast<int>(in.get(24)) : i < 13 ? kRates[i] : 0;
}

/// The slots of a channelConfiguration, in the order its elements come.
bool standard(int number, Config& c)
{
    const Slot centre{kSingle, -1, {2, 0}}, front{kPair, -1, {0, 1}};
    switch (number) {
        case 1: c.slots = {{kSingle, -1, {0, 0}}}; break;
        case 2: c.slots = {front}; break;
        case 3: c.slots = {centre, front}; break;
        case 4: c.slots = {centre, front, {kSingle, -1, {3, 0}}}; break;
        case 5: c.slots = {centre, front, {kPair, -1, {3, 4}}}; break;
        case 6: c.slots = {centre, front, {kPair, -1, {4, 5}}, {kLow, -1, {3, 0}}}; break;
        case 7: case 12:
            c.slots = {centre, front, {kPair, -1, {6, 7}}, {kPair, -1, {4, 5}}, {kLow, -1, {3, 0}}}; break;
        case 11: c.slots = {centre, front, {kPair, -1, {5, 6}}, {kSingle, -1, {4, 0}}, {kLow, -1, {3, 0}}}; break;
        default: return false;
    }
    c.channels = 0;
    for (const Slot& s : c.slots) c.channels += s.type == kPair ? 2 : 1;
    return true;
}

/// program_config_element, from after its tag: a layout spelt out.
bool spelt(Bits& in, Config& c)
{
    in.skip(2 + 4);
    const int front = static_cast<int>(in.get(4)), side = static_cast<int>(in.get(4)), back = static_cast<int>(in.get(4)),
              low = static_cast<int>(in.get(2)), data = static_cast<int>(in.get(3)), coupling = static_cast<int>(in.get(4));
    if (in.flag()) in.skip(4);
    if (in.flag()) in.skip(4);
    if (in.flag()) in.skip(3);
    const auto read = [&](int n, bool sized) {
        std::vector<Slot> some;
        for (int i = 0; i < n; ++i) {
            const int type = sized ? static_cast<int>(in.get(1)) : static_cast<int>(kLow);
            some.push_back({type, static_cast<int>(in.get(4)), {0, 0}});
        }
        return some;
    };
    std::vector<Slot> fronts = read(front, true), sides = read(side, true), backs = read(back, true), lows = read(low, false);
    in.skip(static_cast<size_t>(4 * data + 5 * coupling));
    in.align();
    const size_t end = in.get(8), remarks = in.at();
    // Which are above the ears is told in the remarks, after a mark. They go last.
    std::vector<Slot> raised;
    if (end && in.get(8) == 0xac)
        for (std::vector<Slot>* some : {&fronts, &sides, &backs}) {
            std::vector<Slot> level;
            for (const Slot& s : *some) (in.get(2) == 1 ? raised : level).push_back(s);
            *some = std::move(level);
        }
    if (in.at() > remarks + 8 * end) return false;
    in.skip(remarks + 8 * end - in.at());
    // The front comes from its middle outwards, so its last pair is left and right.
    std::vector<Slot> slots;
    int next = 0;
    const auto place = [&](Slot s) {
        s.to[0] = next++;
        if (s.type == kPair) s.to[1] = next++;
        slots.push_back(s);
    };
    const auto placeAll = [&](const std::vector<Slot>& some, int type, size_t except) {
        for (size_t i = 0; i < some.size(); ++i)
            if (some[i].type == type && i != except) place(some[i]);
    };
    size_t outer = fronts.size();
    for (size_t i = 0; i < fronts.size(); ++i)
        if (fronts[i].type == kPair) outer = i;
    if (outer < fronts.size()) place(fronts[outer]);
    placeAll(fronts, kSingle, outer);
    placeAll(lows, kLow, lows.size());
    placeAll(backs, kPair, backs.size());
    placeAll(fronts, kPair, outer);
    placeAll(backs, kSingle, backs.size());
    placeAll(sides, kPair, sides.size());
    placeAll(sides, kSingle, sides.size());
    placeAll(raised, kPair, raised.size());
    placeAll(raised, kSingle, raised.size());
    if (in.over() || next == 0 || next > 48) return false;
    c.slots = std::move(slots);
    c.channels = next;
    return true;
}

bool parse(const uint8_t* data, size_t size, Config& c, std::string& error)
{
    Bits in(data, size);
    c.object = readObject(in);
    c.rate = readRate(in);
    const int layout = static_cast<int>(in.get(4));
    if (c.object == 5 || c.object == 29) {
        c.sbr = Config::kYes;
        if (c.object == 29) c.ps = Config::kYes;
        c.halved = readRate(in) == c.rate;
        c.object = readObject(in);
    }
    if (in.over() || c.rate <= 0) {
        error = "its AAC configuration is damaged";
        return false;
    }
    if (c.object != 2) {
        const char* name = c.object == 1 ? "Main" : c.object == 3 ? "SSR" : c.object == 4 ? "LTP" : c.object == 42 ? "USAC (xHE-AAC)"
                         : c.object == 23 || c.object == 39 ? "low delay" : nullptr;
        error = name ? std::string("AAC's ") + name + " profile is not one broaudio decodes"
                     : "MPEG-4 audio of type " + std::to_string(c.object) + " is not AAC";
        return false;
    }
    if (in.flag()) {
        error = "AAC in frames of 960 samples is not decoded";
        return false;
    }
    if (in.flag()) in.skip(14);
    in.skip(1);
    if (layout ? !standard(layout, c) : !(in.skip(4), spelt(in, c))) {
        error = "AAC's channel layout " + std::to_string(layout) + " is not known";
        return false;
    }
    // What came later is told where older decoders do not look.
    if (c.sbr == Config::kUnsaid && in.left() >= 16 && in.get(11) == 0x2b7 && readObject(in) == 5) {
        c.sbr = in.flag() ? Config::kYes : Config::kNo;
        if (c.sbr == Config::kYes) {
            c.halved = readRate(in) == c.rate;
            if (in.left() >= 12 && in.get(11) == 0x548) c.ps = in.flag() ? Config::kYes : Config::kNo;
        }
    }
    for (int i = 1; i < 13; ++i)
        if (std::abs(kRates[i] - c.rate) < std::abs(kRates[c.rateIndex] - c.rate)) c.rateIndex = i;
    if (std::abs(kRates[0] - c.rate) < std::abs(kRates[c.rateIndex] - c.rate)) c.rateIndex = 0;
    return true;
}

class Decoder final : public AacDecoder {
public:
    explicit Decoder(Config config) : config_(std::move(config)), parts_(config_.slots.size())
    {
        for (size_t i = 0; i < parts_.size(); ++i) {
            const bool pair = config_.slots[i].type == kPair;
            parts_[i].channel = std::make_unique<Channel[]>(pair ? 2 : 1);
            parts_[i].low = config_.slots[i].type == kLow;
            parts_[i].sbr = std::make_unique<Sbr>(config_.rate, pair, config_.halved);
        }
        replicated_ = config_.sbr == Config::kYes;
        // A channel that may become two is two from the start.
        widened_ = replicated_ && config_.channels == 1 && config_.ps != Config::kNo;
    }

    int sampleRate() const override { return replicated_ && !config_.halved ? 2 * config_.rate : config_.rate; }
    int channels() const override { return widened_ ? 2 : config_.channels; }

    void reset() override
    {
        packet_ = 0;
        for (Part& p : parts_) {
            p.channel[0].filterbank.reset();
            if (p.pair) p.channel[1].filterbank.reset();
            p.sbr->reset();
        }
        for (Coupling& c : couplings_) c.channel->filterbank.reset();
    }

    bool decode(const uint8_t* packet, size_t size, std::vector<float>& out) override
    {
        for (Part& p : parts_) p.here = p.lone = false;
        for (Coupling& c : couplings_) c.here = false;
        // The noise is the packet's own, the same however one came to it, but
        // goes on where the same packet comes again.
        uint32_t own = 2166136261u;
        for (size_t i = 0; i < size; ++i) own = (own ^ packet[i]) * 16777619u;
        if (own != packet_) seed_ = packet_ = own;
        Bits in(packet, size);
        if (!read(in)) return false;

        for (Coupling& c : couplings_)
            if (c.here) c.channel->shape();
        for (size_t i = 0; i < parts_.size(); ++i) {
            Part& p = parts_[i];
            if (!p.here) continue;
            const size_t count = p.pair ? 2 : 1;
            couple(i, p, Coupling::kBeforeShaping, nullptr);
            for (size_t c = 0; c < count; ++c) p.channel[c].shape();
            couple(i, p, Coupling::kBetween, nullptr);
            // Far past what any sound has, it is damage, and would stay in the filters.
            for (size_t c = 0; c < count; ++c)
                for (const float x : p.channel[c].spectrum)
                    if (!(std::abs(x) < 1e9f)) return false;
        }

        if (!begun_) {
            begun_ = true;
            for (const Part& p : parts_)
                if (config_.sbr == Config::kUnsaid && p.replicated) replicated_ = true;
            widened_ = replicated_ && config_.channels == 1 && config_.ps != Config::kNo;
        }

        const size_t frames = replicated_ && !config_.halved ? 2048 : 1024, width = static_cast<size_t>(channels()), at = out.size();
        out.resize(at + frames * width, 0.0f);
        for (Coupling& c : couplings_) {
            if (!c.here || c.point != Coupling::kAfter) continue;
            c.channel->synthesize(c.sound);
        }
        for (size_t i = 0; i < parts_.size(); ++i) {
            Part& p = parts_[i];
            if (!p.here) continue;
            const int count = p.pair ? 2 : 1;
            float core[2][1024], sound[2][2048];
            for (int c = 0; c < count; ++c) p.channel[static_cast<size_t>(c)].synthesize(core[c]);
            couple(i, p, Coupling::kAfter, core);
            if (p.lone) std::copy(core[0], core[0] + 1024, core[1]);
            const float* from[2] = {core[0], core[1]};
            if (replicated_) {
                const bool two = p.pair || widened_;
                p.sbr->apply(from, sound[0], two ? sound[1] : nullptr);
                from[0] = sound[0];
                from[1] = sound[1];
            }
            for (int c = 0; c < (widened_ ? 2 : count); ++c) {
                float* to = out.data() + at + (widened_ ? c : config_.slots[i].to[c]);
                for (size_t s = 0; s < frames; ++s) to[s * width] = from[c][s] * (1.0f / 32768.0f);
            }
        }
        return true;
    }

private:
    struct Part {
        std::unique_ptr<Channel[]> channel;
        std::unique_ptr<Sbr> sbr;
        bool pair = false, low = false;
        bool here = false;         // in this packet
        bool replicated = false;   // it has had SBR data
        bool lone = false;         // a pair that came as a single channel
        int tag = 0;
    };

    /// A channel that is added to others (coupling_channel_element).
    struct Coupling {
        enum Point { kBeforeShaping, kBetween, kAfter };
        struct Target {
            int type = 0, tag = 0, list[2] = {-1, -1};   // which gains each channel takes it at; -1: none
        };
        int tag = 0;
        bool here = false;
        Point point = kBeforeShaping;
        int targets = 0;
        Target target[8];
        float gain[17][8][64];
        float whole[17];           // the one gain of a list of a sound's
        std::unique_ptr<Channel> channel = std::make_unique<Channel>();
        float sound[1024];
    };

    Part* next(int type, int tag)
    {
        for (size_t i = 0; i < parts_.size(); ++i) {
            const Slot& s = config_.slots[i];
            if (parts_[i].here || s.type != type || (s.tag >= 0 && s.tag != tag)) continue;
            parts_[i].here = true;
            parts_[i].pair = type == kPair;
            parts_[i].tag = tag;
            return &parts_[i];
        }
        // Mono in a stream that said it was a pair is heard on both sides.
        if (type == kSingle && parts_.size() == 1 && config_.slots[0].type == kPair && !parts_[0].here) {
            Part& p = parts_[0];
            p.here = p.pair = p.lone = true;
            p.tag = tag;
            Channel& other = p.channel[1];
            std::fill(other.spectrum, other.spectrum + 1024, 0.0f);
            other.layout = {};
            other.clearShaping();
            return &p;
        }
        return nullptr;
    }

    /// raw_data_block.
    bool read(Bits& in)
    {
        Part* last = nullptr;
        while (in.left() >= 3) {
            const int type = static_cast<int>(in.get(3));
            if (type == kEnd) return true;
            const int tag = type == kFill ? 0 : static_cast<int>(in.get(4));
            switch (type) {
                case kSingle: case kLow:
                    last = next(type, tag);
                    if (!last || !last->channel[0].parse(in, config_.rateIndex, false)) return false;
                    last->channel[0].fillNoise(seed_);
                    break;
                case kPair:
                    last = next(type, tag);
                    if (!last || !readPair(in, last->channel[0], last->channel[1])) return false;
                    break;
                case kCoupling:
                    if (!readCoupling(in, tag)) return false;
                    break;
                case kData: {
                    const bool align = in.flag();
                    size_t n = in.get(8);
                    if (n == 255) n += in.get(8);
                    if (align) in.align();
                    in.skip(8 * n);
                    break;
                }
                case kProgram: {
                    Config ignored;
                    if (!spelt(in, ignored)) return false;
                    break;
                }
                case kFill: {
                    size_t n = in.get(4);
                    if (n == 15) n += in.get(8) - 1;
                    const size_t end = in.at() + 8 * n;
                    if (n && !in.over()) {
                        const uint32_t kind = in.get(4);
                        if ((kind == 13 || kind == 14) && last && !last->low && config_.sbr != Config::kNo && in.left() >= 8 * n - 4) {
                            last->sbr->read(in, 8 * n - 4, kind == 14);
                            last->replicated = true;
                        }
                    }
                    in.skip(end - in.at());
                    break;
                }
                default: return false;
            }
        }
        return last != nullptr;   // some encoders leave the end mark out
    }

    bool readPair(Bits& in, Channel& left, Channel& right)
    {
        const bool common = in.flag();
        bool mask[8][64] = {};
        uint32_t how = 0;
        if (common) {
            if (!left.layout.parse(in, config_.rateIndex)) return false;
            right.layout = left.layout;
            how = in.get(2);
            if (how == 3) return false;
            if (how == 1)
                for (int g = 0; g < left.layout.groups; ++g)
                    for (int band = 0; band < left.layout.maxBand; ++band) mask[g][band] = in.flag();
        }
        if (!left.parse(in, config_.rateIndex, common) || !right.parse(in, config_.rateIndex, common)) return false;
        if (common) {
            part(left, right, mask, how == 2, seed_);
        } else {
            left.fillNoise(seed_);
            right.fillNoise(seed_);
        }
        return true;
    }

    bool readCoupling(Bits& in, int tag)
    {
        auto at = std::find_if(couplings_.begin(), couplings_.end(), [&](const Coupling& c) { return c.tag == tag; });
        if (at == couplings_.end()) at = couplings_.insert(couplings_.end(), Coupling{});
        Coupling& c = *at;
        c.tag = tag;
        const bool alone = in.flag();
        c.targets = static_cast<int>(in.get(3)) + 1;
        int lists = 0;
        for (int i = 0; i < c.targets; ++i) {
            Coupling::Target& t = c.target[i];
            t.type = in.flag() ? kPair : kSingle;
            t.tag = static_cast<int>(in.get(4));
            const int which = t.type == kPair ? static_cast<int>(in.get(2)) : 2;   // 2 left, 1 right, 3 each its own, 0 both alike
            t.list[0] = which == 1 ? -1 : lists;
            t.list[1] = which == 2 ? -1 : which == 3 ? lists + 1 : lists;
            lists += which == 3 ? 2 : 1;
        }
        const bool late = in.flag();
        c.point = alone ? Coupling::kAfter : late ? Coupling::kBetween : Coupling::kBeforeShaping;
        const bool isSigned = in.flag();
        const float step = std::exp2(-0.125f * static_cast<float>(1 << in.get(2)));
        Channel& ch = *c.channel;
        if (!ch.parse(in, config_.rateIndex, false)) return false;
        ch.fillNoise(seed_);
        for (int l = 0; l < lists; ++l) {
            bool common = l == 0;
            float gain = 1;
            if (l && (alone || in.flag())) {
                const int v = coreCodes(0).read(in);
                if (v == Codes::none) return false;
                gain = std::pow(step, static_cast<float>(v - 60));
                common = true;
            }
            int sum = 0;
            for (int g = 0; g < ch.layout.groups; ++g)
                for (int band = 0; band < ch.layout.maxBand; ++band) {
                    // An empty band has no gain. Its shaping may have put something
                    // there, which stays out.
                    const bool empty = ch.kind[g][band] == kZero;
                    if (!common && !empty) {
                        const int v = coreCodes(0).read(in);
                        if (v == Codes::none) return false;
                        sum += v - 60;
                        gain = isSigned ? std::pow(step, static_cast<float>(sum >> 1)) * (sum & 1 ? -1.0f : 1.0f)
                                        : std::pow(step, static_cast<float>(sum));
                    }
                    c.gain[l][g][band] = empty ? 0.0f : gain;
                }
            c.whole[l] = gain;
        }
        c.here = !in.over();
        return c.here;
    }

    /// What is coupled to a part at this point of the way, added to its
    /// spectrum, or to its sound.
    void couple(size_t index, Part& p, Coupling::Point point, float (*core)[1024])
    {
        for (const Coupling& c : couplings_) {
            if (!c.here || c.point != point) continue;
            for (int i = 0; i < c.targets; ++i) {
                const Coupling::Target& t = c.target[i];
                if (t.type != config_.slots[index].type || t.tag != p.tag) continue;
                for (int side = 0; side < (p.pair ? 2 : 1); ++side) {
                    if (t.list[side] < 0) continue;
                    const auto& gain = c.gain[t.list[side]];
                    if (point == Coupling::kAfter) {
                        for (int s = 0; s < 1024; ++s) core[side][s] += c.whole[t.list[side]] * c.sound[s];
                        continue;
                    }
                    const Layout& from = c.channel->layout;
                    float* to = p.channel[static_cast<size_t>(side)].spectrum;
                    int base = 0;
                    for (int g = 0; g < from.groups; base += from.groupLength[g++])
                        for (int band = 0; band < from.maxBand; ++band)
                            for (int w = 128 * base; w < 128 * (base + from.groupLength[g]); w += 128)
                                for (int k = w + from.bands->edge[band]; k < w + from.bands->edge[band + 1]; ++k)
                                    to[k] += gain[g][band] * c.channel->spectrum[k];
                }
            }
        }
    }

    Config config_;
    std::vector<Part> parts_;          // beside config_.slots
    std::vector<Coupling> couplings_;
    uint32_t seed_ = 1, packet_ = 0;   // of the noise, and what tells the last packet from others
    bool begun_ = false, replicated_ = false, widened_ = false;
};

} // namespace

std::unique_ptr<AacDecoder> AacDecoder::create(const uint8_t* config, size_t size, std::string* error)
{
    Config c;
    std::string why;
    if (!config || size < 2 || !parse(config, size, c, why)) {
        if (error) *error = why.empty() ? "it has no AAC configuration" : why;
        return nullptr;
    }
    return std::make_unique<Decoder>(std::move(c));
}

} // namespace broaudio
