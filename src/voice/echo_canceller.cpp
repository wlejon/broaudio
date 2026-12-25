#include "echo_canceller.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iterator>

namespace broaudio::voice {

namespace {

// How much of its estimate the filter keeps from block to block: the room is
// taken to change a little all the time.
constexpr float kKeep = 0.999f;
constexpr float kKeep2 = kKeep * kKeep;
constexpr float kFirstDoubt = 1.0f;
// Power per bin of a sound at -90 dBFS: below it nothing is learnt from.
constexpr float kQuiet = kFft * 1e-9f;
// Mean square of a far block that counts as sound (-60 dBFS).
constexpr float kFarSound = 1e-6f;
// A filter that takes this much off knows the delay better than EchoDelay.
constexpr float kFoundDb = 6.0f;

} // namespace

// ---------------------------------------------------------------------------
// EchoDelay
// ---------------------------------------------------------------------------

EchoDelay::EchoDelay()
{
    // 190 Hz to 6.8 kHz, in equal ratios but at least a bin each.
    const double low = 2.0, high = 73.0;
    int at = 2;
    for (int b = 0; b <= kBands; ++b) {
        const int want = static_cast<int>(std::lround(low * std::pow(high / low, static_cast<double>(b) / kBands)));
        edge_[b] = at = b == 0 ? want : std::max(at + 1, want);
    }
}

void EchoDelay::reset()
{
    std::fill(std::begin(far_), std::end(far_), Bands{});
    std::fill(std::begin(cross_), std::end(cross_), 0.0f);
    std::fill(std::begin(farEnergy_), std::end(farEnergy_), 0.0f);
    micEnergy_ = 0.0f;
    quiet_ = kLags;
    heard_ = 0;
    candidate_ = lag_ = -1;
    stable_ = 0;
    confidence_ = 0.0f;
    first_ = true;
}

void EchoDelay::features(const float* power, float* mean, bool first, Bands* out) const
{
    out->energy = 0.0f;
    for (int b = 0; b < kBands; ++b) {
        float sum = 0.0f;
        for (int k = edge_[b]; k < edge_[b + 1]; ++k) sum += power[k];
        // (The floor is -70 dBFS or so: what a quiet room does is not a cue.)
        const float level = std::log10(sum / static_cast<float>(edge_[b + 1] - edge_[b]) + 100.0f * kQuiet);
        if (first) mean[b] = level;
        mean[b] += 0.02f * (level - mean[b]);
        out->v[b] = level - mean[b];
        out->energy += out->v[b] * out->v[b];
    }
}

bool EchoDelay::update(const float* micPower, const float* farPower, bool farActive)
{
    head_ = (head_ + 1) % kLags;
    features(farPower, farMean_, first_, &far_[head_]);
    Bands mic;
    features(micPower, micMean_, first_, &mic);
    first_ = false;

    quiet_ = farActive ? 0 : std::min(quiet_ + 1, kLags);
    if (quiet_ >= kLags) return false;

    ++heard_;
    // An average at first, then the last second and a half.
    const float a = std::max(1.0f / 280.0f, 1.0f / static_cast<float>(heard_ + 1));
    micEnergy_ += a * (mic.energy - micEnergy_);
    int best = 0;
    float bestScore = -1.0f;
    float here = 0.0f;
    for (int l = 0; l < kLags; ++l) {
        const Bands& far = far_[(head_ - l + kLags) % kLags];
        float sum = 0.0f;
        for (int b = 0; b < kBands; ++b) sum += mic.v[b] * far.v[b];
        cross_[l] += a * (sum - cross_[l]);
        farEnergy_[l] += a * (far.energy - farEnergy_[l]);
        const float score = cross_[l] / std::sqrt(micEnergy_ * farEnergy_[l] + 1e-6f);
        if (score > bestScore) {
            bestScore = score;
            best = l;
        }
        if (lag_ >= 0 && std::abs(l - lag_) <= 1) here = std::max(here, score);
    }
    confidence_ = std::max(0.0f, bestScore);
    if (heard_ < 40) return false;

    if (candidate_ >= 0 && std::abs(best - candidate_) <= 1) ++stable_;
    else stable_ = 0;
    candidate_ = best;
    const bool sure = bestScore > 0.35f && stable_ >= 12;
    const bool better = lag_ < 0 || (std::abs(best - lag_) > 1 && bestScore > 1.1f * here + 0.03f);
    if (!sure || !better) return false;
    lag_ = best;
    return true;
}

// ---------------------------------------------------------------------------
// EchoCanceller
// ---------------------------------------------------------------------------

EchoCanceller::EchoCanceller()
    : xRe_(static_cast<size_t>(kHistory) * kBins), xIm_(xRe_.size()), xPower_(xRe_.size())
    , energy_(kHistory)
    , hRe_(static_cast<size_t>(kPartitions) * kBins), hIm_(hRe_.size()), unsure_(hRe_.size(), kFirstDoubt)
    , partPower_(kPartitions)
    , echoable_(kBins)
{
}

void EchoCanceller::reset()
{
    for (auto* v : {&xRe_, &xIm_, &xPower_, &energy_, &hRe_, &hIm_, &partPower_, &echoable_})
        std::fill(v->begin(), v->end(), 0.0f);
    std::fill(unsure_.begin(), unsure_.end(), kFirstDoubt);
    std::fill(std::begin(farWas_), std::end(farWas_), 0.0f);
    std::fill(std::begin(micWas_), std::end(micWas_), 0.0f);
    std::fill(std::begin(near_), std::end(near_), 0.0f);
    delay_.reset();
    head_ = offset_ = nextConstrained_ = 0;
    farActive_ = pathChanged_ = false;
    erleDb_ = 0.0f;
    micSmooth_ = errorSmooth_ = echoSmooth_ = crossSmooth_ = micLong_ = errorLong_ = 0.0f;
    alike_ = worse_ = rest_ = 0;
}

double EchoCanceller::delaySeconds() const
{
    constexpr double block = kBlock / 48000.0;
    if (erleDb_ < kFoundDb) return delay_.lag() < 0 ? 0.0 : delay_.lag() * block;
    // The partition that lets the most through, where voices are. Likeness is
    // broad for a sound whose loudness changes slowly; this is not.
    int most = 0;
    float best = -1.0f;
    for (int p = 0; p < kPartitions; ++p) {
        const float* hr = &hRe_[static_cast<size_t>(p) * kBins];
        const float* hi = &hIm_[static_cast<size_t>(p) * kBins];
        float sum = 0.0f;
        for (int k = 2; k < 73; ++k) sum += hr[k] * hr[k] + hi[k] * hi[k];
        if (sum > best) {
            best = sum;
            most = p;
        }
    }
    return (offset_ + most + 0.5) * block;
}

void EchoCanceller::process(const float* mic, const float* far, float* out)
{
    pathChanged_ = false;

    // The far sound's newest spectrum, over this block and the one before.
    head_ = (head_ + 1) % kHistory;
    std::copy_n(farWas_, kBlock, time_);
    std::copy_n(far, kBlock, time_ + kBlock);
    std::copy_n(far, kBlock, farWas_);
    float* const xr = &xRe_[static_cast<size_t>(head_) * kBins];
    float* const xi = &xIm_[static_cast<size_t>(head_) * kBins];
    float* const xp = &xPower_[static_cast<size_t>(head_) * kBins];
    fft_.forward(time_, xr, xi);
    float farEnergy = 0.0f;
    for (int i = 0; i < kBlock; ++i) farEnergy += far[i] * far[i];
    for (int k = 0; k < kBins; ++k) xp[k] = xr[k] * xr[k] + xi[k] * xi[k];
    energy_[head_] = farEnergy;

    std::copy_n(micWas_, kBlock, time_);
    std::copy_n(mic, kBlock, time_ + kBlock);
    std::copy_n(mic, kBlock, micWas_);
    fft_.forward(time_, re_, im_);
    for (int k = 0; k < kBins; ++k) micPower_[k] = re_[k] * re_[k] + im_[k] * im_[k];

    if (delay_.update(micPower_, xp, farEnergy > kFarSound * kBlock)) {
        // The filter has room for a delay that wanders; it is moved only when
        // the sound arrives before its first partition or late in it.
        const int into = delay_.lag() - offset_;
        if (into < 1 || into > 14) startAt(std::clamp(delay_.lag() - 3, 0, EchoDelay::kLags - 1));
    }

    float reach = 0.0f;
    for (int p = 0; p < kPartitions; ++p) reach = std::max(reach, energy_[slot(p)]);
    farActive_ = reach > kFarSound * kBlock;

    // The echo as the filter has it.
    std::fill(std::begin(re_), std::end(re_), 0.0f);
    std::fill(std::begin(im_), std::end(im_), 0.0f);
    for (int p = 0; p < kPartitions; ++p) {
        const int s = slot(p);
        if (energy_[s] == 0.0f && energy_[(s + kHistory - 1) % kHistory] == 0.0f) continue;
        const float *hr = hRe(p), *hi = hIm(p), *ar = xRe(s), *ai = xIm(s);
        for (int k = 0; k < kBins; ++k) {
            re_[k] += hr[k] * ar[k] - hi[k] * ai[k];
            im_[k] += hr[k] * ai[k] + hi[k] * ar[k];
        }
    }
    im_[0] = im_[kBins - 1] = 0.0f;
    fft_.inverse(re_, im_, echo_);

    float micEnergy = 0.0f, errorEnergy = 0.0f, echoEnergy = 0.0f, cross = 0.0f;
    std::fill_n(time_, kBlock, 0.0f);
    for (int i = 0; i < kBlock; ++i) {
        const float y = echo_[kBlock + i];
        const float e = mic[i] - y;
        time_[kBlock + i] = e;
        micEnergy += mic[i] * mic[i];
        errorEnergy += e * e;
        echoEnergy += y * y;
        cross += e * y;
    }
    // A filter that came out of its range (it cannot, short of a NaN handed in).
    if (!std::isfinite(errorEnergy)) {
        reset();
        std::fill_n(out, kBlock, 0.0f);
        return;
    }

    if (farActive_) {
        fft_.forward(time_, eRe_, eIm_);
        adapt();
        constrain();
    }

    // Worse than nothing: the microphone's own sound goes out.
    const bool use = errorSmooth_ <= 1.2f * micSmooth_ || errorEnergy < micEnergy;
    if (use) std::copy_n(time_ + kBlock, kBlock, out);
    else if (out != mic) std::copy_n(mic, kBlock, out);
    if (farActive_) watch(micEnergy, errorEnergy, echoEnergy, cross);

    // What can still be echoing: the far sound of the partitions, weighed by
    // how much each lets through, and until that is known by a decay like a
    // room's.
    float all = 0.0f;
    for (float p : partPower_) all += p;
    const float known = all > 0.0f ? std::clamp(erleDb_ / 10.0f, 0.0f, 0.95f) : 0.0f;
    for (float& v : echoable_) v *= 0.6f;
    float decay = 0.2f;
    for (int p = 0; p < kPartitions; ++p) {
        const float w = (1.0f - known) * decay + (all > 0.0f ? known * partPower_[p] / all : 0.0f);
        if (p >= 3) decay *= 0.8f;
        const int s = slot(p);
        if (w < 1e-5f || energy_[s] + energy_[(s + kHistory - 1) % kHistory] == 0.0f) continue;
        const float* power = xPower(s);
        for (int k = 0; k < kBins; ++k) echoable_[k] = std::max(echoable_[k], w * power[k]);
    }
}

void EchoCanceller::adapt()
{
    // What is in the error besides echo, which it is at most.
    for (int k = 0; k < kBins; ++k) {
        const float e = eRe_[k] * eRe_[k] + eIm_[k] * eIm_[k];
        near_[k] += 0.5f * (e - near_[k]);
        denom_[k] = 2.0f * near_[k] + kQuiet;
    }
    for (int p = 0; p < kPartitions; ++p) {
        const float *u = unsure(p), *x = xPower(slot(p));
        for (int k = 0; k < kBins; ++k) denom_[k] += u[k] * x[k];
    }
    for (int k = 0; k < kBins; ++k) denom_[k] = 1.0f / denom_[k];

    for (int p = 0; p < kPartitions; ++p) {
        const int s = slot(p);
        const float *ar = xRe(s), *ai = xIm(s), *x = xPower(s);
        float *hr = hRe(p), *hi = hIm(p), *u = unsure(p);
        float sum = 0.0f;
        for (int k = 0; k < kBins; ++k) {
            const float step = u[k] * denom_[k];
            hr[k] += step * (ar[k] * eRe_[k] + ai[k] * eIm_[k]);
            hi[k] += step * (ar[k] * eIm_[k] - ai[k] * eRe_[k]);
            const float h = hr[k] * hr[k] + hi[k] * hi[k];
            sum += h;
            u[k] = kKeep2 * (1.0f - 0.5f * step * x[k]) * u[k] + (1.0f - kKeep2) * h + 1e-9f;
        }
        partPower_[p] = sum;
    }
}

// A partition is a block long; steps taken in the frequency domain leave
// something in the half that has to be empty.
void EchoCanceller::constrain()
{
    float h[kFft];
    for (int n = 0; n < kConstrained; ++n) {
        const int p = nextConstrained_;
        nextConstrained_ = (nextConstrained_ + 1) % kPartitions;
        hIm(p)[0] = hIm(p)[kBins - 1] = 0.0f;
        fft_.inverse(hRe(p), hIm(p), h);
        std::fill_n(h + kBlock, kBlock, 0.0f);
        fft_.forward(h, hRe(p), hIm(p));
    }
}

void EchoCanceller::watch(float micEnergy, float errorEnergy, float echoEnergy, float cross)
{
    constexpr float a = 0.06f;                  // some 90 ms
    micSmooth_ += a * (micEnergy - micSmooth_);
    errorSmooth_ += a * (errorEnergy - errorSmooth_);
    echoSmooth_ += a * (echoEnergy - echoSmooth_);
    crossSmooth_ += a * (cross - crossSmooth_);
    if (energy_[slot(0)] > kFarSound * kBlock) {
        micLong_ += 0.01f * (micEnergy - micLong_);
        errorLong_ += 0.01f * (errorEnergy - errorLong_);
        erleDb_ = 10.0f * std::log10((micLong_ + 1e-9f) / (errorLong_ + 1e-9f));
        erleDb_ = std::clamp(erleDb_, 0.0f, 60.0f);
    }
    if (rest_ > 0) {
        --rest_;
        return;
    }

    // Sound from here has nothing to do with the estimate; the remainder of a
    // wrong estimate does.
    const bool alike = echoSmooth_ > 1e-6f * kBlock && std::fabs(crossSmooth_) > 0.35f * echoSmooth_ &&
                       errorSmooth_ > 0.1f * micSmooth_;
    alike_ = alike ? alike_ + 1 : 0;
    worse_ = errorSmooth_ > 1.5f * micSmooth_ ? worse_ + 1 : 0;
    if (worse_ >= 10) {
        for (float& v : hRe_) v *= 0.5f;
        for (float& v : hIm_) v *= 0.5f;
        doubt(2.0f);
    } else if (alike_ >= 14) {
        doubt(0.5f);
    }
}

void EchoCanceller::doubt(float share)
{
    // As unsure as the estimate is large, over all partitions: a longer way
    // moves the energy to others.
    float all = 0.0f;
    for (float p : partPower_) all += p;
    const float mean = share * all / static_cast<float>(kPartitions * kBins);
    for (int p = 0; p < kPartitions; ++p) {
        const float own = share * partPower_[p] / kBins;
        float* u = unsure(p);
        for (int k = 0; k < kBins; ++k) u[k] = std::max(u[k], own + mean);
    }
    pathChanged_ = true;
    alike_ = worse_ = 0;
    rest_ = 60;
}

// Begins the filter at another delay; what it learnt moves along where the
// two overlap.
void EchoCanceller::startAt(int offset)
{
    const int by = offset - offset_;
    if (by == 0) return;
    offset_ = offset;
    const auto move = [&](std::vector<float>& v, float fresh) {
        if (std::abs(by) >= kPartitions) {
            std::fill(v.begin(), v.end(), fresh);
        } else if (by > 0) {
            std::copy(v.begin() + static_cast<ptrdiff_t>(by) * kBins, v.end(), v.begin());
            std::fill(v.end() - static_cast<ptrdiff_t>(by) * kBins, v.end(), fresh);
        } else {
            std::copy_backward(v.begin(), v.end() + static_cast<ptrdiff_t>(by) * kBins, v.end());
            std::fill(v.begin(), v.begin() - static_cast<ptrdiff_t>(by) * kBins, fresh);
        }
    };
    move(hRe_, 0.0f);
    move(hIm_, 0.0f);
    move(unsure_, kFirstDoubt);
    for (int p = 0; p < kPartitions; ++p) {
        float sum = 0.0f;
        for (int k = 0; k < kBins; ++k) sum += hRe(p)[k] * hRe(p)[k] + hIm(p)[k] * hIm(p)[k];
        partPower_[p] = sum;
    }
    // What was learnt before this was learnt from sound that could not have
    // been its echo.
    for (float& u : unsure_) u = std::max(u, 0.1f * kFirstDoubt);
    pathChanged_ = true;
    rest_ = 60;
}

} // namespace broaudio::voice
