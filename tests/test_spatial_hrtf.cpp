#include "test_harness.h"
#include "broaudio/engine.h"
#include <algorithm>
#include <cmath>
#include <vector>

using namespace broaudio;

namespace {

int findOnsetFrame(const std::vector<float>& stereo, int ch) {
    const int n = static_cast<int>(stereo.size()) / 2;
    float peak = 0.0f;
    for (int i = 0; i < n; ++i) {
        peak = std::max(peak, std::fabs(stereo[static_cast<size_t>(i) * 2 + ch]));
    }
    if (peak < 1e-5f) return -1;
    const float thresh = peak * 0.2f;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(stereo[static_cast<size_t>(i) * 2 + ch]) >= thresh) return i;
    }
    return -1;
}

float dftMagAtHz(const std::vector<float>& stereo, int ch, int startFrame, int len,
                 float freqHz, int sr) {
    double re = 0.0, im = 0.0;
    const double w = 6.283185307179586 * static_cast<double>(freqHz) / static_cast<double>(sr);
    for (int i = 0; i < len; ++i) {
        const float x = stereo[static_cast<size_t>(startFrame + i) * 2 + ch];
        re += x * std::cos(w * i);
        im -= x * std::sin(w * i);
    }
    return static_cast<float>(std::sqrt(re * re + im * im));
}

struct RenderedClick {
    std::vector<float> stereo;
    int sampleRate = 44100;
};

RenderedClick renderSpatialClick(float sx, float sy, float sz,
                                 bool engineHrtf, int pbHrtfOverride,
                                 bool headModelOn = true) {
    Engine engine;
    engine.initHeadless();
    const int sr = engine.sampleRate();
    engine.setMasterGain(1.0f);
    engine.setHeadModelEnabled(headModelOn);
    engine.setSpatialPanningModel(engineHrtf);
    engine.setListenerPosition(0.0f, 0.0f, 0.0f);
    engine.setListenerOrientation(0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f);

    std::vector<float> click(2048, 0.0f);
    click[64] = 1.0f;
    int clipId = engine.createClip(click.data(), static_cast<int>(click.size()), 1);
    int pb = engine.playClip(clipId, 1.0f, false);
    engine.setPlaybackSpatialEnabled(pb, true);
    engine.setPlaybackSpatialPosition(pb, sx, sy, sz);
    engine.setPlaybackSpatialRefDistance(pb, 5.0f);
    engine.setPlaybackSpatialHrtf(pb, pbHrtfOverride);

    engine.startRecording(2, 2.0);
    constexpr int kBlock = 128;
    constexpr int kTotal = 2048;
    for (int off = 0; off < kTotal; off += kBlock) {
        engine.renderBlock(kBlock);
    }
    engine.stopRecording();
    RenderedClick rc;
    rc.stereo = engine.getRecordBuffer();
    rc.sampleRate = sr;
    engine.shutdown();
    return rc;
}

} // namespace

TEST(hrtf_woodworth_itd_lateral) {
    // Hard right (+X): far ear is Left -> Left onset lags Right by ~0.656 ms
    auto outR = renderSpatialClick(5.0f, 0.0f, 0.0f, true, -1);
    int onL = findOnsetFrame(outR.stereo, 0);
    int onR = findOnsetFrame(outR.stereo, 1);
    ASSERT_GT(onL, 0);
    ASSERT_GT(onR, 0);
    float itdMsR = static_cast<float>(onL - onR) * 1000.0f / static_cast<float>(outR.sampleRate);
    ASSERT_GT(itdMsR, 0.50f);
    ASSERT_LT(itdMsR, 0.78f);

    // Hard left (-X): far ear is Right -> Right onset lags Left symmetrically
    auto outL = renderSpatialClick(-5.0f, 0.0f, 0.0f, true, -1);
    int onL2 = findOnsetFrame(outL.stereo, 0);
    int onR2 = findOnsetFrame(outL.stereo, 1);
    ASSERT_GT(onL2, 0);
    ASSERT_GT(onR2, 0);
    float itdMsL = static_cast<float>(onR2 - onL2) * 1000.0f / static_cast<float>(outL.sampleRate);
    ASSERT_GT(itdMsL, 0.50f);
    ASSERT_LT(itdMsL, 0.78f);

    // Equalpower mode: zero ITD lag between ears
    auto outEq = renderSpatialClick(5.0f, 0.0f, 0.0f, false, -1);
    int eqL = findOnsetFrame(outEq.stereo, 0);
    int eqR = findOnsetFrame(outEq.stereo, 1);
    ASSERT_GT(eqL, 0);
    ASSERT_GT(eqR, 0);
    ASSERT_LT(std::abs(eqL - eqR), 3);
    PASS();
}

TEST(hrtf_pinna_elevation_notch_shift) {
    // Isolate pinna notch without one-pole head-shadow lowpass skewing spectral slope.
    auto above = renderSpatialClick(0.0f, 5.0f, 0.0f, true, -1, false);
    auto below = renderSpatialClick(0.0f, -5.0f, 0.0f, true, -1, false);

    auto findNotchHz = [](const RenderedClick& rc) {
        float bestFreq = 0.0f;
        float minMag = 1e9f;
        for (float f = 4500.0f; f <= 14500.0f; f += 100.0f) {
            float m = dftMagAtHz(rc.stereo, 0, 32, 512, f, rc.sampleRate);
            if (m < minMag) {
                minMag = m;
                bestFreq = f;
            }
        }
        return bestFreq;
    };

    float fAbove = findNotchHz(above);
    float fBelow = findNotchHz(below);
    ASSERT_GT(fAbove - fBelow, 2000.0f);
    ASSERT_GT(fAbove, 10000.0f);
    ASSERT_LT(fBelow, 7500.0f);
    PASS();
}

TEST(hrtf_front_back_concha_presence) {
    auto front = renderSpatialClick(0.0f, 0.0f, -5.0f, true, -1, false);
    auto behind = renderSpatialClick(0.0f, 0.0f, 5.0f, true, -1, false);
    float magFront = dftMagAtHz(front.stereo, 0, 32, 512, 4200.0f, front.sampleRate);
    float magBehind = dftMagAtHz(behind.stereo, 0, 32, 512, 4200.0f, behind.sampleRate);
    ASSERT_GT(magFront, magBehind * 1.4f);
    PASS();
}

TEST(hrtf_per_playback_override) {
    // Engine HRTF off, playback override on -> ITD present
    auto forceOn = renderSpatialClick(5.0f, 0.0f, 0.0f, false, 1);
    int onL = findOnsetFrame(forceOn.stereo, 0);
    int onR = findOnsetFrame(forceOn.stereo, 1);
    float itdOn = static_cast<float>(onL - onR) * 1000.0f / static_cast<float>(forceOn.sampleRate);
    ASSERT_GT(itdOn, 0.50f);

    // Engine HRTF on, playback override off -> no ITD
    auto forceOff = renderSpatialClick(5.0f, 0.0f, 0.0f, true, 0);
    int offL = findOnsetFrame(forceOff.stereo, 0);
    int offR = findOnsetFrame(forceOff.stereo, 1);
    ASSERT_LT(std::abs(offL - offR), 3);
    PASS();
}

int main() { return runAllTests(); }
