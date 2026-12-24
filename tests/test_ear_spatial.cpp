#include "test_harness.h"
#include "broaudio/ear/spatial.h"
#include "broaudio/engine.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

using namespace broaudio;

namespace {

// Deterministic broadband pseudo-random noise (slightly pink-tilted via 1-pole
// so energy spans low-mid and high bands like natural real-world sounds).
std::vector<float> makeBroadbandNoise(int frames, uint32_t seed) {
    std::vector<float> out(static_cast<size_t>(frames), 0.0f);
    uint32_t s = seed;
    float lp = 0.0f;
    for (int i = 0; i < frames; ++i) {
        s = s * 1664525u + 1013904223u;
        const float w = (static_cast<float>(s >> 8) / 8388608.0f) - 1.0f;
        lp = 0.65f * lp + 0.35f * w;
        out[static_cast<size_t>(i)] = 0.6f * lp + 0.4f * w;
    }
    return out;
}

struct RenderedStereo {
    std::vector<float> stereo;
    int sampleRate = 44100;
};

RenderedStereo renderSpatialNoise(double azimuthDeg, bool hrtf, float occlusion = 0.0f,
                                  int frames = 16384, bool headModel = true, float lowpassHz = 0.0f) {
    Engine engine;
    engine.initHeadless();
    const int sr = engine.sampleRate();
    engine.setMasterGain(1.0f);
    engine.setHeadModelEnabled(headModel);
    engine.setSpatialPanningModel(hrtf);
    engine.setListenerPosition(0.0f, 0.0f, 0.0f);
    engine.setListenerOrientation(0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f);

    auto noise = makeBroadbandNoise(frames, 0x12345678u);
    if (lowpassHz > 0.0f) {
        const float k = 1.0f - std::exp(-6.2831853f * lowpassHz / static_cast<float>(sr));
        for (int pass = 0; pass < 3; ++pass) {
            float z = 0.0f;
            for (float& v : noise) v = z += k * (v - z);
        }
    }
    const int clipId = engine.createClip(noise.data(), frames, 1);
    const int pb = engine.playClip(clipId, 0.9f, false);
    const double rad = azimuthDeg * (std::numbers::pi / 180.0);
    const float dist = 4.0f;
    const float sx = static_cast<float>(std::sin(rad) * dist);
    const float sz = static_cast<float>(-std::cos(rad) * dist);
    engine.setPlaybackSpatialEnabled(pb, true);
    engine.setPlaybackSpatialPosition(pb, sx, 0.0f, sz);
    engine.setPlaybackSpatialRefDistance(pb, 4.0f);
    engine.setPlaybackSpatialOcclusion(pb, occlusion);

    engine.startRecording(2, 2.0);
    constexpr int kBlock = 128;
    for (int off = 0; off < frames; off += kBlock) {
        engine.renderBlock(kBlock);
    }
    engine.stopRecording();

    RenderedStereo out;
    out.stereo = engine.getRecordBuffer();
    out.sampleRate = sr;
    engine.shutdown();
    return out;
}

} // namespace

TEST(ear_spatial_hrtf_azimuth_sweep) {
    const double angles[] = {-75.0, -35.0, 0.0, 35.0, 75.0};
    for (double deg : angles) {
        const auto rec = renderSpatialNoise(deg, true, 0.0f, 16384, true);
        const size_t n = rec.stereo.size() / 2;
        // Skip first 512 frames (filter / ramp settle)
        const size_t skip = 512;
        const auto m = ear::analyzeSpatial(rec.stereo.data() + skip * 2, n - skip, 2, rec.sampleRate);

        ASSERT_EQ(m.channels, 2);
        ASSERT_EQ(m.sampleRate, rec.sampleRate);
        ASSERT_GT(m.iacc, 0.85);
        ASSERT_NEAR(m.azimuthDeg, deg, 6.0);
        ASSERT_GT(m.azimuthConfidence, 0.70);

        if (deg > 20.0) {
            ASSERT_GT(m.itdSec, 0.0001);
            ASSERT_GT(m.ildDb, 1.0);
            ASSERT_GT(m.combLossDb, std::fabs(deg) < 50.0 ? 0.5 : 0.25);
        } else if (deg < -20.0) {
            ASSERT_LT(m.itdSec, -0.0001);
            ASSERT_LT(m.ildDb, -1.0);
            ASSERT_GT(m.combLossDb, std::fabs(deg) < 50.0 ? 0.5 : 0.25);
        } else {
            ASSERT_NEAR(m.itdSec, 0.0, 0.00005);
            ASSERT_NEAR(m.ildDb, 0.0, 0.5);
            ASSERT_LT(m.combLossDb, 0.25);
        }
    }
    PASS();
}

// A head is no shade to a low sound: placed by its times, level at both ears.
TEST(ear_spatial_hrtf_low_sounds) {
    for (double deg : {-60.0, -30.0, 30.0, 60.0}) {
        const auto rec = renderSpatialNoise(deg, true, 0.0f, 32768, true, 120.0f);
        const size_t n = rec.stereo.size() / 2, skip = 512;
        const auto low = ear::analyzeSpatial(rec.stereo.data() + skip * 2, n - skip, 2, rec.sampleRate);
        ASSERT_LT(std::fabs(low.ildDb), 3.0);
        ASSERT_NEAR(low.azimuthDeg, deg, 12.0);

        const auto full = renderSpatialNoise(deg, true);
        const auto high = ear::analyzeSpatial(full.stereo.data() + skip * 2, full.stereo.size() / 2 - skip, 2, rec.sampleRate);
        ASSERT_GT(std::fabs(high.ildHighDb), 6.0);
        ASSERT_GT(std::fabs(low.itdSec), std::fabs(high.itdSec) * 1.15);
    }
    PASS();
}

TEST(ear_spatial_equalpower_ild_fallback) {
    const auto rec = renderSpatialNoise(45.0, false, 0.0f, 16384, true);
    const size_t skip = 512;
    const size_t n = rec.stereo.size() / 2;
    const auto m = ear::analyzeSpatial(rec.stereo.data() + skip * 2, n - skip, 2, rec.sampleRate);

    ASSERT_NEAR(m.itdSec, 0.0, 0.00005);
    ASSERT_GT(m.ildDb, 3.0);
    ASSERT_GT(m.azimuthDeg, 15.0);
    ASSERT_GT(m.iacc, 0.85);
    PASS();
}

TEST(ear_spatial_uncorrelated_noise) {
    const int sr = 44100;
    const int frames = 16384;
    const auto left = makeBroadbandNoise(frames, 0x11111111u);
    const auto right = makeBroadbandNoise(frames, 0x99999999u);
    std::vector<float> inter(static_cast<size_t>(frames) * 2);
    for (int i = 0; i < frames; ++i) {
        inter[static_cast<size_t>(i) * 2] = left[static_cast<size_t>(i)];
        inter[static_cast<size_t>(i) * 2 + 1] = right[static_cast<size_t>(i)];
    }
    const auto m = ear::analyzeSpatial(inter.data(), static_cast<size_t>(frames), 2, sr);
    ASSERT_LT(m.iacc, 0.35);
    ASSERT_LT(m.azimuthConfidence, 0.35);
    PASS();
}

TEST(ear_spatial_occlusion_darkens_aligned_centroid) {
    const auto clearRec = renderSpatialNoise(35.0, true, 0.0f, 16384, true);
    const auto occRec = renderSpatialNoise(35.0, true, 0.92f, 16384, true);
    const size_t skip = 512;
    const auto mClear = ear::analyzeSpatial(clearRec.stereo.data() + skip * 2,
                                            clearRec.stereo.size() / 2 - skip, 2, clearRec.sampleRate);
    const auto mOcc = ear::analyzeSpatial(occRec.stereo.data() + skip * 2,
                                          occRec.stereo.size() / 2 - skip, 2, occRec.sampleRate);

    ASSERT_GT(mClear.alignedCentroidHz, mOcc.alignedCentroidHz * 2.0);
    ASSERT_GT(mClear.highBandShareDb, mOcc.highBandShareDb + 2.0);
    ASSERT_NEAR(mClear.azimuthDeg, 35.0, 6.0);
    ASSERT_NEAR(mOcc.azimuthDeg, 35.0, 8.0);
    PASS();
}

TEST(ear_spatial_timeline_tracks_motion) {
    Engine engine;
    engine.initHeadless();
    const int sr = engine.sampleRate();
    engine.setMasterGain(1.0f);
    engine.setSpatialPanningModel(true);
    engine.setListenerPosition(0.0f, 0.0f, 0.0f);
    engine.setListenerOrientation(0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f);

    const int totalFrames = 24576;
    const auto noise = makeBroadbandNoise(totalFrames, 0x55AA33CCu);
    const int clipId = engine.createClip(noise.data(), totalFrames, 1);
    const int pb = engine.playClip(clipId, 0.9f, false);
    engine.setPlaybackSpatialEnabled(pb, true);
    engine.setPlaybackSpatialRefDistance(pb, 4.0f);

    engine.startRecording(2, 2.0);
    constexpr int kBlock = 128;
    for (int off = 0; off < totalFrames; off += kBlock) {
        const double t = static_cast<double>(off) / static_cast<double>(totalFrames);
        const double deg = -60.0 + 120.0 * t;
        const double rad = deg * (std::numbers::pi / 180.0);
        engine.setPlaybackSpatialPosition(pb,
                                          static_cast<float>(std::sin(rad) * 4.0),
                                          0.0f,
                                          static_cast<float>(-std::cos(rad) * 4.0));
        engine.renderBlock(kBlock);
    }
    engine.stopRecording();
    const auto stereo = engine.getRecordBuffer();
    engine.shutdown();

    ear::SpatialOptions opts;
    opts.slices = 6;
    const auto m = ear::analyzeSpatial(stereo.data(), stereo.size() / 2, 2, sr, opts);
    ASSERT_EQ(static_cast<int>(m.timeline.size()), 6);
    ASSERT_LT(m.timeline.front().azimuthDeg, -20.0);
    ASSERT_GT(m.timeline.back().azimuthDeg, 20.0);
    PASS();
}

TEST(engine_active_spatial_playbacks_introspection) {
    Engine engine;
    engine.initHeadless();
    engine.setSpatialPanningModel(true);

    const auto noise = makeBroadbandNoise(4096, 0x7777u);
    const int clipId = engine.createClip(noise.data(), 4096, 1);
    const int pbSpatial = engine.playClip(clipId, 0.75f, true);
    const int pbNonSpatial = engine.playClip(clipId, 0.5f, true);

    engine.setPlaybackSpatialEnabled(pbSpatial, true);
    engine.setPlaybackSpatialPosition(pbSpatial, 3.0f, 1.5f, -4.0f);
    engine.setPlaybackSpatialOcclusion(pbSpatial, 0.42f);

    const auto list = engine.activeSpatialPlaybacks();
    ASSERT_EQ(static_cast<int>(list.size()), 1);
    ASSERT_EQ(list[0].instanceId, pbSpatial);
    ASSERT_EQ(list[0].clipId, clipId);
    ASSERT_TRUE(list[0].playing);
    ASSERT_TRUE(list[0].looping);
    ASSERT_TRUE(list[0].hrtf);
    ASSERT_NEAR(list[0].pos[0], 3.0f, 1e-4f);
    ASSERT_NEAR(list[0].pos[1], 1.5f, 1e-4f);
    ASSERT_NEAR(list[0].pos[2], -4.0f, 1e-4f);
    ASSERT_NEAR(list[0].occlusion, 0.42f, 1e-4f);

    engine.stopPlayback(pbSpatial);
    engine.stopPlayback(pbNonSpatial);
    ASSERT_EQ(static_cast<int>(engine.activeSpatialPlaybacks().size()), 0);
    engine.shutdown();
    PASS();
}

int main() { return runAllTests(); }
