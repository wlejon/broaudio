// SynthGraph lifecycle and offline rendering (split from synth_voice.cpp).

#include "synth_voice_data.h"

#include <algorithm>
#include <cmath>

namespace broaudio {

SynthGraph::SynthGraph(std::unique_ptr<SynthGraphData> d) : data_(std::move(d)) {}
SynthGraph::~SynthGraph() = default;

std::shared_ptr<const SynthGraph> SynthGraph::fromJson(std::string_view json)
{
    return std::shared_ptr<const SynthGraph>(new SynthGraph(parseSynthGraph(json)));
}

const std::vector<SynthParamInfo>& SynthGraph::params() const noexcept { return data_->params; }

int SynthGraph::paramIndex(std::string_view name) const noexcept
{
    auto it = data_->paramIndex.find(std::string(name));
    return it == data_->paramIndex.end() ? -1 : it->second;
}

std::vector<float> SynthGraph::values(const SynthTrigger& trigger, int sampleRate, const SynthLoopOptions& loop) const
{
    SynthVoiceData d;
    const int fs = sampleRate > 0 ? sampleRate : 48000;
    d.resolve(*data_, fs, trigger, loop.enabled() && loop.snap ? synthLoopFrames(loop, fs) : 0);
    return std::move(d.values);
}

int SynthGraph::layerCount() const noexcept { return static_cast<int>(data_->layers.size()); }

std::string SynthGraph::layerId(int layer) const
{
    return layer >= 0 && layer < layerCount() ? data_->layers[layer].id : std::string();
}

std::string SynthGraph::layerShapeKey(int layer) const
{
    return layer >= 0 && layer < layerCount() ? data_->layers[layer].shape->plan.key : std::string();
}

bool SynthGraph::compiled() const noexcept
{
    for (const LayerData& L : data_->layers)
        if (!L.shape->kernel()) return false;
    return true;
}

bool SynthGraph::precompile() const
{
    bool all = true;
    for (const LayerData& L : data_->layers) all = compileSynthKernelSync(*L.shape) && all;
    return all;
}

void SynthGraph::requestKernels() const
{
    for (const LayerData& L : data_->layers) requestSynthKernel(*L.shape);
}

std::vector<float> renderSynth(const std::shared_ptr<const SynthGraph>& graph, const SynthRenderOptions& o)
{
    std::vector<float> out;
    if (!graph) return out;
    const bool compiled = o.compiled && graph->precompile();
    if (o.loop.enabled()) {
        SynthVoice voice(graph, o.sampleRate, o.trigger, o.loop, compiled);
        return voice.loopSamples();
    }
    const bool persistent = o.persistent || !o.excitations.empty();
    SynthVoice voice(graph, o.sampleRate, o.trigger, persistent);
    std::vector<SynthExcitation> evs;
    if (!o.excitations.empty()) {
        evs.reserve(o.excitations.size());
        for (const SynthOfflineExcitation& oe : o.excitations) {
            SynthExcitation e;
            e.engineSample = oe.time > 0.0
                ? static_cast<uint64_t>(std::llround(oe.time * static_cast<double>(o.sampleRate)))
                : 0ull;
            e.channel = oe.channel;
            e.mode = oe.mode;
            e.amplitude = oe.amplitude;
            evs.push_back(e);
        }
        std::stable_sort(evs.begin(), evs.end(), [](const SynthExcitation& a, const SynthExcitation& b) {
            return a.engineSample < b.engineSample;
        });
    }
    size_t evCursor = 0;
    const int64_t maxFrames =
        std::max<int64_t>(0, static_cast<int64_t>(std::llround(std::max(0.0, o.maxSeconds) * o.sampleRate)));
    const int block = std::clamp(o.blockSize, 1, 1 << 16);
    std::vector<float> tmp(block);
    while (!voice.finished() && static_cast<int64_t>(out.size()) < maxFrames) {
        const uint64_t bStart = static_cast<uint64_t>(out.size());
        const int n = static_cast<int>(std::min<int64_t>(block, maxFrames - static_cast<int64_t>(out.size())));
        const uint64_t bEnd = bStart + static_cast<uint64_t>(n);
        while (evCursor < evs.size() && evs[evCursor].engineSample < bEnd) {
            voice.pushExcitation(evs[evCursor++]);
        }
        voice.renderAt(tmp.data(), n, bStart, compiled);
        out.insert(out.end(), tmp.begin(), tmp.begin() + n);
    }
    if (voice.finished() && voice.endSample() >= 0 && static_cast<int64_t>(out.size()) > voice.endSample())
        out.resize(static_cast<size_t>(voice.endSample()));
    return out;
}

} // namespace broaudio
