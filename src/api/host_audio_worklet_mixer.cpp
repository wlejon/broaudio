// The live quanta of a context's worklets, on the worklet thread: engine
// sources arrive through rings the audio callback fills, go along the graph's
// edges to the processors, and what reaches the destination is pushed into
// engine streams ahead of the callback. Gains and pans on the way are
// evaluated per sample at the time the quantum is heard.

#include "host_audio_worklet.h"

#include <algorithm>
#include <cmath>

namespace broaudio::api {

namespace {

int64_t alignQuantum(int64_t frame) { return (frame + kRenderQuantum - 1) / kRenderQuantum * kRenderQuantum; }

}  // namespace

void WorkletMixer::setGraph(std::shared_ptr<const LiveGraph> graph) {
    if (!graph_ || graph_->sinks.empty() || graph->sinks.empty() || graph_->sinks[0] != graph->sinks[0]) {
        primedSinks_.clear();
    }
    graph_ = std::move(graph);
    std::erase_if(taps_, [&](const auto& entry) {
        return std::none_of(graph_->taps.begin(), graph_->taps.end(),
                            [&](const LiveTap& t) { return t.ring.get() == entry.first; });
    });
    std::erase_if(io_, [&](const auto& entry) {
        return std::none_of(graph_->nodes.begin(), graph_->nodes.end(),
                            [&](const LiveNode& n) { return n.node->id == entry.first; });
    });
    std::erase_if(primedSinks_, [&](int id) {
        return std::find(graph_->sinks.begin(), graph_->sinks.end(), id) == graph_->sinks.end();
    });
}

void WorkletMixer::renderAhead(WorkletRealm& realm, int frames) {
    if (!running()) return;
    const std::shared_ptr<const LiveGraph> graph = graph_;
    broaudio::Engine& engine = *graph->engine;
    const broaudio::StreamStats stats = engine.getStreamStats(graph->sinks[0]);
    if (!stats.valid) return;
    const int64_t target = alignQuantum(std::max(lead_, frames));
    int64_t buffered = static_cast<int64_t>(stats.bufferedFrames);

    if (primedSinks_.empty()) {
        // The streams start with the lead as silence; the first quantum is
        // heard after it.
        const std::vector<float> silence(static_cast<size_t>(target) * 2, 0.0f);
        for (int id : graph->sinks) engine.pushStreamSamples(id, silence.data(), static_cast<int>(silence.size()));
        primedSinks_ = graph->sinks;
        const double now = engine.currentTime() * engine.sampleRate();
        frame_ = alignQuantum(static_cast<int64_t>(std::llround(now)) + target);
        underrun_ = stats.underrunFrames;
        buffered = target;
    } else if (stats.underrunFrames > underrun_) {
        // The stream stood still while the engine's clock went on: go on
        // from the clock, with more in hand.
        frame_ += alignQuantum(static_cast<int64_t>(stats.underrunFrames - underrun_));
        underrun_ = stats.underrunFrames;
        if (graph->selfPaced) lead_ = std::min(lead_ + 512, kWorkletMaxLead);
    }
    for (int id : graph->sinks) {
        if (std::find(primedSinks_.begin(), primedSinks_.end(), id) != primedSinks_.end()) continue;
        if (buffered > 0) {
            const std::vector<float> silence(static_cast<size_t>(buffered) * 2, 0.0f);
            engine.pushStreamSamples(id, silence.data(), static_cast<int>(silence.size()));
        }
        primedSinks_.push_back(id);
    }

    for (; buffered < target; buffered += kRenderQuantum) {
        renderQuantum(realm);
        scratch_.resize(static_cast<size_t>(kRenderQuantum) * 2);
        for (size_t s = 0; s < graph->sinks.size(); ++s) {
            const float* l = sinkBuses_[s].channel(0);
            const float* r = sinkBuses_[s].channel(1);
            for (size_t i = 0; i < static_cast<size_t>(kRenderQuantum); ++i) {
                scratch_[i * 2] = l[i];
                scratch_[i * 2 + 1] = r[i];
            }
            engine.pushStreamSamples(graph->sinks[s], scratch_.data(), static_cast<int>(scratch_.size()));
        }
        for (size_t s = 0; s < graph->records.size(); ++s) {
            TapRing& ring = graph->records[s]->ring;
            const AudioBus& bus = sinkBuses_[graph->sinks.size() + s];
            if (ring.availableWrite() < scratch_.size()) continue;
            for (size_t i = 0; i < static_cast<size_t>(kRenderQuantum); ++i) {
                scratch_[i * 2] = bus.channel(0)[i];
                scratch_[i * 2 + 1] = bus.channel(1)[i];
            }
            ring.push(scratch_.data(), scratch_.size());
        }
        frame_ += kRenderQuantum;
    }
}

void WorkletMixer::readTap(const LiveTap& tap, TapState& state) {
    const size_t stride = static_cast<size_t>(tap.stride);
    state.bus.setSilent(tap.channels);
    state.playing = false;
    auto drop = [&](size_t frames) {
        scratch_.resize(static_cast<size_t>(kRenderQuantum) * stride);
        for (size_t left = frames * stride; left > 0;) {
            const size_t n = tap.ring->pop(scratch_.data(), std::min(left, scratch_.size()));
            if (n == 0) break;
            left -= n;
        }
    };
    size_t available = tap.ring->availableRead() / stride;
    if (!state.primed) {
        if (available < static_cast<size_t>(kWorkletCushion)) return;
        state.primed = true;
    }
    if (available > static_cast<size_t>(kWorkletMaxWaiting)) {
        drop(available - kWorkletCushion);
        available = kWorkletCushion;
    }
    if (available < static_cast<size_t>(kRenderQuantum)) {
        state.primed = false;
        return;
    }
    scratch_.resize(static_cast<size_t>(kRenderQuantum) * stride);
    tap.ring->pop(scratch_.data(), scratch_.size());
    for (int c = 0; c < tap.channels; ++c) {
        float* out = state.bus.channel(c);
        for (size_t i = 0; i < static_cast<size_t>(kRenderQuantum); ++i) out[i] = scratch_[i * stride + c];
    }
    state.playing = true;
}

void WorkletMixer::applyEdge(const LiveEdge& edge, const AudioBus& in, AudioBus& out) {
    const double sampleRate = graph_->engine->sampleRate();
    const double t0 = static_cast<double>(frame_) / sampleRate;
    float values[kRenderQuantum];
    out = in;
    for (const FeedRef& f : edge.gains) {
        const auto p = f->read();
        computeParam(*p, nullptr, t0, sampleRate, values);
        for (int c = 0; c < out.channels; ++c)
            for (int i = 0; i < kRenderQuantum; ++i) out.channel(c)[i] *= values[i];
    }
    for (const FeedRef& f : edge.pans) {
        const auto p = f->read();
        computeParam(*p, nullptr, t0, sampleRate, values);
        AudioBus from = std::move(out);
        if (from.channels > 2) {
            AudioBus stereo;
            stereo.setSilent(2);
            mixInto(from, stereo, false);
            from = std::move(stereo);
        }
        processStereoPanner(from, values, out);
    }
}

void WorkletMixer::renderQuantum(WorkletRealm& realm) {
    const LiveGraph& g = *graph_;
    for (const LiveTap& t : g.taps) readTap(t, taps_[t.ring.get()]);

    // An edge's source this quantum, or null when it makes nothing.
    auto source = [&](const LiveEdge& e) -> const AudioBus* {
        if (e.fromTap) {
            const TapState& s = taps_[g.taps[static_cast<size_t>(e.src)].ring.get()];
            return s.playing ? &s.bus : nullptr;
        }
        const WorkletIo& io = io_[g.nodes[static_cast<size_t>(e.src)].node->id];
        const size_t o = static_cast<size_t>(e.output);
        return o < io.outputs.size() ? &io.outputs[o] : nullptr;
    };

    for (size_t n = 0; n < g.nodes.size(); ++n) {
        const LiveNode& node = g.nodes[n];
        WorkletIo& io = io_[node.node->id];
        io.inputs.resize(node.node->inputs);
        bool connected = false;
        for (uint32_t i = 0; i < node.node->inputs; ++i) {
            std::vector<AudioBus> parts;
            int channels = 0;
            for (const LiveEdge& e : g.edges) {
                if (e.toSink || e.dst != static_cast<int>(n) || e.input != static_cast<int>(i)) continue;
                connected = true;
                channels = std::max(channels, 1);
                const AudioBus* from = source(e);
                if (!from) continue;
                parts.emplace_back();
                applyEdge(e, *from, parts.back());
                channels = std::max(channels, parts.back().channels);
            }
            if (channels == 0) {
                io.inputs[i].setSilent(0);
                continue;
            }
            const int count = static_cast<int>(std::clamp<uint32_t>(node.channelCount, 1, 32));
            if (node.channelCountMode == HostAudioNode::kModeExplicit) channels = count;
            else if (node.channelCountMode == HostAudioNode::kModeClampedMax) channels = std::min(channels, count);
            io.inputs[i].setSilent(channels);
            for (const AudioBus& part : parts) mixInto(part, io.inputs[i], node.discrete);
        }
        // process() said it has nothing more to say without input.
        if (!connected && !node.node->active.load(std::memory_order_relaxed)) {
            io.outputs.assign(node.node->outputs, AudioBus{});
            for (AudioBus& o : io.outputs) o.setSilent(1);
            continue;
        }
        io.params.resize(node.params.size());
        io.constant.assign(node.params.size(), 1);
        const double sampleRate = g.engine->sampleRate();
        for (size_t p = 0; p < node.params.size(); ++p) {
            const auto param = node.params[p]->read();
            io.constant[p] = param->kRate || param->timeline.empty() ? 1 : 0;
            computeParam(*param, nullptr, static_cast<double>(frame_) / sampleRate, sampleRate, io.params[p].data());
        }
        realm.process(*node.node, io, frame_);
    }

    sinkBuses_.resize(g.sinks.size() + g.records.size());
    for (AudioBus& b : sinkBuses_) b.setSilent(2);
    for (const LiveEdge& e : g.edges) {
        if (!e.toSink) continue;
        const AudioBus* from = source(e);
        if (!from) continue;
        AudioBus part;
        applyEdge(e, *from, part);
        mixInto(part, sinkBuses_[busOfTarget(g, e.dst)], false);
    }
    realm.endQuantum();
}

}  // namespace broaudio::api
