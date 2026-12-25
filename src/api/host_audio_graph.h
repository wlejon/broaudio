#pragma once

// The Web Audio graph as the JS thread has it. Every AudioNode's native half
// is a GraphNode of its context's AudioGraph; connect(), a param and every
// other property edit these, and flush() publishes what changed since the last
// time as one transaction (host_audio_render.h). An AudioContext's graph is
// flushed when the script and its promise jobs are done, so what one turn of
// the program does is heard whole, at one quantum's edge.
//
// A node lives on here when its JS object is collected for as long as it can
// be heard: while a source that plays, or a node a script still has, leads to
// it, or while its own tail sounds.

#include "host_audio_render.h"

#include "host_class.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace broaudio::api {

class AudioGraph;
struct GraphNode;

// An AudioParam's state. Shared ownership: the JS AudioParam object's handle
// holds one reference and its node another, so a node never reads a param the
// collector has freed.
struct HostAudioParam {
    float value = 1.0f;
    float defaultValue = 1.0f;
    float minValue = -3.402823466e+38f;
    float maxValue = 3.402823466e+38f;
    // k-rate params (a buffer source's playbackRate and detune, a panner's
    // ...) are evaluated once per render quantum, the rest per sample.
    bool kRate = false;
    bool alwaysKRate = false;
    std::vector<ParamTimelineEvent> timeline;

    // Whose it is, and which of its params.
    std::weak_ptr<GraphNode> node;
    int index = 0;
    AudioGraph* graph = nullptr;  // null once the graph is gone
    std::shared_ptr<RenderParam> render = std::make_shared<RenderParam>();
    bool dirty = false;

    // The time a schedule call counts as "now".
    double now() const;
    float evaluate(double t) const;
    // The events are whole and in range already: the binding checks what a script gives.
    void requireOutsideCurves(double time) const;
    void addSetValue(float val, double startTime);
    void addLinearRamp(float val, double endTime);
    void addExponentialRamp(float val, double endTime);
    void addSetTarget(float target, double startTime, float timeConstant);
    void addSetValueCurve(const float* data, size_t count, double startTime, double duration);
    void cancelScheduledValues(double cancelTime);
    void cancelAndHoldAtTime(double cancelTime);

private:
    void insert(ParamTimelineEvent e);
    void anchor();
};

using ParamRef = std::shared_ptr<HostAudioParam>;

struct GraphEdge {
    GraphNode* to = nullptr;
    int output = 0;
    int input = 0;
    int param = -1;  // of `to`'s, instead of an input
    bool cut = false;  // fading out
    std::shared_ptr<EdgeFade> fade;
};

struct GraphNode {
    AudioGraph* graph = nullptr;  // null once the graph is gone
    std::shared_ptr<RenderNode> render;
    std::vector<ParamRef> params;  // in the order Renderer::process reads them
    std::vector<GraphEdge> out;
    bool orphan = false;   // its JS object is collected
    bool playing = false;  // a source started and not ended

    const NodeSettings& settings() const { return settings_; }
    // To change them: published with the next flush.
    NodeSettings& edit();

private:
    friend class AudioGraph;
    NodeSettings settings_;
    bool changed_ = true;
    int storageChannels_ = 0;
    // Scratch of a plan or a sweep.
    int index_ = -1;
    int mark_ = 0;
    int channels_ = 1;
};
using GraphNodeRef = std::shared_ptr<GraphNode>;

class AudioGraph {
public:
    // `clock`: an offline context's time; null for a live one, which has the
    // engine's.
    AudioGraph(double sampleRate, std::shared_ptr<const double> clock);
    ~AudioGraph();
    AudioGraph(const AudioGraph&) = delete;
    AudioGraph& operator=(const AudioGraph&) = delete;

    bool live() const { return clock_ == nullptr; }
    double sampleRate() const { return renderer_->sampleRate(); }
    double now() const;
    const std::shared_ptr<Renderer>& renderer() const { return renderer_; }

    // `params` in the order Renderer::process reads them.
    GraphNodeRef add(std::shared_ptr<RenderNode> render, std::vector<ParamRef> params = {});
    const GraphNodeRef& destination() const { return nodes_.front(); }

    // The AudioListener's params: position, forward, up. A live graph's drive
    // the engine's listener, which is everyone's.
    using ListenerParams = std::array<ParamRef, 9>;
    const ListenerParams& listener() const { return listener_; }
    // They are on a timeline or audio is connected to them: the renderer
    // follows them itself, frame by frame.
    bool listenerDriven() const;
    const std::vector<GraphNodeRef>& nodes() const { return nodes_; }
    ListenerState listenerAt(double t) const;
    // Its context was closed.
    bool closed = false;

    // connect() and disconnect(). `param`: of `to`, or -1 for `input`.
    void connect(GraphNode& from, int output, GraphNode& to, int input, int param = -1);
    // Cuts the edges of `from` that `matches` answers true for; how many.
    template <typename Fn>
    int disconnect(GraphNode& from, Fn&& matches) {
        int n = 0;
        for (GraphEdge& e : from.out)
            if (!e.cut && matches(static_cast<const GraphEdge&>(e))) {
                e.cut = true;
                ++n;
            }
        if (n > 0) reshaped();
        return n;
    }
    // Something is connected to one of `node`'s inputs.
    bool hears(const GraphNode& node) const;

    void paramChanged(const ParamRef& p);
    void reshaped();
    // The JS object of `node` was collected.
    void orphaned(GraphNode& node);

    // Publishes what changed. While the renderer has several changes in hand
    // more wait their turn, unless it is about to render `now`.
    void flush(bool now = false);
    // Once a frame: frees what the renderer is done with, publishes what had
    // to wait, lets go of nodes nobody can hear.
    void tick();
    bool empty() const { return nodes_.size() <= 2; }

private:
    void touch();
    void moveListener();
    void sweep();
    std::unique_ptr<Plan> makePlan();

    std::shared_ptr<Renderer> renderer_;
    std::shared_ptr<const double> clock_;
    std::vector<GraphNodeRef> nodes_;  // the destination and the listener first, then as made
    std::vector<ParamRef> dirtyParams_;
    ListenerParams listener_;
    ListenerState heardFrom_;  // as last given to the engine
    bool listenerChanged_ = false;
    bool listenerDrives_ = false;  // in the last plan
    bool reshaped_ = false;
    bool asked_ = false;   // for a flush at the checkpoint
    int cuts_ = 0;         // edges fading out in the last plan
    int orphans_ = 0;
    int ticks_ = 0;
    std::shared_ptr<AudioGraph*> self_;  // what a pending checkpoint call reaches it by
};

}  // namespace broaudio::api
