// AudioGraph (host_audio_graph.h): edges, what a flush publishes, and the
// plans: the nodes in processing order with what each hears.

#include "host_audio_graph.h"

#include "host_audio_worklet.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <utility>

namespace broaudio::api {

namespace {

// Transactions a renderer may have in hand before more wait their turn here,
// where a later value replaces an earlier one.
constexpr size_t kMostWaiting = 4;
// Ticks between two looks for nodes nobody can hear.
constexpr int kSweepTicks = 30;

bool isSource(AudioNodeType kind) {
    return kind == AudioNodeType::Oscillator || kind == AudioNodeType::BufferSource ||
           kind == AudioNodeType::ConstantSource;
}

// Processed whether or not the destination hears them.
bool pulls(const GraphNode& n) {
    switch (n.render->kind) {
    case AudioNodeType::AudioWorklet:
    case AudioNodeType::ScriptProcessor:
    case AudioNodeType::Analyser:
    case AudioNodeType::MediaStreamDestination:
    case AudioNodeType::MediaStreamSource:
    case AudioNodeType::MediaElementSource:
        return true;
    default:
        return n.playing;
    }
}

}  // namespace

NodeSettings& GraphNode::edit() {
    changed_ = true;
    if (graph) graph->reshaped();
    return settings_;
}

// ---- AudioGraph -----------------------------------------------------------------

AudioGraph::AudioGraph(double sampleRate, bool live, std::function<double()> clock)
    : renderer_(std::make_shared<Renderer>(sampleRate, live)),
      live_(live),
      clock_(std::move(clock)),
      self_(std::make_shared<AudioGraph*>(this)) {
    add(std::make_shared<RenderNode>(AudioNodeType::Destination, 1, 0));
    const float defaults[9] = {0, 0, 0, 0, 0, -1, 0, 1, 0};
    for (size_t i = 0; i < listener_.size(); ++i) listener_[i] = makeAudioParam(defaults[i], -kMostFloat, kMostFloat);
    add(std::make_shared<RenderNode>(AudioNodeType::Listener, 0, 0), {listener_.begin(), listener_.end()});
    // The engine's stays where it is until a script moves this one.
    listenerChanged_ = false;
    heardFrom_ = {};
}

AudioGraph::~AudioGraph() {
    *self_ = nullptr;
    for (const GraphNodeRef& n : nodes_) {
        n->graph = nullptr;
        n->out.clear();
        for (const ParamRef& p : n->params) p->graph = nullptr;
    }
}

double AudioGraph::now() const { return clock_(); }

GraphNodeRef AudioGraph::add(std::shared_ptr<RenderNode> render, std::vector<ParamRef> params) {
    auto n = std::make_shared<GraphNode>();
    n->graph = this;
    n->render = std::move(render);
    n->params = std::move(params);
    for (size_t i = 0; i < n->params.size(); ++i) {
        HostAudioParam& p = *n->params[i];
        p.graph = this;
        p.node = n;
        p.index = static_cast<int>(i);
        p.render->defaultValue = p.defaultValue;
        p.render->minValue = p.minValue;
        p.render->maxValue = p.maxValue;
        paramChanged(n->params[i]);
    }
    nodes_.push_back(n);
    reshaped();
    return n;
}

void AudioGraph::connect(GraphNode& from, int output, GraphNode& to, int input, int param) {
    for (GraphEdge& e : from.out) {
        if (e.to != &to || e.output != output || e.input != input || e.param != param) continue;
        // The same edge twice is one edge; one cut a moment ago comes back.
        if (e.cut && e.fade->gone.load(std::memory_order_acquire)) continue;
        if (!e.cut) return;
        e.cut = false;
        reshaped();
        return;
    }
    GraphEdge e;
    e.to = &to;
    e.output = output;
    e.input = input;
    e.param = param;
    e.fade = std::make_shared<EdgeFade>();
    from.out.push_back(std::move(e));
    reshaped();
}

bool AudioGraph::listenerDriven() const {
    const GraphNode* listener = nodes_[1].get();
    if (std::any_of(listener_.begin(), listener_.end(), [](const ParamRef& p) { return !p->timeline.empty(); })) return true;
    return std::any_of(nodes_.begin(), nodes_.end(), [&](const GraphNodeRef& n) {
        return std::any_of(n->out.begin(), n->out.end(), [&](const GraphEdge& e) { return e.to == listener; });
    });
}

bool AudioGraph::hears(const GraphNode& node) const {
    for (const GraphNodeRef& n : nodes_)
        for (const GraphEdge& e : n->out)
            if (e.to == &node && e.param < 0 && !e.cut) return true;
    return false;
}

void AudioGraph::paramChanged(const ParamRef& p) {
    if (const auto at = std::find(listener_.begin(), listener_.end(), p); at != listener_.end()) {
        // Written even where it says what it said before: something else may
        // have moved the engine's since.
        (at < listener_.begin() + 3 ? heardFrom_.pos : heardFrom_.forward)[0] = std::numeric_limits<double>::quiet_NaN();
        listenerChanged_ = true;
        reshaped_ = reshaped_ || (!listenerDrives_ && !p->timeline.empty());
    }
    if (p->dirty) return;
    p->dirty = true;
    dirtyParams_.push_back(p);
    touch();
}

void AudioGraph::reshaped() {
    reshaped_ = true;
    touch();
}

void AudioGraph::touch() {
    if (asked_ || !live()) return;
    asked_ = true;
    ev::atCheckpoint([](void* p) {
        const std::unique_ptr<std::shared_ptr<AudioGraph*>> self(static_cast<std::shared_ptr<AudioGraph*>*>(p));
        if (AudioGraph* g = **self) {
            g->asked_ = false;
            g->flush();
        }
    }, new std::shared_ptr<AudioGraph*>(self_));
}

ListenerState AudioGraph::listenerAt(double t) const {
    ListenerState s;
    double* fields[3] = {s.pos, s.forward, s.up};
    for (size_t i = 0; i < listener_.size(); ++i) fields[i / 3][i % 3] = listener_[i]->evaluate(t);
    return s;
}

// Writes the engine's listener where this one's params moved: a script may
// move the engine's by itself.
void AudioGraph::moveListener() {
    listenerChanged_ = false;
    auto* e = existingAudioEngine();
    if (!live() || !e) return;
    const ListenerState s = listenerAt(now());
    const auto f = [](double v) { return static_cast<float>(v); };
    if (!std::equal(s.pos, s.pos + 3, heardFrom_.pos)) e->setListenerPosition(f(s.pos[0]), f(s.pos[1]), f(s.pos[2]));
    if (!std::equal(s.forward, s.forward + 3, heardFrom_.forward) || !std::equal(s.up, s.up + 3, heardFrom_.up))
        e->setListenerOrientation(f(s.forward[0]), f(s.forward[1]), f(s.forward[2]), f(s.up[0]), f(s.up[1]), f(s.up[2]));
    heardFrom_ = s;
}

void AudioGraph::orphaned(GraphNode& node) {
    node.orphan = true;
    ++orphans_;
}

void AudioGraph::flush(bool rendersNow) {
    if (listenerChanged_) moveListener();
    if (!reshaped_ && dirtyParams_.empty()) return;
    // A context that is paused takes nothing up: what changes goes on
    // gathering here.
    if (!rendersNow && renderer_->waiting() >= kMostWaiting) return;
    auto t = std::make_unique<Transaction>();
    const double t0 = now();
    for (const ParamRef& p : dirtyParams_) {
        p->dirty = false;
        Transaction::ParamChange c;
        c.param = p->render;
        c.value = p->value;
        c.kRate = p->kRate;
        if (!p->timeline.empty()) {
            // What is over, but for the points the value still stands on.
            if (live() && p->timeline.size() > 32) {
                size_t past = 0;
                while (past < p->timeline.size() && p->timeline[past].time < t0 - 1.0) ++past;
                while (past > 0 && (p->timeline[past - 1].type == ParamEventType::SetTarget ||
                                    p->timeline[past - 1].type == ParamEventType::SetValueCurve))
                    --past;
                if (past > 1) p->timeline.erase(p->timeline.begin(), p->timeline.begin() + static_cast<std::ptrdiff_t>(past - 1));
            }
            c.events = std::make_unique<const std::vector<ParamTimelineEvent>>(p->timeline);
        }
        t->params.push_back(std::move(c));
    }
    dirtyParams_.clear();
    if (reshaped_) {
        reshaped_ = false;
        sweep();
        for (const GraphNodeRef& n : nodes_) {
            if (!n->changed_) continue;
            n->changed_ = false;
            t->settings.push_back({n->render, std::make_unique<const NodeSettings>(n->settings_)});
        }
        t->plan = makePlan();
    }
    renderer_->publish(std::move(t));
}

void AudioGraph::tick() {
    renderer_->reclaim();
    bool stale = false;
    if (cuts_ > 0)
        for (const GraphNodeRef& n : nodes_)
            for (const GraphEdge& e : n->out) stale = stale || (e.cut && e.fade->gone.load(std::memory_order_acquire));
    if (orphans_ > 0 && ++ticks_ >= kSweepTicks) {
        ticks_ = 0;
        stale = true;
    }
    if (stale) reshaped_ = true;
    for (const ParamRef& p : listener_) listenerChanged_ = listenerChanged_ || !p->timeline.empty();
    flush();
}

// Lets go of the edges that have faded out and of the nodes that can no longer
// be heard: collected, sounding no more, and led to by nothing that a script
// has or that plays.
void AudioGraph::sweep() {
    for (const GraphNodeRef& n : nodes_)
        std::erase_if(n->out, [&](const GraphEdge& e) {
            return e.cut && (!live() || e.fade->gone.load(std::memory_order_acquire));
        });
    if (orphans_ == 0) return;
    std::vector<GraphNode*> reached;
    for (const GraphNodeRef& n : nodes_) {
        const bool sounds = n->render->sounding.load(std::memory_order_relaxed) && !isSource(n->render->kind);
        // The microphone brings sound for as long as anything is connected to it.
        const bool brings = n->render->kind == AudioNodeType::MediaStreamSource && !n->out.empty();
        n->mark_ = !n->orphan || n->playing || sounds || brings || n == nodes_[0] || n == nodes_[1] ? 1 : 0;
        if (n->mark_) reached.push_back(n.get());
    }
    while (!reached.empty()) {
        GraphNode* n = reached.back();
        reached.pop_back();
        for (const GraphEdge& e : n->out) {
            if (e.to->mark_) continue;
            e.to->mark_ = 1;
            reached.push_back(e.to);
        }
    }
    std::erase_if(nodes_, [&](const GraphNodeRef& n) {
        if (n->mark_) return false;
        n->graph = nullptr;
        for (const ParamRef& p : n->params) p->graph = nullptr;
        n->out.clear();
        --orphans_;
        return true;
    });
}

// ---- Plans ----------------------------------------------------------------------

std::unique_ptr<Plan> AudioGraph::makePlan() {
    // As made: each node's inputs, then the order they are processed in.
    struct Draft {
        GraphNode* host = nullptr;
        PlanNode node;
        int state = 0;  // 0 new, 1 on the stack, 2 done
    };
    std::vector<Draft> drafts(nodes_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        GraphNode& h = *nodes_[i];
        h.index_ = static_cast<int>(i);
        Draft& d = drafts[i];
        d.host = &h;
        d.node.node = h.render;
        d.node.inputs.resize(static_cast<size_t>(h.render->inputs));
        for (const ParamRef& p : h.params) d.node.params.push_back(PlanParam{p->render, {}});
    }
    cuts_ = 0;
    for (const GraphNodeRef& n : nodes_) {
        for (const GraphEdge& e : n->out) {
            PlanEdge p;
            p.src = n->index_;
            p.output = e.output;
            p.cut = e.cut;
            p.fade = e.fade;
            cuts_ += e.cut ? 1 : 0;
            PlanNode& to = drafts[static_cast<size_t>(e.to->index_)].node;
            if (e.param >= 0) to.params[static_cast<size_t>(e.param)].inputs.push_back(std::move(p));
            else to.inputs[static_cast<size_t>(e.input)].push_back(std::move(p));
        }
    }

    // Depth first over inputs and param inputs, so a node comes after what it
    // hears. An edge back to a node on the stack closes a cycle: a DelayNode in
    // it is split, read without its input, which is written at the quantum's
    // end; without one the cycle is silent. Either way the walk starts again.
    std::vector<int> order;
    std::vector<std::pair<int, size_t>> stack;
    auto edgeOf = [&](const PlanNode& n, size_t at) -> const PlanEdge* {
        if (n.muted) return nullptr;
        for (const auto& in : n.inputs) {
            if (n.split) break;
            if (at < in.size()) return &in[at];
            at -= in.size();
        }
        for (const PlanParam& p : n.params) {
            if (at < p.inputs.size()) return &p.inputs[at];
            at -= p.inputs.size();
        }
        return nullptr;
    };
    auto visit = [&](int root) {  // false: start again
        stack.assign(1, {root, 0});
        drafts[static_cast<size_t>(root)].state = 1;
        while (!stack.empty()) {
            const int at = stack.back().first;
            const PlanEdge* e = edgeOf(drafts[static_cast<size_t>(at)].node, stack.back().second++);
            if (!e) {
                drafts[static_cast<size_t>(at)].state = 2;
                order.push_back(at);
                stack.pop_back();
                continue;
            }
            Draft& src = drafts[static_cast<size_t>(e->src)];
            if (src.state == 2) continue;
            if (src.state == 0) {
                src.state = 1;
                stack.push_back({e->src, 0});
                continue;
            }
            auto from = std::find_if(stack.begin(), stack.end(), [&](const auto& s) { return s.first == e->src; });
            const auto delay = std::find_if(from, stack.end(), [&](const auto& s) {
                const PlanNode& n = drafts[static_cast<size_t>(s.first)].node;
                return n.node->kind == AudioNodeType::Delay && !n.split;
            });
            if (delay != stack.end()) {
                drafts[static_cast<size_t>(delay->first)].node.split = true;
                return false;
            }
            for (auto it = from; it != stack.end(); ++it) drafts[static_cast<size_t>(it->first)].node.muted = true;
            return false;
        }
        return true;
    };
    for (bool again = true; again;) {
        again = false;
        order.clear();
        for (Draft& d : drafts) d.state = 0;
        // The listener before the panners that hear by it.
        listenerDrives_ = listenerDriven();
        again = listenerDrives_ && !visit(1);
        if (!again && drafts[0].state == 0) again = !visit(0);
        for (size_t i = 2; !again && i < drafts.size(); ++i)
            if (drafts[i].state == 0 && pulls(*drafts[i].host)) again = !visit(static_cast<int>(i));
        // What the split delays hear.
        for (size_t at = 0; !again && at < order.size(); ++at) {
            const PlanNode& n = drafts[static_cast<size_t>(order[at])].node;
            if (!n.split) continue;
            for (const PlanEdge& e : n.inputs[0])
                if (!again && drafts[static_cast<size_t>(e.src)].state == 0) again = !visit(e.src);
        }
    }

    // The most channels each may come to have, from its sources on: again
    // while a cycle still adds some.
    auto inputChannels = [&](const Draft& d, size_t input) {
        const NodeSettings& s = d.host->settings_;
        const int count = static_cast<int>(s.channelCount);
        if (s.channelCountMode == NodeSettings::kModeExplicit) return count;
        int n = 1;
        for (const PlanEdge& e : d.node.inputs[input])
            n = std::max(n, drafts[static_cast<size_t>(e.src)].host->channels_);
        return s.channelCountMode == NodeSettings::kModeClampedMax ? std::min(n, count) : n;
    };
    auto outputChannels = [&](const Draft& d) {
        const NodeSettings& s = d.host->settings_;
        const int in = d.node.inputs.empty() ? 1 : inputChannels(d, 0);
        switch (d.node.node->kind) {
        case AudioNodeType::BufferSource:
            return s.pcm ? std::max<int>(1, static_cast<int>(s.pcm->channels.size())) : 1;
        case AudioNodeType::MediaStreamSource:
        case AudioNodeType::MediaElementSource:
            return d.node.node->input ? d.node.node->input->stride : 1;
        case AudioNodeType::StereoPanner:
        case AudioNodeType::Panner:
            return 2;
        case AudioNodeType::Convolver:
            return std::max(in, 2);
        case AudioNodeType::ChannelSplitter:
            return 1;
        case AudioNodeType::ScriptProcessor:
            return std::max(d.node.node->script->outputs, 1);
        case AudioNodeType::ChannelMerger:
            return static_cast<int>(d.node.inputs.size());
        case AudioNodeType::AudioWorklet: {
            const std::vector<uint32_t>& given = d.node.node->worklet->outputChannels;
            int n = in;
            for (uint32_t c : given) n = std::max(n, static_cast<int>(c));
            return n;
        }
        default:
            return in;
        }
    };
    const bool splits = std::any_of(drafts.begin(), drafts.end(), [](const Draft& d) { return d.node.split; });
    for (Draft& d : drafts) d.host->channels_ = 1;
    for (bool more = true; more;) {
        more = false;
        for (int i : order) {
            const Draft& d = drafts[static_cast<size_t>(i)];
            const int n = std::min(outputChannels(d), kMaxChannels);
            more = more || (n > d.host->channels_ && splits);
            d.host->channels_ = std::max(n, d.host->channels_);
        }
    }

    auto plan = std::make_unique<Plan>();
    std::vector<int> position(drafts.size(), -1);
    for (int i : order) {
        position[static_cast<size_t>(i)] = static_cast<int>(plan->nodes.size());
        Draft& d = drafts[static_cast<size_t>(i)];
        GraphNode& h = *d.host;
        PlanNode n = std::move(d.node);
        n.outputs.resize(static_cast<size_t>(std::max(h.render->outputs, 1)));
        for (AudioBus& o : n.outputs) {
            o.reserve(h.channels_);
            o.setSilent(1);
        }
        if (n.split) plan->split.push_back(static_cast<int>(plan->nodes.size()));
        plan->nodes.push_back(std::move(n));
    }
    // (`inputs` is moved from the drafts by now.)
    for (size_t i = 0; i < plan->nodes.size(); ++i) {
        PlanNode& n = plan->nodes[i];
        GraphNode& h = *drafts[static_cast<size_t>(order[i])].host;
        const NodeSettings& s = h.settings_;
        int in = 1;
        if (!n.inputs.empty())
            for (const PlanEdge& e : n.inputs[0]) in = std::max(in, drafts[static_cast<size_t>(e.src)].host->channels_);
        if (s.channelCountMode == NodeSettings::kModeExplicit) in = static_cast<int>(s.channelCount);
        else if (s.channelCountMode == NodeSettings::kModeClampedMax) in = std::min(in, static_cast<int>(s.channelCount));
        if (in > h.storageChannels_) {
            n.storage = makeNodeStorage(n.node->kind, s, in, sampleRate());
            h.storageChannels_ = in;
        }
        auto place = [&](std::vector<PlanEdge>& edges) {
            // Every source of a node in the plan is in it; a muted node's are not.
            std::erase_if(edges, [&](const PlanEdge& e) { return position[static_cast<size_t>(e.src)] < 0; });
            for (PlanEdge& e : edges) e.src = position[static_cast<size_t>(e.src)];
        };
        for (auto& edges : n.inputs) place(edges);
        for (PlanParam& p : n.params) place(p.inputs);
    }
    plan->destination = position[0];
    // Cut edges the plan leaves out have nothing to fade.
    for (const GraphNodeRef& n : nodes_)
        for (const GraphEdge& e : n->out)
            if (e.cut && (position[static_cast<size_t>(e.to->index_)] < 0 || position[static_cast<size_t>(n->index_)] < 0))
                e.fade->gone.store(true, std::memory_order_release);
    return plan;
}

}  // namespace broaudio::api
