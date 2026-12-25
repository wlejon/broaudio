// The panners' quantum (host_audio_render.h): StereoPannerNode, and PannerNode
// with the equal-power model or the engine's own head.

#include "host_audio_render.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace broaudio::api {

void processStereoPanner(const AudioBus& in, const float* pan, AudioBus& out) {
    out.setSilent(2);
    if (in.silent) return;
    out.silent = false;
    const double halfPi = std::numbers::pi / 2.0;
    float* l = out.channel(0);
    float* r = out.channel(1);
    if (in.channels == 1) {
        const float* m = in.channel(0);
        for (int i = 0; i < kRenderQuantum; ++i) {
            const double x = (std::clamp(static_cast<double>(pan[i]), -1.0, 1.0) + 1.0) / 2.0;
            l[i] = static_cast<float>(m[i] * std::cos(x * halfPi));
            r[i] = static_cast<float>(m[i] * std::sin(x * halfPi));
        }
        return;
    }
    const float* il = in.channel(0);
    const float* ir = in.channel(1);
    for (int i = 0; i < kRenderQuantum; ++i) {
        const double p = std::clamp(static_cast<double>(pan[i]), -1.0, 1.0);
        const double x = p <= 0.0 ? p + 1.0 : p;
        const double gl = std::cos(x * halfPi), gr = std::sin(x * halfPi);
        if (p <= 0.0) {
            l[i] = static_cast<float>(il[i] + ir[i] * gl);
            r[i] = static_cast<float>(ir[i] * gr);
        } else {
            l[i] = static_cast<float>(il[i] * gl);
            r[i] = static_cast<float>(ir[i] + il[i] * gr);
        }
    }
}

namespace {

void normalize3(double v[3]) {
    const double m = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (m > 0.0) {
        v[0] /= m;
        v[1] /= m;
        v[2] /= m;
    }
}

void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// PannerNode with panningModel 'HRTF': the engine's own head (spatial/listener.h),
// each side of a stereo input to its own ear.
void processHrtfPanner(RenderNode& n, const AudioBus& in, const SpatialResult& where, double gain,
                       const KernelContext& k, AudioBus& out) {
    if (!n.panned) n.headGain = gain;
    n.panned = true;
    float* l = out.channel(0);
    float* r = out.channel(1);
    const float* il = in.channel(0);
    const float* ir = in.channel(in.channels > 1 ? 1 : 0);
    const double step = (gain - n.headGain) / kRenderQuantum;
    for (int i = 0; i < kRenderQuantum; ++i) {
        const double g = n.headGain + step * (i + 1);
        l[i] = static_cast<float>(il[i] * g);
        r[i] = static_cast<float>(ir[i] * g);
    }
    n.headGain = gain;
    chainHrtf(computeHrtfParams(where, static_cast<int>(std::lround(k.sampleRate))), n.head, l, r, kRenderQuantum);
}

struct Panning {
    SpatialResult where;  // straight ahead, for a source at the listener
    double gain = 1.0;    // distance and cone
    double to[4] = {};    // equal power: left from left and right, right from left and right
};

Panning panningOf(const NodeSettings& s, const ListenerState& listener, const double src[3], const double orient[3],
                  bool mono) {
    Panning p;
    // Azimuth (Web Audio, "Azimuth and Elevation").
    double rel[3] = {src[0] - listener.pos[0], src[1] - listener.pos[1], src[2] - listener.pos[2]};
    const double distance = std::sqrt(dot3(rel, rel));
    double azimuth = 0.0;
    if (distance > 0.0) {
        double dir[3] = {rel[0], rel[1], rel[2]};
        normalize3(dir);
        double front[3] = {listener.forward[0], listener.forward[1], listener.forward[2]};
        double up[3] = {listener.up[0], listener.up[1], listener.up[2]};
        double right[3];
        cross3(front, up, right);
        normalize3(right);
        double upn[3];
        cross3(right, front, upn);
        normalize3(upn);
        const double upProj = dot3(dir, upn);
        double frontn[3] = {front[0], front[1], front[2]};
        normalize3(frontn);
        p.where.pan = static_cast<float>(dot3(dir, right));
        p.where.frontBack = static_cast<float>(dot3(dir, frontn));
        p.where.elevation = static_cast<float>(upProj);
        double proj[3] = {dir[0] - upProj * upn[0], dir[1] - upProj * upn[1], dir[2] - upProj * upn[2]};
        normalize3(proj);
        azimuth = std::acos(std::clamp(dot3(proj, right), -1.0, 1.0)) * 180.0 / std::numbers::pi;
        if (dot3(proj, front) < 0.0) azimuth = 360.0 - azimuth;
        azimuth = (azimuth >= 0.0 && azimuth <= 270.0) ? 90.0 - azimuth : 450.0 - azimuth;
    }
    if (azimuth < -90.0) azimuth = -180.0 - azimuth;
    else if (azimuth > 90.0) azimuth = 180.0 - azimuth;

    // Distance gain.
    double dg = 1.0;
    const double ref = s.refDistance, maxd = s.maxDistance, roll = s.rolloffFactor;
    if (s.distance == PannerDistance::Linear) {
        const double dd = std::clamp(distance, ref, maxd);
        dg = maxd > ref ? 1.0 - std::min(roll, 1.0) * (dd - ref) / (maxd - ref) : 1.0;
    } else if (s.distance == PannerDistance::Exponential) {
        dg = ref > 0.0 ? std::pow(std::max(distance, ref) / ref, -roll) : 1.0;
    } else {
        dg = ref > 0.0 ? ref / (ref + roll * (std::max(distance, ref) - ref)) : 1.0;
    }
    // Cone gain.
    double cg = 1.0;
    if (!(s.coneInnerAngle >= 360.0 && s.coneOuterAngle >= 360.0) && distance > 0.0) {
        double o[3] = {orient[0], orient[1], orient[2]};
        normalize3(o);
        if (dot3(o, o) > 0.0) {
            double toListener[3] = {-rel[0], -rel[1], -rel[2]};
            normalize3(toListener);
            const double angle = std::acos(std::clamp(dot3(toListener, o), -1.0, 1.0)) * 180.0 / std::numbers::pi;
            const double absAngle = std::abs(angle);
            const double inner = std::abs(s.coneInnerAngle) / 2.0, outer = std::abs(s.coneOuterAngle) / 2.0;
            if (absAngle <= inner) cg = 1.0;
            else if (absAngle >= outer) cg = s.coneOuterGain;
            else cg = 1.0 + (s.coneOuterGain - 1.0) * (absAngle - inner) / (outer - inner);
        }
    }
    const double g = p.gain = dg * cg;
    const double halfPi = std::numbers::pi / 2.0;
    double* to = p.to;
    if (mono) {
        const double x = (azimuth + 90.0) / 180.0;
        to[0] = std::cos(x * halfPi) * g;
        to[2] = std::sin(x * halfPi) * g;
    } else {
        const double x = azimuth <= 0.0 ? (azimuth + 90.0) / 90.0 : azimuth / 90.0;
        const double gl = std::cos(x * halfPi), gr = std::sin(x * halfPi);
        if (azimuth <= 0.0) to[0] = g, to[1] = gl * g, to[3] = gr * g;
        else to[0] = gl * g, to[2] = gr * g, to[3] = g;
    }
    return p;
}

// Where the source, or the listener, moves on a timeline: each frame its own.
void processMovingPanner(RenderNode& n, const AudioBus& in, const float at[][kRenderQuantum], const KernelContext& k,
                         AudioBus& out) {
    const float* il = in.channel(0);
    const float* ir = in.channels > 1 ? in.channel(1) : nullptr;
    ListenerState listener = k.listener;
    for (int i = 0; i < kRenderQuantum; ++i) {
        if (k.listenerPath) {
            double* fields[3] = {listener.pos, listener.forward, listener.up};
            for (size_t j = 0; j < 9; ++j) fields[j / 3][j % 3] = k.listenerPath[j][static_cast<size_t>(i)];
        }
        const double src[3] = {at[0][i], at[1][i], at[2][i]}, orient[3] = {at[3][i], at[4][i], at[5][i]};
        const Panning p = panningOf(*n.settings, listener, src, orient, !ir);
        const double a = il[i], b = ir ? ir[i] : 0.0;
        out.channel(0)[i] = static_cast<float>(a * p.to[0] + b * p.to[1]);
        out.channel(1)[i] = static_cast<float>(a * p.to[2] + b * p.to[3]);
        if (i == kRenderQuantum - 1) std::copy(p.to, p.to + 4, n.panGains);
    }
    n.panned = true;
}

}  // namespace

void processPanner(RenderNode& n, const AudioBus& in, const float at[][kRenderQuantum], bool constant,
                   const KernelContext& k, AudioBus& out) {
    out.setSilent(2);
    const NodeSettings& s = *n.settings;
    if (in.silent && !s.hrtf) {
        n.panned = false;
        return;
    }
    out.silent = false;
    const bool mono = in.channels == 1;
    const double src[3] = {at[0][0], at[1][0], at[2][0]}, orient[3] = {at[3][0], at[4][0], at[5][0]};
    if (s.hrtf) {
        const Panning p = panningOf(s, k.listener, src, orient, mono);
        return processHrtfPanner(n, in, p.where, p.gain, k, out);
    }
    if (!constant || k.listenerPath) return processMovingPanner(n, in, at, k, out);
    const Panning p = panningOf(s, k.listener, src, orient, mono);
    const double* to = p.to;
    // Live, a source that moves glides there over the quantum.
    double from[4], step[4];
    for (int i = 0; i < 4; ++i) {
        from[i] = k.live && n.panned ? n.panGains[i] : to[i];
        step[i] = (to[i] - from[i]) / kRenderQuantum;
        n.panGains[i] = to[i];
    }
    n.panned = true;
    const float* il = in.channel(0);
    const float* ir = in.channels > 1 ? in.channel(1) : nullptr;
    float* l = out.channel(0);
    float* r = out.channel(1);
    for (int i = 0; i < kRenderQuantum; ++i) {
        double m[4];
        for (int j = 0; j < 4; ++j) m[j] = from[j] + step[j] * (i + 1);
        const double a = il[i], b = ir ? ir[i] : 0.0;
        l[i] = static_cast<float>(a * m[0] + b * m[1]);
        r[i] = static_cast<float>(a * m[2] + b * m[3]);
    }
}

}  // namespace broaudio::api
