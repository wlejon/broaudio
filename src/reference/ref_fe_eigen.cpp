// The eigensolvers of ref_fe.h: cyclic Jacobi for the small projected
// problem, and shift-invert block Lanczos with full reorthogonalisation in
// the M inner product for the large sparse one.

#include "ref_fe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace broaudio::reference::detail {

void jacobiEigen(std::vector<double> a, int n, std::vector<double>& values, std::vector<double>& v) {
    v.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i) * n + i] = 1.0;
    auto A = [&](int i, int j) -> double& { return a[static_cast<size_t>(i) * n + j]; };
    double scale = 0;
    for (double x : a) scale += x * x;
    scale = std::sqrt(scale);
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) off += A(i, j) * A(i, j);
        }
        if (std::sqrt(off) <= 1e-15 * scale) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A(p, q);
                if (std::fabs(apq) <= 1e-300) continue;
                const double theta = (A(q, q) - A(p, p)) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; ++k) {
                    const double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = A(p, k), aqk = A(q, k);
                    A(p, k) = c * apk - s * aqk;
                    A(q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    double& vkp = v[static_cast<size_t>(k) * n + p];
                    double& vkq = v[static_cast<size_t>(k) * n + q];
                    const double x = vkp, y = vkq;
                    vkp = c * x - s * y;
                    vkq = s * x + c * y;
                }
            }
        }
    }
    std::vector<int> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int x, int y) { return A(x, x) < A(y, y); });
    values.resize(static_cast<size_t>(n));
    std::vector<double> vs(v.size());
    for (int c = 0; c < n; ++c) {
        values[static_cast<size_t>(c)] = A(idx[c], idx[c]);
        for (int r = 0; r < n; ++r) vs[static_cast<size_t>(r) * n + c] = v[static_cast<size_t>(r) * n + idx[c]];
    }
    v.swap(vs);
}

namespace {

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

} // namespace

void lanczosLowest(const ClassSystem& sys, const BandMatrix& factor, double shift, int want,
                   std::vector<EigenPair>& out) {
    out.clear();
    const int n = sys.n;
    const size_t un = static_cast<size_t>(n);
    const int limit = n - (sys.rigid.empty() ? 0 : 1);
    want = std::min(want, limit);
    if (want <= 0) return;
    const int p = std::min(3, limit);

    std::vector<double> mRigid;
    if (!sys.rigid.empty()) {
        mRigid.resize(un);
        sys.ms.multiply(sys.rigid.data(), mRigid.data());
    }
    std::vector<std::vector<double>> Q, MQ, W;
    uint64_t seed = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(sys.cls * 7919 + n);
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(seed >> 11) * (1.0 / 9007199254740992.0) - 0.5;
    };
    std::vector<double> mv(un);
    // Orthogonalise v against the rigid mode and the basis (twice), M-normalise
    // and append it; a vector that vanishes is replaced by a random one.
    auto append = [&](std::vector<double> v) {
        for (int attempt = 0; attempt < 4; ++attempt) {
            sys.ms.multiply(v.data(), mv.data());
            const double before = std::sqrt(std::max(0.0, dot(v, mv)));
            for (int pass = 0; pass < 2; ++pass) {
                if (!mRigid.empty()) {
                    const double c = dot(mRigid, v);
                    for (size_t i = 0; i < un; ++i) v[i] -= c * sys.rigid[i];
                }
                for (size_t q = 0; q < Q.size(); ++q) {
                    const double c = dot(MQ[q], v);
                    const std::vector<double>& qq = Q[q];
                    for (size_t i = 0; i < un; ++i) v[i] -= c * qq[i];
                }
            }
            sys.ms.multiply(v.data(), mv.data());
            const double nrm = std::sqrt(std::max(0.0, dot(v, mv)));
            if (nrm > 1e-10 * before && nrm > 0) {
                for (size_t i = 0; i < un; ++i) {
                    v[i] /= nrm;
                    mv[i] /= nrm;
                }
                Q.push_back(v);
                MQ.push_back(mv);
                return true;
            }
            for (double& x : v) x = rnd();
        }
        return false;
    };

    for (int b = 0; b < p; ++b) {
        std::vector<double> v(un);
        for (double& x : v) x = rnd();
        append(std::move(v));
    }
    int check = std::min(limit, 2 * want + 4 * p + 8);
    std::vector<double> T, vals, vecs, prev;
    while (true) {
        // Grow the Krylov basis: column t's image under (K - shift M)^-1 M yields column t + p.
        while (static_cast<int>(W.size()) < check && W.size() < Q.size()) {
            const size_t t = W.size();
            std::vector<double> w = MQ[t];
            factor.solve(w.data());
            W.push_back(w);
            if (static_cast<int>(Q.size()) < limit) append(w);
        }
        const int m = static_cast<int>(W.size());
        T.assign(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m; ++i) {
            for (int j = i; j < m; ++j) {
                const double v = 0.5 * (dot(MQ[i], W[j]) + dot(MQ[j], W[i]));
                T[static_cast<size_t>(i) * m + j] = T[static_cast<size_t>(j) * m + i] = v;
            }
        }
        jacobiEigen(T, m, vals, vecs);
        // theta = 1 / (lambda - shift): the lowest lambda is the largest theta.
        std::vector<EigenPair> pairs;
        bool converged = true;
        std::vector<double> kx(un), mx(un);
        for (int r = 0; r < want && r < m; ++r) {
            const int col = m - 1 - r;
            const double theta = vals[static_cast<size_t>(col)];
            EigenPair e;
            e.lambda = theta > 0 ? shift + 1.0 / theta : 1e300;
            e.x.assign(un, 0.0);
            for (int i = 0; i < m; ++i) {
                const double y = vecs[static_cast<size_t>(i) * m + col];
                const std::vector<double>& qi = Q[static_cast<size_t>(i)];
                for (size_t k = 0; k < un; ++k) e.x[k] += y * qi[k];
            }
            sys.ks.multiply(e.x.data(), kx.data());
            sys.ms.multiply(e.x.data(), mx.data());
            double rr = 0, kk = 0;
            for (size_t k = 0; k < un; ++k) {
                const double d = kx[k] - e.lambda * mx[k];
                rr += d * d;
                kk += kx[k] * kx[k];
            }
            e.residual = kk > 0 ? std::sqrt(rr / kk) : 1.0;
            // Converged when the residual is small, or when the Ritz value has
            // stopped moving: a thin body's bending modes sit on a rounding
            // floor of the residual set by its in-plane stiffness.
            const bool settled = static_cast<size_t>(r) < prev.size() &&
                                 std::fabs(e.lambda - prev[static_cast<size_t>(r)]) <= 1e-10 * std::fabs(e.lambda);
            if (!(e.residual < 1e-6) && !settled) converged = false;
            pairs.push_back(std::move(e));
        }
        prev.clear();
        for (const EigenPair& e : pairs) prev.push_back(e.lambda);
        if (converged || m >= limit || m >= 8 * want + 64 || static_cast<int>(Q.size()) <= m) {
            std::sort(pairs.begin(), pairs.end(), [](const EigenPair& a, const EigenPair& b) { return a.lambda < b.lambda; });
            out = std::move(pairs);
            return;
        }
        check = std::min(limit, m + want / 2 + 2 * p + 8);
    }
}

} // namespace broaudio::reference::detail
