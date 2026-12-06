// Knapsack-budget D-optimal design via supermodular branch-and-bound.
//
//   maximize_{S}  logdet M(S)   s.t.  sum_{i in S} w_i <= B,
//   M(S) = eps I + sum_{i in S} a_i a_i^T / sigma_i^2.
//
// The acquisition weights w_i (read from the instance's cost column) are heterogeneous, so this is
// a 0/1-knapsack side constraint rather than a cardinality cap. The greedy heuristic (cost-benefit /
// ratio greedy) has NO approximation guarantee under a knapsack constraint, so the exact B&B is
// motivated.
//
// BOUND: logdet M is monotone submodular, so the marginal gain of adding j at A,
//   gain_j(A) = log(1 + a_j^T M(A)^{-1} a_j / sigma_j^2),
// over-estimates its gain in any superset. The best completion T with w(T) <= B' (remaining budget)
// therefore satisfies  logdet M(A u T) <= logdet M(A) + max_{w(T)<=B'} sum_{j in T} gain_j, and the
// inner max is upper-bounded by its LP / FRACTIONAL-KNAPSACK relaxation (sort by gain/weight). This
// is the natural generalization of the cardinality additive bound (w_i=1 -> take the top-(B') gains).
//
// Reads the same instance files as dopt (cost column = knapsack weight w_i).
//   knap_dopt INSTANCE --budget B [--budget-frac F] [--greedy] [--brute] [--time-limit T]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Instance {
    int p = 0, d = 0;
    double eps = 1.0;
    std::vector<double> sigma2, w;              // w = knapsack weight (cost column)
    std::vector<std::vector<double>> a;
};

bool readInstance(const std::string& path, Instance& in) {
    std::ifstream f(path);
    if (!f) { std::cerr << "cannot open " << path << "\n"; return false; }
    std::string line;
    auto next = [&](std::string& out) -> bool {
        while (std::getline(f, line)) {
            size_t s = line.find_first_not_of(" \t\r\n");
            if (s == std::string::npos || line[s] == '#') continue;
            out = line; return true;
        }
        return false;
    };
    std::string l;
    if (!next(l)) return false; { std::istringstream is(l); is >> in.p >> in.d; }
    if (!next(l)) return false; { std::istringstream is(l); is >> in.eps; }
    in.sigma2.assign(in.p, 1.0); in.w.assign(in.p, 1.0);
    in.a.assign(in.p, std::vector<double>(in.d, 0.0));
    for (int i = 0; i < in.p; ++i) {
        if (!next(l)) return false;
        std::istringstream is(l); is >> in.w[i] >> in.sigma2[i];
        for (int r = 0; r < in.d; ++r) is >> in.a[i][r];
    }
    return true;
}

// ---- dense symmetric linear algebra -------------------------------------------------------------
bool cholesky(const std::vector<double>& M, int n, std::vector<double>& L) {
    L.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = M[(size_t)i * n + j];
            for (int t = 0; t < j; ++t) s -= L[(size_t)i * n + t] * L[(size_t)j * n + t];
            if (i == j) { if (s <= 0.0) return false; L[(size_t)i * n + j] = std::sqrt(s); }
            else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    return true;
}
double logDetFromCholesky(const std::vector<double>& L, int n) {
    double s = 0.0; for (int i = 0; i < n; ++i) s += std::log(L[(size_t)i * n + i]); return 2.0 * s;
}
double quadForm(const std::vector<double>& L, int n, const std::vector<double>& a, std::vector<double>& y) {
    for (int i = 0; i < n; ++i) {
        double s = a[i]; for (int t = 0; t < i; ++t) s -= L[(size_t)i * n + t] * y[t];
        y[i] = s / L[(size_t)i * n + i];
    }
    double q = 0.0; for (int i = 0; i < n; ++i) q += y[i] * y[i]; return q;
}

void buildInfo(const Instance& in, const std::vector<int>& S, std::vector<double>& M) {
    const int d = in.d;
    M.assign((size_t)d * d, 0.0);
    for (int r = 0; r < d; ++r) M[(size_t)r * d + r] = in.eps;
    for (int j : S) {
        const double iv = 1.0 / in.sigma2[j];
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) M[(size_t)r * d + c] += iv * in.a[j][r] * in.a[j][c];
    }
}
void buildInfoFrac(const Instance& in, const std::vector<double>& z, std::vector<double>& M) {
    const int d = in.d;
    M.assign((size_t)d * d, 0.0);
    for (int r = 0; r < d; ++r) M[(size_t)r * d + r] = in.eps;
    for (int j = 0; j < in.p; ++j) if (z[j] > 0.0) {
        const double iv = z[j] / in.sigma2[j];
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) M[(size_t)r * d + c] += iv * in.a[j][r] * in.a[j][c];
    }
}
double logDet(const Instance& in, const std::vector<int>& S) {
    std::vector<double> M, L; buildInfo(in, S, M);
    return cholesky(M, in.d, L) ? logDetFromCholesky(L, in.d) : -kInf;
}

// Fractional-knapsack value: max sum of gains with total weight <= cap (LP relaxation).
double fracKnap(std::vector<std::pair<double, double>> gw, double cap) {  // (gain, weight)
    // Items without gain are skipped and zero-weight items are taken whole, so only items with positive
    // gain and weight are sorted. A (gain 0, weight 0) item would compare as tied with every item, which is
    // not a strict weak ordering, and could end the greedy fill early.
    double tot = 0.0;
    std::vector<std::pair<double, double>> pos;
    pos.reserve(gw.size());
    for (auto& [g, w] : gw) {
        if (g <= 0.0) continue;
        if (w <= 1e-15) tot += g; else pos.push_back({g, w});
    }
    std::sort(pos.begin(), pos.end(), [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
        return a.first * b.second > b.first * a.second;     // gain/weight desc; all g, w > 0 here
    });
    for (auto& [g, w] : pos) {
        if (w <= cap) { tot += g; cap -= w; }
        else { tot += g * (cap / w); break; }
    }
    return tot;
}

// Solve M x = b for SPD M given its Cholesky L (M = L L^T): forward L y = b, back L^T x = y.
void solveChol(const std::vector<double>& L, int d, const double* b, double* x) {
    std::vector<double> y(d);
    for (int i = 0; i < d; ++i) { double s = b[i]; for (int t = 0; t < i; ++t) s -= L[(size_t)i * d + t] * y[t]; y[i] = s / L[(size_t)i * d + i]; }
    for (int i = d - 1; i >= 0; --i) { double s = y[i]; for (int t = i + 1; t < d; ++t) s -= L[(size_t)t * d + i] * x[t]; x[i] = s / L[(size_t)i * d + i]; }
}
// M(sel)^{-1} (dense) and logdet, from scratch (used at the root and for periodic drift refresh).
bool invSPD(const Instance& in, const std::vector<int>& sel, std::vector<double>& Ninv, double& logDet) {
    const int d = in.d;
    std::vector<double> M, L; buildInfo(in, sel, M);
    if (!cholesky(M, d, L)) return false;
    logDet = logDetFromCholesky(L, d);
    Ninv.assign((size_t)d * d, 0.0);
    std::vector<double> e(d, 0.0), col(d);
    for (int j = 0; j < d; ++j) { e[j] = 1.0; solveChol(L, d, e.data(), col.data()); for (int r = 0; r < d; ++r) Ninv[(size_t)r * d + j] = col[r]; e[j] = 0.0; }
    return true;
}
double quadNinv(const std::vector<double>& Ninv, int d, const std::vector<double>& a) {  // a^T Ninv a
    double q = 0.0;
    for (int r = 0; r < d; ++r) { double s = 0.0; for (int c = 0; c < d; ++c) s += Ninv[(size_t)r * d + c] * a[c]; q += a[r] * s; }
    return q;
}

// ---- branch and bound (Sherman-Morrison threaded) -----------------------------------------------
struct Stats { std::uint64_t nodes = 0, fathoms = 0, refreshes = 0; };

class Solver {
public:
    Solver(const Instance& in, double B, double timeLimit, int refreshEvery = 32)
        : in_(in), B_(B), timeLimit_(timeLimit), refreshEvery_(refreshEvery),
          start_(std::chrono::steady_clock::now()) {}
    void solve() {
        const int d = in_.d;
        std::vector<int> sel, freeV(in_.p);
        std::iota(freeV.begin(), freeV.end(), 0);
        std::vector<double> Ninv((size_t)d * d, 0.0);
        for (int r = 0; r < d; ++r) Ninv[(size_t)r * d + r] = 1.0 / in_.eps;   // M(empty)^{-1} = (1/eps) I
        const double logDet0 = d * std::log(in_.eps);
        std::vector<double> qFree(in_.p);
        for (int j = 0; j < in_.p; ++j) { double n2 = 0.0; for (double v : in_.a[j]) n2 += v * v; qFree[j] = n2 / in_.eps; }
        best_bound_ = branch(sel, freeV, 0.0, std::move(Ninv), logDet0, std::move(qFree), 0);
    }
    double best() const { return incumbent_; }
    const std::vector<int>& bestSet() const { return incSet_; }
    const Stats& stats() const { return st_; }
    bool timedOut() const { return timedOut_; }

private:
    bool timeUp() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() > timeLimit_;
    }
    // sel = selected (feasible). usedW = sum weights. Ninv,logDet threaded; qFree[t]=a_{freeV[t]}^T Ninv a.
    // Returns a valid upper bound on logdet attainable in this subtree; root return = dual bound.
    double branch(std::vector<int>& sel, const std::vector<int>& freeV, double usedW,
                  std::vector<double> Ninv, double ld, std::vector<double> qFree, int sinceRefresh) {
        ++st_.nodes;
        const int d = in_.d;
        if (sinceRefresh >= refreshEvery_) {              // rebuild from scratch to bound FP drift;
                                                           // refreshEvery_=1 (--no-thread) forces
                                                           // full O(d^3+pd^2) refactorization at
                                                           // every node instead of the threaded
                                                           // O(d^2+pd) Sherman-Morrison update
            invSPD(in_, sel, Ninv, ld);
            for (size_t t = 0; t < freeV.size(); ++t) qFree[t] = quadNinv(Ninv, d, in_.a[freeV[t]]);
            sinceRefresh = 0; ++st_.refreshes;
        }
        if (ld > incumbent_ + 1e-9) {                     // re-evaluate exactly before accepting
            double exact = logDet(in_, sel);
            if (exact > incumbent_ + 1e-12) { incumbent_ = exact; incSet_ = sel; }
        }

        const double rem = B_ - usedW;
        std::vector<std::pair<double, double>> gw; gw.reserve(freeV.size());
        std::vector<double> gains(freeV.size());
        for (size_t t = 0; t < freeV.size(); ++t) {
            gains[t] = std::log1p(qFree[t] / in_.sigma2[freeV[t]]);
            gw.push_back({gains[t], in_.w[freeV[t]]});
        }
        const double nodeBound = ld + fracKnap(gw, rem);
        if (nodeBound <= incumbent_ + 1e-9) { ++st_.fathoms; return nodeBound; }
        if (timeUp()) { timedOut_ = true; return nodeBound; }

        int starPos = -1; double bestRatio = -kInf;
        for (size_t t = 0; t < freeV.size(); ++t) {
            if (in_.w[freeV[t]] > rem + 1e-12) continue;
            double ratio = gains[t] / std::max(in_.w[freeV[t]], 1e-12);
            if (ratio > bestRatio) { bestRatio = ratio; starPos = (int)t; }
        }
        if (starPos < 0) return ld;                          // leaf: nothing else fits
        const int jStar = freeV[starPos];

        std::vector<int> childFree; childFree.reserve(freeV.size() - 1);
        std::vector<double> qClose; qClose.reserve(freeV.size() - 1);
        for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) { childFree.push_back(freeV[t]); qClose.push_back(qFree[t]); }

        // ---- open child: M' = M + w w^T, w = a_{j*}/sigma_{j*}; rank-one update of Ninv, logDet, q ----
        // When refreshEvery_==1 (--no-thread) the child always refreshes from scratch on entry
        // (sinceRefresh+1 >= 1), so this threaded update would be computed only to be discarded;
        // skip it so the ablation measures refactorization-only cost.
        std::vector<double> NinvOpen; double logDetOpen = 0.0;
        std::vector<double> qOpen(childFree.size(), 0.0);
        if (refreshEvery_ > 1) {
            const double invSig = 1.0 / std::sqrt(in_.sigma2[jStar]);
            std::vector<double> wv(d), g(d, 0.0);
            for (int r = 0; r < d; ++r) wv[r] = in_.a[jStar][r] * invSig;
            for (int r = 0; r < d; ++r) { const double* Nr = &Ninv[(size_t)r * d]; double s = 0.0; for (int c = 0; c < d; ++c) s += Nr[c] * wv[c]; g[r] = s; }
            double wg = 0.0; for (int r = 0; r < d; ++r) wg += wv[r] * g[r];
            const double denom = 1.0 + wg, invDen = 1.0 / denom;
            NinvOpen = Ninv;
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) NinvOpen[(size_t)r * d + c] -= g[r] * g[c] * invDen;
            logDetOpen = ld + std::log(denom);
            for (size_t t = 0; t < childFree.size(); ++t) {
                const auto& aj = in_.a[childFree[t]];
                double ag = 0.0; for (int r = 0; r < d; ++r) ag += aj[r] * g[r];
                qOpen[t] = qClose[t] - ag * ag * invDen;
            }
        } else {
            NinvOpen.assign(Ninv.size(), 0.0);   // overwritten by refresh on child entry
        }

        sel.push_back(jStar);
        double ubo = branch(sel, childFree, usedW + in_.w[jStar], std::move(NinvOpen), logDetOpen, std::move(qOpen), sinceRefresh + 1);
        sel.pop_back();
        if (timedOut_) {                                     // close sibling unexplored: its frac-knapsack
            std::vector<std::pair<double, double>> gwc; gwc.reserve(freeV.size() - 1);  // bound (jStar excluded)
            for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) gwc.push_back({gains[t], in_.w[freeV[t]]});
            double closeUB = ld + fracKnap(gwc, rem);
            return std::max(ubo, closeUB);
        }
        double ubc = branch(sel, childFree, usedW, std::move(Ninv), ld, std::move(qClose), sinceRefresh);  // close: inherit
        return std::max(ubo, ubc);
    }

public:
    double dualBound() const { return best_bound_; }

private:
    const Instance& in_;
    double B_, timeLimit_;
    int refreshEvery_ = 32;   // exact-rebuild interval; ablation: --no-thread/--refresh 1 forces
                              // full O(d^3+pd^2) refactorization every node instead of the
                              // threaded O(d^2+pd) Sherman-Morrison update
    std::chrono::steady_clock::time_point start_;
    double incumbent_ = -kInf;
    double best_bound_ = kInf;
    std::vector<int> incSet_;
    Stats st_;
    bool timedOut_ = false;
};

// ---- baselines ----------------------------------------------------------------------------------
// Greedy variants: repeatedly add the fitting item maximizing either the raw marginal gain
// ("basic") or the marginal gain per unit weight ("ratio" / modified -- the cost-benefit greedy).
std::vector<int> greedyKnap(const Instance& in, double B, bool ratio) {
    std::vector<int> S; std::vector<char> taken(in.p, 0);
    double used = 0.0;
    while (true) {
        std::vector<double> M, L; buildInfo(in, S, M);
        if (!cholesky(M, in.d, L)) break;
        std::vector<double> y(in.d);
        int best = -1; double bestScore = 0.0;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j] || used + in.w[j] > B + 1e-12) continue;
            double gain = std::log1p(quadForm(L, in.d, in.a[j], y) / in.sigma2[j]);
            double score = ratio ? gain / std::max(in.w[j], 1e-12) : gain;
            if (score > bestScore) { bestScore = score; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1; used += in.w[best];
    }
    return S;
}

// Ratio-greedy completion from a fixed (feasible) seed set: seed is kept, its weight pre-used, then
// non-seed items are added by best marginal/weight that still fits. Shared by the guaranteed variants.
std::vector<int> ratioCompleteFrom(const Instance& in, double B, const std::vector<int>& seed) {
    std::vector<int> S = seed; std::vector<char> taken(in.p, 0);
    double used = 0.0;
    for (int j : seed) { taken[j] = 1; used += in.w[j]; }
    while (true) {
        std::vector<double> M, L; buildInfo(in, S, M);
        if (!cholesky(M, in.d, L)) break;
        std::vector<double> y(in.d);
        int best = -1; double bestScore = 0.0;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j] || used + in.w[j] > B + 1e-12) continue;
            double gain = std::log1p(quadForm(L, in.d, in.a[j], y) / in.sigma2[j]);
            double score = gain / std::max(in.w[j], 1e-12);
            if (score > bestScore) { bestScore = score; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1; used += in.w[best];
    }
    return S;
}

// Modified greedy (Khuller-Moss-Naor / Lin-Bilmes): the better of the ratio greedy and the single
// most valuable feasible item. This is the variant with the (1/2)(1-1/e) knapsack guarantee; plain
// ratio greedy alone has none (it can be baited into efficient-but-redundant items).
std::vector<int> greedyModified(const Instance& in, double B) {
    std::vector<int> S = greedyKnap(in, B, true);
    double v = logDet(in, S);
    int best = -1; double bv = -kInf;                          // most valuable feasible singleton
    for (int j = 0; j < in.p; ++j) if (in.w[j] <= B + 1e-12) { double vj = logDet(in, {j}); if (vj > bv) { bv = vj; best = j; } }
    return (best >= 0 && bv > v) ? std::vector<int>{best} : S;
}

// Sviridenko (1-1/e): best over all feasible seed sets T (|T|<=3) of T + ratio-greedy completion.
// O(p^3) completions; capped at the same time limit as the B&B solver -- if it expires before the
// enumeration finishes, returns the best feasible design found so far and sets completed=false
// (its gap is then still valid but the (1-1/e) guarantee no longer holds).
std::vector<int> greedyEnum3(const Instance& in, double B, double timeLimit, bool& completed) {
    std::vector<int> bestS; double bestV = -kInf;
    const auto start = std::chrono::steady_clock::now();
    auto timeUp = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > timeLimit; };
    auto consider = [&](std::vector<int> seed) {
        std::vector<int> S = ratioCompleteFrom(in, B, seed);
        double v = logDet(in, S); if (v > bestV) { bestV = v; bestS = S; }
    };
    completed = true;
    const int p = in.p;
    consider({});
    bool stop = false;
    for (int i = 0; i < p && !stop; ++i) { if (in.w[i] > B + 1e-12) continue; consider({i});
        for (int j = i + 1; j < p && !stop; ++j) { if (in.w[i] + in.w[j] > B + 1e-12) continue; consider({i, j});
            for (int k = j + 1; k < p; ++k) { if (in.w[i] + in.w[j] + in.w[k] > B + 1e-12) continue; consider({i, j, k});
                if (timeUp()) { stop = true; completed = false; break; } } } }
    return bestS;
}

// Joshi-Boyd convex relaxation max logdet M(z) s.t. z in [0,1], sum w_i z_i <= B, by Frank-Wolfe
// (LMO = fractional knapsack of the gradient), then round (z* descending, greedily fill the budget).
struct RelaxRound { double relaxLogDet, roundLogDet; std::vector<int> roundedSet; int iters; };
RelaxRound relaxRound(const Instance& in, double B, int maxIter = 3000) {
    const int p = in.p, d = in.d;
    std::vector<double> z(p, 0.0), y(d);
    int it = 0;
    for (; it < maxIter; ++it) {
        std::vector<double> M, L; buildInfoFrac(in, z, M);
        if (!cholesky(M, d, L)) break;
        std::vector<double> g(p);
        for (int t = 0; t < p; ++t) g[t] = quadForm(L, d, in.a[t], y) / in.sigma2[t];   // dlogdet/dz_t
        std::vector<int> ord(p); std::iota(ord.begin(), ord.end(), 0);                   // LMO: frac knapsack
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return g[a] * in.w[b] > g[b] * in.w[a]; });
        std::vector<double> s(p, 0.0); double cap = B;
        for (int j : ord) {
            if (g[j] <= 0.0) break;
            if (in.w[j] <= 1e-15) { s[j] = 1.0; continue; }
            if (in.w[j] <= cap) { s[j] = 1.0; cap -= in.w[j]; }
            else { s[j] = cap / in.w[j]; cap = 0.0; break; }
        }
        double gap = 0.0; for (int t = 0; t < p; ++t) gap += g[t] * (s[t] - z[t]);
        if (gap <= 1e-7) break;
        double gamma = 2.0 / (it + 2.0);
        for (int t = 0; t < p; ++t) z[t] += gamma * (s[t] - z[t]);
    }
    std::vector<double> Mb, Lb; buildInfoFrac(in, z, Mb);
    double relaxLogDet = cholesky(Mb, d, Lb) ? logDetFromCholesky(Lb, d) : kInf;
    std::vector<int> ord(p); std::iota(ord.begin(), ord.end(), 0);                        // round
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a] > z[b]; });
    std::vector<int> R; double used = 0.0;
    for (int j : ord) if (used + in.w[j] <= B + 1e-12) { R.push_back(j); used += in.w[j]; }
    return {relaxLogDet, logDet(in, R), R, it};
}
double bruteKnap(const Instance& in, double B, std::vector<int>& bestSet) {
    double best = -kInf;
    for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << in.p); ++mask) {
        double wsum = 0.0; std::vector<int> S;
        for (int j = 0; j < in.p; ++j) if (mask & (std::uint64_t(1) << j)) { S.push_back(j); wsum += in.w[j]; }
        if (wsum > B + 1e-12) continue;
        double v = logDet(in, S);
        if (v > best) { best = v; bestSet = S; }
    }
    return best;
}
void printSet(const std::vector<int>& s) {
    std::cout << "{"; for (size_t i = 0; i < s.size(); ++i) std::cout << s[i] << (i + 1 < s.size() ? "," : ""); std::cout << "}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: knap_dopt INSTANCE --budget B [--budget-frac F] [--greedy] [--brute] [--time-limit T] [--no-thread | --refresh N]\n"; return 1; }
    std::string path = argv[1];
    double B = -1, Bfrac = -1, timeLimit = 300.0;
    bool greedy = false, brute = false;
    int refreshEvery = 32;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--budget" && i + 1 < argc) B = std::atof(argv[++i]);
        else if (a == "--budget-frac" && i + 1 < argc) Bfrac = std::atof(argv[++i]);
        else if (a == "--greedy") greedy = true;
        else if (a == "--brute") brute = true;
        else if (a == "--time-limit" && i + 1 < argc) timeLimit = std::atof(argv[++i]);
        else if (a == "--no-thread") refreshEvery = 1;    // ablation: force full refactorization every node
        else if (a == "--refresh" && i + 1 < argc) refreshEvery = std::atoi(argv[++i]);
        else { std::cerr << "unknown option: " << a << "\n"; return 1; }
    }
    Instance in;
    if (!readInstance(path, in)) return 1;
    double totalW = 0.0; for (double w : in.w) totalW += w;
    if (Bfrac > 0) B = Bfrac * totalW;                    // budget as fraction of total weight
    if (B <= 0) { std::cerr << "need --budget B or --budget-frac F\n"; return 1; }

    std::cout << "instance=" << path << " p=" << in.p << " d=" << in.d
              << " budget=" << B << " total_weight=" << totalW << "\n";

    auto t0 = std::chrono::steady_clock::now();
    Solver solver(in, B, timeLimit, refreshEvery);
    solver.solve();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double usedW = 0.0; for (int j : solver.bestSet()) usedW += in.w[j];
    std::cout << "status=" << (solver.timedOut() ? "TimeLimit" : "Optimal") << "\n";
    std::cout << "logdet=" << solver.best() << "\n";
    {   // B&B dual bound + certified optimality gap of the incumbent (0 if proven optimal)
        const double inc = solver.best(), dual = solver.dualBound();
        double og = (std::isfinite(dual) && std::abs(inc) > 1e-12) ? (dual - inc) / std::abs(inc) * 100.0 : 0.0;
        std::cout << "dual_bound=" << dual << " opt_gap_percent=" << std::max(0.0, og) << "\n";
    }
    std::cout << "selected="; printSet(solver.bestSet());
    std::cout << " size=" << solver.bestSet().size() << " used_weight=" << usedW << "\n";
    std::cout << "nodes=" << solver.stats().nodes << " fathoms=" << solver.stats().fathoms
              << " refreshes=" << solver.stats().refreshes << "\n";
    std::cout << "solve_time_seconds=" << sec << "\n";
    std::cout << "nodes_per_second=" << (sec > 0 ? solver.stats().nodes / sec : 0.0)
              << " refresh_every=" << refreshEvery << "\n";

    auto gapOf = [&](double v) { return solver.best() != 0.0 ? (solver.best() - v) / std::abs(solver.best()) * 100.0 : 0.0; };
    if (greedy) {
        auto g0 = std::chrono::steady_clock::now();
        double vb = logDet(in, greedyKnap(in, B, false));          // basic: max marginal that fits
        double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        auto g1 = std::chrono::steady_clock::now();
        double vr = logDet(in, greedyKnap(in, B, true));           // modified: max marginal/weight
        double t2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - g1).count();
        std::cout << "greedy_basic_logdet=" << vb << " greedy_basic_gap_percent=" << gapOf(vb) << " greedy_basic_time=" << t1 << "\n";
        std::cout << "greedy_ratio_logdet=" << vr << " greedy_ratio_gap_percent=" << gapOf(vr) << " greedy_ratio_time=" << t2 << "\n";

        // modified greedy: ratio OR best single item -- (1/2)(1-1/e) guarantee
        auto gm0 = std::chrono::steady_clock::now();
        double vm = logDet(in, greedyModified(in, B));
        double tm = std::chrono::duration<double>(std::chrono::steady_clock::now() - gm0).count();
        std::cout << "greedy_modified_logdet=" << vm << " greedy_modified_gap_percent=" << gapOf(vm) << " greedy_modified_time=" << tm << "\n";

        // size-3 enumeration greedy (Sviridenko) -- (1-1/e) guarantee; same time limit as the B&B,
        // returns best-so-far if the O(p^3) enumeration does not finish in time (enum3_complete=no)
        auto ge0 = std::chrono::steady_clock::now();
        bool enum3Complete = true;
        double ve = logDet(in, greedyEnum3(in, B, timeLimit, enum3Complete));
        double te = std::chrono::duration<double>(std::chrono::steady_clock::now() - ge0).count();
        std::cout << "greedy_enum3_logdet=" << ve << " greedy_enum3_gap_percent=" << gapOf(ve)
                  << " greedy_enum3_time=" << te << " greedy_enum3_complete=" << (enum3Complete ? "yes" : "no") << "\n";

        auto r0 = std::chrono::steady_clock::now();
        RelaxRound rr = relaxRound(in, B);
        double t3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
        std::cout << "relax_bound_logdet=" << rr.relaxLogDet << "\n";
        std::cout << "rounded_logdet=" << rr.roundLogDet << " rounded_gap_percent=" << gapOf(rr.roundLogDet) << " relax_round_time=" << t3 << "\n";
    }
    if (brute) {
        if (in.p > 24) std::cout << "brute=skipped (p>24)\n";
        else {
            std::vector<int> bs; double bv = bruteKnap(in, B, bs);
            std::cout << "brute_logdet=" << bv << " validity_check=" << (std::abs(bv - solver.best()) <= 1e-6 ? "PASS" : "FAIL") << "\n";
        }
    }
    return 0;
}
