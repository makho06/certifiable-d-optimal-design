// Max-min FAIR / robust D-optimal design via supermodular branch-and-bound.
//
//   maximize_{S in F}   min_g  w_g * logdet M_g(S),
//   M_g(S) = eps * I_{d_g} + sum_{i in S} a_i^(g) a_i^(g)^T / sigma_i^2,   a_i^(g) = W_g a_i,
//   with the feasible family F = {|S| <= k}  (--card)  OR  {sum_{i in S} w_i <= B}  (--budget).
//
// Groups (see groups.hpp): "modes" = contiguous coordinate blocks (principal submatrices);
// "regions" = k-means spatial regions with field-reconstruction features (fair across locations).
// w_g = 1 (raw) or 1/d_g (--normalized: standardized maximin / D-efficiency, max_S min_g
// det(M_g)^{1/d_g}). The min of submodular functions is non-submodular, so greedy has no guarantee;
// each per-group logdet M_g IS submodular, so min_g of the per-group additive bounds is a valid
// (optimistic) upper bound and the B&B is exact. The additive bound uses ANY relaxation of the
// feasible completions: the largest (k-|A|) free gains under cardinality, or the per-group
// FRACTIONAL-KNAPSACK value (sort gain/weight) under a knapsack budget. Knapsack weights w_i are
// read from the instance's cost column, exactly as in dopt_knap.
//
//   fair_dopt INSTANCE (--card K | --budget B | --budget-frac F) [--groups G | --groups-file F]
//             [--grouping modes|regions] [--normalized] [--brute] [--greedy] [--time-limit T]

#include "groups.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using fairgrp::Instance;
using fairgrp::Groups;

constexpr double kInf = std::numeric_limits<double>::infinity();

// ---- dense symmetric linear algebra (row-major n x n) -------------------------------------------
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
double quadForm(const std::vector<double>& L, int n, const std::vector<double>& a,
                std::vector<double>& y) {
    for (int i = 0; i < n; ++i) {
        double s = a[i]; for (int t = 0; t < i; ++t) s -= L[(size_t)i * n + t] * y[t];
        y[i] = s / L[(size_t)i * n + i];
    }
    double q = 0.0; for (int i = 0; i < n; ++i) q += y[i] * y[i]; return q;
}

// ---- per-group oracle (works on precomputed features feat[g][i]) --------------------------------
void buildGroupInfo(const Groups& gr, int g, const Instance& in,
                    const std::vector<int>& selected, std::vector<double>& M) {
    const int n = gr.dg[g];
    M.assign((size_t)n * n, 0.0);
    for (int r = 0; r < n; ++r) M[(size_t)r * n + r] = in.eps;
    for (int j : selected) {
        const auto& f = gr.feat[g][j];
        const double w = 1.0 / in.sigma2[j];
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c) M[(size_t)r * n + c] += w * f[r] * f[c];
    }
}
double groupLogDet(const Groups& gr, int g, const Instance& in, const std::vector<int>& S) {
    std::vector<double> M, L; buildGroupInfo(gr, g, in, S, M);
    return cholesky(M, gr.dg[g], L) ? logDetFromCholesky(L, gr.dg[g]) : -kInf;
}
double fairValue(const Groups& gr, const Instance& in, const std::vector<double>& w,
                 const std::vector<int>& S) {
    double m = kInf;
    for (int g = 0; g < gr.count(); ++g) m = std::min(m, w[g] * groupLogDet(gr, g, in, S));
    return m;
}

// Solve M x = b given Cholesky L (M = L L^T): forward L y = b, back L^T x = y.
void solveChol(const std::vector<double>& L, int n, const double* b, double* x) {
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) { double s = b[i]; for (int t = 0; t < i; ++t) s -= L[(size_t)i * n + t] * y[t]; y[i] = s / L[(size_t)i * n + i]; }
    for (int i = n - 1; i >= 0; --i) { double s = y[i]; for (int t = i + 1; t < n; ++t) s -= L[(size_t)t * n + i] * x[t]; x[i] = s / L[(size_t)i * n + i]; }
}
bool invGroup(const Groups& gr, int g, const Instance& in, const std::vector<int>& sel,
              std::vector<double>& Ninv, double& logDet) {
    const int n = gr.dg[g];
    std::vector<double> M, L; buildGroupInfo(gr, g, in, sel, M);
    if (!cholesky(M, n, L)) return false;
    logDet = logDetFromCholesky(L, n);
    Ninv.assign((size_t)n * n, 0.0);
    std::vector<double> e(n, 0.0), col(n);
    for (int j = 0; j < n; ++j) { e[j] = 1.0; solveChol(L, n, e.data(), col.data()); for (int r = 0; r < n; ++r) Ninv[(size_t)r * n + j] = col[r]; e[j] = 0.0; }
    return true;
}
double quadNinv(const std::vector<double>& Ninv, int n, const std::vector<double>& a) {
    double q = 0.0;
    for (int r = 0; r < n; ++r) { double s = 0.0; for (int c = 0; c < n; ++c) s += Ninv[(size_t)r * n + c] * a[c]; q += a[r] * s; }
    return q;
}

// Fractional-knapsack value: max sum of gains with total weight <= cap (LP relaxation of the 0/1
// knapsack). Used per group for the knapsack maxmin upper bound. Mirrors dopt_knap::fracKnap.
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

// ---- branch and bound (per-group Sherman-Morrison threaded) -------------------------------------
struct Stats { std::uint64_t nodes = 0, fathoms = 0, incumbents = 0, refreshes = 0; };

class Solver {
public:
    Solver(const Instance& in, const Groups& gr, int k, double timeLimit, bool normalized,
           bool fixedCost = false, double costWeight = 1.0, bool knap = false, double budget = 0.0,
           bool matroid = false, std::vector<int> mGroup = {}, std::vector<int> mCap = {},
           bool sizeBound = false, int refreshEvery = 32)
        : in_(in), gr_(gr), k_(k), timeLimit_(timeLimit), fixedCost_(fixedCost),
          costWeight_(costWeight), knap_(knap), B_(budget),
          matroid_(matroid), mGroup_(std::move(mGroup)), mCap_(std::move(mCap)), sizeBound_(sizeBound),
          mC_((int)mCap_.size()), refreshEvery_(refreshEvery), start_(std::chrono::steady_clock::now()) {
        w_.resize(gr.count());
        for (int g = 0; g < gr.count(); ++g) w_[g] = normalized ? 1.0 / (double)gr.dg[g] : 1.0;
    }
    // Remaining per-constraint-group capacities of the partition matroid, given the fixed set A.
    std::vector<int> remCaps(const std::vector<int>& sel) const {
        std::vector<int> rc = mCap_;
        for (int j : sel) --rc[mGroup_[j]];
        return rc;
    }
    // Objective of a concrete set: min-max value minus the fixed-cost charge (0 in cardinality mode).
    double objValue(const std::vector<int>& S) const {
        double v = fairValue(gr_, in_, w_, S);
        if (fixedCost_) { double c = 0.0; for (int j : S) c += in_.cost[j]; v -= costWeight_ * c; }
        return v;
    }
    void solve() {
        const int G = gr_.count();
        std::vector<int> selected, freeV(in_.p);
        std::iota(freeV.begin(), freeV.end(), 0);
        std::vector<std::vector<double>> Ninv(G), qFree(G);
        std::vector<double> logDet(G);
        for (int g = 0; g < G; ++g) {                       // M_g(empty)^{-1} = (1/eps) I
            const int n = gr_.dg[g];
            Ninv[g].assign((size_t)n * n, 0.0);
            for (int r = 0; r < n; ++r) Ninv[g][(size_t)r * n + r] = 1.0 / in_.eps;
            logDet[g] = n * std::log(in_.eps);
            qFree[g].resize(in_.p);
            for (int j = 0; j < in_.p; ++j) { double s = 0.0; for (double v : gr_.feat[g][j]) s += v * v; qFree[g][j] = s / in_.eps; }
        }
        best_bound_ = branch(selected, freeV, 0.0, std::move(Ninv), std::move(logDet), std::move(qFree), 0);
    }
    double best() const { return incumbent_; }
    double dualBound() const { return best_bound_; }        // valid upper bound on the optimum
    const std::vector<int>& bestSet() const { return incumbentSet_; }
    const Stats& stats() const { return st_; }
    bool timedOut() const { return timedOut_; }
    const std::vector<double>& weights() const { return w_; }

private:
    bool timeUp() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() > timeLimit_;
    }
    // Ninv[g],logDet[g] threaded per group; qFree[g][t] = a_{freeV[t]}^(g)^T Ninv[g] a^(g).
    // Returns a valid upper bound on the best (max-min) value attainable in this subtree, so the
    // root return is the global dual bound; (dual - incumbent) is the certified optimality gap.
    double branch(std::vector<int>& selected, const std::vector<int>& freeV, double usedW,
                  std::vector<std::vector<double>> Ninv, std::vector<double> logDet,
                  std::vector<std::vector<double>> qFree, int sinceRefresh) {
        ++st_.nodes;
        const int G = gr_.count();
        if (sinceRefresh >= refreshEvery_) {                // exact rebuild to bound FP drift;
                                                             // refreshEvery_=1 (--no-thread) forces
                                                             // full O(d^3+pd^2) refactorization at
                                                             // every node instead of the threaded
                                                             // O(d^2+pd) Sherman-Morrison update
            for (int g = 0; g < G; ++g) { invGroup(gr_, g, in_, selected, Ninv[g], logDet[g]);
                for (size_t t = 0; t < freeV.size(); ++t) qFree[g][t] = quadNinv(Ninv[g], gr_.dg[g], gr_.feat[g][freeV[t]]); }
            sinceRefresh = 0; ++st_.refreshes;
        }

        std::vector<std::vector<double>> gains(G);
        for (int g = 0; g < G; ++g) { gains[g].resize(freeV.size());
            for (size_t t = 0; t < freeV.size(); ++t) gains[g][t] = std::log1p(qFree[g][t] / in_.sigma2[freeV[t]]); }

        double costA = 0.0;
        if (fixedCost_) { for (int j : selected) costA += in_.cost[j]; costA *= costWeight_; }

        double val = kInf;
        for (int g = 0; g < G; ++g) val = std::min(val, w_[g] * logDet[g]);
        if (fixedCost_) val -= costA;
        if (val > incumbent_ + 1e-9) {                      // exact re-eval before accepting
            double exact = objValue(selected);
            if (exact > incumbent_ + 1e-12) { incumbent_ = exact; incumbentSet_ = selected; ++st_.incumbents; }
        }

        int gWorst = 0; double worstVal = kInf;
        for (int g = 0; g < G; ++g) if (w_[g] * logDet[g] < worstVal) { worstVal = w_[g] * logDet[g]; gWorst = g; }

        double bound; int starPos;
        std::vector<int> childPos;                          // positions into freeV kept for the children
        if (fixedCost_) {
            if (freeV.empty()) return val;                  // leaf
            // Per-group bound w_g logDet + sum of positive net (w_g gain - lambda cost); survivors only.
            std::vector<int> surv; std::vector<double> ubg(G);
            for (int g = 0; g < G; ++g) ubg[g] = w_[g] * logDet[g];
            for (size_t t = 0; t < freeV.size(); ++t) {
                double bestNet = -kInf; const double c = costWeight_ * in_.cost[freeV[t]];
                for (int g = 0; g < G; ++g) { double net = w_[g] * gains[g][t] - c; if (net > 0) ubg[g] += net; if (net > bestNet) bestNet = net; }
                if (bestNet > 1e-12) surv.push_back((int)t);        // else dominated: fixed out (submodular)
            }
            bound = kInf; for (int g = 0; g < G; ++g) bound = std::min(bound, ubg[g]); bound -= costA;
            if (surv.empty()) return val;                   // nothing helps any group -> leaf
            if (bound <= incumbent_ + 1e-9) { ++st_.fathoms; return bound; }
            if (timeUp()) { timedOut_ = true; return bound; }
            double bestSel = -kInf; starPos = surv[0];      // branch on worst-group's best net survivor
            for (int t : surv) { double net = w_[gWorst] * gains[gWorst][t] - costWeight_ * in_.cost[freeV[t]]; if (net > bestSel) { bestSel = net; starPos = t; } }
            if (bestSel <= 0)                               // worst group unhelpable here: global best net
                for (int t : surv) for (int g = 0; g < G; ++g) { double net = w_[g] * gains[g][t] - costWeight_ * in_.cost[freeV[t]]; if (net > bestSel) { bestSel = net; starPos = t; } }
            for (int t : surv) if (t != starPos) childPos.push_back(t);   // children keep survivors only
        } else if (knap_) {
            const double rem = B_ - usedW;
            if (freeV.empty()) return val;                  // leaf
            bound = kInf;                                   // per-group fractional-knapsack relaxation
            for (int g = 0; g < G; ++g) {
                std::vector<std::pair<double, double>> gw; gw.reserve(freeV.size());
                for (size_t t = 0; t < freeV.size(); ++t) gw.push_back({gains[g][t], in_.cost[freeV[t]]});
                bound = std::min(bound, w_[g] * (logDet[g] + fracKnap(gw, rem)));
            }
            if (bound <= incumbent_ + 1e-9) { ++st_.fathoms; return bound; }
            if (timeUp()) { timedOut_ = true; return bound; }   // unexplored: node bound is a valid UB
            starPos = -1; double bestRatio = -kInf;         // branch on worst group's best fitting ratio
            for (size_t t = 0; t < freeV.size(); ++t) {
                if (in_.cost[freeV[t]] > rem + 1e-12) continue;
                double ratio = gains[gWorst][t] / std::max(in_.cost[freeV[t]], 1e-12);
                if (ratio > bestRatio) { bestRatio = ratio; starPos = (int)t; }
            }
            if (starPos < 0) return val;                    // leaf: nothing else fits the budget
            for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) childPos.push_back((int)t);
        } else if (matroid_) {
            if (freeV.empty()) return val;                  // leaf
            std::vector<int> rc = remCaps(selected);        // remaining per-constraint-group capacity
            bool anyFeasible = false;
            for (size_t t = 0; t < freeV.size(); ++t) if (rc[mGroup_[freeV[t]]] > 0) { anyFeasible = true; break; }
            if (!anyFeasible) return val;                   // leaf: matroid saturated
            bound = kInf;
            if (sizeBound_) {                               // ABLATION: cardinality-style bound, budget = total residual capacity
                int budget = 0; for (int c = 0; c < mC_; ++c) budget += std::max(rc[c], 0);
                for (int g = 0; g < G; ++g) {
                    std::vector<double> gg = gains[g];
                    std::sort(gg.begin(), gg.end(), std::greater<double>());
                    double ub = logDet[g];
                    for (int t = 0; t < budget && t < (int)gg.size(); ++t) ub += gg[t];
                    bound = std::min(bound, w_[g] * ub);
                }
            } else {                                        // per-group matroid-greedy: top r_c within each constraint-group
            std::vector<std::vector<double>> bucket(mC_);
            for (int g = 0; g < G; ++g) {
                for (int c = 0; c < mC_; ++c) bucket[c].clear();
                for (size_t t = 0; t < freeV.size(); ++t) bucket[mGroup_[freeV[t]]].push_back(gains[g][t]);
                double ub = logDet[g];
                for (int c = 0; c < mC_; ++c) {
                    if (rc[c] <= 0) continue;
                    std::sort(bucket[c].begin(), bucket[c].end(), std::greater<double>());
                    for (int t = 0; t < rc[c] && t < (int)bucket[c].size(); ++t) ub += bucket[c][t];
                }
                bound = std::min(bound, w_[g] * ub);
            }
            }
            if (bound <= incumbent_ + 1e-9) { ++st_.fathoms; return bound; }
            if (timeUp()) { timedOut_ = true; return bound; }
            starPos = -1; double bestG = -kInf;             // branch on worst group's best FEASIBLE gain
            for (size_t t = 0; t < freeV.size(); ++t) {
                if (rc[mGroup_[freeV[t]]] <= 0) continue;
                if (gains[gWorst][t] > bestG) { bestG = gains[gWorst][t]; starPos = (int)t; }
            }
            if (starPos < 0) return val;                    // leaf: no constraint-group has capacity
            for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) childPos.push_back((int)t);
        } else {
            const int budget = k_ - (int)selected.size();
            if (budget <= 0 || freeV.empty()) return val;   // leaf: subtree max = this value
            bound = kInf;
            for (int g = 0; g < G; ++g) {
                std::vector<double> gg = gains[g];
                std::sort(gg.begin(), gg.end(), std::greater<double>());
                double ub = logDet[g];
                for (int t = 0; t < budget && t < (int)gg.size(); ++t) ub += gg[t];
                bound = std::min(bound, w_[g] * ub);
            }
            if (bound <= incumbent_ + 1e-9) { ++st_.fathoms; return bound; }
            if (timeUp()) { timedOut_ = true; return bound; }   // unexplored: node bound is a valid UB
            starPos = 0; double bestG = -kInf;
            for (size_t t = 0; t < freeV.size(); ++t) if (gains[gWorst][t] > bestG) { bestG = gains[gWorst][t]; starPos = (int)t; }
            for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) childPos.push_back((int)t);
        }
        const int jStar = freeV[starPos];

        std::vector<int> childFree; childFree.reserve(childPos.size());
        std::vector<std::vector<double>> qClose(G);
        for (int g = 0; g < G; ++g) qClose[g].reserve(childPos.size());
        for (int t : childPos) { childFree.push_back(freeV[t]); for (int g = 0; g < G; ++g) qClose[g].push_back(qFree[g][t]); }

        // ---- open child: rank-one update of each group's Ninv, logDet, q ----
        // When refreshEvery_==1 (--no-thread) the child always refreshes from scratch on entry
        // (sinceRefresh+1 >= 1), so this threaded update would be computed only to be discarded;
        // skip it entirely so the ablation measures refactorization-only cost, not threaded update
        // plus a redundant rebuild. NinvOpen/logDetOpen/qOpen are left as placeholders in that case.
        std::vector<std::vector<double>> NinvOpen(G), qOpen(G);
        std::vector<double> logDetOpen(G, 0.0);
        if (refreshEvery_ > 1) {
            const double invSig = 1.0 / std::sqrt(in_.sigma2[jStar]);
            for (int g = 0; g < G; ++g) {
                const int n = gr_.dg[g];
                std::vector<double> wv(n), gv(n, 0.0);
                for (int r = 0; r < n; ++r) wv[r] = gr_.feat[g][jStar][r] * invSig;
                for (int r = 0; r < n; ++r) { const double* Nr = &Ninv[g][(size_t)r * n]; double s = 0.0; for (int c = 0; c < n; ++c) s += Nr[c] * wv[c]; gv[r] = s; }
                double wg = 0.0; for (int r = 0; r < n; ++r) wg += wv[r] * gv[r];
                const double denom = 1.0 + wg, invDen = 1.0 / denom;
                NinvOpen[g] = Ninv[g];
                for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) NinvOpen[g][(size_t)r * n + c] -= gv[r] * gv[c] * invDen;
                logDetOpen[g] = logDet[g] + std::log(denom);
                qOpen[g].resize(childFree.size());
                for (size_t t = 0; t < childFree.size(); ++t) {
                    const auto& aj = gr_.feat[g][childFree[t]];
                    double ag = 0.0; for (int r = 0; r < n; ++r) ag += aj[r] * gv[r];
                    qOpen[g][t] = qClose[g][t] - ag * ag * invDen;
                }
            }
        } else {
            for (int g = 0; g < G; ++g) qOpen[g].assign(childFree.size(), 0.0);  // overwritten by refresh
        }

        selected.push_back(jStar);
        const double openW = usedW + (knap_ ? in_.cost[jStar] : 0.0);
        double ubo = branch(selected, childFree, openW, std::move(NinvOpen), std::move(logDetOpen), std::move(qOpen), sinceRefresh + 1);
        selected.pop_back();
        if (timedOut_) {                                    // close sibling unexplored: its additive
            double closeUB = kInf;                          // bound (jStar excluded) is a tight UB
            if (fixedCost_) {
                std::vector<double> ubg(G);
                for (int g = 0; g < G; ++g) ubg[g] = w_[g] * logDet[g];
                for (int t : childPos) { const double c = costWeight_ * in_.cost[freeV[t]];   // survivors\{jStar}
                    for (int g = 0; g < G; ++g) { double net = w_[g] * gains[g][t] - c; if (net > 0) ubg[g] += net; } }
                for (int g = 0; g < G; ++g) closeUB = std::min(closeUB, ubg[g]); closeUB -= costA;
            } else if (knap_) {
                const double rem = B_ - usedW;
                for (int g = 0; g < G; ++g) {
                    std::vector<std::pair<double, double>> gwc; gwc.reserve(freeV.size() - 1);
                    for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) gwc.push_back({gains[g][t], in_.cost[freeV[t]]});
                    closeUB = std::min(closeUB, w_[g] * (logDet[g] + fracKnap(gwc, rem)));
                }
            } else if (matroid_) {
                std::vector<int> rc = remCaps(selected);    // jStar already popped from selected
                std::vector<std::vector<double>> bucket(mC_);
                for (int g = 0; g < G; ++g) {
                    for (int c = 0; c < mC_; ++c) bucket[c].clear();
                    for (int t : childPos) bucket[mGroup_[freeV[t]]].push_back(gains[g][t]);
                    double ub = logDet[g];
                    for (int c = 0; c < mC_; ++c) {
                        if (rc[c] <= 0) continue;
                        std::sort(bucket[c].begin(), bucket[c].end(), std::greater<double>());
                        for (int t = 0; t < rc[c] && t < (int)bucket[c].size(); ++t) ub += bucket[c][t];
                    }
                    closeUB = std::min(closeUB, w_[g] * ub);
                }
            } else {
                const int budget = k_ - (int)selected.size();
                for (int g = 0; g < G; ++g) {
                    std::vector<double> gg; gg.reserve(freeV.size() - 1);
                    for (size_t t = 0; t < freeV.size(); ++t) if ((int)t != starPos) gg.push_back(gains[g][t]);
                    std::sort(gg.begin(), gg.end(), std::greater<double>());
                    double ub = logDet[g]; for (int t = 0; t < budget && t < (int)gg.size(); ++t) ub += gg[t];
                    closeUB = std::min(closeUB, w_[g] * ub);
                }
            }
            return std::max(ubo, closeUB);
        }
        double ubc = branch(selected, childFree, usedW, std::move(Ninv), std::move(logDet), std::move(qClose), sinceRefresh);
        return std::max(ubo, ubc);
    }

    const Instance& in_;
    const Groups& gr_;
    int k_; double timeLimit_;
    bool fixedCost_ = false; double costWeight_ = 1.0;
    bool knap_ = false; double B_ = 0.0;
    bool matroid_ = false; std::vector<int> mGroup_, mCap_; int mC_ = 0;
    bool sizeBound_ = false;   // ablation: size-only truncation instead of per-stratum caps
    int refreshEvery_ = 32;    // exact-rebuild interval; ablation: --no-thread sets this to 1
                               // (every node refactorizes from scratch, O(d^3+pd^2), instead of
                               // the threaded Sherman-Morrison update, O(d^2+pd))
    std::chrono::steady_clock::time_point start_;
    double incumbent_ = -kInf;
    double best_bound_ = kInf;
    std::vector<int> incumbentSet_;
    std::vector<double> w_;
    Stats st_;
    bool timedOut_ = false;
};

// ---- baselines ----------------------------------------------------------------------------------
std::vector<int> greedyFair(const Groups& gr, const Instance& in, const std::vector<double>& w, int k) {
    std::vector<int> S; std::vector<char> taken(in.p, 0);
    for (int step = 0; step < k; ++step) {
        int best = -1; double bestVal = -kInf;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j]) continue;
            S.push_back(j); double v = fairValue(gr, in, w, S); S.pop_back();
            if (v > bestVal) { bestVal = v; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1;
    }
    return S;
}
double bruteFair(const Groups& gr, const Instance& in, const std::vector<double>& w, int k,
                 std::vector<int>& bestSet) {
    double best = -kInf;
    for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << in.p); ++mask) {
        if (__builtin_popcountll(mask) > (unsigned)k) continue;
        std::vector<int> S;
        for (int j = 0; j < in.p; ++j) if (mask & (std::uint64_t(1) << j)) S.push_back(j);
        double v = fairValue(gr, in, w, S);
        if (v > best) { best = v; bestSet = S; }
    }
    return best;
}

// ---- knapsack (max-min under sum w_i <= B) baselines --------------------------------------------
// Cost-benefit (ratio) greedy: add the fitting candidate with the largest worst-group-value
// improvement per unit weight. No approximation guarantee under a knapsack constraint.
std::vector<int> greedyKnapFair(const Groups& gr, const Instance& in, const std::vector<double>& w,
                                double B) {
    std::vector<int> S; std::vector<char> taken(in.p, 0); double usedW = 0.0;
    double cur = fairValue(gr, in, w, S);
    while (true) {
        int best = -1; double bestScore = 0.0;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j] || in.cost[j] > B - usedW + 1e-12) continue;
            S.push_back(j); double v = fairValue(gr, in, w, S); S.pop_back();
            double impr = v - cur, score = impr / std::max(in.cost[j], 1e-12);
            if (impr > 0 && score > bestScore) { bestScore = score; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1; usedW += in.cost[best]; cur = fairValue(gr, in, w, S);
    }
    return S;
}
double bruteKnapFair(const Groups& gr, const Instance& in, const std::vector<double>& w, double B,
                     std::vector<int>& bestSet) {
    double best = -kInf;
    for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << in.p); ++mask) {
        std::vector<int> S; double wsum = 0.0;
        for (int j = 0; j < in.p; ++j) if (mask & (std::uint64_t(1) << j)) { S.push_back(j); wsum += in.cost[j]; }
        if (wsum > B + 1e-9) continue;                      // infeasible: over budget
        double v = fairValue(gr, in, w, S);
        if (v > best) { best = v; bestSet = S; }
    }
    return best;
}

// ---- partition-matroid (max-min under <= cap_c per constraint-group c) baselines ----------------
// Matroid greedy: add the feasible (cap-respecting) candidate with the largest worst-group-value
// improvement. Guarantees only 1/2 of optimum for monotone submodular under a matroid.
std::vector<int> greedyMatroidFair(const Groups& gr, const Instance& in, const std::vector<double>& w,
                                   const std::vector<int>& mGroup, const std::vector<int>& mCap) {
    std::vector<int> S; std::vector<char> taken(in.p, 0); std::vector<int> rc = mCap;
    while (true) {
        int best = -1; double bestVal = -kInf;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j] || rc[mGroup[j]] <= 0) continue;
            S.push_back(j); double v = fairValue(gr, in, w, S); S.pop_back();
            if (v > bestVal) { bestVal = v; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1; --rc[mGroup[best]];
    }
    return S;
}
double bruteMatroidFair(const Groups& gr, const Instance& in, const std::vector<double>& w,
                        const std::vector<int>& mGroup, const std::vector<int>& mCap,
                        std::vector<int>& bestSet) {
    double best = -kInf; const int C = (int)mCap.size();
    for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << in.p); ++mask) {
        std::vector<int> S, cnt(C, 0); bool feas = true;
        for (int j = 0; j < in.p; ++j) if (mask & (std::uint64_t(1) << j)) {
            if (++cnt[mGroup[j]] > mCap[mGroup[j]]) { feas = false; break; }
            S.push_back(j);
        }
        if (!feas) continue;                                // violates a per-group cap
        double v = fairValue(gr, in, w, S);
        if (v > best) { best = v; bestSet = S; }
    }
    return best;
}

// ---- fixed-cost (unconstrained) baselines: maximize  min_g w_g logdet M_g(S) - lambda*sum cost ----
double objFixed(const Groups& gr, const Instance& in, const std::vector<double>& w,
                const std::vector<int>& S, double lambda) {
    double c = 0.0; for (int j : S) c += in.cost[j];
    return fairValue(gr, in, w, S) - lambda * c;
}
std::vector<int> greedyFixedFair(const Groups& gr, const Instance& in, const std::vector<double>& w,
                                 double lambda) {
    std::vector<int> S; std::vector<char> taken(in.p, 0);
    double cur = objFixed(gr, in, w, S, lambda);            // empty set is feasible (nonmonotone)
    while (true) {                                          // hill-climb while the best add improves
        int best = -1; double bestV = cur;
        for (int j = 0; j < in.p; ++j) {
            if (taken[j]) continue;
            S.push_back(j); double v = objFixed(gr, in, w, S, lambda); S.pop_back();
            if (v > bestV) { bestV = v; best = j; }
        }
        if (best < 0) break;
        S.push_back(best); taken[best] = 1; cur = bestV;
    }
    return S;
}
double bruteFixedFair(const Groups& gr, const Instance& in, const std::vector<double>& w,
                      double lambda, std::vector<int>& bestSet) {
    double best = -kInf;
    for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << in.p); ++mask) {   // all subsets (unconstrained)
        std::vector<int> S;
        for (int j = 0; j < in.p; ++j) if (mask & (std::uint64_t(1) << j)) S.push_back(j);
        double v = objFixed(gr, in, w, S, lambda);
        if (v > best) { best = v; bestSet = S; }
    }
    return best;
}
void printSet(const std::vector<int>& s) {
    std::cout << "{";
    for (size_t i = 0; i < s.size(); ++i) std::cout << s[i] << (i + 1 < s.size() ? "," : "");
    std::cout << "}";
}

// Partition-matroid file: "C" / "cap_0 .. cap_{C-1}" / then p lines each = constraint-group id.
bool readMatroidFile(const std::string& path, int p, std::vector<int>& mGroup, std::vector<int>& mCap) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    auto next = [&](std::string& out) -> bool {
        while (std::getline(f, line)) {
            size_t s = line.find_first_not_of(" \t\r\n");
            if (s == std::string::npos || line[s] == '#') continue;
            out = line; return true;
        }
        return false;
    };
    std::string l; int C = 0;
    if (!next(l)) return false; { std::istringstream is(l); is >> C; }
    if (C < 1) return false;
    mCap.assign(C, 0);
    if (!next(l)) return false; { std::istringstream is(l); for (int c = 0; c < C; ++c) if (!(is >> mCap[c])) return false; }
    mGroup.assign(p, 0);
    for (int i = 0; i < p; ++i) {
        if (!next(l)) return false;
        std::istringstream is(l); if (!(is >> mGroup[i])) return false;
        if (mGroup[i] < 0 || mGroup[i] >= C) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool sizeBound = false;
    int refreshEvery = 32;
    if (argc < 2) { std::cerr << "usage: fair_dopt INSTANCE (--card K | --budget B | --budget-frac F | --matroid FILE) [--groups G | --groups-file F] [--grouping modes|regions] [--normalized] [--brute] [--greedy] [--time-limit T] [--no-thread | --refresh-every N] [--size-bound]\n"; return 1; }
    std::string path = argv[1], grouping = "modes", groupsFile, matroidFile;
    int k = -1, G = 2;
    double timeLimit = 300.0, costWeight = 1.0, budget = -1.0, budgetFrac = -1.0;
    bool brute = false, greedy = false, normalized = false, fixedCost = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--card" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (a == "--budget" && i + 1 < argc) budget = std::atof(argv[++i]);
        else if (a == "--budget-frac" && i + 1 < argc) budgetFrac = std::atof(argv[++i]);
        else if (a == "--matroid" && i + 1 < argc) matroidFile = argv[++i];
        else if (a == "--groups" && i + 1 < argc) G = std::atoi(argv[++i]);
        else if (a == "--groups-file" && i + 1 < argc) groupsFile = argv[++i];
        else if (a == "--grouping" && i + 1 < argc) grouping = argv[++i];
        else if (a == "--normalized") normalized = true;
        else if (a == "--size-bound") sizeBound = true;   // ablation: matroid bound without per-stratum caps
        else if (a == "--no-thread") refreshEvery = 1;    // ablation: force full refactorization every node (no Sherman-Morrison threading)
        else if (a == "--refresh-every" && i + 1 < argc) refreshEvery = std::atoi(argv[++i]);
        else if (a == "--fixed-cost") fixedCost = true;     // unconstrained: maximize maxmin - lambda*cost
        else if (a == "--cost-weight" && i + 1 < argc) costWeight = std::atof(argv[++i]);
        else if (a == "--brute") brute = true;
        else if (a == "--greedy") greedy = true;
        else if (a == "--time-limit" && i + 1 < argc) timeLimit = std::atof(argv[++i]);
        else { std::cerr << "unknown option: " << a << "\n"; return 1; }
    }
    const bool knap = (budget >= 0.0 || budgetFrac >= 0.0);
    const bool matroid = !matroidFile.empty();
    if ((int)knap + (int)fixedCost + (int)matroid > 1) { std::cerr << "--budget/--fixed-cost/--matroid are mutually exclusive\n"; return 1; }

    Instance in;
    if (!fairgrp::readInstance(path, in)) { std::cerr << "cannot read " << path << "\n"; return 1; }
    std::vector<int> mGroup, mCap;
    if (matroid) {                                          // partition-matroid constraint (<= cap_c per group c)
        if (k >= 1) { std::cerr << "--matroid and --card are mutually exclusive\n"; return 1; }
        if (!readMatroidFile(matroidFile, in.p, mGroup, mCap)) { std::cerr << "cannot read --matroid " << matroidFile << "\n"; return 1; }
        k = in.p;
    }
    else if (fixedCost) { k = in.p; }                       // no cardinality cap in fixed-cost mode
    else if (knap) {                                        // knapsack: budget on the cost column
        k = in.p;
        double totW = 0.0; for (double c : in.cost) totW += c;
        if (budgetFrac >= 0.0) budget = budgetFrac * totW;
        if (budget <= 0.0) { std::cerr << "need --budget B > 0 or --budget-frac F in (0,1]\n"; return 1; }
    }
    else if (k < 1 || k > in.p) { std::cerr << "need 1 <= --card K <= p (or use --budget B / --matroid FILE / --fixed-cost)\n"; return 1; }
    Groups gr;
    if (!groupsFile.empty()) {                              // externally-defined groups (e.g. subpopulations)
        if (!fairgrp::readGroupsFile(groupsFile, in, gr)) { std::cerr << "cannot read --groups-file " << groupsFile << "\n"; return 1; }
        G = gr.G; grouping = "file";
    } else {
        if (G < 1 || (grouping == "modes" && G > in.d) || (grouping == "regions" && G > in.p)) {
            std::cerr << "bad --groups G for grouping " << grouping << "\n"; return 1; }
        gr = fairgrp::buildGroups(in, G, grouping);
    }

    std::cout << "instance=" << path << " p=" << in.p << " d=" << in.d;
    if (fixedCost) std::cout << " constraint=fixed_cost cost_weight=" << costWeight;
    else if (knap) std::cout << " constraint=knapsack budget=" << budget;
    else if (matroid) { std::cout << " constraint=matroid caps="; for (size_t c = 0; c < mCap.size(); ++c) std::cout << mCap[c] << (c + 1 < mCap.size() ? "," : ""); }
    else std::cout << " card=" << k;
    std::cout << " groups=" << G << " grouping=" << grouping
              << " criterion=" << (normalized ? "standardized_maximin" : "raw_maxmin_logdet") << "\n";
    std::cout << "group_dims=";
    for (int g = 0; g < gr.count(); ++g) std::cout << gr.dg[g] << (g + 1 < gr.count() ? "," : "");
    std::cout << "\n";

    auto t0 = std::chrono::steady_clock::now();
    Solver solver(in, gr, k, timeLimit, normalized, fixedCost, costWeight, knap, budget, matroid, mGroup, mCap, sizeBound, refreshEvery);
    solver.solve();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::vector<double>& w = solver.weights();

    std::cout << "status=" << (solver.timedOut() ? "TimeLimit" : "Optimal") << "\n";
    if (fixedCost) {
        double rawmm = fairValue(gr, in, w, solver.bestSet());
        double tc = 0.0; for (int j : solver.bestSet()) tc += in.cost[j];
        std::cout << "objective=" << solver.best() << " maxmin=" << rawmm
                  << " total_cost=" << tc << " cost_charge=" << costWeight * tc << "\n";
    } else {
        std::cout << "maxmin=" << solver.best() << "\n";
        if (normalized) std::cout << "maxmin_efficiency=" << std::exp(solver.best()) << "\n";
        if (knap) {
            double tw = 0.0; for (int j : solver.bestSet()) tw += in.cost[j];
            std::cout << "total_weight=" << tw << " budget=" << budget << "\n";
        }
    }
    {   // B&B dual bound + certified optimality gap of the incumbent (0 if proven optimal)
        const double inc = solver.best(), dual = solver.dualBound();
        double og = (std::isfinite(dual) && std::abs(inc) > 1e-12) ? (dual - inc) / std::abs(inc) * 100.0 : 0.0;
        std::cout << "dual_bound=" << dual << " opt_gap_percent=" << std::max(0.0, og) << "\n";
    }
    std::cout << "selected="; printSet(solver.bestSet());
    std::cout << " size=" << solver.bestSet().size() << "\n";
    std::cout << "per_group_logdet=";
    for (int g = 0; g < gr.count(); ++g)
        std::cout << groupLogDet(gr, g, in, solver.bestSet()) << (g + 1 < gr.count() ? "," : "");
    std::cout << "\n";
    std::cout << "nodes=" << solver.stats().nodes << " fathoms=" << solver.stats().fathoms
              << " incumbents=" << solver.stats().incumbents << " refreshes=" << solver.stats().refreshes << "\n";
    std::cout << "solve_time_seconds=" << sec << "\n";
    std::cout << "nodes_per_second=" << (sec > 0 ? solver.stats().nodes / sec : 0.0)
              << " refresh_every=" << refreshEvery << "\n";

    if (greedy) {
        auto g0 = std::chrono::steady_clock::now();
        std::vector<int> gs = fixedCost ? greedyFixedFair(gr, in, w, costWeight)
                            : knap     ? greedyKnapFair(gr, in, w, budget)
                            : matroid  ? greedyMatroidFair(gr, in, w, mGroup, mCap)
                                       : greedyFair(gr, in, w, k);
        double gsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        double gv = fixedCost ? objFixed(gr, in, w, gs, costWeight) : fairValue(gr, in, w, gs);
        double gap = (std::abs(solver.best()) > 1e-12) ? (solver.best() - gv) / std::abs(solver.best()) * 100.0 : 0.0;
        const char* key = fixedCost ? "greedy_objective=" : "greedy_maxmin=";
        std::cout << key << gv << " greedy_size=" << gs.size()
                  << " greedy_gap_percent=" << std::max(0.0, gap) << " greedy_time=" << gsec << "\n";
    }
    if (brute) {
        if (in.p > 24) std::cout << "brute=skipped (p>24)\n";
        else {
            std::vector<int> bs;
            double bv = fixedCost ? bruteFixedFair(gr, in, w, costWeight, bs)
                      : knap     ? bruteKnapFair(gr, in, w, budget, bs)
                      : matroid  ? bruteMatroidFair(gr, in, w, mGroup, mCap, bs)
                                 : bruteFair(gr, in, w, k, bs);
            const char* key = fixedCost ? "brute_objective=" : "brute_maxmin=";
            std::cout << key << bv << " validity_check=" << (std::abs(bv - solver.best()) <= 1e-6 ? "PASS" : "FAIL") << "\n";
        }
    }
    return 0;
}
