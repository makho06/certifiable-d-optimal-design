// D-optimal Bayesian experimental design / sensor selection via custom branch-and-bound.
//
// Problem (minimization, supermodular by construction):
//
//   min_{S subseteq N}  f(S) = -log det M(S) + sum_{i in S} c_i
//   with M(S) = J0 + sum_{i in S} (1/sigma_i^2) a_i a_i^T,   J0 = epsilon * I
//   optional cardinality side constraint |S| <= k.
//
// f is unconditionally supermodular in S (matrix determinant lemma: the gain in
// log det M from adding any element is non-increasing in the base set). This makes
// the single-variable dominance prune and the additive marginal bound valid with
// no data-dependent conditions. The prior J0 > 0 keeps M(S) > 0 for every S, so f
// is finite on the whole lattice (no infeasibility boundary).
//
// No external solver is used. Node lower bounds come from (a) the additive
// supermodular marginal bound (combinatorial, default) and optionally (b) a
// Frank-Wolfe lower bound on the convex continuous relaxation. The only linear
// algebra is a dense Cholesky of a small symmetric positive-definite matrix.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;

// ----------------------------- Instance ------------------------------------

struct Instance {
    int p = 0;             // number of candidate sensors/experiments
    int d = 0;             // dimension of the parameter / measurement vector
    double epsilon = 1.0;  // prior precision scale, J0 = epsilon * I
    std::vector<std::vector<double>> a;  // p x d measurement vectors
    std::vector<double> sigma2;          // p noise variances
    std::vector<double> cost;            // p acquisition costs
};

struct Options {
    std::string instancePath;
    int cardinality = -1;       // |S| <= k; -1 means no cardinality constraint
    double epsilonOverride = -1;
    double timeLimit = 300.0;
    bool useAdditiveBound = true;
    bool useDominancePrune = true;
    bool useBlock = false;      // block-dominance tightening of the additive bound
    bool useBidirectional = false;  // primal+dual (Cherenin/Goldengorin) preservation rules
    bool useFrankWolfe = false;
    bool useInfoBound = false;  // generic (non-supermodular) full-information bound
    bool runBruteForce = false;
    bool relaxGap = false;      // measure root log-det conic relaxation gap (no Mosek needed)
    bool zeroCost = false;      // ignore acquisition costs: pure D-optimal (max logdet only)
    double costMult = 1.0;      // multiply the instance cost column at load (e.g. 2 -> cost-scale 0.5*2=1.0)
    bool greedyOnly = false;    // heuristic baseline: greedy (1-1/e) only, no B&B
    bool relaxRoundMode = false;// heuristic baseline: convex relaxation + top-k rounding, no B&B
    bool greedyWarmStart = true;
    bool incremental = false;   // thread node state down branch edges (reuse marginals)
    bool lazyIncremental = false;  // thread marginal lower bounds; refresh selectively
    bool lazyBidirectional = false;  // lazy open/closed-frontier preservation rules
    int refreshEvery = 24;      // rebuild incremental state from scratch every k opens
    int lazyRefresh = 8;        // exact marginal refreshes per node in lazy mode
    int lazyFwIterations = 8;   // short FW screen used only to rank lazy refreshes
    int lazyFwEvery = 16;       // run the FW screen every k lazy nodes; 1 means every node
    int lazyCachePerVariable = 64;  // max cross-node cached marginal anchors per variable
    bool verbose = false;
    double tol = 1e-9;
};

// ----------------------------- Linear algebra ------------------------------
// Dense row-major d x d symmetric matrices stored as length d*d vectors.

// Cholesky factorization M = L L^T (L lower triangular). Returns false if the
// matrix is not numerically positive definite.
bool cholesky(const std::vector<double>& M, int d, std::vector<double>& L) {
    L.assign(static_cast<size_t>(d) * d, 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = M[static_cast<size_t>(i) * d + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[static_cast<size_t>(i) * d + k] * L[static_cast<size_t>(j) * d + k];
            }
            if (i == j) {
                if (sum <= 0.0) return false;
                L[static_cast<size_t>(i) * d + i] = std::sqrt(sum);
            } else {
                L[static_cast<size_t>(i) * d + j] = sum / L[static_cast<size_t>(j) * d + j];
            }
        }
    }
    return true;
}

double logDetFromCholesky(const std::vector<double>& L, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) {
        s += std::log(L[static_cast<size_t>(i) * d + i]);
    }
    return 2.0 * s;
}

// Forward solve L y = b for lower-triangular L.
void forwardSolve(const std::vector<double>& L, int d, const std::vector<double>& b,
                  std::vector<double>& y) {
    y.assign(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) {
            s -= L[static_cast<size_t>(i) * d + k] * y[k];
        }
        y[i] = s / L[static_cast<size_t>(i) * d + i];
    }
}

// Quadratic form a^T M^{-1} a, given the Cholesky factor L of M.
// a^T M^{-1} a = || L^{-1} a ||^2.
double quadForm(const std::vector<double>& L, int d, const std::vector<double>& a,
                std::vector<double>& scratch) {
    forwardSolve(L, d, a, scratch);
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += scratch[i] * scratch[i];
    return s;
}

// Back solve L^T x = y for lower-triangular L.
void backSolveT(const std::vector<double>& L, int d, const std::vector<double>& y,
                std::vector<double>& x) {
    x.assign(d, 0.0);
    for (int i = d - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < d; ++k) s -= L[static_cast<size_t>(k) * d + i] * x[k];
        x[i] = s / L[static_cast<size_t>(i) * d + i];
    }
}

// Inverse of an SPD matrix from its Cholesky factor: Ninv = M^{-1}, column by column.
void invertFromCholesky(const std::vector<double>& L, int d, std::vector<double>& Ninv) {
    Ninv.assign(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> e(d), y, x;
    for (int k = 0; k < d; ++k) {
        std::fill(e.begin(), e.end(), 0.0);
        e[k] = 1.0;
        forwardSolve(L, d, e, y);
        backSolveT(L, d, y, x);
        for (int r = 0; r < d; ++r) Ninv[static_cast<size_t>(r) * d + k] = x[r];
    }
}

// ----------------------------- Model oracle --------------------------------

class Model {
public:
    explicit Model(const Instance& inst) : inst_(inst), d_(inst.d) {}

    // Build M(S) = J0 + sum_{i in S} (1/sigma_i^2) a_i a_i^T.
    void buildInfoMatrix(const std::vector<int>& selected, std::vector<double>& M) const {
        M.assign(static_cast<size_t>(d_) * d_, 0.0);
        for (int i = 0; i < d_; ++i) M[static_cast<size_t>(i) * d_ + i] = inst_.epsilon;
        for (int idx : selected) addRankOne(M, idx, 1.0);
    }

    // M += weight * (1/sigma_idx^2) a_idx a_idx^T.
    void addRankOne(std::vector<double>& M, int idx, double weight) const {
        const std::vector<double>& a = inst_.a[idx];
        const double w = weight / inst_.sigma2[idx];
        for (int r = 0; r < d_; ++r) {
            const double ar = a[r] * w;
            for (int c = 0; c < d_; ++c) {
                M[static_cast<size_t>(r) * d_ + c] += ar * a[c];
            }
        }
    }

    double costSum(const std::vector<int>& selected) const {
        double s = 0.0;
        for (int idx : selected) s += inst_.cost[idx];
        return s;
    }

    // f(S) = -log det M(S) + sum cost. Requires M(S) positive definite (guaranteed
    // by the prior). Returns false only on numerical breakdown.
    bool objective(const std::vector<int>& selected, double& value) const {
        std::vector<double> M, L;
        buildInfoMatrix(selected, M);
        if (!cholesky(M, d_, L)) return false;
        value = -logDetFromCholesky(L, d_) + costSum(selected);
        return true;
    }

    const Instance& instance() const { return inst_; }
    int dim() const { return d_; }

private:
    const Instance& inst_;
    int d_;
};

// ----------------------------- Solver --------------------------------------

struct Stats {
    std::uint64_t nodes = 0;
    std::uint64_t dominanceFixes = 0;
    std::uint64_t additiveFathoms = 0;
    std::uint64_t blockFathoms = 0;
    std::uint64_t dualFathoms = 0;     // node closed by the dual (closed-frontier) bound
    std::uint64_t includeFixes = 0;    // dual dominance: variable forced open
    std::uint64_t fwFathoms = 0;
    std::uint64_t infoFathoms = 0;
    std::uint64_t incumbentUpdates = 0;
    std::uint64_t lazyExactRefreshes = 0;
    std::uint64_t lazyInheritedUses = 0;
    std::uint64_t lazyFwScreens = 0;
    std::uint64_t lazyCacheLookups = 0;
    std::uint64_t lazyCacheHits = 0;
    std::uint64_t lazyCacheRecords = 0;
};

struct LazyItem {
    int j;
    double deltaLB;  // valid lower bound on current marginal Delta_j(A)
};

struct LazyBidirItem {
    int j;
    double openDeltaLB;  // lower bound on Delta_j(A)
    double topDeltaUB;   // upper bound on Delta_j(U \ {j})
};

struct CachedDelta {
    std::vector<std::uint64_t> anchorMask;
    double delta = -kInf;
};

class Solver {
public:
    Solver(const Model& model, const Options& opt)
        : model_(model), opt_(opt), d_(model.dim()),
          start_(std::chrono::steady_clock::now()) {}

    struct RelaxDiag {
        double relaxValue;   // convex relaxation optimum  min -logdet M(z) + c^T z  (FW primal)
        double weakLB;       // weak-duality lower bound (<= relaxValue), convergence floor
        int    numFractional;// count of z*_i strictly inside (0,1)
        double maxFrac;      // max_i min(z_i, 1 - z_i): 0 => relaxation is already integral
        double fwGap;        // relaxValue - weakLB at stop (FW convergence quality)
        int    iters;
    };

    // Solve the ROOT log-det conic relaxation  min_{z in [0,1]^p} -logdet M(z) + c^T z to high
    // accuracy by Frank-Wolfe with a per-step line search, and measure how fractional z* is.
    // This is exactly the continuous relaxation a conic solver (Mosek) would put at the root;
    // if its optimum is near-integral and its value is near the integer optimum, the conic
    // branch-and-bound closes in ~0 nodes and the supermodular pruning has nothing to add.
    RelaxDiag relaxationDiag(int maxIter = 20000) {
        const Instance& inst = model_.instance();
        const int m = inst.p;
        std::vector<int> freeVars(m);
        std::iota(freeVars.begin(), freeVars.end(), 0);
        std::vector<double> baseM;
        model_.buildInfoMatrix(std::vector<int>{}, baseM);

        std::vector<double> z(m, 0.0), bestZ(m, 0.0);
        std::vector<double> scratch(d_);
        double weakLB = -kInf, bestPhi = kInf;
        int it = 0;
        for (; it < maxIter; ++it) {
            std::vector<double> Mz = baseM;
            for (int t = 0; t < m; ++t)
                if (z[t] > 0.0) model_.addRankOne(Mz, freeVars[t], z[t]);
            std::vector<double> L;
            if (!cholesky(Mz, d_, L)) break;
            double cz = 0.0;
            for (int t = 0; t < m; ++t) cz += inst.cost[freeVars[t]] * z[t];
            const double phi = -logDetFromCholesky(L, d_) + cz;
            if (phi < bestPhi) { bestPhi = phi; bestZ = z; }

            // Gradient g_t = c_t - a_t^T Mz^{-1} a_t / sigma_t^2; LMO s over [0,1]; FW gap.
            std::vector<double> s(m);
            double gap = 0.0;
            for (int t = 0; t < m; ++t) {
                double q = quadForm(L, d_, inst.a[freeVars[t]], scratch) /
                           inst.sigma2[freeVars[t]];
                double g = inst.cost[freeVars[t]] - q;
                s[t] = (g < 0.0) ? 1.0 : 0.0;
                gap += g * (z[t] - s[t]);
            }
            weakLB = std::max(weakLB, phi - gap);
            if (gap <= 1e-10) break;

            // Backtracking line search along d = s - z (faster than the 2/(t+2) schedule).
            std::vector<double> dvec(m);
            for (int t = 0; t < m; ++t) dvec[t] = s[t] - z[t];
            double step = 1.0, phiNew = phi;
            std::vector<double> zTry(m);
            for (int ls = 0; ls < 30; ++ls) {
                for (int t = 0; t < m; ++t) zTry[t] = z[t] + step * dvec[t];
                std::vector<double> Mt = baseM;
                for (int t = 0; t < m; ++t)
                    if (zTry[t] > 0.0) model_.addRankOne(Mt, freeVars[t], zTry[t]);
                std::vector<double> Lt;
                if (cholesky(Mt, d_, Lt)) {
                    double czt = 0.0;
                    for (int t = 0; t < m; ++t) czt += inst.cost[freeVars[t]] * zTry[t];
                    phiNew = -logDetFromCholesky(Lt, d_) + czt;
                    if (phiNew <= phi - 1e-4 * step * gap) break;  // sufficient decrease
                }
                step *= 0.5;
            }
            for (int t = 0; t < m; ++t) z[t] += step * dvec[t];
        }
        int nf = 0; double mf = 0.0;
        for (int t = 0; t < m; ++t) {
            double f = std::min(bestZ[t], 1.0 - bestZ[t]);
            if (f > 1e-4) ++nf;
            mf = std::max(mf, f);
        }
        return {bestPhi, weakLB, nf, mf, bestPhi - weakLB, it};
    }

    // ---- Heuristic baselines (cardinality-constrained pure D-optimal) -------------------------

    // The greedy heuristic is already the B&B warm start; expose it as a standalone baseline.
    void runGreedy() { greedyIncumbent(); }

    struct RelaxRound {
        double relaxLogDet;            // logdet at the convex optimum  (UPPER bound on the optimum)
        double roundLogDet;            // logdet of the top-k rounded design (feasible -> lower bound)
        std::vector<int> roundedSet;
        int iters;
    };

    // Joshi-Boyd convex relaxation of cardinality-constrained D-optimal:
    //   max logdet M(z)  s.t.  z in [0,1]^p,  sum z <= k,
    // solved by Frank-Wolfe (LMO picks the k most-improving coordinates), then rounded by taking
    // the k largest z*_i. logdet M(z*) is a valid UPPER bound on the integer optimum; the rounded
    // design is feasible (a lower bound). No moment lifting [[1,x'];[x,X]] is needed -- logdet is
    // concave in z, so this convex program already gives the tightest SDP-relaxation bound.
    RelaxRound relaxRound(int k, int maxIter = 3000) {
        const Instance& inst = model_.instance();
        const int m = inst.p;
        std::vector<double> baseM;
        model_.buildInfoMatrix(std::vector<int>{}, baseM);
        std::vector<double> z(m, 0.0), bestZ(m, 0.0), scratch(d_);
        double bestPhi = kInf;
        int it = 0;
        for (; it < maxIter; ++it) {
            std::vector<double> Mz = baseM;
            for (int t = 0; t < m; ++t) if (z[t] > 0.0) model_.addRankOne(Mz, t, z[t]);
            std::vector<double> L;
            if (!cholesky(Mz, d_, L)) break;
            double cz = 0.0; for (int t = 0; t < m; ++t) cz += inst.cost[t] * z[t];
            const double phi = -logDetFromCholesky(L, d_) + cz;
            if (phi < bestPhi) { bestPhi = phi; bestZ = z; }

            std::vector<double> g(m);                        // gradient of phi: g_t = c_t - q_t
            for (int t = 0; t < m; ++t)
                g[t] = inst.cost[t] - quadForm(L, d_, inst.a[t], scratch) / inst.sigma2[t];

            // LMO over {s in [0,1]^p, sum s <= k}: s_t = 1 for the k most-negative g_t (g_t < 0).
            std::vector<int> order(m); std::iota(order.begin(), order.end(), 0);
            const int kk = std::min(k, m);
            std::partial_sort(order.begin(), order.begin() + kk, order.end(),
                              [&](int a, int b) { return g[a] < g[b]; });
            std::vector<double> s(m, 0.0);
            for (int idx = 0; idx < kk; ++idx) { int t = order[idx]; if (g[t] < 0.0) s[t] = 1.0; }
            double gap = 0.0; for (int t = 0; t < m; ++t) gap += g[t] * (z[t] - s[t]);
            if (gap <= 1e-6 * (std::abs(phi) + 1.0)) break;   // relative FW-gap stop (baseline)

            const double gamma = 2.0 / (it + 2.0);           // standard FW step (cheap, no resolve)
            for (int t = 0; t < m; ++t) z[t] += gamma * (s[t] - z[t]);
        }
        std::vector<double> Mb = baseM, Lb;                  // relaxation bound = logdet at z*
        for (int t = 0; t < m; ++t) if (bestZ[t] > 0.0) model_.addRankOne(Mb, t, bestZ[t]);
        double relaxLogDet = cholesky(Mb, d_, Lb) ? logDetFromCholesky(Lb, d_) : kInf;

        std::vector<int> ord(m); std::iota(ord.begin(), ord.end(), 0);   // round: k largest z*_i
        const int kk = std::min(k, m);
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int a, int b) { return bestZ[a] > bestZ[b]; });
        std::vector<int> roundedSet(ord.begin(), ord.begin() + kk);
        double val; model_.objective(roundedSet, val);
        double roundLogDet = model_.costSum(roundedSet) - val;           // logdet of rounded design
        return {relaxLogDet, roundLogDet, roundedSet, it};
    }

    void solve() {
        const Instance& inst = model_.instance();
        std::vector<int> allFree(inst.p);
        std::iota(allFree.begin(), allFree.end(), 0);

        if (opt_.greedyWarmStart) greedyIncumbent();

        std::vector<int> selected;
        selected.reserve(inst.p);
        if (opt_.lazyBidirectional) {
            std::vector<double> NinvA(static_cast<size_t>(d_) * d_, 0.0);
            for (int i = 0; i < d_; ++i)
                NinvA[static_cast<size_t>(i) * d_ + i] = 1.0 / inst.epsilon;
            const double logDetA0 = d_ * std::log(inst.epsilon);
            std::vector<double> NinvU;
            double logDetU0;
            buildInverseFor(allFree, NinvU, logDetU0);
            std::vector<LazyBidirItem> freeLazy;
            freeLazy.reserve(inst.p);
            for (int j : allFree) {
                double n2 = 0.0;
                for (int r = 0; r < d_; ++r) n2 += inst.a[j][r] * inst.a[j][r];
                const double qA = n2 / inst.epsilon;
                const double openDelta = inst.cost[j] - std::log1p(qA / inst.sigma2[j]);
                const double qU = rawQuad(NinvU, inst.a[j]) / inst.sigma2[j];
                const double topDelta = inst.cost[j] + std::log(std::max(1e-15, 1.0 - qU));
                freeLazy.push_back({j, openDelta, topDelta});
            }
            bestBound_ = branchLazyBidir(selected, 0.0, logDetA0, std::move(NinvA),
                                         logDetU0, std::move(NinvU), std::move(freeLazy), 0);
        } else if (opt_.useBidirectional) {
            // Open frontier A = empty: M(A)^{-1} = (1/epsilon) I. Closed frontier U = N
            // (nothing closed yet): build M(N)^{-1} once.
            std::vector<double> NinvA(static_cast<size_t>(d_) * d_, 0.0);
            for (int i = 0; i < d_; ++i)
                NinvA[static_cast<size_t>(i) * d_ + i] = 1.0 / inst.epsilon;
            const double logDetA0 = d_ * std::log(inst.epsilon);
            std::vector<double> NinvU;
            double logDetU0;
            buildInverseFor(allFree, NinvU, logDetU0);
            std::vector<FreeItem> freeQ;
            freeQ.reserve(inst.p);
            for (int j : allFree) {
                double n2 = 0.0;
                for (int r = 0; r < d_; ++r) n2 += inst.a[j][r] * inst.a[j][r];
                freeQ.push_back({j, n2 / inst.epsilon, rawQuad(NinvU, inst.a[j])});
            }
            bestBound_ = branchBidir(selected, 0.0, logDetA0, std::move(NinvA), logDetU0,
                                     std::move(NinvU), std::move(freeQ), 0);
        } else if (opt_.lazyIncremental) {
            // Lazy root state: exact M(empty)^{-1}, but descendants inherit only
            // marginal lower bounds and refresh selected candidates on demand.
            std::vector<double> Ninv(static_cast<size_t>(d_) * d_, 0.0);
            for (int i = 0; i < d_; ++i)
                Ninv[static_cast<size_t>(i) * d_ + i] = 1.0 / inst.epsilon;
            const double logDet0 = d_ * std::log(inst.epsilon);
            std::vector<LazyItem> freeLazy;
            freeLazy.reserve(inst.p);
            for (int j : allFree) {
                double n2 = 0.0;
                for (int r = 0; r < d_; ++r) n2 += inst.a[j][r] * inst.a[j][r];
                const double q = n2 / inst.epsilon;
                const double delta = inst.cost[j] - std::log1p(q / inst.sigma2[j]);
                freeLazy.push_back({j, delta});
            }
            bestBound_ = branchLazy(selected, 0.0, logDet0, std::move(Ninv),
                                    std::move(freeLazy), 0);
        } else if (opt_.incremental) {
            // Root state: M(empty) = epsilon*I, so M^{-1} = (1/epsilon)*I, and the
            // marginal numerators are q_j = a_j^T M^{-1} a_j = ||a_j||^2 / epsilon.
            std::vector<double> Ninv(static_cast<size_t>(d_) * d_, 0.0);
            for (int i = 0; i < d_; ++i)
                Ninv[static_cast<size_t>(i) * d_ + i] = 1.0 / inst.epsilon;
            const double logDet0 = d_ * std::log(inst.epsilon);
            std::vector<FreeItem> freeQ;
            freeQ.reserve(inst.p);
            for (int j : allFree) {
                double n2 = 0.0;
                for (int r = 0; r < d_; ++r) n2 += inst.a[j][r] * inst.a[j][r];
                freeQ.push_back({j, n2 / inst.epsilon});
            }
            bestBound_ = branchInc(selected, 0.0, logDet0, std::move(Ninv), std::move(freeQ), 0);
        } else {
            bestBound_ = branch(selected, allFree);
        }
        timedOut_ = timedOut_ || timeUp();
        // If the search completed, the global bound equals the optimum (clamp drift).
        if (!timedOut_) bestBound_ = incumbent_;
    }

    double incumbentValue() const { return incumbent_; }
    double bestBound() const { return bestBound_; }
    const std::vector<int>& incumbentSet() const { return incumbentSet_; }
    const Stats& stats() const { return stats_; }
    bool timedOut() const { return timedOut_; }

private:
    bool timeUp() const {
        std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
        return elapsed.count() > opt_.timeLimit;
    }

    void updateIncumbent(double value, const std::vector<int>& selected) {
        if (value < incumbent_ - 1e-12) {
            incumbent_ = value;
            incumbentSet_ = selected;
            ++stats_.incumbentUpdates;
            if (opt_.verbose) {
                std::cout << "  incumbent=" << incumbent_ << " size=" << selected.size()
                          << " nodes=" << stats_.nodes << "\n";
            }
        }
    }

    // Cheap greedy: keep adding the most-improving (most negative marginal)
    // candidate until none improves or the cardinality budget is exhausted.
    void greedyIncumbent() {
        std::vector<int> selected;
        std::vector<char> taken(model_.instance().p, 0);
        while (opt_.cardinality < 0 || static_cast<int>(selected.size()) < opt_.cardinality) {
            std::vector<double> M, L;
            model_.buildInfoMatrix(selected, M);
            if (!cholesky(M, d_, L)) break;
            std::vector<double> scratch(d_);
            int best = -1;
            double bestDelta = -opt_.tol;  // require strict improvement
            for (int j = 0; j < model_.instance().p; ++j) {
                if (taken[j]) continue;
                double q = quadForm(L, d_, model_.instance().a[j], scratch) /
                           model_.instance().sigma2[j];
                double delta = model_.instance().cost[j] - std::log1p(q);
                if (delta < bestDelta) {
                    bestDelta = delta;
                    best = j;
                }
            }
            if (best < 0) break;
            selected.push_back(best);
            taken[best] = 1;
        }
        double value;
        if (model_.objective(selected, value)) updateIncumbent(value, selected);
    }

    // Recursive depth-first branch-and-bound.
    // selected: variables fixed to 1 on this path. free: still-branchable candidates.
    double branch(std::vector<int>& selected, const std::vector<int>& freeVars) {
        if (timeUp()) { timedOut_ = true; return -kInf; }
        ++stats_.nodes;

        // M(selected) and its factorization (always PD thanks to the prior).
        std::vector<double> M, L;
        model_.buildInfoMatrix(selected, M);
        if (!cholesky(M, d_, L)) return -kInf;  // should not happen
        const double logDet = logDetFromCholesky(L, d_);
        const double fSelected = -logDet + model_.costSum(selected);

        // 'selected' is itself a feasible solution.
        updateIncumbent(fSelected, selected);

        // Tightest valid lower bound on this subtree's optimum (for the global gap).
        double nodeLB = -kInf;

        // Generic full-information lower bound (no supermodularity used): for any
        // completion T subseteq F, f(A u T) >= -log det M(A u F) + cost(A), since
        // M(A u T) <= M(A u F) in PSD order and free-variable costs are nonnegative.
        // This is the honest baseline a convex-MINLP B&B would have.
        if (opt_.useInfoBound && !freeVars.empty()) {
            std::vector<int> available = selected;
            available.insert(available.end(), freeVars.begin(), freeVars.end());
            std::vector<double> Mu, Lu;
            model_.buildInfoMatrix(available, Mu);
            if (cholesky(Mu, d_, Lu)) {
                double lb = -logDetFromCholesky(Lu, d_) + model_.costSum(selected);
                nodeLB = std::max(nodeLB, lb);
                if (lb >= incumbent_ - opt_.tol) {
                    ++stats_.infoFathoms;
                    return lb;
                }
            }
        }

        const int budget = (opt_.cardinality < 0)
                               ? static_cast<int>(freeVars.size())
                               : opt_.cardinality - static_cast<int>(selected.size());
        if (budget <= 0 || freeVars.empty()) return fSelected;

        // Marginals delta_j(selected) = c_j - log(1 + a_j^T M^{-1} a_j / sigma_j^2).
        const Instance& inst = model_.instance();
        std::vector<double> scratch(d_);
        std::vector<std::pair<double, int>> improving;  // delta < 0
        std::vector<int> branchable;
        branchable.reserve(freeVars.size());
        for (int j : freeVars) {
            double q = quadForm(L, d_, inst.a[j], scratch) / inst.sigma2[j];
            double delta = inst.cost[j] - std::log1p(q);
            if (delta >= -opt_.tol) {
                // Dominated: activating j cannot improve here, and by supermodularity
                // it cannot improve in any descendant. Fix j to 0 in this subtree.
                if (opt_.useDominancePrune) {
                    ++stats_.dominanceFixes;
                    continue;
                }
                branchable.push_back(j);
            } else {
                branchable.push_back(j);
                improving.emplace_back(delta, j);
            }
        }

        // Additive supermodular lower bound: f(selected) + sum of the (budget) most
        // negative marginals. Valid because every true marginal along a completion
        // is >= its value at 'selected'.
        if (opt_.useAdditiveBound && !improving.empty()) {
            std::sort(improving.begin(), improving.end());
            double bound = fSelected;
            int take = std::min<int>(budget, static_cast<int>(improving.size()));
            for (int t = 0; t < take; ++t) bound += improving[t].first;
            nodeLB = std::max(nodeLB, bound);
            if (bound >= incumbent_ - opt_.tol) {
                ++stats_.additiveFathoms;
                return bound;
            }
        }

        // Optional tighter bound from the convex continuous relaxation.
        if (opt_.useFrankWolfe) {
            double fwBound = frankWolfeBound(selected, branchable);
            nodeLB = std::max(nodeLB, fwBound);
            if (fwBound >= incumbent_ - opt_.tol) {
                ++stats_.fwFathoms;
                return fwBound;
            }
        }

        if (branchable.empty()) return fSelected;

        // Branch on the most-improving candidate; explore the "select" side first.
        int starIdx = 0;
        double bestDelta = kInf;
        std::vector<double> scratch2(d_);
        for (size_t t = 0; t < branchable.size(); ++t) {
            int j = branchable[t];
            double q = quadForm(L, d_, inst.a[j], scratch2) / inst.sigma2[j];
            double delta = inst.cost[j] - std::log1p(q);
            if (delta < bestDelta) {
                bestDelta = delta;
                starIdx = static_cast<int>(t);
            }
        }
        const int jStar = branchable[starIdx];

        std::vector<int> childFree;
        childFree.reserve(branchable.size() - 1);
        for (size_t t = 0; t < branchable.size(); ++t) {
            if (static_cast<int>(t) != starIdx) childFree.push_back(branchable[t]);
        }

        if (timeUp()) { timedOut_ = true; return nodeLB; }
        double lb1 = kInf;
        // z_jStar = 1
        if (opt_.cardinality < 0 ||
            static_cast<int>(selected.size()) < opt_.cardinality) {
            selected.push_back(jStar);
            lb1 = branch(selected, childFree);
            selected.pop_back();
        }
        if (timedOut_) return nodeLB;  // z=0 child unexplored -> nodeLB bounds it

        // z_jStar = 0
        double lb0 = branch(selected, childFree);
        return std::min(lb1, lb0);
    }

    // ---------------------- Incremental (threaded) B&B ----------------------
    // A free candidate carried with its marginal numerator q_j = a_j^T M(A)^{-1} a_j
    // (the supermodular marginal is delta_j = c_j - log(1 + q_j / sigma_j^2)).
    struct FreeItem {
        int j;
        double q;       // a_j^T M(A)^{-1} a_j         (primal: open-frontier marginal)
        double qU = 0;  // a_j^T M(N\B)^{-1} a_j        (dual: closed-frontier marginal)
    };

    double deltaOf(const FreeItem& it) const {
        const Instance& inst = model_.instance();
        return inst.cost[it.j] - std::log1p(it.q / inst.sigma2[it.j]);
    }

    // Exact block marginal Delta_W(A) = sum_{j in W} c_j - (log det M(A u W) - log det M(A)),
    // by replaying |W| rank-one updates on a scratch copy of M(A)^{-1}. Non-mutating; the
    // determinant lemma gives the log-det gain a step at a time. If Delta_W(A) >= 0 then
    // opening all of W (on top of A) cannot improve, and by increasing differences the same
    // holds in every descendant -- so at least one member of W stays closed below.
    double exactBlockDelta(const std::vector<double>& Ninv0, const std::vector<int>& W) const {
        const Instance& inst = model_.instance();
        std::vector<double> N = Ninv0;  // scratch M(A)^{-1}
        std::vector<double> w(d_), g(d_);
        double logDetGain = 0.0, costSum = 0.0;
        for (int j : W) {
            const std::vector<double>& a = inst.a[j];
            const double invSig = 1.0 / std::sqrt(inst.sigma2[j]);
            for (int r = 0; r < d_; ++r) w[r] = a[r] * invSig;
            for (int r = 0; r < d_; ++r) {
                const double* Nr = &N[static_cast<size_t>(r) * d_];
                double s = 0.0;
                for (int c = 0; c < d_; ++c) s += Nr[c] * w[c];
                g[r] = s;
            }
            double wg = 0.0;
            for (int r = 0; r < d_; ++r) wg += w[r] * g[r];
            const double denom = 1.0 + wg;
            logDetGain += std::log(denom);
            costSum += inst.cost[j];
            const double invDen = 1.0 / denom;
            for (int r = 0; r < d_; ++r) {
                const double gr = g[r] * invDen;
                double* Nr = &N[static_cast<size_t>(r) * d_];
                for (int c = 0; c < d_; ++c) Nr[c] -= gr * g[c];
            }
        }
        return costSum - logDetGain;
    }

    // Rebuild M(selected)^{-1}, log det, and every free q_j from scratch. Used at the
    // root-of-a-refresh-block to cap the drift of the rank-one Sherman-Morrison chain.
    void rebuildState(const std::vector<int>& selected, std::vector<double>& Ninv,
                      double& logDet, std::vector<FreeItem>& freeQ) const {
        std::vector<double> M, L;
        model_.buildInfoMatrix(selected, M);
        cholesky(M, d_, L);  // PD by construction
        logDet = logDetFromCholesky(L, d_);
        invertFromCholesky(L, d_, Ninv);
        const Instance& inst = model_.instance();
        std::vector<double> scratch(d_);
        for (auto& it : freeQ) it.q = quadForm(L, d_, inst.a[it.j], scratch);
    }

    double exactDeltaFromInverse(const std::vector<double>& Ninv, int j) const {
        const Instance& inst = model_.instance();
        const std::vector<double>& a = inst.a[j];
        double q = 0.0;
        for (int r = 0; r < d_; ++r) {
            const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            double rowDot = 0.0;
            for (int c = 0; c < d_; ++c) rowDot += Nr[c] * a[c];
            q += a[r] * rowDot;
        }
        return inst.cost[j] - std::log1p(q / inst.sigma2[j]);
    }

    void rebuildLazyState(const std::vector<int>& selected, std::vector<double>& Ninv,
                          double& logDet, std::vector<LazyItem>& freeLazy) const {
        std::vector<double> M, L;
        model_.buildInfoMatrix(selected, M);
        cholesky(M, d_, L);
        logDet = logDetFromCholesky(L, d_);
        invertFromCholesky(L, d_, Ninv);
        const Instance& inst = model_.instance();
        std::vector<double> scratch(d_);
        for (LazyItem& it : freeLazy) {
            const double q = quadForm(L, d_, inst.a[it.j], scratch) / inst.sigma2[it.j];
            const double exact = inst.cost[it.j] - std::log1p(q);
            // Exact current marginals are valid lower bounds for every descendant.
            it.deltaLB = std::max(it.deltaLB, exact);
        }
    }

    std::vector<std::uint64_t> selectedMask(const std::vector<int>& selected) const {
        const int words = (model_.instance().p + 63) / 64;
        std::vector<std::uint64_t> mask(words, 0);
        for (int j : selected) {
            mask[static_cast<size_t>(j) / 64] |=
                (static_cast<std::uint64_t>(1) << (j % 64));
        }
        return mask;
    }

    static bool isSubsetMask(const std::vector<std::uint64_t>& small,
                             const std::vector<std::uint64_t>& large) {
        for (size_t w = 0; w < small.size(); ++w) {
            if ((small[w] & ~large[w]) != 0) return false;
        }
        return true;
    }

    void applyLazyCache(const std::vector<std::uint64_t>& currentMask,
                        std::vector<LazyItem>& freeLazy) {
        if (opt_.lazyCachePerVariable <= 0 || lazyCache_.empty()) return;
        for (LazyItem& it : freeLazy) {
            ++stats_.lazyCacheLookups;
            if (it.j < 0 || it.j >= static_cast<int>(lazyCache_.size())) continue;
            double best = it.deltaLB;
            bool hit = false;
            for (const CachedDelta& rec : lazyCache_[it.j]) {
                if (isSubsetMask(rec.anchorMask, currentMask)) {
                    if (rec.delta > best) {
                        best = rec.delta;
                        hit = true;
                    }
                }
            }
            if (hit) {
                it.deltaLB = best;
                ++stats_.lazyCacheHits;
            }
        }
    }

    void storeLazyCache(int j, const std::vector<std::uint64_t>& anchorMask, double delta) {
        if (opt_.lazyCachePerVariable <= 0) return;
        if (lazyCache_.empty()) lazyCache_.resize(model_.instance().p);
        std::vector<CachedDelta>& bucket = lazyCache_[j];
        for (CachedDelta& rec : bucket) {
            if (rec.anchorMask == anchorMask) {
                if (delta > rec.delta) rec.delta = delta;
                return;
            }
        }
        const int cap = std::max(1, opt_.lazyCachePerVariable);
        if (static_cast<int>(bucket.size()) < cap) {
            bucket.push_back({anchorMask, delta});
            ++stats_.lazyCacheRecords;
            return;
        }
        auto weakest = std::min_element(bucket.begin(), bucket.end(),
            [](const CachedDelta& left, const CachedDelta& right) {
                return left.delta < right.delta;
            });
        if (weakest != bucket.end() && delta > weakest->delta) {
            weakest->anchorMask = anchorMask;
            weakest->delta = delta;
        }
    }

    std::vector<std::uint64_t> upperMask(
        const std::vector<int>& selected,
        const std::vector<LazyBidirItem>& freeLazy) const {
        std::vector<std::uint64_t> mask = selectedMask(selected);
        for (const LazyBidirItem& it : freeLazy) {
            mask[static_cast<size_t>(it.j) / 64] |=
                (static_cast<std::uint64_t>(1) << (it.j % 64));
        }
        return mask;
    }

    double exactTopDeltaFromInverse(const std::vector<double>& NinvU, int j) const {
        const Instance& inst = model_.instance();
        const double q = rawQuad(NinvU, inst.a[j]) / inst.sigma2[j];
        return inst.cost[j] + std::log(std::max(1e-15, 1.0 - q));
    }

    void applyLazyBidirCache(const std::vector<std::uint64_t>& openMask,
                             const std::vector<std::uint64_t>& topMask,
                             std::vector<LazyBidirItem>& freeLazy) {
        if (opt_.lazyCachePerVariable <= 0) return;
        for (LazyBidirItem& it : freeLazy) {
            ++stats_.lazyCacheLookups;
            if (!lazyCache_.empty() && it.j >= 0 && it.j < static_cast<int>(lazyCache_.size())) {
                for (const CachedDelta& rec : lazyCache_[it.j]) {
                    if (isSubsetMask(rec.anchorMask, openMask) && rec.delta > it.openDeltaLB) {
                        it.openDeltaLB = rec.delta;
                        ++stats_.lazyCacheHits;
                    }
                }
            }
            ++stats_.lazyCacheLookups;
            if (!lazyTopCache_.empty() && it.j >= 0 && it.j < static_cast<int>(lazyTopCache_.size())) {
                for (const CachedDelta& rec : lazyTopCache_[it.j]) {
                    if (isSubsetMask(topMask, rec.anchorMask) && rec.delta < it.topDeltaUB) {
                        it.topDeltaUB = rec.delta;
                        ++stats_.lazyCacheHits;
                    }
                }
            }
        }
    }

    void storeLazyTopCache(int j, const std::vector<std::uint64_t>& anchorMask, double delta) {
        if (opt_.lazyCachePerVariable <= 0) return;
        if (lazyTopCache_.empty()) lazyTopCache_.resize(model_.instance().p);
        std::vector<CachedDelta>& bucket = lazyTopCache_[j];
        for (CachedDelta& rec : bucket) {
            if (rec.anchorMask == anchorMask) {
                if (delta < rec.delta) rec.delta = delta;
                return;
            }
        }
        const int cap = std::max(1, opt_.lazyCachePerVariable);
        if (static_cast<int>(bucket.size()) < cap) {
            bucket.push_back({anchorMask, delta});
            ++stats_.lazyCacheRecords;
            return;
        }
        auto weakest = std::max_element(bucket.begin(), bucket.end(),
            [](const CachedDelta& left, const CachedDelta& right) {
                return left.delta < right.delta;
            });
        if (weakest != bucket.end() && delta < weakest->delta) {
            weakest->anchorMask = anchorMask;
            weakest->delta = delta;
        }
    }

    void refreshLazyBidirCandidates(const std::vector<int>& selected,
                                    const std::vector<double>& NinvA,
                                    const std::vector<double>& NinvU,
                                    std::vector<LazyBidirItem>& freeLazy) {
        const std::vector<std::uint64_t> openM = selectedMask(selected);
        const std::vector<std::uint64_t> topM = upperMask(selected, freeLazy);
        applyLazyBidirCache(openM, topM, freeLazy);
        if (freeLazy.empty() || opt_.lazyRefresh <= 0) {
            stats_.lazyInheritedUses += 2 * freeLazy.size();
            return;
        }

        const int k = std::min<int>(opt_.lazyRefresh, static_cast<int>(freeLazy.size()));
        std::vector<int> openOrder(freeLazy.size()), topOrder(freeLazy.size());
        std::iota(openOrder.begin(), openOrder.end(), 0);
        std::iota(topOrder.begin(), topOrder.end(), 0);

        std::vector<double> openDeltaUB(freeLazy.size(), kInf);
        const bool runFwScreen =
            opt_.useFrankWolfe &&
            (opt_.lazyFwEvery <= 1 ||
             (opt_.lazyFwEvery > 1 && stats_.nodes % static_cast<std::uint64_t>(opt_.lazyFwEvery) == 0));
        if (runFwScreen) {
            std::vector<LazyItem> openItems;
            openItems.reserve(freeLazy.size());
            for (const LazyBidirItem& it : freeLazy) openItems.push_back({it.j, it.openDeltaLB});
            openDeltaUB = fwMarginalUpperBounds(selected, openItems);
            ++stats_.lazyFwScreens;
        }

        std::sort(openOrder.begin(), openOrder.end(), [&](int lhs, int rhs) {
            if (runFwScreen) {
                const double gl = openDeltaUB[lhs] - freeLazy[lhs].openDeltaLB;
                const double gr = openDeltaUB[rhs] - freeLazy[rhs].openDeltaLB;
                const bool fl = std::isfinite(gl), fr = std::isfinite(gr);
                if (fl != fr) return fl;
                if (fl && std::abs(gl - gr) > 1e-12) return gl > gr;
            }
            return freeLazy[lhs].openDeltaLB < freeLazy[rhs].openDeltaLB;
        });
        std::sort(topOrder.begin(), topOrder.end(), [&](int lhs, int rhs) {
            const double dl = std::abs(freeLazy[lhs].topDeltaUB);
            const double dr = std::abs(freeLazy[rhs].topDeltaUB);
            if (std::abs(dl - dr) > 1e-12) return dl < dr;
            return freeLazy[lhs].topDeltaUB < freeLazy[rhs].topDeltaUB;
        });

        const int openK = (k + 1) / 2;
        const int topK = k - openK;
        std::vector<char> refreshOpen(freeLazy.size(), 0), refreshTop(freeLazy.size(), 0);
        for (int t = 0; t < openK; ++t) refreshOpen[openOrder[t]] = 1;
        for (int t = 0; t < topK; ++t) refreshTop[topOrder[t]] = 1;

        for (int idx = 0; idx < static_cast<int>(freeLazy.size()); ++idx) {
            if (refreshOpen[idx]) {
                const double exact = exactDeltaFromInverse(NinvA, freeLazy[idx].j);
                freeLazy[idx].openDeltaLB = std::max(freeLazy[idx].openDeltaLB, exact);
                storeLazyCache(freeLazy[idx].j, openM, exact);
                ++stats_.lazyExactRefreshes;
            } else {
                ++stats_.lazyInheritedUses;
            }
            if (refreshTop[idx]) {
                const double exact = exactTopDeltaFromInverse(NinvU, freeLazy[idx].j);
                freeLazy[idx].topDeltaUB = std::min(freeLazy[idx].topDeltaUB, exact);
                storeLazyTopCache(freeLazy[idx].j, topM, exact);
                ++stats_.lazyExactRefreshes;
            } else {
                ++stats_.lazyInheritedUses;
            }
        }
    }

    std::vector<double> fwMarginalUpperBounds(const std::vector<int>& selected,
                                              const std::vector<LazyItem>& freeLazy) {
        const Instance& inst = model_.instance();
        const int m = static_cast<int>(freeLazy.size());
        std::vector<double> deltaUB(m, kInf);
        if (m == 0) return deltaUB;

        std::vector<double> baseM;
        model_.buildInfoMatrix(selected, baseM);
        std::vector<double> z(m, 0.0);
        std::vector<double> scratch(d_);
        const int maxIter = std::max(0, opt_.lazyFwIterations);

        for (int iter = 0; iter < maxIter; ++iter) {
            std::vector<double> Mz = baseM;
            for (int t = 0; t < m; ++t) {
                if (z[t] > 0.0) model_.addRankOne(Mz, freeLazy[t].j, z[t]);
            }
            std::vector<double> L;
            if (!cholesky(Mz, d_, L)) break;

            std::vector<double> s(m, 0.0);
            for (int t = 0; t < m; ++t) {
                const int j = freeLazy[t].j;
                const double q = quadForm(L, d_, inst.a[j], scratch) / inst.sigma2[j];
                const double gradient = inst.cost[j] - q;
                s[t] = (gradient < 0.0) ? 1.0 : 0.0;
            }
            const double gamma = 2.0 / (iter + 2.0);
            for (int t = 0; t < m; ++t) z[t] += gamma * (s[t] - z[t]);
        }

        std::vector<double> Mz = baseM;
        for (int t = 0; t < m; ++t) {
            if (z[t] > 0.0) model_.addRankOne(Mz, freeLazy[t].j, z[t]);
        }
        std::vector<double> L;
        if (!cholesky(Mz, d_, L)) return deltaUB;
        for (int t = 0; t < m; ++t) {
            const int j = freeLazy[t].j;
            const double q = quadForm(L, d_, inst.a[j], scratch) / inst.sigma2[j];
            // Since M(A + fractional free set) >= M(A), this is an upper bound on
            // the current discrete marginal Delta_j(A).
            deltaUB[t] = inst.cost[j] - std::log1p(q);
        }
        ++stats_.lazyFwScreens;
        return deltaUB;
    }

    void refreshLazyCandidates(const std::vector<int>& selected,
                               const std::vector<double>& Ninv,
                               std::vector<LazyItem>& freeLazy,
                               int budget) {
        const std::vector<std::uint64_t> mask = selectedMask(selected);
        applyLazyCache(mask, freeLazy);

        if (freeLazy.empty() || opt_.lazyRefresh <= 0) {
            stats_.lazyInheritedUses += freeLazy.size();
            return;
        }

        std::vector<double> deltaUB(freeLazy.size(), -kInf);
        const bool runFwScreen =
            opt_.useFrankWolfe &&
            (opt_.lazyFwEvery <= 1 ||
             (stats_.nodes % static_cast<std::uint64_t>(opt_.lazyFwEvery) == 0));
        if (runFwScreen) {
            deltaUB = fwMarginalUpperBounds(selected, freeLazy);
        } else {
            // Between FW screens, fall back to the inherited lower-bound ordering.
            // This keeps the lazy mode moving without paying a relaxation screen at
            // every node.
            for (int idx = 0; idx < static_cast<int>(freeLazy.size()); ++idx) {
                deltaUB[idx] = freeLazy[idx].deltaLB;
            }
        }
        std::vector<int> order(freeLazy.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            const double gapL = std::max(0.0, deltaUB[lhs] - freeLazy[lhs].deltaLB);
            const double gapR = std::max(0.0, deltaUB[rhs] - freeLazy[rhs].deltaLB);
            if (std::abs(gapL - gapR) > 1e-12) return gapL > gapR;
            return freeLazy[lhs].deltaLB < freeLazy[rhs].deltaLB;
        });

        std::vector<char> mark(freeLazy.size(), 0);
        const int k = std::min<int>(opt_.lazyRefresh, static_cast<int>(freeLazy.size()));
        (void)budget;

        for (int t = 0; t < k; ++t) {
            mark[order[t]] = 1;
        }

        for (int idx = 0; idx < static_cast<int>(freeLazy.size()); ++idx) {
            if (!mark[idx]) {
                ++stats_.lazyInheritedUses;
                continue;
            }
            const double exact = exactDeltaFromInverse(Ninv, freeLazy[idx].j);
            freeLazy[idx].deltaLB = std::max(freeLazy[idx].deltaLB, exact);
            storeLazyCache(freeLazy[idx].j, mask, exact);
            ++stats_.lazyExactRefreshes;
        }
    }

    double branchLazy(std::vector<int>& selected, double cost, double logDet,
                      std::vector<double> Ninv, std::vector<LazyItem> freeLazy,
                      int sinceRefresh) {
        if (timeUp()) { timedOut_ = true; return -kInf; }
        ++stats_.nodes;
        const Instance& inst = model_.instance();

        if (sinceRefresh >= opt_.refreshEvery) {
            rebuildLazyState(selected, Ninv, logDet, freeLazy);
            sinceRefresh = 0;
        }

        const double fSelected = -logDet + cost;
        if (fSelected < incumbent_ - 1e-9) {
            double exact;
            if (model_.objective(selected, exact)) updateIncumbent(exact, selected);
        }

        const int budget = (opt_.cardinality < 0)
                               ? static_cast<int>(freeLazy.size())
                               : opt_.cardinality - static_cast<int>(selected.size());
        if (budget <= 0 || freeLazy.empty()) return fSelected;

        // Tighten only selected marginal lower bounds. The remaining entries are still
        // valid by supermodularity because they were evaluated at an ancestor set.
        refreshLazyCandidates(selected, Ninv, freeLazy, budget);

        std::vector<LazyItem> survivors;
        survivors.reserve(freeLazy.size());
        std::vector<double> improving;
        improving.reserve(freeLazy.size());
        for (const LazyItem& it : freeLazy) {
            if (it.deltaLB >= -opt_.tol) {
                if (opt_.useDominancePrune) {
                    ++stats_.dominanceFixes;
                    continue;
                }
                survivors.push_back(it);
            } else {
                survivors.push_back(it);
                improving.push_back(it.deltaLB);
            }
        }

        double nodeLB = -kInf;
        if (opt_.useAdditiveBound && !improving.empty()) {
            std::sort(improving.begin(), improving.end());
            double bound = fSelected;
            const int take = std::min<int>(budget, static_cast<int>(improving.size()));
            for (int t = 0; t < take; ++t) bound += improving[t];
            nodeLB = std::max(nodeLB, bound);
            if (bound >= incumbent_ - opt_.tol) {
                ++stats_.additiveFathoms;
                return bound;
            }
        }

        if (survivors.empty()) return fSelected;

        if (opt_.useFrankWolfe) {
            std::vector<int> freeIdx;
            freeIdx.reserve(survivors.size());
            for (const LazyItem& it : survivors) freeIdx.push_back(it.j);
            const double fwBound = frankWolfeBound(selected, freeIdx);
            nodeLB = std::max(nodeLB, fwBound);
            if (fwBound >= incumbent_ - opt_.tol) {
                ++stats_.fwFathoms;
                return fwBound;
            }
        }

        int starPos = 0;
        double bestDeltaLB = kInf;
        for (int t = 0; t < static_cast<int>(survivors.size()); ++t) {
            if (survivors[t].deltaLB < bestDeltaLB) {
                bestDeltaLB = survivors[t].deltaLB;
                starPos = t;
            }
        }
        const int jStar = survivors[starPos].j;

        std::vector<LazyItem> childFree;
        childFree.reserve(survivors.size() - 1);
        for (int t = 0; t < static_cast<int>(survivors.size()); ++t) {
            if (t != starPos) childFree.push_back(survivors[t]);
        }

        if (timeUp()) { timedOut_ = true; return nodeLB; }
        double lb1 = kInf;
        if (opt_.cardinality < 0 || static_cast<int>(selected.size()) < opt_.cardinality) {
            const std::vector<double>& aStar = inst.a[jStar];
            const double invSig = 1.0 / std::sqrt(inst.sigma2[jStar]);
            std::vector<double> w(d_), g(d_, 0.0);
            for (int r = 0; r < d_; ++r) w[r] = aStar[r] * invSig;
            for (int r = 0; r < d_; ++r) {
                const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
                double s = 0.0;
                for (int c = 0; c < d_; ++c) s += Nr[c] * w[c];
                g[r] = s;
            }
            double wg = 0.0;
            for (int r = 0; r < d_; ++r) wg += w[r] * g[r];
            const double denom = 1.0 + wg;
            const double invDenom = 1.0 / denom;

            std::vector<double> openNinv = Ninv;
            for (int r = 0; r < d_; ++r) {
                const double gr = g[r] * invDenom;
                double* Nr = &openNinv[static_cast<size_t>(r) * d_];
                for (int c = 0; c < d_; ++c) Nr[c] -= gr * g[c];
            }
            double openLogDet = logDet + std::log(denom);
            std::vector<LazyItem> openFree = childFree;
            std::vector<int> childSel = selected;
            childSel.push_back(jStar);
            const bool refresh = (sinceRefresh + 1 >= opt_.refreshEvery);
            if (refresh) {
                rebuildLazyState(childSel, openNinv, openLogDet, openFree);
            }

            selected.push_back(jStar);
            lb1 = branchLazy(selected, cost + inst.cost[jStar], openLogDet,
                             std::move(openNinv), std::move(openFree),
                             refresh ? 0 : sinceRefresh + 1);
            selected.pop_back();
        }
        if (timedOut_) return nodeLB;

        double lb0 = branchLazy(selected, cost, logDet, std::move(Ninv),
                               std::move(childFree), sinceRefresh);
        return std::min(lb1, lb0);
    }

    double branchLazyBidir(std::vector<int> selected, double cost,
                           double logDetA, std::vector<double> NinvA,
                           double logDetU, std::vector<double> NinvU,
                           std::vector<LazyBidirItem> freeLazy,
                           int sinceRefresh) {
        if (timeUp()) { timedOut_ = true; return -kInf; }
        ++stats_.nodes;
        const Instance& inst = model_.instance();

        // Periodic exact rebuild of both anchors and all carried bounds.
        if (sinceRefresh >= opt_.refreshEvery) {
            buildInverseFor(selected, NinvA, logDetA);
            std::vector<int> Uidx = selected;
            for (const LazyBidirItem& it : freeLazy) Uidx.push_back(it.j);
            buildInverseFor(Uidx, NinvU, logDetU);
            for (LazyBidirItem& it : freeLazy) {
                it.openDeltaLB = std::max(it.openDeltaLB, exactDeltaFromInverse(NinvA, it.j));
                it.topDeltaUB = std::min(it.topDeltaUB, exactTopDeltaFromInverse(NinvU, it.j));
            }
            sinceRefresh = 0;
        }

        refreshLazyBidirCandidates(selected, NinvA, NinvU, freeLazy);

        // One preservation pass from both frontiers.
        std::vector<LazyBidirItem> survivors;
        survivors.reserve(freeLazy.size());
        std::vector<int> toExclude, toInclude;
        for (const LazyBidirItem& it : freeLazy) {
            if (it.openDeltaLB >= -opt_.tol) {
                toExclude.push_back(it.j);
                ++stats_.dominanceFixes;
            } else if (it.topDeltaUB <= opt_.tol) {
                toInclude.push_back(it.j);
                ++stats_.includeFixes;
            } else {
                survivors.push_back(it);
            }
        }

        std::vector<FreeItem> dummy;
        for (int j : toExclude) {
            anchorRemove(j, NinvU, logDetU, dummy);
        }
        for (int j : toInclude) {
            anchorAdd(j, NinvA, logDetA, dummy);
            cost += inst.cost[j];
            selected.push_back(j);
        }

        const double fA = -logDetA + cost;
        if (fA < incumbent_ - 1e-9) {
            double exact;
            if (model_.objective(selected, exact)) updateIncumbent(exact, selected);
        }

        const int budget = (opt_.cardinality < 0)
                               ? static_cast<int>(survivors.size())
                               : opt_.cardinality - static_cast<int>(selected.size());
        if (budget <= 0 || survivors.empty()) return fA;

        std::vector<int> freeIdx;
        freeIdx.reserve(survivors.size());
        for (const LazyBidirItem& it : survivors) freeIdx.push_back(it.j);

        double primalBound = fA;
        if (opt_.useAdditiveBound) {
            std::vector<double> dP;
            dP.reserve(survivors.size());
            for (const LazyBidirItem& it : survivors) {
                if (it.openDeltaLB < 0.0) dP.push_back(it.openDeltaLB);
            }
            std::sort(dP.begin(), dP.end());
            const int take = std::min<int>(budget, static_cast<int>(dP.size()));
            for (int t = 0; t < take; ++t) primalBound += dP[t];
        }

        double dualBound = -kInf;
        if (opt_.cardinality < 0) {
            double costU = cost;
            for (const LazyBidirItem& it : survivors) costU += inst.cost[it.j];
            dualBound = -logDetU + costU;
            for (const LazyBidirItem& it : survivors) {
                const double closeMarginalLB = -it.topDeltaUB;
                if (closeMarginalLB < 0.0) dualBound += closeMarginalLB;
            }
        }

        double fwBound = -kInf;
        if (opt_.useFrankWolfe) fwBound = frankWolfeBound(selected, freeIdx);

        const double nodeLB = std::max(std::max(primalBound, dualBound), fwBound);
        if (nodeLB >= incumbent_ - opt_.tol) {
            if (opt_.useFrankWolfe && fwBound >= primalBound && fwBound >= dualBound)
                ++stats_.fwFathoms;
            else if (dualBound >= primalBound) ++stats_.dualFathoms;
            else ++stats_.additiveFathoms;
            return nodeLB;
        }

        int starPos = 0;
        double bestDelta = kInf;
        for (int t = 0; t < static_cast<int>(survivors.size()); ++t) {
            if (survivors[t].openDeltaLB < bestDelta) {
                bestDelta = survivors[t].openDeltaLB;
                starPos = t;
            }
        }
        const int jStar = survivors[starPos].j;
        std::vector<LazyBidirItem> childFree;
        childFree.reserve(survivors.size() - 1);
        for (int t = 0; t < static_cast<int>(survivors.size()); ++t) {
            if (t != starPos) childFree.push_back(survivors[t]);
        }

        if (timeUp()) { timedOut_ = true; return nodeLB; }
        double lb1 = kInf;
        if (opt_.cardinality < 0 || static_cast<int>(selected.size()) < opt_.cardinality) {
            std::vector<double> NinvAOpen = NinvA;
            double logDetAOpen = logDetA;
            std::vector<FreeItem> openDummy;
            anchorAdd(jStar, NinvAOpen, logDetAOpen, openDummy);
            std::vector<int> openSelected = selected;
            openSelected.push_back(jStar);
            lb1 = branchLazyBidir(std::move(openSelected), cost + inst.cost[jStar],
                                  logDetAOpen, std::move(NinvAOpen),
                                  logDetU, NinvU, childFree, sinceRefresh + 1);
        }
        if (timedOut_) return nodeLB;

        std::vector<double> NinvUClose = NinvU;
        double logDetUClose = logDetU;
        std::vector<FreeItem> closeDummy;
        anchorRemove(jStar, NinvUClose, logDetUClose, closeDummy);
        double lb0 = branchLazyBidir(std::move(selected), cost, logDetA, std::move(NinvA),
                                     logDetUClose, std::move(NinvUClose),
                                     std::move(childFree), sinceRefresh + 1);
        return std::min(lb1, lb0);
    }

    // Threaded depth-first B&B. The node carries M(A)^{-1}, log det M(A), cost(A), and
    // the marginal numerators of every free candidate. The close child (A unchanged)
    // inherits all of this untouched; the open child (A u {j*}) gets it by one rank-one
    // update (Sherman-Morrison on the inverse, determinant lemma on log det, and an
    // O(|R|) dot-product sweep on the marginals) -- no rebuild, no refactor.
    double branchInc(std::vector<int>& selected, double cost, double logDet,
                     std::vector<double> Ninv, std::vector<FreeItem> freeQ, int sinceRefresh) {
        if (timeUp()) { timedOut_ = true; return -kInf; }
        ++stats_.nodes;
        const Instance& inst = model_.instance();

        const double fSelected = -logDet + cost;
        // Accept incumbents on an exact re-evaluation so drift never corrupts the answer.
        if (fSelected < incumbent_ - 1e-9) {
            double exact;
            if (model_.objective(selected, exact)) updateIncumbent(exact, selected);
        }

        const int budget = (opt_.cardinality < 0)
                               ? static_cast<int>(freeQ.size())
                               : opt_.cardinality - static_cast<int>(selected.size());
        if (budget <= 0 || freeQ.empty()) return fSelected;

        double nodeLB = -kInf;  // tightest valid lower bound on this subtree (for the gap)

        // Dominance prune (delta_j >= 0 stays >= 0 in every descendant) and collect the
        // improving marginals for the additive bound.
        std::vector<FreeItem> survivors;
        survivors.reserve(freeQ.size());
        std::vector<double> improving;        // delta_j < 0
        std::vector<FreeItem> improvingItems; // same elements, with indices for the block
        improving.reserve(freeQ.size());
        for (const FreeItem& it : freeQ) {
            double delta = deltaOf(it);
            if (delta >= -opt_.tol) {
                if (opt_.useDominancePrune) { ++stats_.dominanceFixes; continue; }
                survivors.push_back(it);
            } else {
                survivors.push_back(it);
                improving.push_back(delta);
                improvingItems.push_back(it);
            }
        }

        if (opt_.useAdditiveBound && !improving.empty()) {
            std::sort(improving.begin(), improving.end());
            double bound = fSelected;
            int take = std::min<int>(budget, static_cast<int>(improving.size()));
            for (int t = 0; t < take; ++t) bound += improving[t];
            nodeLB = std::max(nodeLB, bound);
            if (bound >= incumbent_ - opt_.tol) { ++stats_.additiveFathoms; return bound; }
        }

        // Block-dominance tightening: if opening the whole improving set is jointly
        // non-improving (Delta_W(A) >= 0), at least one of them stays closed, so the
        // optimistic additive gain must give up at least its smallest member. The node
        // bound rises by -max_k delta_k. Only safe when the budget does not already cap
        // the count (otherwise the additive sum is a different, restricted selection).
        if (opt_.useBlock && improvingItems.size() >= 2 &&
            budget >= static_cast<int>(improvingItems.size())) {
            std::vector<int> W;
            W.reserve(improvingItems.size());
            for (const FreeItem& it : improvingItems) W.push_back(it.j);
            if (exactBlockDelta(Ninv, W) >= -opt_.tol) {
                double sumDelta = 0.0, maxDelta = -kInf;
                for (double dl : improving) { sumDelta += dl; if (dl > maxDelta) maxDelta = dl; }
                double bound = fSelected + sumDelta - maxDelta;
                nodeLB = std::max(nodeLB, bound);
                if (bound >= incumbent_ - opt_.tol) { ++stats_.blockFathoms; return bound; }
            }
        }

        if (survivors.empty()) return fSelected;

        // Optional convex-relaxation bound, on top of the supermodular rules. This is
        // the analog of the CPLEX callback: an engine-style relaxation bound (here
        // Frank-Wolfe, solved from scratch -- it does not thread) co-existing with the
        // threaded additive + dominance logic.
        if (opt_.useFrankWolfe) {
            std::vector<int> freeIdx;
            freeIdx.reserve(survivors.size());
            for (const FreeItem& it : survivors) freeIdx.push_back(it.j);
            double fwBound = frankWolfeBound(selected, freeIdx);
            nodeLB = std::max(nodeLB, fwBound);
            if (fwBound >= incumbent_ - opt_.tol) {
                ++stats_.fwFathoms;
                return fwBound;
            }
        }

        // Branch on the most-improving candidate.
        int starPos = 0;
        double bestDelta = kInf;
        for (size_t t = 0; t < survivors.size(); ++t) {
            double delta = deltaOf(survivors[t]);
            if (delta < bestDelta) { bestDelta = delta; starPos = static_cast<int>(t); }
        }
        const int jStar = survivors[starPos].j;

        std::vector<FreeItem> childFree;
        childFree.reserve(survivors.size() - 1);
        for (size_t t = 0; t < survivors.size(); ++t)
            if (static_cast<int>(t) != starPos) childFree.push_back(survivors[t]);

        if (timeUp()) { timedOut_ = true; return nodeLB; }
        double lb1 = kInf;
        // ---- Open child: A := A u {j*}.  M' = M + w w^T, w = a_{j*} / sigma_{j*}. ----
        if (opt_.cardinality < 0 || static_cast<int>(selected.size()) < opt_.cardinality) {
            const std::vector<double>& aStar = inst.a[jStar];
            const double invSig = 1.0 / std::sqrt(inst.sigma2[jStar]);
            std::vector<double> w(d_), g(d_, 0.0);
            for (int r = 0; r < d_; ++r) w[r] = aStar[r] * invSig;
            for (int r = 0; r < d_; ++r) {           // g = M^{-1} w
                const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
                double s = 0.0;
                for (int c = 0; c < d_; ++c) s += Nr[c] * w[c];
                g[r] = s;
            }
            double wg = 0.0;
            for (int r = 0; r < d_; ++r) wg += w[r] * g[r];
            const double denom = 1.0 + wg;           // = 1 + q_{j*}/sigma_{j*}^2
            const double invDenom = 1.0 / denom;

            std::vector<int> childSel = selected;
            childSel.push_back(jStar);
            std::vector<FreeItem> openFree = childFree;
            std::vector<double> openNinv;
            double openLogDet;

            const bool refresh = (sinceRefresh + 1 >= opt_.refreshEvery);
            if (refresh) {
                rebuildState(childSel, openNinv, openLogDet, openFree);
            } else {
                openLogDet = logDet + std::log(denom);
                openNinv = Ninv;                     // M'^{-1} = M^{-1} - g g^T / denom
                for (int r = 0; r < d_; ++r) {
                    const double gr = g[r] * invDenom;
                    double* Nr = &openNinv[static_cast<size_t>(r) * d_];
                    for (int c = 0; c < d_; ++c) Nr[c] -= gr * g[c];
                }
                for (FreeItem& it : openFree) {      // q_j' = q_j - (a_j^T g)^2 / denom
                    const std::vector<double>& aj = inst.a[it.j];
                    double ajg = 0.0;
                    for (int r = 0; r < d_; ++r) ajg += aj[r] * g[r];
                    it.q -= ajg * ajg * invDenom;
                    if (it.q < 0.0) it.q = 0.0;
                }
            }

            selected.push_back(jStar);
            lb1 = branchInc(selected, cost + inst.cost[jStar], openLogDet, std::move(openNinv),
                            std::move(openFree), refresh ? 0 : sinceRefresh + 1);
            selected.pop_back();
        }
        if (timedOut_) return nodeLB;  // close child unexplored -> nodeLB bounds it

        // ---- Close child: A unchanged -> state and marginals inherited verbatim. ----
        double lb0 = branchInc(selected, cost, logDet, std::move(Ninv), std::move(childFree),
                               sinceRefresh);
        return std::min(lb1, lb0);
    }

    // ---------------------- Bidirectional (primal + dual) B&B ----------------------
    // Cherenin/Goldengorin preservation rules, evaluated incrementally. Two anchors are
    // threaded: M(A)^{-1} on the open frontier (rank-one UP-date on the y=1 edge, inherited
    // on y=0) and M(N\B)^{-1} on the closed frontier (rank-one DOWN-date on the y=0 edge,
    // inherited on y=1). The open frontier excludes variables (forces y=0); the closed
    // frontier includes variables (forces y=1); and each gives a valid node bound, fathomed
    // on the tighter of the two.

    double rawQuad(const std::vector<double>& Ninv, const std::vector<double>& a) const {
        double s = 0.0;
        for (int r = 0; r < d_; ++r) {
            const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            double t = 0.0;
            for (int c = 0; c < d_; ++c) t += Nr[c] * a[c];
            s += a[r] * t;
        }
        return s;
    }

    void buildInverseFor(const std::vector<int>& idx, std::vector<double>& Ninv,
                         double& logDet) const {
        std::vector<double> M, L;
        model_.buildInfoMatrix(idx, M);
        cholesky(M, d_, L);
        logDet = logDetFromCholesky(L, d_);
        invertFromCholesky(L, d_, Ninv);
    }

    // Primal UP-date A -> A u {j}: M += (1/sigma_j) a a^T. Mutates Ninv, logDet, and each
    // item's primal numerator q = a^T M^{-1} a.
    void anchorAdd(int j, std::vector<double>& Ninv, double& logDet,
                   std::vector<FreeItem>& items) const {
        const Instance& inst = model_.instance();
        const std::vector<double>& a = inst.a[j];
        const double invSig = 1.0 / std::sqrt(inst.sigma2[j]);
        std::vector<double> w(d_), g(d_, 0.0);
        for (int r = 0; r < d_; ++r) w[r] = a[r] * invSig;
        for (int r = 0; r < d_; ++r) {
            const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            double s = 0.0;
            for (int c = 0; c < d_; ++c) s += Nr[c] * w[c];
            g[r] = s;
        }
        double wg = 0.0;
        for (int r = 0; r < d_; ++r) wg += w[r] * g[r];
        const double denom = 1.0 + wg, invD = 1.0 / denom;
        logDet += std::log(denom);
        for (int r = 0; r < d_; ++r) {
            const double gr = g[r] * invD;
            double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            for (int c = 0; c < d_; ++c) Nr[c] -= gr * g[c];
        }
        for (FreeItem& it : items) {
            const std::vector<double>& ak = inst.a[it.j];
            double akg = 0.0;
            for (int r = 0; r < d_; ++r) akg += ak[r] * g[r];
            it.q -= akg * akg * invD;
            if (it.q < 0.0) it.q = 0.0;
        }
    }

    // Dual DOWN-date U -> U \ {j}: M -= (1/sigma_j) a a^T. Mutates Ninv, logDet, and each
    // item's dual numerator qU = a^T M^{-1} a. Valid for j in U (denom = 1 - qU_j/sig^2 > 0).
    void anchorRemove(int j, std::vector<double>& Ninv, double& logDet,
                      std::vector<FreeItem>& items) const {
        const Instance& inst = model_.instance();
        const std::vector<double>& a = inst.a[j];
        const double invSig = 1.0 / std::sqrt(inst.sigma2[j]);
        std::vector<double> w(d_), h(d_, 0.0);
        for (int r = 0; r < d_; ++r) w[r] = a[r] * invSig;
        for (int r = 0; r < d_; ++r) {
            const double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            double s = 0.0;
            for (int c = 0; c < d_; ++c) s += Nr[c] * w[c];
            h[r] = s;
        }
        double wh = 0.0;
        for (int r = 0; r < d_; ++r) wh += w[r] * h[r];
        const double denom = 1.0 - wh, invD = 1.0 / denom;
        logDet += std::log(denom);
        for (int r = 0; r < d_; ++r) {
            const double hr = h[r] * invD;
            double* Nr = &Ninv[static_cast<size_t>(r) * d_];
            for (int c = 0; c < d_; ++c) Nr[c] += hr * h[c];
        }
        for (FreeItem& it : items) {
            const std::vector<double>& ak = inst.a[it.j];
            double akh = 0.0;
            for (int r = 0; r < d_; ++r) akh += ak[r] * h[r];
            it.qU += akh * akh * invD;
        }
    }

    double branchBidir(std::vector<int> selected, double cost,
                       double logDetA, std::vector<double> NinvA,
                       double logDetU, std::vector<double> NinvU,
                       std::vector<FreeItem> freeQ, int sinceRefresh) {
        if (timeUp()) { timedOut_ = true; return -kInf; }
        ++stats_.nodes;
        const Instance& inst = model_.instance();

        // Periodic exact rebuild of both anchors caps the rank-one drift.
        if (sinceRefresh >= opt_.refreshEvery) {
            buildInverseFor(selected, NinvA, logDetA);
            std::vector<int> Uidx = selected;
            for (const FreeItem& it : freeQ) Uidx.push_back(it.j);
            buildInverseFor(Uidx, NinvU, logDetU);
            for (FreeItem& it : freeQ) {
                it.q = rawQuad(NinvA, inst.a[it.j]);
                it.qU = rawQuad(NinvU, inst.a[it.j]);
            }
            sinceRefresh = 0;
        }

        // Preservation closure (one pass): exclude (force y=0) and include (force y=1).
        std::vector<FreeItem> survivors;
        survivors.reserve(freeQ.size());
        std::vector<int> toExclude, toInclude;
        for (const FreeItem& it : freeQ) {
            const double s2 = inst.sigma2[it.j];
            const double gainBottom = std::log1p(it.q / s2);     // gain of opening j at A
            const double gainTop = -std::log(1.0 - it.qU / s2);  // gain of opening j at U\j
            if (gainBottom <= inst.cost[it.j] + opt_.tol) {
                toExclude.push_back(it.j); ++stats_.dominanceFixes;
            } else if (gainTop >= inst.cost[it.j] - opt_.tol) {
                toInclude.push_back(it.j); ++stats_.includeFixes;
            } else {
                survivors.push_back(it);
            }
        }
        for (int j : toExclude) anchorRemove(j, NinvU, logDetU, survivors);
        for (int j : toInclude) {
            anchorAdd(j, NinvA, logDetA, survivors);
            cost += inst.cost[j];
            selected.push_back(j);
        }

        const double fA = -logDetA + cost;
        if (fA < incumbent_ - 1e-9) {
            double exact;
            if (model_.objective(selected, exact)) updateIncumbent(exact, selected);
        }

        const int budget = (opt_.cardinality < 0)
                               ? static_cast<int>(survivors.size())
                               : opt_.cardinality - static_cast<int>(selected.size());
        if (budget <= 0 || survivors.empty()) return fA;

        std::vector<int> freeIdx;
        freeIdx.reserve(survivors.size());
        for (const FreeItem& it : survivors) freeIdx.push_back(it.j);

        // Primal additive bound: lower bound over completions S superset A.
        double primalBound = fA;
        {
            std::vector<double> dP;
            dP.reserve(survivors.size());
            for (const FreeItem& it : survivors) {
                double d = inst.cost[it.j] - std::log1p(it.q / inst.sigma2[it.j]);
                if (d < 0.0) dP.push_back(d);
            }
            std::sort(dP.begin(), dP.end());
            int take = std::min<int>(budget, static_cast<int>(dP.size()));
            for (int t = 0; t < take; ++t) primalBound += dP[t];
        }

        // Optional block-dominance tightening of the primal bound (as in branchInc): if the
        // whole survivor set is jointly non-improving, the optimistic gain forgoes its
        // smallest member.
        bool blockBinding = false;
        if (opt_.useBlock && survivors.size() >= 2 && opt_.cardinality < 0) {
            if (exactBlockDelta(NinvA, freeIdx) >= -opt_.tol) {
                double sumAll = 0.0, maxD = -kInf;
                for (const FreeItem& it : survivors) {
                    double d = inst.cost[it.j] - std::log1p(it.q / inst.sigma2[it.j]);
                    sumAll += d;
                    if (d > maxD) maxD = d;
                }
                double blockB = fA + sumAll - maxD;
                if (blockB > primalBound) { primalBound = blockB; blockBinding = true; }
            }
        }

        // Dual bound: lower bound over completions S subset U (= A u survivors) -- the
        // all-open value f(U) plus the savings of every variable worth closing at the top.
        double dualBound = -kInf;
        if (opt_.cardinality < 0) {
            double costU = cost;
            for (const FreeItem& it : survivors) costU += inst.cost[it.j];
            dualBound = -logDetU + costU;
            for (const FreeItem& it : survivors) {
                double dD = -std::log(1.0 - it.qU / inst.sigma2[it.j]) - inst.cost[it.j];
                if (dD < 0.0) dualBound += dD;
            }
        }

        // Optional convex-relaxation bound co-existing with the supermodular rules.
        double fwBound = -kInf;
        if (opt_.useFrankWolfe) fwBound = frankWolfeBound(selected, freeIdx);

        const double nodeLB = std::max(std::max(primalBound, dualBound), fwBound);
        if (nodeLB >= incumbent_ - opt_.tol) {
            if (opt_.useFrankWolfe && fwBound >= primalBound && fwBound >= dualBound)
                ++stats_.fwFathoms;
            else if (dualBound >= primalBound) ++stats_.dualFathoms;
            else if (blockBinding) ++stats_.blockFathoms;
            else ++stats_.additiveFathoms;
            return nodeLB;
        }

        // Branch on the most-improving survivor.
        int starPos = 0;
        double bestDelta = kInf;
        for (size_t t = 0; t < survivors.size(); ++t) {
            double d = inst.cost[survivors[t].j] -
                       std::log1p(survivors[t].q / inst.sigma2[survivors[t].j]);
            if (d < bestDelta) { bestDelta = d; starPos = static_cast<int>(t); }
        }
        const int jStar = survivors[starPos].j;
        std::vector<FreeItem> childFree;
        childFree.reserve(survivors.size() - 1);
        for (size_t t = 0; t < survivors.size(); ++t)
            if (static_cast<int>(t) != starPos) childFree.push_back(survivors[t]);

        if (timeUp()) { timedOut_ = true; return nodeLB; }
        double lb1 = kInf;
        // y_jStar = 1: update the open frontier, inherit the closed frontier.
        if (opt_.cardinality < 0 || static_cast<int>(selected.size()) < opt_.cardinality) {
            std::vector<double> NinvA_open = NinvA;
            double logDetA_open = logDetA;
            std::vector<FreeItem> openFree = childFree;
            anchorAdd(jStar, NinvA_open, logDetA_open, openFree);
            std::vector<int> openSel = selected;
            openSel.push_back(jStar);
            lb1 = branchBidir(std::move(openSel), cost + inst.cost[jStar], logDetA_open,
                              std::move(NinvA_open), logDetU, NinvU, std::move(openFree),
                              sinceRefresh + 1);
        }
        if (timedOut_) return nodeLB;  // y=0 child unexplored -> nodeLB bounds it

        // y_jStar = 0: update the closed frontier, inherit the open frontier.
        std::vector<FreeItem> closeFree = childFree;
        anchorRemove(jStar, NinvU, logDetU, closeFree);
        double lb0 = branchBidir(std::move(selected), cost, logDetA, std::move(NinvA), logDetU,
                                 std::move(NinvU), std::move(closeFree), sinceRefresh + 1);
        return std::min(lb1, lb0);
    }

    // Frank-Wolfe lower bound on min over completions of the convex relaxation,
    // relaxing free z_j to [0,1] (cardinality dropped, which only loosens the
    // bound while keeping it valid). Returns a valid lower bound on f(selected u T).
    double frankWolfeBound(const std::vector<int>& selected,
                           const std::vector<int>& freeVars) {
        const Instance& inst = model_.instance();
        const int m = static_cast<int>(freeVars.size());
        if (m == 0) {
            double value;
            return model_.objective(selected, value) ? value : -kInf;
        }
        std::vector<double> baseM;
        model_.buildInfoMatrix(selected, baseM);
        const double selectedCost = model_.costSum(selected);

        std::vector<double> z(m, 0.0);
        std::vector<double> scratch(d_);
        double best = -kInf;
        const int maxIter = 60;
        for (int iter = 0; iter < maxIter; ++iter) {
            std::vector<double> Mz = baseM;
            for (int t = 0; t < m; ++t) {
                if (z[t] > 0.0) model_.addRankOne(Mz, freeVars[t], z[t]);
            }
            std::vector<double> L;
            if (!cholesky(Mz, d_, L)) break;
            const double phi =
                -logDetFromCholesky(L, d_) + selectedCost +
                [&] {
                    double s = 0.0;
                    for (int t = 0; t < m; ++t) s += inst.cost[freeVars[t]] * z[t];
                    return s;
                }();

            // Gradient g_t = c_t - a_t^T Mz^{-1} a_t / sigma_t^2  and LMO over [0,1].
            std::vector<double> s(m);
            double gap = 0.0;
            for (int t = 0; t < m; ++t) {
                double q = quadForm(L, d_, inst.a[freeVars[t]], scratch) /
                           inst.sigma2[freeVars[t]];
                double g = inst.cost[freeVars[t]] - q;
                s[t] = (g < 0.0) ? 1.0 : 0.0;
                gap += g * (z[t] - s[t]);
            }
            best = std::max(best, phi - gap);  // weak-duality valid lower bound
            if (gap <= 1e-7) break;

            const double gamma = 2.0 / (iter + 2.0);
            for (int t = 0; t < m; ++t) z[t] += gamma * (s[t] - z[t]);
        }
        return best;
    }

    const Model& model_;
    const Options& opt_;
    int d_;
    std::chrono::steady_clock::time_point start_;
    double incumbent_ = kInf;
    double bestBound_ = -kInf;
    std::vector<int> incumbentSet_;
    Stats stats_;
    bool timedOut_ = false;
    std::vector<std::vector<CachedDelta>> lazyCache_;
    std::vector<std::vector<CachedDelta>> lazyTopCache_;
};

// ----------------------------- Brute force ---------------------------------

// Exhaustive enumeration for validity testing (p <= ~24).
double bruteForce(const Model& model, const Options& opt, std::vector<int>& bestSet) {
    const int p = model.instance().p;
    double best = kInf;
    for (std::uint64_t mask = 0; mask < (static_cast<std::uint64_t>(1) << p); ++mask) {
        std::vector<int> S;
        for (int i = 0; i < p; ++i) {
            if (mask & (static_cast<std::uint64_t>(1) << i)) S.push_back(i);
        }
        if (opt.cardinality >= 0 && static_cast<int>(S.size()) > opt.cardinality) continue;
        double value;
        if (!model.objective(S, value)) continue;
        if (value < best) {
            best = value;
            bestSet = S;
        }
    }
    return best;
}

// ----------------------------- Supermodularity check -----------------------

// Empirically verify increasing differences: delta_j(A) <= delta_j(B) for A subset B.
// (A guaranteed property; this is a numerical sanity demonstration.)
void checkSupermodularity(const Model& model, unsigned seed) {
    const Instance& inst = model.instance();
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> coin(0, 1);
    double maxViolation = 0.0;
    const int trials = 20000;
    std::vector<double> scratch(inst.d);
    for (int t = 0; t < trials; ++t) {
        std::vector<int> A, B;
        int j = -1;
        // Build A subset B, j outside B.
        std::vector<int> roleOf(inst.p, 0);  // 0=out,1=B-only,2=both
        for (int i = 0; i < inst.p; ++i) roleOf[i] = coin(rng) ? (coin(rng) ? 2 : 1) : 0;
        for (int i = 0; i < inst.p; ++i) {
            if (roleOf[i] == 2) { A.push_back(i); B.push_back(i); }
            else if (roleOf[i] == 1) { B.push_back(i); }
        }
        for (int i = 0; i < inst.p; ++i) {
            if (roleOf[i] == 0) { j = i; break; }
        }
        if (j < 0) continue;

        auto marginal = [&](const std::vector<int>& base) -> double {
            std::vector<double> M, L;
            model.buildInfoMatrix(base, M);
            cholesky(M, inst.d, L);
            double q = quadForm(L, inst.d, inst.a[j], scratch) / inst.sigma2[j];
            return inst.cost[j] - std::log1p(q);
        };
        double dA = marginal(A);
        double dB = marginal(B);
        // increasing differences requires dA <= dB; violation if dA > dB.
        maxViolation = std::max(maxViolation, dA - dB);
    }
    std::cout << "supermodularity_check_max_violation=" << maxViolation
              << " (expected ~0; positive beyond 1e-6 would indicate a bug)\n";
}

// ----------------------------- I/O -----------------------------------------

bool readInstance(const std::string& path, Instance& inst) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Cannot open instance file: " << path << "\n";
        return false;
    }
    std::vector<double> tok;
    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::istringstream ss(line);
        double v;
        while (ss >> v) tok.push_back(v);
    }
    size_t pos = 0;
    auto next = [&](double& out) -> bool {
        if (pos >= tok.size()) return false;
        out = tok[pos++];
        return true;
    };
    double pp, dd, eps;
    if (!next(pp) || !next(dd) || !next(eps)) {
        std::cerr << "Malformed header.\n";
        return false;
    }
    inst.p = static_cast<int>(pp);
    inst.d = static_cast<int>(dd);
    inst.epsilon = eps;
    inst.a.assign(inst.p, std::vector<double>(inst.d));
    inst.sigma2.assign(inst.p, 1.0);
    inst.cost.assign(inst.p, 0.0);
    for (int i = 0; i < inst.p; ++i) {
        if (!next(inst.cost[i]) || !next(inst.sigma2[i])) {
            std::cerr << "Truncated row " << i << ".\n";
            return false;
        }
        for (int r = 0; r < inst.d; ++r) {
            if (!next(inst.a[i][r])) {
                std::cerr << "Truncated row " << i << ".\n";
                return false;
            }
        }
    }
    return true;
}

// Generate a random instance with one of several structure modes and write it.
//
//   iid       a_i ~ N(0, I)                       (no structure; easy reference)
//   lowrank   a_i = B g_i + noise, B is d x r     (correlated, redundant directions)
//   clustered a_i = cluster center + jitter        (many near-duplicate substitutes)
//   spatial   random Fourier features of 2D points (GP/kernel-like, nearby correlated)
//   poly      Chebyshev basis at random x in [-1,1] (classical polynomial design)
int generateInstance(int p, int d, unsigned seed, double costScale,
                     const std::string& mode, int rank, int clusters,
                     double lengthScale, const std::string& outPath) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_real_distribution<double> jitter(0.8, 1.2);
    const double epsilon = 1.0;

    std::vector<std::vector<double>> A(p, std::vector<double>(d, 0.0));

    if (mode == "iid") {
        for (int i = 0; i < p; ++i)
            for (int r = 0; r < d; ++r) A[i][r] = normal(rng);
    } else if (mode == "lowrank") {
        const int r = (rank > 0) ? rank : std::max(1, d / 3);
        std::vector<std::vector<double>> B(d, std::vector<double>(r));
        for (int k = 0; k < d; ++k)
            for (int j = 0; j < r; ++j) B[k][j] = normal(rng);
        const double noiseScale = 0.1;
        for (int i = 0; i < p; ++i) {
            std::vector<double> g(r);
            for (int j = 0; j < r; ++j) g[j] = normal(rng);
            for (int k = 0; k < d; ++k) {
                double v = 0.0;
                for (int j = 0; j < r; ++j) v += B[k][j] * g[j];
                A[i][k] = v + noiseScale * normal(rng);
            }
        }
    } else if (mode == "clustered") {
        const int K = (clusters > 0) ? clusters : std::max(2, p / 8);
        std::vector<std::vector<double>> C(K, std::vector<double>(d));
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < d; ++r) C[k][r] = normal(rng);
        const double jit = 0.15;
        std::uniform_int_distribution<int> pick(0, K - 1);
        for (int i = 0; i < p; ++i) {
            const int k = pick(rng);
            for (int r = 0; r < d; ++r) A[i][r] = C[k][r] + jit * normal(rng);
        }
    } else if (mode == "spatial") {
        const double ell = (lengthScale > 0) ? lengthScale : 0.3;
        std::vector<std::array<double, 2>> loc(p);
        for (int i = 0; i < p; ++i) loc[i] = {unif(rng), unif(rng)};
        std::normal_distribution<double> wdist(0.0, 1.0 / ell);
        std::vector<std::array<double, 2>> w(d);
        std::vector<double> b(d);
        for (int j = 0; j < d; ++j) {
            w[j] = {wdist(rng), wdist(rng)};
            b[j] = 2.0 * kPi * unif(rng);
        }
        const double scale = std::sqrt(2.0 / d);
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < d; ++j)
                A[i][j] = scale * std::cos(w[j][0] * loc[i][0] + w[j][1] * loc[i][1] + b[j]);
    } else if (mode == "poly") {
        for (int i = 0; i < p; ++i) {
            const double x = 2.0 * unif(rng) - 1.0;
            double t0 = 1.0, t1 = x;
            A[i][0] = t0;
            if (d > 1) A[i][1] = t1;
            for (int k = 2; k < d; ++k) {
                const double tk = 2.0 * x * t1 - t0;
                A[i][k] = tk;
                t0 = t1;
                t1 = tk;
            }
        }
    } else {
        std::cerr << "Unknown --mode: " << mode
                  << " (use iid|lowrank|clustered|spatial|poly)\n";
        return 1;
    }

    std::ofstream out(outPath);
    if (!out) {
        std::cerr << "Cannot write " << outPath << "\n";
        return 1;
    }
    out << "# D-optimal design instance (generated, mode=" << mode << ")\n";
    out << "# p d\n" << p << " " << d << "\n";
    out << "# epsilon (prior scale, J0 = epsilon*I)\n" << epsilon << "\n";
    out << "# rows: cost sigma2 a[0..d-1]\n";
    out.precision(8);
    for (int i = 0; i < p; ++i) {
        double norm2 = 0.0;
        for (int r = 0; r < d; ++r) norm2 += A[i][r] * A[i][r];
        const double sigma2 = 1.0;
        // Cost near a fraction of the empty-set marginal so that roughly half of the
        // candidates are individually attractive (the weak-relaxation regime).
        const double emptyMarginal = std::log1p(norm2 / epsilon / sigma2);
        const double cost = costScale * emptyMarginal * jitter(rng);
        out << cost << " " << sigma2;
        for (int r = 0; r < d; ++r) out << " " << A[i][r];
        out << "\n";
    }
    std::cout << "Wrote " << outPath << " (mode=" << mode << ", p=" << p << ", d=" << d
              << ", seed=" << seed << ", cost_scale=" << costScale << ")\n";
    return 0;
}

// ----------------------------- Intel Berkeley converter --------------------

// Symmetric eigendecomposition via cyclic Jacobi rotations (n small).
// A (n x n, row-major, symmetric) is taken by value; on return eval holds the
// eigenvalues and the columns of V hold the corresponding eigenvectors.
void jacobiEigen(std::vector<double> A, int n, std::vector<double>& eval,
                 std::vector<double>& V) {
    V.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) V[static_cast<size_t>(i) * n + i] = 1.0;
    const int maxSweeps = 100;
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A[static_cast<size_t>(p) * n + q] * A[static_cast<size_t>(p) * n + q];
        if (off < 1e-18) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                if (std::abs(apq) < 1e-300) continue;
                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                double t;
                if (tau >= 0) t = 1.0 / (tau + std::sqrt(1.0 + tau * tau));
                else t = -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (int k = 0; k < n; ++k) {  // columns p,q  (A := A J)
                    const double akp = A[static_cast<size_t>(k) * n + p];
                    const double akq = A[static_cast<size_t>(k) * n + q];
                    A[static_cast<size_t>(k) * n + p] = c * akp - s * akq;
                    A[static_cast<size_t>(k) * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {  // rows p,q  (A := J^T A)
                    const double apk = A[static_cast<size_t>(p) * n + k];
                    const double aqk = A[static_cast<size_t>(q) * n + k];
                    A[static_cast<size_t>(p) * n + k] = c * apk - s * aqk;
                    A[static_cast<size_t>(q) * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {  // accumulate eigenvectors V := V J
                    const double vkp = V[static_cast<size_t>(k) * n + p];
                    const double vkq = V[static_cast<size_t>(k) * n + q];
                    V[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    V[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    eval.assign(n, 0.0);
    for (int i = 0; i < n; ++i) eval[i] = A[static_cast<size_t>(i) * n + i];
}

// Rewrite the raw Intel Berkeley data (whitespace-delimited, no header) as a proper
// comma-delimited CSV with a header row. Streaming, so it is fast on the ~150 MB file.
int rawToCsv(const std::string& inPath, const std::string& outPath) {
    std::ifstream in(inPath);
    if (!in) {
        std::cerr << "Cannot open " << inPath << "\n";
        return 1;
    }
    std::ofstream out(outPath);
    if (!out) {
        std::cerr << "Cannot write " << outPath << "\n";
        return 1;
    }
    out << "date,time,epoch,moteid,temperature,humidity,light,voltage\n";
    std::string line;
    long rows = 0;
    while (std::getline(in, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');  // idempotent if already CSV
        std::istringstream ss(line);
        std::string t;
        std::string csv;
        bool first = true;
        while (ss >> t) {
            if (!first) csv += ',';
            csv += t;
            first = false;
        }
        if (first) continue;  // blank line
        out << csv << '\n';
        ++rows;
    }
    std::cout << "Wrote " << outPath << " (" << rows << " data rows + header).\n";
    return 0;
}

// Convert the Intel Berkeley Lab sensor dataset into a D-optimal instance.
// Raw line format: date time epoch moteid temperature humidity light voltage.
// We build the sensor-by-sensor covariance of the chosen variable, take its top-d
// POD modes, and use each sensor's mode loadings (energy-weighted) as a_i. Selecting
// sensors to minimize -log det of the resulting information matrix is exactly the
// data-driven sparse sensor-placement problem (Manohar/Brunton/Kutz).
int convertIntel(const std::string& dataPath, const std::string& outPath,
                 int modes, int varIndex, double costScale) {
    std::ifstream in(dataPath);
    if (!in) {
        std::cerr << "Cannot open " << dataPath << "\n";
        return 1;
    }
    // Plausible value range per variable, to drop sensor-failure outliers.
    double lo = -1e30, hi = 1e30;
    if (varIndex == 4) { lo = -20; hi = 60; }       // temperature (C)
    else if (varIndex == 5) { lo = 0; hi = 100; }   // humidity (%)
    else if (varIndex == 6) { lo = 0; hi = 2000; }  // light
    else if (varIndex == 7) { lo = 1.5; hi = 3.5; } // voltage

    const int maxEpochs = 30000;
    const int MOTE_CAP = 60;
    std::unordered_map<long long, int> epochIdx;
    std::vector<double> X(static_cast<size_t>(maxEpochs) * MOTE_CAP, 0.0);
    std::vector<char> mask(static_cast<size_t>(maxEpochs) * MOTE_CAP, 0);
    int nMotes = 0;
    long parsed = 0, skipped = 0;
    std::string line;
    while (std::getline(in, line)) {
        // Accept either comma- or whitespace-delimited input; a header line fails
        // the integer parse below and is skipped automatically.
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        std::string tk;
        std::vector<std::string> tok;
        tok.reserve(8);
        while (ss >> tk) {
            tok.push_back(tk);
            if (tok.size() >= 8) break;
        }
        if (static_cast<int>(tok.size()) < 8) { ++skipped; continue; }
        long long epoch;
        int mote;
        double val;
        try {
            epoch = std::stoll(tok[2]);
            mote = std::stoi(tok[3]);
            val = std::stod(tok[varIndex]);
        } catch (...) { ++skipped; continue; }
        if (mote < 1 || mote > MOTE_CAP) { ++skipped; continue; }
        if (val < lo || val > hi) { ++skipped; continue; }
        int ei;
        auto it = epochIdx.find(epoch);
        if (it == epochIdx.end()) {
            if (static_cast<int>(epochIdx.size()) >= maxEpochs) continue;
            ei = static_cast<int>(epochIdx.size());
            epochIdx[epoch] = ei;
        } else {
            ei = it->second;
        }
        X[static_cast<size_t>(ei) * MOTE_CAP + (mote - 1)] = val;
        mask[static_cast<size_t>(ei) * MOTE_CAP + (mote - 1)] = 1;
        nMotes = std::max(nMotes, mote);
        ++parsed;
    }
    const int T = static_cast<int>(epochIdx.size());
    const int n = nMotes;
    if (T < 2 || n < 1) {
        std::cerr << "Not enough data parsed (epochs=" << T << ", sensors=" << n << ")\n";
        return 1;
    }

    std::vector<double> mean(n, 0.0);
    std::vector<long> cnt(n, 0);
    for (int e = 0; e < T; ++e)
        for (int m = 0; m < n; ++m)
            if (mask[static_cast<size_t>(e) * MOTE_CAP + m]) {
                mean[m] += X[static_cast<size_t>(e) * MOTE_CAP + m];
                cnt[m]++;
            }
    for (int m = 0; m < n; ++m)
        if (cnt[m] > 0) mean[m] /= cnt[m];

    // Sensor covariance (missing entries contribute a centered value of 0).
    std::vector<double> S(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> row(n);
    for (int e = 0; e < T; ++e) {
        for (int m = 0; m < n; ++m)
            row[m] = mask[static_cast<size_t>(e) * MOTE_CAP + m]
                         ? (X[static_cast<size_t>(e) * MOTE_CAP + m] - mean[m])
                         : 0.0;
        for (int a = 0; a < n; ++a) {
            if (row[a] == 0.0) continue;
            const double ra = row[a];
            for (int b = a; b < n; ++b) S[static_cast<size_t>(a) * n + b] += ra * row[b];
        }
    }
    const double denom = (T > 1) ? (T - 1) : 1;
    for (int a = 0; a < n; ++a)
        for (int b = a; b < n; ++b) {
            const double v = S[static_cast<size_t>(a) * n + b] / denom;
            S[static_cast<size_t>(a) * n + b] = v;
            S[static_cast<size_t>(b) * n + a] = v;
        }

    std::vector<double> eval, V;
    jacobiEigen(S, n, eval, V);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return eval[i] > eval[j]; });
    const int d = std::min(modes, n);
    const double lam1 = std::max(eval[order[0]], 1e-12);

    std::vector<std::vector<double>> A(n, std::vector<double>(d, 0.0));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k) {
            const double lam = std::max(eval[order[k]], 0.0);
            A[i][k] = std::sqrt(lam / lam1) * V[static_cast<size_t>(i) * n + order[k]];
        }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> jitter(0.8, 1.2);
    const double epsilon = 1.0;
    std::ofstream out(outPath);
    if (!out) {
        std::cerr << "Cannot write " << outPath << "\n";
        return 1;
    }
    out << "# D-optimal design instance (Intel Berkeley Lab; varIndex=" << varIndex
        << "; " << d << " POD modes; sensor feature = energy-weighted mode loadings)\n";
    out << "# p d\n" << n << " " << d << "\n";
    out << "# epsilon\n" << epsilon << "\n";
    out << "# rows: cost sigma2 a[0..d-1]\n";
    out.precision(8);
    for (int i = 0; i < n; ++i) {
        double norm2 = 0.0;
        for (int k = 0; k < d; ++k) norm2 += A[i][k] * A[i][k];
        const double sigma2 = 1.0;
        const double emptyMarginal = std::log1p(norm2 / epsilon / sigma2);
        const double cost = costScale * emptyMarginal * jitter(rng);
        out << cost << " " << sigma2;
        for (int k = 0; k < d; ++k) out << " " << A[i][k];
        out << "\n";
    }

    double total = 0, captured = 0;
    for (int i = 0; i < n; ++i) total += std::max(eval[i], 0.0);
    for (int k = 0; k < d; ++k) captured += std::max(eval[order[k]], 0.0);
    std::cout << "Converted " << dataPath << ": parsed=" << parsed << " skipped=" << skipped
              << " epochs=" << T << " sensors=" << n << " modes=" << d << " -> " << outPath
              << "\n";
    std::cout << "top_eigenvalues:";
    for (int k = 0; k < std::min(d, 8); ++k) std::cout << " " << eval[order[k]];
    std::cout << "\n";
    std::cout << "variance_captured_by_" << d
              << "_modes=" << (total > 0 ? captured / total : 0.0) << "\n";
    return 0;
}

void printSet(const std::vector<int>& S) {
    std::cout << "{";
    for (size_t i = 0; i < S.size(); ++i) {
        std::cout << S[i] << (i + 1 < S.size() ? "," : "");
    }
    std::cout << "}";
}

void usage() {
    std::cout <<
        "Usage:\n"
        "  doptimal_bnb --gen P D SEED OUT [gen-options]      generate an instance\n"
        "  doptimal_bnb --convert-intel DATA OUT [conv-opts]  convert Intel Berkeley data\n"
        "  doptimal_bnb --raw-to-csv IN OUT                   rewrite raw data as CSV\n"
        "  doptimal_bnb INSTANCE [options]                    solve\n\n"
        "Intel conversion options:\n"
        "  --modes D          number of POD modes = instance dimension (default 10)\n"
        "  --var V            temperature|humidity|light|voltage (default temperature)\n"
        "  --cost-scale S     cost as fraction of empty-set marginal (default 0.5)\n\n"
        "Generation options:\n"
        "  --mode M           iid|lowrank|clustered|spatial|poly (default iid)\n"
        "  --cost-scale S     cost as fraction of empty-set marginal (default 0.5)\n"
        "  --rank R           factor rank for lowrank mode\n"
        "  --clusters K       number of clusters for clustered mode\n"
        "  --length-scale L   kernel length scale for spatial mode\n\n"
        "Solve options:\n"
        "  --card K           cardinality cap |S| <= K\n"
        "  --epsilon E        override prior scale\n"
        "  --time-limit T     seconds (default 300)\n"
        "  --no-prune         disable the supermodular dominance prune (ablation)\n"
        "  --no-additive      disable the additive marginal bound (ablation)\n"
        "  --block            block-dominance tightening of the additive bound (implies --incremental)\n"
        "  --bidirectional    primal+dual preservation rules and bounds (Cherenin/Goldengorin)\n"
        "  --frank-wolfe      use the convex-relaxation bound in addition\n"
        "  --info-bound       use the generic full-information bound (fair baseline)\n"
        "  --no-greedy        skip the greedy warm start\n"
        "  --incremental      thread node state down branch edges (reuse marginals)\n"
        "  --lazy-incremental thread inherited marginal lower bounds and refresh selectively\n"
        "  --lazy-bidirectional  lazy open/closed-frontier bounds with bidirectional cache\n"
        "  --lazy-refresh K   exact marginal refreshes per node in lazy mode (default 8)\n"
        "  --lazy-fw-iterations K  FW iterations for lazy refresh ranking (default 8)\n"
        "  --lazy-fw-every K  run FW refresh ranking every K lazy nodes (default 16)\n"
        "  --lazy-cache K     cached marginal anchors per variable (default 64; 0 disables)\n"
        "  --refresh K        rebuild incremental state every K opens (default 24)\n"
        "  --brute            also run brute force and check the optimum matches\n"
        "  --check-supermod   numerically verify increasing differences\n"
        "  --verbose          log incumbent improvements\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    if (argc < 2) {
        usage();
        return 1;
    }

    std::string first = argv[1];
    if (first == "--gen") {
        if (argc < 6) {
            usage();
            return 1;
        }
        int p = std::stoi(argv[2]);
        int d = std::stoi(argv[3]);
        unsigned seed = static_cast<unsigned>(std::stoul(argv[4]));
        std::string out = argv[5];
        double costScale = 0.5;
        std::string mode = "iid";
        int rank = -1, clusters = -1;
        double lengthScale = -1;
        for (int i = 6; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--cost-scale" && i + 1 < argc) costScale = std::stod(argv[++i]);
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
            else if (a == "--clusters" && i + 1 < argc) clusters = std::stoi(argv[++i]);
            else if (a == "--length-scale" && i + 1 < argc) lengthScale = std::stod(argv[++i]);
        }
        return generateInstance(p, d, seed, costScale, mode, rank, clusters, lengthScale, out);
    }
    if (first == "--convert-intel") {
        if (argc < 4) {
            usage();
            return 1;
        }
        std::string dataPath = argv[2];
        std::string out = argv[3];
        int modes = 10, varIndex = 4;
        double costScale = 0.5;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--modes" && i + 1 < argc) modes = std::stoi(argv[++i]);
            else if (a == "--cost-scale" && i + 1 < argc) costScale = std::stod(argv[++i]);
            else if (a == "--var" && i + 1 < argc) {
                std::string v = argv[++i];
                if (v == "temperature") varIndex = 4;
                else if (v == "humidity") varIndex = 5;
                else if (v == "light") varIndex = 6;
                else if (v == "voltage") varIndex = 7;
                else { std::cerr << "Unknown --var: " << v << "\n"; return 1; }
            }
        }
        return convertIntel(dataPath, out, modes, varIndex, costScale);
    }
    if (first == "--raw-to-csv") {
        if (argc < 4) {
            usage();
            return 1;
        }
        return rawToCsv(argv[2], argv[3]);
    }
    if (first == "--help" || first == "-h") {
        usage();
        return 0;
    }

    Options opt;
    opt.instancePath = first;
    bool checkSupermod = false;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--card" && i + 1 < argc) opt.cardinality = std::stoi(argv[++i]);
        else if (arg == "--epsilon" && i + 1 < argc) opt.epsilonOverride = std::stod(argv[++i]);
        else if (arg == "--time-limit" && i + 1 < argc) opt.timeLimit = std::stod(argv[++i]);
        else if (arg == "--no-prune") opt.useDominancePrune = false;
        else if (arg == "--no-additive") opt.useAdditiveBound = false;
        else if (arg == "--block") { opt.useBlock = true; opt.incremental = true; }
        else if (arg == "--bidirectional") opt.useBidirectional = true;
        else if (arg == "--frank-wolfe") opt.useFrankWolfe = true;
        else if (arg == "--info-bound") opt.useInfoBound = true;
        else if (arg == "--no-greedy") opt.greedyWarmStart = false;
        else if (arg == "--incremental") opt.incremental = true;
        else if (arg == "--lazy-incremental") opt.lazyIncremental = true;
        else if (arg == "--lazy-bidirectional") opt.lazyBidirectional = true;
        else if (arg == "--lazy-refresh" && i + 1 < argc) opt.lazyRefresh = std::stoi(argv[++i]);
        else if (arg == "--lazy-fw-iterations" && i + 1 < argc) opt.lazyFwIterations = std::stoi(argv[++i]);
        else if (arg == "--lazy-fw-every" && i + 1 < argc) opt.lazyFwEvery = std::stoi(argv[++i]);
        else if (arg == "--lazy-cache" && i + 1 < argc) opt.lazyCachePerVariable = std::stoi(argv[++i]);
        else if (arg == "--refresh" && i + 1 < argc) opt.refreshEvery = std::stoi(argv[++i]);
        else if (arg == "--brute") opt.runBruteForce = true;
        else if (arg == "--relax-gap") opt.relaxGap = true;
        else if (arg == "--zero-cost") opt.zeroCost = true;
        else if (arg == "--cost-mult" && i + 1 < argc) opt.costMult = std::stod(argv[++i]);
        else if (arg == "--greedy-only") opt.greedyOnly = true;
        else if (arg == "--relax-round") opt.relaxRoundMode = true;
        else if (arg == "--check-supermod") checkSupermod = true;
        else if (arg == "--verbose") opt.verbose = true;
        else {
            std::cerr << "Unknown option: " << arg << "\n";
            usage();
            return 1;
        }
    }

    Instance inst;
    if (!readInstance(opt.instancePath, inst)) return 1;
    if (opt.epsilonOverride > 0) inst.epsilon = opt.epsilonOverride;
    if (opt.costMult != 1.0) for (double& c : inst.cost) c *= opt.costMult;
    if (opt.zeroCost) std::fill(inst.cost.begin(), inst.cost.end(), 0.0);

    std::cout << "instance=" << opt.instancePath << " p=" << inst.p << " d=" << inst.d
              << " epsilon=" << inst.epsilon
              << " cardinality=" << (opt.cardinality < 0 ? -1 : opt.cardinality) << "\n";

    Model model(inst);

    if (checkSupermod) checkSupermodularity(model, 12345u);

    Solver solver(model, opt);

    // Heuristic baselines (no branch-and-bound): report a feasible design + its logdet, then exit.
    if (opt.greedyOnly) {
        auto tg = std::chrono::steady_clock::now();
        solver.runGreedy();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
        const double inc = solver.incumbentValue();
        std::cout << "method=greedy\n";
        std::cout << "objective=" << inc << "\n";
        std::cout << "greedy_logdet=" << (model.costSum(solver.incumbentSet()) - inc) << "\n";
        std::cout << "selected="; printSet(solver.incumbentSet());
        std::cout << " size=" << solver.incumbentSet().size() << "\n";
        std::cout << "solve_time_seconds=" << sec << "\n";
        return 0;
    }
    if (opt.relaxRoundMode) {
        if (opt.cardinality < 0) { std::cerr << "--relax-round requires --card K\n"; return 1; }
        auto tr = std::chrono::steady_clock::now();
        Solver::RelaxRound rr = solver.relaxRound(opt.cardinality);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr).count();
        std::cout << "method=relax_round\n";
        std::cout << "relax_bound_logdet=" << rr.relaxLogDet << "\n";   // UPPER bound on optimum
        std::cout << "rounded_logdet=" << rr.roundLogDet << "\n";       // feasible (lower bound)
        std::cout << "objective=" << -rr.roundLogDet << "\n";           // zero-cost convention
        std::cout << "relax_iters=" << rr.iters << "\n";
        std::cout << "selected="; printSet(rr.roundedSet);
        std::cout << " size=" << rr.roundedSet.size() << "\n";
        std::cout << "solve_time_seconds=" << sec << "\n";
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    solver.solve();
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - t0;

    const Stats& st = solver.stats();
    std::cout << "status=" << (solver.timedOut() ? "TimeLimit" : "Optimal") << "\n";
    std::cout << "objective=" << solver.incumbentValue() << "\n";
    {
        const double inc = solver.incumbentValue();
        const double lb = solver.bestBound();
        std::cout << "best_bound=" << lb << "\n";
        double gap = 0.0;
        if (std::isfinite(inc) && std::isfinite(lb))
            gap = std::max(0.0, (inc - lb)) / (std::abs(inc) + 1e-10) * 100.0;
        else if (!std::isfinite(lb))
            gap = std::numeric_limits<double>::infinity();
        std::cout << "gap_percent=" << gap << "\n";
    }
    std::cout << "selected="; printSet(solver.incumbentSet());
    std::cout << " size=" << solver.incumbentSet().size() << "\n";
    std::cout << "nodes=" << st.nodes << "\n";
    std::cout << "dominance_fixes=" << st.dominanceFixes << "\n";
    std::cout << "additive_fathoms=" << st.additiveFathoms << "\n";
    std::cout << "block_fathoms=" << st.blockFathoms << "\n";
    std::cout << "dual_fathoms=" << st.dualFathoms << "\n";
    std::cout << "include_fixes=" << st.includeFixes << "\n";
    std::cout << "frank_wolfe_fathoms=" << st.fwFathoms << "\n";
    std::cout << "info_bound_fathoms=" << st.infoFathoms << "\n";
    std::cout << "incumbent_updates=" << st.incumbentUpdates << "\n";
    std::cout << "lazy_exact_refreshes=" << st.lazyExactRefreshes << "\n";
    std::cout << "lazy_inherited_uses=" << st.lazyInheritedUses << "\n";
    std::cout << "lazy_fw_screens=" << st.lazyFwScreens << "\n";
    std::cout << "lazy_cache_lookups=" << st.lazyCacheLookups << "\n";
    std::cout << "lazy_cache_hits=" << st.lazyCacheHits << "\n";
    std::cout << "lazy_cache_records=" << st.lazyCacheRecords << "\n";
    std::cout << "solve_time_seconds=" << elapsed.count() << "\n";
    std::cout << "prune_active=" << (opt.useDominancePrune ? "on" : "off")
              << " additive_bound=" << (opt.useAdditiveBound ? "on" : "off")
              << " frank_wolfe=" << (opt.useFrankWolfe ? "on" : "off")
              << " info_bound=" << (opt.useInfoBound ? "on" : "off")
              << " incremental=" << (opt.incremental ? "on" : "off")
              << " lazy_incremental=" << (opt.lazyIncremental ? "on" : "off")
              << " lazy_bidirectional=" << (opt.lazyBidirectional ? "on" : "off")
              << " lazy_refresh=" << opt.lazyRefresh
              << " lazy_fw_iterations=" << opt.lazyFwIterations
              << " lazy_fw_every=" << opt.lazyFwEvery
              << " lazy_cache=" << opt.lazyCachePerVariable
              << " bidirectional=" << (opt.useBidirectional ? "on" : "off") << "\n";

    if (opt.relaxGap) {
        Solver::RelaxDiag rd = solver.relaxationDiag();
        const double inc = solver.incumbentValue();
        const double absGap = inc - rd.relaxValue;
        const double relGap = absGap / (std::abs(inc) + 1e-10) * 100.0;
        std::cout << "--- root log-det conic relaxation (Mosek-free proxy) ---\n";
        std::cout << "integer_optimum=" << inc << "\n";
        std::cout << "relaxation_value=" << rd.relaxValue << "\n";
        std::cout << "relaxation_weak_lb=" << rd.weakLB << "\n";
        std::cout << "relax_fw_gap=" << rd.fwGap << " (iters=" << rd.iters << ")\n";
        std::cout << "integrality_gap_abs=" << absGap << "\n";
        std::cout << "integrality_gap_percent=" << relGap << "\n";
        std::cout << "relax_fractional_vars=" << rd.numFractional << "/" << inst.p << "\n";
        std::cout << "relax_max_fractionality=" << rd.maxFrac << "\n";
    }

    if (opt.runBruteForce) {
        if (inst.p > 26) {
            std::cout << "brute_force=skipped (p>26)\n";
        } else {
            std::vector<int> bfSet;
            double bf = bruteForce(model, opt, bfSet);
            std::cout << "brute_force_objective=" << bf << "\n";
            std::cout << "brute_force_selected="; printSet(bfSet);
            std::cout << "\n";
            bool match = std::abs(bf - solver.incumbentValue()) <= 1e-6;
            std::cout << "validity_check=" << (match ? "PASS" : "FAIL") << "\n";
        }
    }
    return 0;
}
