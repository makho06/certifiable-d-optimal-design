// Shared instance reader + group construction for the max-min fair D-optimal solver and its CBF
// generator, so both build IDENTICAL groups.
//
// A group g is defined by a per-group linear projection W_g (d_g x d): the per-group feature of
// sensor i is  a_i^(g) = W_g a_i, and the group information matrix is
//     M_g(S) = eps I_{d_g} + sum_{i in S} a_i^(g) a_i^(g)^T / sigma_i^2.
// All downstream code (oracle, B&B, bounds, CBF) sees only the precomputed features feat[g][i],
// so it is agnostic to how the group was built.
//
//   "modes"   : W_g = selection of a contiguous block of the d coordinates  (principal submatrix).
//   "regions" : sensors are clustered into G spatial regions (k-means on the loading vectors a_i,
//               deterministic). Region r's quality is the D-optimality of reconstructing the field
//               at region r's sensor locations: W_r = [a_i^T]_{i in region r}, so
//               a_j^(r) = (a_i . a_j)_{i in region r}  -- "estimate the field in every region well".

#pragma once
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fairgrp {

struct Instance {
    int p = 0, d = 0;
    double eps = 1.0;
    std::vector<double> sigma2;                 // p
    std::vector<double> cost;                   // p  (acquisition cost / fixed charge)
    std::vector<std::vector<double>> a;         // p x d  (mode loadings of each sensor)
};

inline bool readInstance(const std::string& path, Instance& in) {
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
    std::string l;
    if (!next(l)) return false; { std::istringstream is(l); is >> in.p >> in.d; }
    if (!next(l)) return false; { std::istringstream is(l); is >> in.eps; }
    in.sigma2.assign(in.p, 1.0);
    in.cost.assign(in.p, 0.0);
    in.a.assign(in.p, std::vector<double>(in.d, 0.0));
    for (int i = 0; i < in.p; ++i) {
        if (!next(l)) return false;
        std::istringstream is(l);
        is >> in.cost[i] >> in.sigma2[i];             // acquisition cost (fixed charge) + noise
        for (int r = 0; r < in.d; ++r) is >> in.a[i][r];
    }
    return true;
}

// A group is a list of per-sensor feature vectors feat[i] (each of dimension dg).
struct Groups {
    int G = 0;
    std::vector<int> dg;                                // d_g per group
    std::vector<std::vector<std::vector<double>>> feat; // feat[g][i] = a_i^(g)  (length dg[g])
    int count() const { return G; }
};

// Deterministic Lloyd k-means on the loading vectors a_i (Euclidean). Centroids initialized at
// evenly-spaced sensors; empty clusters reseeded to the farthest point. Returns sensor->region.
inline std::vector<int> kmeansAssign(const Instance& in, int G) {
    const int p = in.p, d = in.d;
    // Cluster by loading DIRECTION (unit-normalized) so regions reflect which modes a sensor
    // responds to (~ spatial pattern), not the energy-ordered magnitude of the dominant mode.
    std::vector<std::vector<double>> a(p, std::vector<double>(d));
    for (int i = 0; i < p; ++i) {
        double nrm = 0.0; for (int r = 0; r < d; ++r) nrm += in.a[i][r] * in.a[i][r];
        nrm = std::sqrt(nrm) + 1e-12;
        for (int r = 0; r < d; ++r) a[i][r] = in.a[i][r] / nrm;
    }
    std::vector<std::vector<double>> cen(G, std::vector<double>(d, 0.0));
    for (int g = 0; g < G; ++g) cen[g] = a[(long long)g * p / G];
    std::vector<int> assign(p, 0);
    auto dist2 = [&](const std::vector<double>& x, const std::vector<double>& y) {
        double s = 0.0; for (int r = 0; r < d; ++r) { double t = x[r] - y[r]; s += t * t; } return s;
    };
    for (int it = 0; it < 50; ++it) {
        bool changed = false;
        for (int i = 0; i < p; ++i) {
            int best = 0; double bd = dist2(a[i], cen[0]);
            for (int g = 1; g < G; ++g) { double dd = dist2(a[i], cen[g]); if (dd < bd) { bd = dd; best = g; } }
            if (best != assign[i]) { assign[i] = best; changed = true; }
        }
        std::vector<int> cnt(G, 0);
        std::vector<std::vector<double>> sum(G, std::vector<double>(d, 0.0));
        for (int i = 0; i < p; ++i) { ++cnt[assign[i]]; for (int r = 0; r < d; ++r) sum[assign[i]][r] += a[i][r]; }
        for (int g = 0; g < G; ++g) {
            if (cnt[g] == 0) {                          // reseed empty cluster to the farthest point
                int far = 0; double fd = -1;
                for (int i = 0; i < p; ++i) { double dd = dist2(a[i], cen[assign[i]]); if (dd > fd) { fd = dd; far = i; } }
                cen[g] = a[far]; assign[far] = g; continue;
            }
            for (int r = 0; r < d; ++r) cen[g][r] = sum[g][r] / cnt[g];
        }
        if (!changed && it > 0) break;
    }
    return assign;
}

// Build groups. mode = "modes" (contiguous coordinate blocks) or "regions" (k-means + field recon).
inline Groups buildGroups(const Instance& in, int G, const std::string& mode) {
    Groups gr; gr.G = G; gr.dg.assign(G, 0);
    gr.feat.assign(G, std::vector<std::vector<double>>(in.p));
    if (mode == "regions") {
        std::vector<int> assign = kmeansAssign(in, G);
        std::vector<std::vector<int>> members(G);
        for (int i = 0; i < in.p; ++i) members[assign[i]].push_back(i);
        for (int g = 0; g < G; ++g) {
            gr.dg[g] = (int)members[g].size();          // d_g = #locations in region g
            for (int j = 0; j < in.p; ++j) {            // a_j^(g) = (a_i . a_j)_{i in region g}
                std::vector<double> v(gr.dg[g], 0.0);
                for (int s = 0; s < gr.dg[g]; ++s) {
                    const auto& ai = in.a[members[g][s]];
                    double dot = 0.0; for (int r = 0; r < in.d; ++r) dot += ai[r] * in.a[j][r];
                    v[s] = dot;
                }
                gr.feat[g][j] = std::move(v);
            }
        }
    } else {                                            // "modes": contiguous coordinate blocks
        int base = in.d / G, rem = in.d % G, c = 0;
        for (int g = 0; g < G; ++g) {
            int sz = base + (g < rem ? 1 : 0);
            std::vector<int> coords; for (int t = 0; t < sz; ++t) coords.push_back(c++);
            gr.dg[g] = sz;
            for (int j = 0; j < in.p; ++j) {
                std::vector<double> v(sz);
                for (int t = 0; t < sz; ++t) v[t] = in.a[j][coords[t]];
                gr.feat[g][j] = std::move(v);
            }
        }
    }
    return gr;
}

// Load groups from an external file (the per-group projection W_g is computed elsewhere, e.g. in
// Python: top-r PCA of each subpopulation's feature covariance), so the solver supports ARBITRARY
// externally-defined groups -- e.g. protected subpopulations -- not just coordinate blocks / k-means.
// Format (lines starting with '#' or blank are skipped):
//     G
//     dg_0                          # group 0: its feature dimension d_{g0}
//     <p lines, each dg_0 floats>   # feat[0][i] = a_i^(0) for candidate i = 0..p-1
//     dg_1
//     <p lines, each dg_1 floats>
//     ...
inline bool readGroupsFile(const std::string& path, const Instance& in, Groups& gr) {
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
    std::string l;
    if (!next(l)) return false; { std::istringstream is(l); is >> gr.G; }
    if (gr.G < 1) return false;
    gr.dg.assign(gr.G, 0);
    gr.feat.assign(gr.G, std::vector<std::vector<double>>(in.p));
    for (int g = 0; g < gr.G; ++g) {
        if (!next(l)) return false; { std::istringstream is(l); is >> gr.dg[g]; }
        if (gr.dg[g] < 1) return false;
        for (int i = 0; i < in.p; ++i) {
            if (!next(l)) return false;
            std::istringstream is(l);
            std::vector<double> v(gr.dg[g]);
            for (int r = 0; r < gr.dg[g]; ++r) if (!(is >> v[r])) return false;
            gr.feat[g][i] = std::move(v);
        }
    }
    return true;
}

}  // namespace fairgrp
