// Standardized-maximin (fair / robust) D-optimal design as a mixed-integer SDP in CBF format,
// for SCIP-SDP -- the external MISDP baseline for the max-min B&B (fair_dopt --normalized).
//
//   maximize tau   s.t.  det(M_g(z))^{1/d_g} >= tau  for each group g,  sum z = k,  z in {0,1},
//   M_g(z) = eps*I + sum_i z_i a_i^(g) a_i^(g)^T / sigma_i^2,   a_i^(g) = W_g a_i.
//
// Groups are built by the SHARED groups.hpp (identical to fair_dopt): "modes" (coordinate blocks)
// or "regions" (k-means spatial regions, field-reconstruction features). Each group reuses the
// det-root reformulation (PSD block + geometric-mean tree of 2x2 PSD blocks); all groups share z;
// s_g >= tau ties them. Linear + PSD + integer -> a MISDP SCIP-SDP can branch-and-bound.
//
//   fair2cbf INSTANCE k G [grouping] [out.cbf]      (grouping in {modes,regions}; default modes)

#include "src/groups.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: fair2cbf INSTANCE k G [grouping] [out.cbf]\n"; return 1; }
    fairgrp::Instance in;
    if (!fairgrp::readInstance(argv[1], in)) { std::cerr << "cannot read " << argv[1] << "\n"; return 1; }
    const int p = in.p, k = std::atoi(argv[2]), G = std::atoi(argv[3]);
    std::string grouping = "modes", outPath;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "modes" || a == "regions") grouping = a; else outPath = a;
    }
    if (k < 1 || k > p) { std::cerr << "need 1<=k<=p\n"; return 1; }
    fairgrp::Groups gr = fairgrp::buildGroups(in, G, grouping);

    // ---- variable layout: z_0..z_{p-1} | tau | per group g: s_g, L_g (dg(dg+1)/2), tree (m_g-1) ---
    const int vTau = p;
    int cursor = p + 1;
    std::vector<int> sVar(G), baseL(G), baseG(G), dg(G), mG(G);
    for (int g = 0; g < G; ++g) {
        dg[g] = gr.dg[g];
        int m = 1; while (m < dg[g]) m <<= 1; mG[g] = m;
        sVar[g] = cursor++;
        baseL[g] = cursor; cursor += dg[g] * (dg[g] + 1) / 2;
        baseG[g] = cursor; cursor += (m - 1);
    }
    const int nvars = cursor;
    auto Lidx = [&](int g, int r, int s) { return baseL[g] + r * (r + 1) / 2 + s; };

    std::ostringstream objA, A, B, H, D;
    int nObjA = 0, nA = 0, nB = 0, nH = 0, nD = 0;
    auto addA = [&](int con, int var, double v) { A << con << " " << var << " " << v << "\n"; ++nA; };
    auto addB = [&](int con, double v) { B << con << " " << v << "\n"; ++nB; };
    auto addH = [&](int pc, int var, int r, int c, double v) { H << pc << " " << var << " " << r << " " << c << " " << v << "\n"; ++nH; };
    auto addD = [&](int pc, int r, int c, double v) { D << pc << " " << r << " " << c << " " << v << "\n"; ++nD; };

    objA << vTau << " -1.0\n"; ++nObjA;

    int con = 0;
    const int c_card = con++;
    for (int i = 0; i < p; ++i) addA(c_card, i, 1.0);
    addB(c_card, -(double)k);
    for (int i = 0; i < p; ++i) { addA(con, i, -1.0); addB(con, 1.0); ++con; }   // 1 - z_i >= 0
    for (int i = 0; i < p; ++i) { addA(con, i, 1.0); ++con; }                    // z_i >= 0
    std::vector<int> rootVar(G);

    int pc = 0;
    for (int g = 0; g < G; ++g) {
        const int n = dg[g];
        const int detPc = pc++;
        for (int r = 0; r < n; ++r) addD(detPc, r, r, in.eps);
        for (int i = 0; i < p; ++i) {                       // H_{z_i} = a_i^(g) a_i^(g)^T (lower tri)
            const auto& f = gr.feat[g][i];
            const double inv = 1.0 / in.sigma2[i];
            for (int r = 0; r < n; ++r)
                for (int s = 0; s <= r; ++s) {
                    double v = f[r] * f[s] * inv;
                    if (v != 0.0) addH(detPc, i, r, s, v);
                }
        }
        for (int r = 0; r < n; ++r)                          // H_{L_g(r,s)}: Z block + Diag(Z)
            for (int s = 0; s <= r; ++s) {
                int var = Lidx(g, r, s);
                if (r > s) addH(detPc, var, n + s, r, 1.0);
                else { addH(detPc, var, n + r, r, 1.0); addH(detPc, var, n + r, n + r, 1.0); }
            }
        std::vector<int> level;                              // geo-mean tree, leaves padded with s_g
        for (int r = 0; r < n; ++r) level.push_back(Lidx(g, r, r));
        for (int r = n; r < mG[g]; ++r) level.push_back(sVar[g]);
        int gnext = baseG[g];
        while (level.size() > 1) {
            std::vector<int> nxt;
            for (size_t i = 0; i < level.size(); i += 2) {
                int node = gnext++; int rc = pc++;
                addH(rc, level[i], 0, 0, 1.0); addH(rc, level[i + 1], 1, 1, 1.0); addH(rc, node, 1, 0, 1.0);
                nxt.push_back(node);
            }
            level = nxt;
        }
        rootVar[g] = level.empty() ? Lidx(g, 0, 0) : level[0];
    }
    const int npsd = pc;

    for (int g = 0; g < G; ++g) {                            // s_g >= 0; root_g - s_g >= 0; s_g - tau >= 0
        addA(con, sVar[g], 1.0); ++con;
        addA(con, rootVar[g], 1.0); addA(con, sVar[g], -1.0); ++con;
        addA(con, sVar[g], 1.0); addA(con, vTau, -1.0); ++con;
    }
    const int ncon = con;
    const int nLplus = ncon - 1;

    std::ostream* os = &std::cout;
    std::ofstream fout;
    if (!outPath.empty()) { fout.open(outPath); os = &fout; }
    std::ostream& o = *os;
    o << "VER\n1\n\n" << "OBJSENSE\nMIN\n\n";
    o << "VAR\n" << nvars << " 1\nF " << nvars << "\n\n";
    o << "INT\n" << p << "\n"; for (int i = 0; i < p; ++i) o << i << "\n"; o << "\n";
    o << "CON\n" << ncon << " 2\nL= 1\nL+ " << nLplus << "\n\n";
    o << "PSDCON\n" << npsd << "\n";
    for (int g = 0; g < G; ++g) { o << (2 * dg[g]) << "\n"; for (int t = 0; t < mG[g] - 1; ++t) o << "2\n"; }
    o << "\n";
    o << "OBJACOORD\n" << nObjA << "\n" << objA.str() << "\n";
    o << "ACOORD\n" << nA << "\n" << A.str() << "\n";
    o << "BCOORD\n" << nB << "\n" << B.str() << "\n";
    o << "HCOORD\n" << nH << "\n" << H.str() << "\n";
    o << "DCOORD\n" << nD << "\n" << D.str() << "\n";

    std::cerr << "wrote fair CBF: p=" << p << " k=" << k << " G=" << G << " grouping=" << grouping
              << " vars=" << nvars << " lin_con=" << ncon << " psdcon=" << npsd << "\n";
    return 0;
}
