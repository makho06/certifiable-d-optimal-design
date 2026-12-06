// Encode cardinality-constrained D-optimal design as a mixed-integer SDP in CBF format,
// for SCIP-SDP (the external MISDP branch-and-bound baseline).
//
//   max  logdet M(z)   s.t.  sum_i z_i = k,  z in {0,1}^p,
//   M(z) = eps*I_d + sum_i z_i a_i a_i^T / sigma_i^2.
//
// SCIP-SDP optimizes a LINEAR objective over linear + PSD cones (no exp/SOC), so we maximize
// t = det(M(z))^{1/d} (same argmax as logdet over the same feasible set) using the standard
// det-root reformulation (MOSEK cookbook):
//
//   t <= det(X)^{1/d}   <=>   [[X, L],[L^T, Diag(L)]] >= 0  with L lower-triangular,
//                             and  t <= (L_00 L_11 ... L_{d-1,d-1})^{1/d}.
//
// The geometric mean is built from a balanced binary tree of rotated cones u^2 <= a*b, each of
// which is the 2x2 PSD block [[a,u],[u,b]] >= 0 -- so the whole model is linear + PSD only.
// Leaves are padded up to the next power of two with t (textbook trick: t <= (prod_{r<d} L_rr *
// t^{m-d})^{1/m}  <=>  t <= (prod L_rr)^{1/d}).
//
// Reads the same instance files as doptimal_bnb (costs are ignored: pure D-optimal). The CBF
// scalar variables x_0..x_{p-1} are exactly z_0..z_{p-1}, so SCIP-SDP's x_i give the design.
//
//   dopt2cbf INSTANCE k [out.cbf]      (writes to stdout if out.cbf omitted)
//
// Convert the SCIP-SDP objective back:  logdet = d * ln(-objective).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Inst {
    int p = 0, d = 0;
    double eps = 1.0;
    std::vector<double> sig2;
    std::vector<std::vector<double>> a;
};

bool readInst(const std::string& path, Inst& in) {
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
    in.sig2.assign(in.p, 1.0);
    in.a.assign(in.p, std::vector<double>(in.d, 0.0));
    for (int i = 0; i < in.p; ++i) {
        if (!next(l)) return false;
        std::istringstream is(l);
        double cost; is >> cost >> in.sig2[i];          // cost read and discarded
        for (int r = 0; r < in.d; ++r) is >> in.a[i][r];
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: dopt2cbf INSTANCE k [out.cbf]\n"; return 1; }
    Inst in;
    if (!readInst(argv[1], in)) return 1;
    const int p = in.p, d = in.d, k = std::atoi(argv[2]);
    if (k < 1 || k > p) { std::cerr << "k out of range\n"; return 1; }

    // ---- variable layout (all scalar; z are integer) -------------------------------------
    // 0..p-1            : z_i
    // p                 : t  (objective)
    // base_L + idx(r,s) : L_{rs}, lower-triangular incl. diagonal, r>=s   (d(d+1)/2 vars)
    // base_g + j        : g_j  internal geometric-mean tree nodes         (m-1 vars)
    const int t_var = p;
    const int base_L = p + 1;
    auto Lidx = [&](int r, int s) { return base_L + r * (r + 1) / 2 + s; };  // r>=s
    const int nL = d * (d + 1) / 2;
    int m = 1; while (m < d) m <<= 1;                  // next power of two >= d
    const int nG = m - 1;
    const int base_g = base_L + nL;
    const int nvars = base_g + nG;

    // ---- build the geometric-mean tree of rotated cones (each a 2x2 PSD constraint) --------
    // psdcon 0 is the big det-root block (size 2d); rotated cones are psdcon 1..nG.
    struct Rot { int a, b, g; };                       // [[a,g],[g,b]] >= 0  (a,b,g are var ids)
    std::vector<Rot> rots;
    std::vector<int> level;
    for (int r = 0; r < d; ++r) level.push_back(Lidx(r, r));   // leaves = L_rr
    for (int r = d; r < m; ++r) level.push_back(t_var);        // pad with t
    int gnext = base_g;
    while (level.size() > 1) {
        std::vector<int> nxt;
        for (size_t i = 0; i < level.size(); i += 2) {
            int g = gnext++;
            rots.push_back({level[i], level[i + 1], g});
            nxt.push_back(g);
        }
        level = nxt;
    }
    const int root_var = level.empty() ? Lidx(0, 0) : level[0];   // d==1 -> root is L_00

    // ---- assemble coordinate lists ---------------------------------------------------------
    std::ostringstream objA, A, B, H, D;
    int nObjA = 0, nA = 0, nB = 0, nH = 0, nD = 0;
    auto addA = [&](int con, int var, double v) { A << con << " " << var << " " << v << "\n"; ++nA; };
    auto addB = [&](int con, double v) { B << con << " " << v << "\n"; ++nB; };
    auto addH = [&](int pc, int var, int r, int c, double v) { H << pc << " " << var << " " << r << " " << c << " " << v << "\n"; ++nH; };
    auto addD = [&](int pc, int r, int c, double v) { D << pc << " " << r << " " << c << " " << v << "\n"; ++nD; };

    // objective: minimize -t
    objA << t_var << " -1.0\n"; ++nObjA;

    // linear constraints: con 0 = cardinality (L=), then a block of L+ constraints.
    int con = 0;
    const int c_card = con++;
    for (int i = 0; i < p; ++i) addA(c_card, i, 1.0);
    addB(c_card, -(double)k);                           // sum z_i - k = 0
    for (int i = 0; i < p; ++i) { addA(con, i, -1.0); addB(con, 1.0); ++con; }   // 1 - z_i >= 0
    for (int i = 0; i < p; ++i) { addA(con, i, 1.0); ++con; }                    // z_i >= 0
    addA(con, t_var, 1.0); ++con;                       // t >= 0
    addA(con, root_var, 1.0); addA(con, t_var, -1.0); ++con;   // root - t >= 0
    const int ncon = con;                               // = 2p + 3
    const int nLplus = ncon - 1;

    // psdcon 0: det-root block Y (size 2d):  sum H x + D >= 0
    for (int r = 0; r < d; ++r) addD(0, r, r, in.eps);  // D = eps*I in top-left
    for (int i = 0; i < p; ++i)                          // H_{z_i}: Outer_i in lower-tri of top-left
        for (int r = 0; r < d; ++r)
            for (int s = 0; s <= r; ++s) {
                double v = in.a[i][r] * in.a[i][s] / in.sig2[i];
                if (v != 0.0) addH(0, i, r, s, v);
            }
    for (int r = 0; r < d; ++r)
        for (int s = 0; s <= r; ++s) {
            int var = Lidx(r, s);
            if (r > s) addH(0, var, d + s, r, 1.0);      // Z[r][s] = Y(r,d+s) -> lower (d+s,r)
            else { addH(0, var, d + r, r, 1.0);          // Z diagonal Y(r,d+r) -> (d+r,r)
                   addH(0, var, d + r, d + r, 1.0); }     // DZ diagonal Y(d+r,d+r)
        }
    // psdcon 1..nG: rotated cones [[a,g],[g,b]] >= 0
    for (size_t j = 0; j < rots.size(); ++j) {
        int pc = 1 + (int)j;
        addH(pc, rots[j].a, 0, 0, 1.0);
        addH(pc, rots[j].b, 1, 1, 1.0);
        addH(pc, rots[j].g, 1, 0, 1.0);
    }

    // ---- emit CBF --------------------------------------------------------------------------
    std::ostream* os = &std::cout;
    std::ofstream fout;
    if (argc >= 4) { fout.open(argv[3]); os = &fout; }
    std::ostream& o = *os;
    o << "VER\n1\n\n";
    o << "OBJSENSE\nMIN\n\n";
    o << "VAR\n" << nvars << " 1\nF " << nvars << "\n\n";
    o << "INT\n" << p << "\n";
    for (int i = 0; i < p; ++i) o << i << "\n";
    o << "\n";
    o << "CON\n" << ncon << " 2\nL= 1\nL+ " << nLplus << "\n\n";
    o << "PSDCON\n" << (1 + nG) << "\n" << (2 * d) << "\n";
    for (int j = 0; j < nG; ++j) o << "2\n";
    o << "\n";
    o << "OBJACOORD\n" << nObjA << "\n" << objA.str() << "\n";
    o << "ACOORD\n" << nA << "\n" << A.str() << "\n";
    o << "BCOORD\n" << nB << "\n" << B.str() << "\n";
    o << "HCOORD\n" << nH << "\n" << H.str() << "\n";
    o << "DCOORD\n" << nD << "\n" << D.str() << "\n";

    std::cerr << "wrote CBF: p=" << p << " d=" << d << " k=" << k
              << " vars=" << nvars << " lin_con=" << ncon
              << " psdcon=" << (1 + nG) << " (1 of size " << 2 * d << ", " << nG << " of size 2)\n";
    return 0;
}
