// Knapsack-budget D-optimal design as a mixed-integer SDP in CBF format, for SCIP-SDP.
// Identical det-root reformulation as dopt2cbf (max det(M(z))^{1/d} = max logdet), but the
// cardinality constraint is replaced by a single knapsack row  sum_i w_i z_i <= B  (w_i = the
// instance cost column). So the only change vs the cardinality MISDP is one linear L+ constraint.
//
//   knap2cbf INSTANCE B [out.cbf]      (B = budget; weights w_i from the cost column)
// SCIP-SDP objective = -det(M(z*))^{1/d}; logdet = d * ln(-objective).

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
struct Inst { int p = 0, d = 0; double eps = 1.0; std::vector<double> w, sig2; std::vector<std::vector<double>> a; };

bool readInst(const std::string& path, Inst& in) {
    std::ifstream f(path); if (!f) { std::cerr << "cannot open " << path << "\n"; return false; }
    std::string line;
    auto next = [&](std::string& out) -> bool {
        while (std::getline(f, line)) {
            size_t s = line.find_first_not_of(" \t\r\n");
            if (s == std::string::npos || line[s] == '#') continue;
            out = line; return true;
        } return false; };
    std::string l;
    if (!next(l)) return false; { std::istringstream is(l); is >> in.p >> in.d; }
    if (!next(l)) return false; { std::istringstream is(l); is >> in.eps; }
    in.w.assign(in.p, 1.0); in.sig2.assign(in.p, 1.0); in.a.assign(in.p, std::vector<double>(in.d, 0.0));
    for (int i = 0; i < in.p; ++i) {
        if (!next(l)) return false;
        std::istringstream is(l); is >> in.w[i] >> in.sig2[i];          // cost column = knapsack weight
        for (int r = 0; r < in.d; ++r) is >> in.a[i][r];
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: knap2cbf INSTANCE B [out.cbf]\n"; return 1; }
    Inst in;
    if (!readInst(argv[1], in)) return 1;
    const int p = in.p, d = in.d;
    const double B = std::atof(argv[2]);

    const int t_var = p, base_L = p + 1;
    auto Lidx = [&](int r, int s) { return base_L + r * (r + 1) / 2 + s; };
    const int nL = d * (d + 1) / 2;
    int m = 1; while (m < d) m <<= 1;
    const int nG = m - 1, base_g = base_L + nL, nvars = base_g + nG;

    struct Rot { int a, b, g; };
    std::vector<Rot> rots; std::vector<int> level;
    for (int r = 0; r < d; ++r) level.push_back(Lidx(r, r));
    for (int r = d; r < m; ++r) level.push_back(t_var);
    int gnext = base_g;
    while (level.size() > 1) {
        std::vector<int> nxt;
        for (size_t i = 0; i < level.size(); i += 2) { int g = gnext++; rots.push_back({level[i], level[i + 1], g}); nxt.push_back(g); }
        level = nxt;
    }
    const int root_var = level.empty() ? Lidx(0, 0) : level[0];

    std::ostringstream objA, A, Bs, H, D;
    int nObjA = 0, nA = 0, nB = 0, nH = 0, nD = 0;
    auto addA = [&](int con, int var, double v) { A << con << " " << var << " " << v << "\n"; ++nA; };
    auto addB = [&](int con, double v) { Bs << con << " " << v << "\n"; ++nB; };
    auto addH = [&](int pc, int var, int r, int c, double v) { H << pc << " " << var << " " << r << " " << c << " " << v << "\n"; ++nH; };
    auto addD = [&](int pc, int r, int c, double v) { D << pc << " " << r << " " << c << " " << v << "\n"; ++nD; };

    objA << t_var << " -1.0\n"; ++nObjA;                    // minimize -t (= -det^{1/d})

    int con = 0;
    const int c_bud = con++;                                // knapsack: B - sum w_i z_i >= 0  (L+)
    for (int i = 0; i < p; ++i) addA(c_bud, i, -in.w[i]);
    addB(c_bud, B);
    for (int i = 0; i < p; ++i) { addA(con, i, -1.0); addB(con, 1.0); ++con; }   // 1 - z_i >= 0
    for (int i = 0; i < p; ++i) { addA(con, i, 1.0); ++con; }                    // z_i >= 0
    addA(con, t_var, 1.0); ++con;                           // t >= 0
    addA(con, root_var, 1.0); addA(con, t_var, -1.0); ++con;// root - t >= 0
    const int ncon = con;                                   // = 2p + 3, all L+

    for (int r = 0; r < d; ++r) addD(0, r, r, in.eps);
    for (int i = 0; i < p; ++i)
        for (int r = 0; r < d; ++r)
            for (int s = 0; s <= r; ++s) { double v = in.a[i][r] * in.a[i][s] / in.sig2[i]; if (v != 0.0) addH(0, i, r, s, v); }
    for (int r = 0; r < d; ++r)
        for (int s = 0; s <= r; ++s) {
            int var = Lidx(r, s);
            if (r > s) addH(0, var, d + s, r, 1.0);
            else { addH(0, var, d + r, r, 1.0); addH(0, var, d + r, d + r, 1.0); }
        }
    for (size_t j = 0; j < rots.size(); ++j) { int pc = 1 + (int)j; addH(pc, rots[j].a, 0, 0, 1.0); addH(pc, rots[j].b, 1, 1, 1.0); addH(pc, rots[j].g, 1, 0, 1.0); }

    std::ostream* os = &std::cout; std::ofstream fout;
    if (argc >= 4) { fout.open(argv[3]); os = &fout; }
    std::ostream& o = *os;
    o << "VER\n1\n\n" << "OBJSENSE\nMIN\n\n";
    o << "VAR\n" << nvars << " 1\nF " << nvars << "\n\n";
    o << "INT\n" << p << "\n"; for (int i = 0; i < p; ++i) o << i << "\n"; o << "\n";
    o << "CON\n" << ncon << " 1\nL+ " << ncon << "\n\n";    // all linear constraints are L+
    o << "PSDCON\n" << (1 + nG) << "\n" << (2 * d) << "\n";
    for (int j = 0; j < nG; ++j) o << "2\n"; o << "\n";
    o << "OBJACOORD\n" << nObjA << "\n" << objA.str() << "\n";
    o << "ACOORD\n" << nA << "\n" << A.str() << "\n";
    o << "BCOORD\n" << nB << "\n" << Bs.str() << "\n";
    o << "HCOORD\n" << nH << "\n" << H.str() << "\n";
    o << "DCOORD\n" << nD << "\n" << D.str() << "\n";

    std::cerr << "wrote knapsack CBF: p=" << p << " d=" << d << " B=" << B
              << " vars=" << nvars << " lin_con=" << ncon << " psdcon=" << (1 + nG) << "\n";
    return 0;
}
