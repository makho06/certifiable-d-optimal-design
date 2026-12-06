"""Build the Appendix G tables of the extended version (arXiv) from results/ and print them as LaTeX.

  Table G.1  greedy's D-efficiency next to its optimality gap, per synthetic regime (Tables 1-2) and per
             downstream row (Tables 3-4 and the California Gamma table)
  Table G.2  search effort of our B&B per synthetic regime: nodes and solve time, mean +- SD over all runs
             (runs that hit the time limit are counted at the limit)
  Table G.3  absolute test metrics per split for the rows of Tables 3 and 4 (B&B, basic greedy, random)

Row selections follow regenerate_tables.py (synthetic) and regenerate_downstream.py (downstream).

D-efficiency of greedy's design relative to the optimum is (det M(S_greedy) / det M(S*))^(1/d)
= exp(-(f* - f_greedy)/d) for a log-det objective f, and exp(-(F* - F_greedy)) for the per-dimension maximin
objective F (and for the downstream runs, whose objective is per-dimension normalized for every variant).
It is computed from the relative gap: f* - f_greedy = f* * gap / 100.

Usage: python regenerate_appendix_g.py [--results ../results] [--out FILE]   (prints the LaTeX; --out also writes it)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OK = ("Optimal", "True", "1")


def num(x):
    return pd.to_numeric(x, errors="coerce")


def ok_mask(s):
    return s.astype(str).isin(OK)


def dim_of(name):
    m = re.search(r"_d(\d+)_", str(name))
    return float(m.group(1)) if m else np.nan


def big(x):
    """Format a count for the table: 1,234 or 6.4\\times10^{6}."""
    if not np.isfinite(x):
        return "--"
    if x >= 1e5:
        e = int(np.floor(np.log10(x)))
        return f"${x / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"
    return f"${x:,.0f}$".replace(",", "{,}")


def pct(x):
    """Gap in percent: one decimal from 1% up, two decimals below (as in Table 1)."""
    return f"{x:.1f}" if abs(x) >= 1 else f"{x:.2f}"


def tm(x, unit):
    return f"{x * 1e3:.2f}" if unit == "ms" else (f"{x:.1f}" if x < 100 else f"{x:.0f}")


def synthetic_frames(R):
    def load(name):
        return pd.read_csv(os.path.join(R, name), encoding="utf-8-sig")

    def large(df):
        if "p" not in df.columns:
            df["p"] = df["instance"].str.extract(r"_p(\d+)_", expand=False).astype(float)
        if "d" not in df.columns:
            df["d"] = df["instance"].str.extract(r"_d(\d+)_", expand=False).astype(float)
        return df[(df.p < 100) & (df.d < 100)].copy()

    def frame(df, gap, time, status, nodes, obj=None, kind="logdet"):
        out = pd.DataFrame({"gap": num(df[gap]).values, "time": num(df[time]).values,
                            "ok": ok_mask(df[status]).values, "nodes": num(df[nodes]).values})
        out["obj"] = num(df[obj]).values if obj else np.nan
        out["d"] = df["d"].values if "d" in df.columns else df["instance"].map(dim_of).values
        out["kind"] = kind
        return out

    cs, ks, cc = load("card_small.csv"), load("knap_small.csv"), load("cardcost.csv")
    ms_, mf = load("maxmin_synth_modes.csv"), large(load("modfair_modes.csv"))
    lc, lk = large(load("large_synth_card.csv")), large(load("large_synth_knap.csv"))
    gsb = pd.concat([load("grouped_synth_small_balanced.csv"), load("grouped_synth_small_skewed.csv")])
    prp = load("probe_rp.csv")
    ms_["maxmin"] = np.log(num(ms_["eff_dopt"]))   # eff_dopt = exp(normalized maximin objective)

    v2 = gsb[gsb.variant == "V2_plain_matroid"]
    mat_g, mat_x = v2[v2.method == "greedy"], v2[v2.method == "exact"]
    v3 = prp[(prp.variant == "V3") & (prp.p == 60)]
    F = {
        ("small", "(Card)"): frame(cs, "greedy_gap_pct", "eager_time", "eager_status", "eager_nodes", "logdet_opt"),
        ("small", "(Knap)"): frame(ks, "greedy_basic_gap_pct", "dopt_time", "dopt_status", "dopt_nodes", "logdet"),
        ("small", "(Cost)"): frame(cc[cc.group == "small"], "greedy_gap_pct", "dopt_time", "status", "nodes",
                                   kind="cost"),
        ("small", "(Maximin)"): frame(ms_, "greedy_gap_pct", "dopt_time", "dopt_status", "dopt_nodes", "maxmin",
                                      kind="maximin"),
        ("matroid", "(Mat), $p{=}18$--$30$"): pd.DataFrame({
            "gap": num(mat_g.greedy_obj_gap_pct).values, "time": num(mat_x.time).values,
            "ok": ok_mask(mat_x.status).values, "nodes": num(mat_x.nodes).values,
            "obj": num(mat_x.obj_value).values, "d": mat_x.d.values, "kind": "logdet"}),
        ("matroid", "(Mat+Maximin), $p{=}60$"): pd.DataFrame({
            "gap": num(v3.greedy_gap_pct).values, "time": num(v3.time_s).values, "ok": ok_mask(v3.status).values,
            "nodes": num(v3.nodes).values, "obj": num(v3.maxmin).values, "d": v3.d.values, "kind": "maximin"}),
        ("large", "(Card)"): frame(lc, "greedy_gap_pct", "time", "status", "nodes", "logdet"),
        ("large", "(Knap)"): frame(lk, "greedy_basic_gap_pct", "time", "status", "nodes", "logdet"),
        ("large", "(Cost)"): frame(cc[cc.group == "large"], "greedy_gap_pct", "dopt_time", "status", "nodes",
                                   kind="cost"),
        ("large", "(Maximin)"): frame(mf, "greedy_gap_pct", "time", "status", "nodes", "maxmin", kind="maximin"),
    }
    return F


def deff(obj, gap, d, kind):
    loss = obj * gap / 100.0
    return np.exp(-loss / d.astype(float)) if kind == "logdet" else np.exp(-loss)


BLOCKS = [("small", "Synthetic, small ($p{=}18$--$30$, $d{=}8$--$12$)"),
          ("matroid", "Synthetic, matroid-constrained"),
          ("large", "Synthetic, large ($p,d{=}60$--$80$)")]


def table_g1_synthetic(F):
    lines = []
    for block, title in BLOCKS:
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for (b, lab), f in F.items():
            if b != block or f.kind.iloc[0] == "cost":
                continue
            c = f[f.ok]
            e = deff(c.obj, c.gap, c.d, c.kind.iloc[0])
            lines.append(f"{lab} & ${int(f.ok.sum())}/{len(f)}$ & ${pct(c.gap.max())}$ / ${pct(c.gap.mean())}$ "
                         f"& ${e.min():.3f}$ / ${e.mean():.3f}$ \\\\")
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def table_g2(F):
    lines = []
    for block, title in BLOCKS:
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for (b, lab), f in F.items():
            if b != block:
                continue
            unit = "ms" if f.time.max() < 1 else "s"
            lines.append(f"{lab} & ${len(f)}$ & {big(f.nodes.mean())} $\\pm$ {big(f.nodes.std())} "
                         f"& ${tm(f.time.mean(), unit)}$ $\\pm$ ${tm(f.time.std(), unit)}$\\,{unit} \\\\")
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


DOWN = [  # (results file, kind, dataset label, filter variable or None)
    ("intel_ridge.csv", "ridge", "temperature", "temperature"),
    ("intel_ridge.csv", "ridge", "humidity", "humidity"),
    ("california_ridge.csv", "ridge", "CA house value", None),
    ("intel_logistic.csv", "logistic", "temperature", "temperature"),
    ("intel_logistic.csv", "logistic", "humidity", "humidity"),
    ("california_gamma.csv", "ridge", "CA house value", None),   # block heading says Gamma
]
ROWS = [("plain", "knapsack"), ("plain", "matroid"), ("maximin", "knapsack"), ("maximin", "matroid")]


def load_down(R, name):
    return pd.read_csv(os.path.join(R, name))


def table_g1_downstream(R):
    lines, current = [], None
    for name, kind, label, var in DOWN:
        tab = {"intel_ridge.csv": "Table~\\ref{tab:table4a}, ridge", "california_ridge.csv":
               "Table~\\ref{tab:table4a}, ridge", "intel_logistic.csv": "Table~\\ref{tab:table5a}, logistic",
               "california_gamma.csv": "Table~\\ref{tab:californiagamma}, Gamma"}[name]
        if tab != current:
            if current is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{tab}}}}}\\\\")
            current = tab
        d = load_down(R, name)
        if var:
            d = d[d.variable == var]
        for obj, cons in ROWS:
            x = d[(d.objective == obj) & (d.constraint == cons)]
            e = np.exp(-num(x.exact_objective) * num(x.greedy_gap_pct) / 100.0)
            dag = "" if ok_mask(x.exact_status).all() else "^{\\dagger}"
            lines.append(f"{label} & {obj}, {cons} & ${pct(num(x.greedy_gap_pct).mean())}{dag}$ "
                         f"& ${e.mean():.4f}$ & ${e.min():.4f}$ \\\\")
    return "\n".join(lines)


def table_g3(R, which):
    """Per-split absolute metrics: B&B / greedy / random, averaged over budgets and regimes within a split."""
    lines = []
    srcs = [s for s in DOWN if (s[1] == "logistic") == (which == "logistic") and "gamma" not in s[0]]
    for name, kind, label, var in srcs:
        d = load_down(R, name)
        if var:
            d = d[d.variable == var]
        short = {"temperature": "Temp.", "humidity": "Humid.", "CA house value": "CA"}[label]
        for obj, cons in ROWS:
            x = d[(d.objective == obj) & (d.constraint == cons)]
            if kind == "logistic":
                vals = {k: (1 - num(x[f"{k}_accuracy"])) * 100 for k in ("exact", "greedy", "random")}
                fmt = "{:.1f}"
            else:
                vals = {k: num(x[f"{k}_metric"]) for k in ("exact", "greedy", "random")}
                fmt = "{:.3f}" if label == "CA house value" else "{:.2f}"
            tag = f"{short} {'plain' if obj == 'plain' else 'maximin'} {'knap' if cons == 'knapsack' else 'mat'}"
            for k, name_k in (("exact", "B\\&B"), ("greedy", "greedy"), ("random", "random")):
                per = [vals[k][x.split == s].mean() for s in sorted(x.split.unique())]
                first = tag if k == "exact" else ""
                lines.append(f"{first} & {name_k} & " + " & ".join(f"${fmt.format(v)}$" for v in per) + " \\\\")
            lines.append("\\addlinespace[2pt]")
    return "\n".join(lines[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--out", default=None, help="also write the LaTeX to this file")
    a = ap.parse_args()
    F = synthetic_frames(a.results)
    parts = {
        "G1_synthetic": table_g1_synthetic(F),
        "G1_downstream": table_g1_downstream(a.results),
        "G2_effort": table_g2(F),
        "G3_ridge": table_g3(a.results, "ridge"),
        "G3_logistic": table_g3(a.results, "logistic"),
    }
    text = "\n\n".join(f"% ---- {k} ----\n{v}" for k, v in parts.items()) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
