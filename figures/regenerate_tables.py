"""Recompute Table 1 (greedy gaps), Table 2 (solver comparison) and the numbers quoted in the text of the synthetic
experiments from results/, and print them next to the values printed in the paper.

  Table 1/2 small (Card)      card_small.csv                     greedy_gap_pct, eager_* columns
  Table 1/2 small (Knap)      knap_small.csv                     greedy_basic_gap_pct, dopt_* columns
  Table 1/2 (Cost)            cardcost.csv, group small / large  (Cost) also caps the design size, |S| <= k
  Table 1/2 small (Maximin)   maxmin_synth_modes.csv             greedy_gap_pct, dopt_* columns
  Table 1 (Mat), p=18-30      grouped_synth_small_{balanced,skewed}.csv, variant V2_plain_matroid
                              (greedy rows: greedy_obj_gap_pct; exact rows: time, status)
  Table 1 (Mat+Maximin), p=60 probe_rp.csv, variant V3, p == 60; gap and time over certified runs
  Table 2 large (Card/Knap)   large_synth_card.csv, large_synth_knap.csv
  Table 2 large (Maximin)     modfair_modes.csv
  Table 2 large, SCIP-SDP     card_scip.csv, knap_scip.csv, maxmin_scip.csv
  Text                        knap_small.csv, knap_enum3.csv, cardcost.csv, probe_rp.csv, ablation_threading.csv,
                              hao_race.csv, mr_race.csv, matroid_bound_ablation.csv

Greedy gaps are relative log-det gaps (%). Times: "avg/worst" over certified runs, as in the captions. The script
also prints node counts and solve times (mean +- SD over all runs, timeouts counted at the limit) and greedy's
D-efficiency, exp(-(f* - f_greedy)/d) for log-det objectives and exp(-(f* - f_greedy)) for the normalized maximin
objective (already per dimension).

Usage: python regenerate_tables.py [--results ../results]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

OK = ("Optimal", "True", "1")

# values printed in the paper, for side-by-side comparison
PAPER_T1 = {
    "Card (small)": "0.4 / 0.05 / 0.5 ms", "Knap (small)": "15.3 / 8.3 / 2.8 ms", "Cost (small)": "13.6 / 4.0 / 0.1 ms",
    "Maximin (small)": "15.7 / 7.1 / 20 ms", "(Mat) p=18-30": "2.3 / 0.24 / 3.3 ms",
    "(Mat+Maximin) p=60": "51.3 / 5.8 / 22 s (38/40)",
}
PAPER_T2 = {
    "Card (small)": "12/12 0.5/1.3 ms | 10/12 29/221 s", "Knap (small)": "8/8 2.8/14 ms | 6/8 25/113 s",
    "Cost (small)": "21/21 0.1/0.4 ms", "Maximin (small)": "8/8 20/102 ms | 8/8 1.5/6.0 s",
    "Card (large)": "18/18 0.4/1.7 s | 0/18", "Knap (large)": "33/36 40/492 s | 0/36",
    "Cost (large)": "18/18 7/25 ms", "Maximin (large)": "15/18 153/468 s | 7/18 88/275 s",
}


def num(x):
    return pd.to_numeric(x, errors="coerce")


def ok_mask(s):
    return s.astype(str).isin(OK)


def dim_of(name):
    m = re.search(r"_d(\d+)_", str(name))
    return float(m.group(1)) if m else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    R = ap.parse_args().results

    def load(name):
        return pd.read_csv(os.path.join(R, name), encoding="utf-8-sig")

    def large(df):
        if "p" not in df.columns:
            df["p"] = df["instance"].str.extract(r"_p(\d+)_", expand=False).astype(float)
        if "d" not in df.columns:
            df["d"] = df["instance"].str.extract(r"_d(\d+)_", expand=False).astype(float)
        return df[(df.p < 100) & (df.d < 100)].copy()

    # ---- standardized frames: gap, time, status, nodes, objective, dimension, SCIP columns ----------------
    def frame(df, gap, time, status, nodes, obj=None, kind="logdet", scip_solved=None, scip_time=None):
        out = pd.DataFrame({"gap": num(df[gap]), "time": num(df[time]), "ok": ok_mask(df[status]),
                            "nodes": num(df[nodes]) if nodes else np.nan})
        out["obj"] = num(df[obj]) if obj else np.nan
        out["d"] = df["d"].values if "d" in df.columns else df["instance"].map(dim_of).values
        out["kind"] = kind
        if scip_solved is not None:
            out["scip_ok"] = ok_mask(scip_solved).values
            out["scip_time"] = num(scip_time).values
        return out

    cs, ks, cc = load("card_small.csv"), load("knap_small.csv"), load("cardcost.csv")
    ms_, mf = load("maxmin_synth_modes.csv"), large(load("modfair_modes.csv"))
    lc, lk = large(load("large_synth_card.csv")), large(load("large_synth_knap.csv"))
    msc = large(load("maxmin_scip.csv"))
    gsb = pd.concat([load("grouped_synth_small_balanced.csv"), load("grouped_synth_small_skewed.csv")])
    prp = load("probe_rp.csv")
    mf["greedy_gap_pct"] = num(mf["greedy_gap_pct"])
    ms_["maxmin"] = np.log(num(ms_["eff_dopt"]))   # eff_dopt = exp(normalized maximin objective)

    F = {
        "Card (small)": frame(cs, "greedy_gap_pct", "eager_time", "eager_status", "eager_nodes", "logdet_opt",
                              scip_solved=cs.get("scipsdp_solved"), scip_time=cs.get("scipsdp_time")),
        "Knap (small)": frame(ks, "greedy_basic_gap_pct", "dopt_time", "dopt_status", "dopt_nodes", "logdet",
                              scip_solved=ks.get("scipsdp_solved"), scip_time=ks.get("scipsdp_time")),
        "Cost (small)": frame(cc[cc.group == "small"], "greedy_gap_pct", "dopt_time", "status", "nodes", kind="cost"),
        "Maximin (small)": frame(ms_, "greedy_gap_pct", "dopt_time", "dopt_status", "dopt_nodes", "maxmin",
                                 kind="maximin", scip_solved=ms_["scipsdp_solved"], scip_time=ms_["scipsdp_time"]),
        "Card (large)": frame(lc, "greedy_gap_pct", "time", "status", "nodes", "logdet"),
        "Knap (large)": frame(lk, "greedy_basic_gap_pct", "time", "status", "nodes", "logdet"),
        "Cost (large)": frame(cc[cc.group == "large"], "greedy_gap_pct", "dopt_time", "status", "nodes", kind="cost"),
        "Maximin (large)": frame(mf, "greedy_gap_pct", "time", "status", "nodes", "maxmin", kind="maximin"),
    }
    # SCIP-SDP side of the large block: separate files, matched on instance (+ k or budget fraction)
    for lab, ours, scip, keys in (("Maximin (large)", mf, msc, ["instance"]),
                                  ("Card (large)", lc, large(load("card_scip.csv")), ["instance", "k"]),
                                  ("Knap (large)", lk, large(load("knap_scip.csv")), ["instance", "budget_frac"])):
        m = ours[keys].merge(scip[keys + ["scipsdp_solved", "scipsdp_time"]], on=keys, how="left")
        assert len(m) == len(ours) and m.scipsdp_solved.notna().all(), lab
        F[lab]["scip_ok"] = ok_mask(m.scipsdp_solved).values
        F[lab]["scip_time"] = num(m.scipsdp_time).values

    # (Mat) small: greedy gaps from the greedy rows, times from the exact rows
    v2 = gsb[gsb.variant == "V2_plain_matroid"]
    mat_g, mat_x = v2[v2.method == "greedy"], v2[v2.method == "exact"]
    F["(Mat) p=18-30"] = pd.DataFrame({"gap": num(mat_g.greedy_obj_gap_pct).values, "time": num(mat_x.time).values,
                                       "ok": ok_mask(mat_x.status).values, "nodes": num(mat_x.nodes).values,
                                       "obj": num(mat_x.obj_value).values, "d": mat_x.d.values, "kind": "logdet"})
    v3 = prp[(prp.variant == "V3") & (prp.p == 60)]
    F["(Mat+Maximin) p=60"] = pd.DataFrame({"gap": num(v3.greedy_gap_pct).values, "time": num(v3.time_s).values,
                                            "ok": ok_mask(v3.status).values, "nodes": num(v3.nodes).values,
                                            "obj": num(v3.maxmin).values, "d": v3.d.values, "kind": "maximin"})

    # ---- Table 1 -----------------------------------------------------------------------------------------------
    print("=" * 100)
    print("TABLE 1: greedy gap worst / average (%), our B&B certified count and average time")
    print("=" * 100)
    print(f"{'row':22s} {'n':>3s} {'certified':>9s} {'worst':>7s} {'avg':>7s} {'avg time':>10s}   paper (worst/avg/time)")
    for lab in ["Card (small)", "Knap (small)", "Cost (small)", "Maximin (small)", "(Mat) p=18-30", "(Mat+Maximin) p=60"]:
        f = F[lab]
        g = f[f.ok] if lab == "(Mat+Maximin) p=60" else f          # caption: certified instances only for this row
        t = f.loc[f.ok, "time"].mean()
        tt = f"{t * 1e3:.2f} ms" if t < 1 else f"{t:.1f} s"
        print(f"{lab:22s} {len(f):3d} {int(f.ok.sum()):5d}/{len(f):<3d} {g.gap.max():7.2f} {g.gap.mean():7.2f} "
              f"{tt:>10s}   {PAPER_T1[lab]}")

    # ---- Table 2 -----------------------------------------------------------------------------------------------
    print()
    print("=" * 100)
    print("TABLE 2: certified counts and avg/worst time over certified runs; SCIP-SDP side; per-instance speedup range")
    print("=" * 100)
    for lab in ["Card (small)", "Knap (small)", "Cost (small)", "Maximin (small)",
                "Card (large)", "Knap (large)", "Cost (large)", "Maximin (large)"]:
        f = F[lab]
        c = f.loc[f.ok, "time"]
        unit, sc = ("ms", 1e3) if c.max() < 1 else ("s", 1.0)
        line = f"{lab:16s} ours {int(f.ok.sum()):2d}/{len(f):<2d} {c.mean() * sc:7.2f}/{c.max() * sc:<8.2f}{unit:2s}"
        if "scip_ok" in f.columns:
            s = f.loc[f.scip_ok, "scip_time"]
            line += f" | SCIP {int(f.scip_ok.sum()):2d}/{len(f):<2d}"
            if len(s):
                line += f" {s.mean():6.1f}/{s.max():<6.1f}s"
                both = f[f.ok & f.scip_ok & (f.time > 0)]
                if len(both):
                    r = both.scip_time / both.time
                    line += f"  speedup {r.min():.2g}x-{r.max():.3g}x"
        else:
            line += " | no MISDP comparator"
        print(f"{line:92s} paper: {PAPER_T2[lab]}")

    # ---- node counts, times, D-efficiency ------------------------------------------------------------------------
    print()
    print("=" * 100)
    print("Nodes and solve time, mean +- SD over all runs (timeouts counted at the limit);")
    print("greedy D-efficiency (min / mean) over certified runs")
    print("=" * 100)
    for lab, f in F.items():
        line = (f"{lab:22s} nodes {f.nodes.mean():12,.0f} +- {f.nodes.std():<12,.0f} "
                f"time {f.time.mean():9.4g} +- {f.time.std():<9.4g} s")
        if f.kind.iloc[0] != "cost":
            c = f[f.ok]
            loss = c.obj * c.gap / 100.0
            eff = np.exp(-loss / c.d.astype(float)) if f.kind.iloc[0] == "logdet" else np.exp(-loss)
            line += f"  D-eff {eff.min():.3f} / {eff.mean():.3f}"
        print(line)
    print("\n(Cost) has no D-efficiency: its objective subtracts the design cost from the log-det.")

    text_claims(load, ks, cc, prp)


def text_claims(load, ks, cc, prp):
    """Numbers quoted in the text of the synthetic experiments (claims C2 and C3) and the solver comparisons."""
    print()
    print("=" * 100)
    print("Numbers quoted in the text")
    print("=" * 100)
    fam = ks.instance.str.split("_").str[0]

    # C2: threading
    t = load("ablation_threading.csv")
    for solver, g in t.groupby("solver"):
        th = num(g[g["mode"] == "threaded"].nodes_per_second)
        nt = num(g[g["mode"] == "no-thread"].nodes_per_second)
        print(f"C2 threading, {solver:9s}: {th.min():,.0f}-{th.max():,.0f} nodes/s threaded vs "
              f"{nt.min():,.0f}-{nt.max():,.0f} without ({(th.values / nt.values).min():.1f}-"
              f"{(th.values / nt.values).max():.1f}x); machine-dependent")

    # C3 (Cost)
    c = cc[cc.group.isin(["small", "large"])]
    print(f"C3 (Cost): {int(ok_mask(c.status).sum())}/{len(c)} certified, max time {num(c.dopt_time).max():.3f} s; "
          f"greedy worst gap small {num(c[c.group == 'small'].greedy_gap_pct).max():.1f}%, "
          f"large {num(c[c.group == 'large'].greedy_gap_pct).max():.1f}%")

    # C3 (Knap): heuristics on the small and large instances
    for f_, lab in (("iid", "iid"), ("lowrank", "lowrank"), ("clustered", "clustered")):
        x = ks[fam == f_]
        print(f"C3 (Knap) small {lab:9s}: basic {num(x.greedy_basic_gap_pct).mean():5.2f}%  "
              f"ratio {num(x.greedy_ratio_gap_pct).mean():5.2f}%  rounding {num(x.rounded_gap_pct).mean():5.2f}% "
              f"(max {num(x.rounded_gap_pct).max():.2f}%)")
    print(f"C3 (Knap) modified greedy equals ratio greedy on every small run: "
          f"{bool(np.allclose(num(ks.greedy_modified_gap_pct), num(ks.greedy_ratio_gap_pct)))}")
    e = load("knap_enum3.csv")
    efam = e.instance.str.split("_").str[0]
    for f_ in ("iid", "spatial"):
        x = e[efam == f_]
        print(f"C3 (Knap) large {f_:7s}: basic {num(x.basic_gap_pct).mean():5.2f}%  ratio {num(x.ratio_gap_pct).mean():5.2f}%  "
              f"rounding {num(x.rounded_gap_pct).mean():.2f}% (max {num(x.rounded_gap_pct).max():.2f}%)  "
              f"enum3 {num(x.enum3_gap_pct).mean():.2f}% (max {num(x.enum3_gap_pct).max():.2f}%)")
    print(f"C3 (Knap) large, median time: enum3 {num(e.enum3_time).median():.1f} s, our B&B {num(e.dopt_time).median():.2f} s; "
          f"enum3 completed within the limit in {int((e.enum3_complete.astype(str).str.lower().isin(['true', '1', 'yes'])).sum())}/{len(e)}")

    # C3 (Mat): certification at p = 60, (Mat+Maximin) vs (Maximin) under (Card)
    p60 = prp[prp.p == 60]
    v = {var: ok_mask(g.status).mean() * 100 for var, g in p60.groupby("variant")}
    print(f"C3 (Mat): at p=60, (Mat+Maximin) certifies {v['V3']:.0f}% vs {v['V1']:.0f}% for (Maximin) under (Card)")

    # matroid-bound ablation
    m = load("matroid_bound_ablation.csv")
    cert = {b: int(ok_mask(g.status).sum()) for b, g in m.groupby("bound")}
    w = m.pivot_table(index=["instance", "r"], columns="bound", values=["nodes", "time_s", "status"], aggfunc="first")
    both = w[(w["status"]["matroid"] == "Optimal") & (w["status"]["size"] == "Optimal")]
    print(f"Matroid-bound ablation (120 s): Eq. 9 certifies {cert['matroid']}/40, size-only {cert['size']}/40; "
          f"where both certify ({len(both)}), size-only needs {np.median(num(both['nodes']['size']) / num(both['nodes']['matroid'])):.1f}x "
          f"the nodes and {np.median(num(both['time_s']['size']) / num(both['time_s']['matroid'])):.1f}x the time (median)")

    # speed comparison with Hao et al. and Muench & Raach (300 s limit, 36 large knapsack runs)
    for name, best in (("hao_race.csv", "hao-basic-fk-logdet"), ("mr_race.csv", "mr-best-cached")):
        d = load(name)
        d = d[d.set == "large"]
        med = {s: np.median(np.where(g.status == "Optimal", num(g.time), np.inf)) for s, g in d.groupby("solver")}
        print(f"Speed ({name}): median time ours {med['ours']:.2f} s, {best} {med[best]:.2f} s "
              f"({med[best] / med['ours']:.1f}x); see experiments/speed_comparison/analyze_speed.py for every variant")


if __name__ == "__main__":
    main()
