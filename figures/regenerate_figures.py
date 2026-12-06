"""Matplotlib equivalents of paper Figure 1 (greedy optimality gap per regime) and Figure 2 (solve time, ours vs.
SCIP-SDP), drawn from the results/ CSVs, with the median and n of every box printed for comparison with the labels in
the paper's figures.

The paper's figures are TikZ/pgfplots with the data embedded in the .tex source. This script draws the same data
from the CSVs (same sources and filters as regenerate_tables.py); it is not a pixel copy of the paper's figures.

Usage: python regenerate_figures.py [--results ../results] [--out .]
"""
import argparse
import os

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit(f"matplotlib required: {e}")

LIMIT = 500.0   # time limit of the Table 2 / Figure 2 runs; timeouts are pinned here as in the paper


def num(x):
    return pd.to_numeric(x, errors="coerce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    def load(name):
        return pd.read_csv(os.path.join(args.results, name), encoding="utf-8-sig")

    def large(df):
        for c in ("p", "d"):
            if c not in df.columns:
                df[c] = df["instance"].str.extract(rf"_{c}(\d+)_", expand=False).astype(float)
        return df[(df.p < 100) & (df.d < 100)].copy()

    cs, ks, cc, mm = load("card_small.csv"), load("knap_small.csv"), load("cardcost.csv"), load("maxmin_synth_modes.csv")
    lc, lk, mf = large(load("large_synth_card.csv")), large(load("large_synth_knap.csv")), large(load("modfair_modes.csv"))
    msc = large(load("maxmin_scip.csv")).set_index("instance").reindex(mf.instance)

    # ---- Figure 1: greedy gap per regime -------------------------------------------------------------------
    gaps = {
        "small": [("Card", num(cs.greedy_gap_pct)), ("Knap", num(ks.greedy_basic_gap_pct)),
                  ("Cost", num(cc[cc.group == "small"].greedy_gap_pct)), ("Maximin", num(mm.greedy_gap_pct))],
        "large": [("Card", num(lc.greedy_gap_pct)), ("Knap", num(lk.greedy_basic_gap_pct)),
                  ("Cost", num(cc[cc.group == "large"].greedy_gap_pct)), ("Maximin", num(mf.greedy_gap_pct))],
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    print("Figure 1 (greedy gap, %): median [n]")
    for ax, (title, specs) in zip(axes, gaps.items()):
        data = [s.dropna().to_numpy() for _, s in specs]
        ax.boxplot(data, tick_labels=[r for r, _ in specs], showfliers=True)
        ax.set_title(f"{title} synthetic", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        print(f"  {title:6s} " + "   ".join(f"{r} {np.median(d):.2f} [{len(d)}]" for (r, _), d in zip(specs, data)))
    axes[0].set_ylabel("greedy gap (%)")
    fig.tight_layout()
    out1 = os.path.join(args.out, "fig1_equivalent_greedy_gap.png")
    fig.savefig(out1, dpi=150)
    print(f"wrote {out1}")

    # ---- Figure 2: solve times, ours vs SCIP-SDP --------------------------------------------------------------
    def ours(df, tcol, scol):
        t = num(df[tcol]).to_numpy(dtype=float)
        return np.where(df[scol].astype(str) == "Optimal", t, LIMIT)

    def scip(df):
        ok = df["scipsdp_solved"].astype(str).isin(["True", "1", "1.0"]).to_numpy()
        return np.where(ok, num(df["scipsdp_time"]).to_numpy(dtype=float), LIMIT)

    times = {
        "small": [("Card", ours(cs, "eager_time", "eager_status"), scip(cs)),
                  ("Knap", ours(ks, "dopt_time", "dopt_status"), scip(ks)),
                  ("Cost", ours(cc[cc.group == "small"], "dopt_time", "status"), None),
                  ("Maximin", ours(mm, "dopt_time", "dopt_status"), scip(mm))],
        "large": [("Card", ours(lc, "time", "status"), np.full(len(lc), LIMIT)),       # SCIP-SDP: 0/18 certified
                  ("Knap", ours(lk, "time", "status"), np.full(len(lk), LIMIT)),       # SCIP-SDP: 0/36 certified
                  ("Cost", ours(cc[cc.group == "large"], "dopt_time", "status"), None),
                  ("Maximin", ours(mf, "time", "status"), scip(msc.reset_index()))],
    }
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    print("Figure 2 (solve time, s): median ours / SCIP-SDP [n]")
    for ax, (title, specs) in zip(axes2, times.items()):
        data, pos, cols, ticks = [], [], [], []
        for i, (r, a, b) in enumerate(specs):
            data.append(a); pos.append(3 * i + 1); cols.append("tab:blue")
            if b is not None:
                data.append(b); pos.append(3 * i + 1.8); cols.append("tab:red")
            ticks.append((3 * i + 1.4, r))
        bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=True)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.5)
        ax.set_xticks([t for t, _ in ticks], [r for _, r in ticks])
        ax.axhline(LIMIT, ls="--", c="gray", lw=0.8)
        ax.set_yscale("log"); ax.set_title(f"{title} synthetic (blue: ours, red: SCIP-SDP)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        print(f"  {title:6s} " + "   ".join(
            f"{r} {np.median(a):.4g}" + (f" / {np.median(b):.4g}" if b is not None else "") + f" [{len(a)}]"
            for r, a, b in specs))
    axes2[0].set_ylabel("solve time (s, log scale)")
    fig2.tight_layout()
    out2 = os.path.join(args.out, "fig2_equivalent_solve_time.png")
    fig2.savefig(out2, dpi=150)
    print(f"wrote {out2}")


if __name__ == "__main__":
    main()
