# Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound

Code, data and results for the AAAI-27 paper of the same title. The repository contains the three branch-and-bound
solvers, the instances, the experiment drivers, the raw results behind every table and figure, and scripts that
recompute the tables and figures from those results.

## Quick start

```bash
./build.sh                      # or build.bat on Windows; needs a C++17 compiler (g++)
pip install -r requirements.txt
cd figures
python regenerate_tables.py     # Tables 1-2 and the numbers quoted in the synthetic-experiment text
python regenerate_downstream.py # Tables 3-4 and the appendix downstream tables (--by-budget for the breakdowns)
python regenerate_figures.py    # Figures 1-2 (matplotlib versions of the paper's plots)
python regenerate_appendix_g.py # Appendix G of the extended version: D-efficiency, node counts, per-split metrics
```

Each script prints its values next to the values printed in the paper. Recomputing from `results/` needs no solver;
the build step is only needed to rerun experiments.

## Contents

```
solver/                 C++17 sources (standard library only)
  dopt/                 B&B for (Card) and (Cost); instance generator (--gen); dopt2cbf.cpp, the MISDP model for SCIP-SDP
  dopt_knap/            B&B for (Knap) with the greedy heuristics; knap2cbf.cpp
  dopt_fair/            B&B for (Maximin) and (Mat); fair2cbf.cpp
experiments/            drivers; build.sh / build.bat put the executables next to the drivers that call them
  dopt/instances/       small, medium, mod (large synthetic, p, d = 60-80), large (threading test), matroid (Table 1 (Mat+Maximin))
  dopt_fair/            maximin, matroid and downstream drivers; saved Intel instances and regions
  downstream/data/      California Housing data
  speed_comparison/     comparison with Hao et al. (2025) and Münch & Raach (2025)
  matroid_ablation/     the matroid-aware bound (Eq. 9) versus the size-only bound
  ablation_threading/   threaded updates versus refactorizing at every node
results/                raw results behind the paper
figures/                scripts that recompute the tables and figures from results/
```

## Tables, figures and the experiments behind them

Drivers are Windows batch/PowerShell scripts (`.bat` wrappers call the `.ps1` of the same name) or Python scripts.
Their defaults are the paper's settings. Single-threaded BLAS is used throughout (`OMP_NUM_THREADS=1`).

| Paper | Results | Driver (in `experiments/`) | Runtime |
|---|---|---|---|
| Table 1, Fig. 1–2: (Card), (Knap), (Maximin), small; Table 2 small | `card_small`, `knap_small`, `maxmin_synth_modes` | `dopt/scipsdp/run_race.bat`, `dopt_knap/run_knap.bat`, `dopt_fair/run_fair.bat` | hours (SCIP-SDP) |
| (Cost), small and large | `cardcost` | `run_cardcost.bat` | seconds |
| Table 1 (Mat) | `grouped_synth_small_{balanced,skewed}` (variant V2) | `dopt_fair/run_grouped_synth.bat` | minutes |
| Table 1 (Mat+Maximin); text: 95% vs. 57% at p = 60 | `probe_rp` | `dopt_fair/run_probe_rp.bat` | hours |
| Table 2 and Fig. 1–2, large block (our B&B) | `large_synth_card`, `large_synth_knap`, `modfair_modes` | `run_large_synth.bat`, `dopt_fair/run_modfair.bat` | hours |
| Table 2, large block (SCIP-SDP) | `card_scip`, `knap_scip`, `maxmin_scip` | `run_large_scip.bat` | hours (SCIP-SDP) |
| Text (C3): knapsack heuristics, enum3 | `knap_small`, `knap_enum3` | `dopt_knap/run_knap.bat`, `run_enum3.bat` | hours |
| Text (C2): threading | `ablation_threading` | `ablation_threading/run_threading_ablation.py` | 15 min |
| Speed vs. Hao et al. and Münch & Raach | `hao_race`, `mr_race` | `speed_comparison/` (see below) | hours |
| Matroid-bound ablation (36/40 vs. 15/40) | `matroid_bound_ablation` | `matroid_ablation/run_ablation.py` | 40 min |
| Table 3 (Intel rows) and appendix breakdown | `intel_ridge` | `dopt_fair/run_intel_ridge.bat` | hours |
| Table 4 and appendix breakdown | `intel_logistic` | `dopt_fair/run_intel_logistic.bat` | many hours |
| Table 3 (California rows) and appendix | `california_ridge` | `dopt_fair/run_california_ridge.bat` | about 1 h |
| Appendix: California Gamma | `california_gamma` | `dopt_fair/run_california_gamma.bat` | about 1 h |

Drivers write to `experiments/results/` (or the path passed with `-OutCsv`/`--out`), so reruns never overwrite the
shipped results. The downstream drivers skip rows already present in their output file, so they can be stopped and
restarted.

## External software

- **SCIP-SDP with MOSEK** (Table 2's comparator) is license-gated and not included. Our runs used SCIP-SDP built from
  its GitHub main branch on the SCIP Optimization Suite 10.0.2 with MOSEK 11.2. The drivers find it through the
  environment variable `SCIPSDP_HOME` (the folder holding `SCIP-SDP-main\build`,
  `scip-prebuilt\scipoptsuite-10.0.2-win-x64`, `mosek\mosek\11.2` and `openblas`), or through their path parameters.
- **Speed comparison.** The solvers of Hao et al. and Münch & Raach are not redistributed.
  `experiments/speed_comparison/build_third_party.sh` clones both public repositories at the commits we used,
  applies our patches (a D-optimal log-det oracle; nothing else changes) and builds them. Then
  `python run_hao.py race`, `python run_mr.py race` and `python analyze_speed.py`. The comparison is the median solve
  time over the 36 large knapsack runs, counting timeouts as infinitely slow.

## Data

- **Synthetic instances** are included. `doptimal_bnb --gen P D SEED OUT --mode {iid,lowrank,clustered,spatial,poly}`
  regenerates them; the included files were generated with a g++ build, and other C++ standard libraries implement
  `std::normal_distribution` differently.
- **Intel Berkeley Research Lab** sensor data (http://db.csail.mit.edu/labdata/labdata.html). The instance files and region memberships used in
  Tables 3–4 are in `experiments/dopt_fair/intel_*_instances/`. The test-time readings come from the raw log, which
  `experiments/dopt/get_intel_berkeley.bat` downloads (34 MB) and converts; or point `INTEL_CSV` at a copy.
- **California Housing** (Pace and Barry, 1997) is in `experiments/downstream/data/` and keeps its original terms.

## Notes on reproducing

- Solve times depend on the machine; reruns reproduce the comparisons, not the exact times.
- The Intel regions are k-means clusters, and k-means on these data is sensitive to last-digit rounding. The
  drivers therefore read the saved region files instead of recomputing them.
- In the matroid experiments, per-stratum PCA with more directions than a stratum's rank returns arbitrary extra
  directions, which can differ between library builds. The ablation regenerated its instances from the same
  sources as the Table 1 runs, which is why Eq. 9 certifies 36/40 there and 38/40 in Table 1.
  `experiments/matroid_ablation/instances/` holds the exact files behind the ablation.

## License

MIT for the code and other original material (see `LICENSE`). The datasets keep their own terms.
