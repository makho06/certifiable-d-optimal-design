# SCIP-SDP: set the environment variable SCIPSDP_HOME to the folder holding SCIP-SDP-main\build,
# scip-prebuilt\scipoptsuite-10.0.2-win-x64, mosek\mosek\11.2 and openblas, or pass the paths as parameters.
param(
    [string]$Instances = "",          # comma-separated instance files; default = a built-in set
    [string]$Bfracs = "0.2,0.35",     # budgets as fraction of total weight
    [double]$TimeLimit = 500,
    [string]$OutCsv = "",
    [string]$Scipsdp   = "$env:SCIPSDP_HOME\SCIP-SDP-main\build\bin\scipsdp.exe",
    [string]$ScipBin   = "$env:SCIPSDP_HOME\scip-prebuilt\scipoptsuite-10.0.2-win-x64\bin",
    [string]$MosekBin  = "$env:SCIPSDP_HOME\mosek\mosek\11.2\tools\platform\win64x86\bin",
    [string]$OpenblasBin = "$env:SCIPSDP_HOME\openblas\bin",
    [string]$Tmp       = "$env:SCIPSDP_HOME\_knap.cbf"
)

# Knapsack-budget D-optimal: compare ALL methods on the IDENTICAL instance+budget.
#   knap_dopt   - exact supermodular B&B (fractional-knapsack additive bound)
#   scipsdp     - SCIP-SDP MISDP (det-root CBF + one knapsack linear row)
#   greedy_basic- add max marginal gain that fits
#   greedy_ratio- add max marginal gain / weight that fits  (modified / cost-benefit greedy)
#   relax+round - convex relaxation (FW, knapsack LMO) then round to the budget
# Reports exact logdet, match vs SCIP-SDP, nodes/time, and each heuristic's optimality gap (%).

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$knap = Join-Path $root "knap_dopt.exe"
$gen  = Join-Path $root "knap2cbf.exe"
$env:PATH = "$ScipBin;$MosekBin;$OpenblasBin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
foreach ($e in @($knap, $gen, $Scipsdp)) { if (-not (Test-Path $e)) { throw "missing $e (build it first)" } }
if ([string]::IsNullOrEmpty($OutCsv)) { $OutCsv = Join-Path $root "knap_race.csv" }

function GF($lines, $key) { $m = $lines | Select-String "(^|\s)$key=([^\s]+)"; if ($m) { $m.Matches[0].Groups[2].Value } else { "" } }
function GScip($lines, $pat) { $m = $lines | Select-String $pat; if ($m) { $m.Matches[0].Groups[1].Value } else { "" } }

if ([string]::IsNullOrEmpty($Instances)) {
    $base = Join-Path (Split-Path -Parent $root) "dopt\instances"
    $Instances = (@("small\lowrank_p18_d8_s1.txt", "small\clustered_p18_d8_s1.txt",
                    "small\iid_p20_d10_s1.txt", "medium\iid_p30_d12_s1.txt") |
                  ForEach-Object { Join-Path $base $_ }) -join ","
}
$instList = $Instances.Split(",") | ForEach-Object { $_.Trim() }
$bfList = $Bfracs.Split(",") | ForEach-Object { [double]$_.Trim() }

$rows = @()
foreach ($inst in $instList) {
    if (-not (Test-Path $inst)) { Write-Host "skip (missing) $inst"; continue }
    foreach ($bf in $bfList) {
        Write-Host "knap race $(Split-Path -Leaf $inst) bf=$bf ..."
        # one knap_dopt run gives the exact optimum + all dopt-side baselines + the absolute budget
        $o1 = & $knap $inst --budget-frac $bf --greedy --time-limit $TimeLimit 2>&1
        $d = [int](GF $o1 "d"); $B = [double](GF $o1 "budget")
        $ld = [double](GF $o1 "logdet"); $ndD = GF $o1 "nodes"; $tD = GF $o1 "solve_time_seconds"; $stD = GF $o1 "status"
        $optGap = GF $o1 "opt_gap_percent"      # B&B certified optimality gap of our incumbent (0 if proven)
        # every heuristic: gap (% below the certified optimum) and wall time
        $gB = GF $o1 "greedy_basic_gap_percent";    $gBt = GF $o1 "greedy_basic_time"
        $gR = GF $o1 "greedy_ratio_gap_percent";    $gRt = GF $o1 "greedy_ratio_time"
        $gM = GF $o1 "greedy_modified_gap_percent"; $gMt = GF $o1 "greedy_modified_time"   # ratio OR single: (1/2)(1-1/e)
        $gE = GF $o1 "greedy_enum3_gap_percent";    $gEt = GF $o1 "greedy_enum3_time"      # size-3 enum (Sviridenko): (1-1/e)
        $gEc = GF $o1 "greedy_enum3_complete"       # no => O(p^3) enum hit the time limit, value is best-so-far
        $rGap = GF $o1 "rounded_gap_percent";       $rrt = GF $o1 "relax_round_time"
        $relB = GF $o1 "relax_bound_logdet"

        & $gen $inst $B $Tmp 2>&1 | Out-Null
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $o2 = & $Scipsdp -c "set timing clocktype 2" -c "read $Tmp" -c "set limits time $TimeLimit" -c "optimize" -c "quit" 2>&1
        $sw.Stop()
        $pb = [double](GScip $o2 "Primal Bound\s*:\s*([-0-9.eE+]+)")
        $lds = if ($pb -lt 0) { $d * [Math]::Log(-$pb) } else { [double]::NaN }
        $ns = GScip $o2 "Solving Nodes\s*:\s*([0-9]+)"; $solved = $null -ne ($o2 | Select-String "problem is solved")

        $rows += [pscustomobject]@{
            instance = Split-Path -Leaf $inst; d = $d; budget_frac = $bf; budget = [Math]::Round($B, 3)
            logdet = [Math]::Round($ld, 4); logdet_scipsdp = [Math]::Round($lds, 4)
            match = ([Math]::Abs($ld - $lds) -lt 1e-2)
            dopt_nodes = $ndD; dopt_time = $tD; dopt_status = $stD; dopt_opt_gap_pct = $optGap
            scipsdp_nodes = $ns; scipsdp_time = [Math]::Round([Math]::Max(0.0, $sw.Elapsed.TotalSeconds), 3); scipsdp_solved = $solved
            greedy_basic_gap_pct = $gB;    greedy_basic_time = $gBt
            greedy_ratio_gap_pct = $gR;    greedy_ratio_time = $gRt
            greedy_modified_gap_pct = $gM; greedy_modified_time = $gMt
            greedy_enum3_gap_pct = $gE;    greedy_enum3_time = $gEt;  greedy_enum3_complete = $gEc
            rounded_gap_pct = $rGap;       rounded_time = $rrt;  relax_bound = [Math]::Round([double]$relB, 3)
        }
    }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
$rows | Format-Table instance, d, budget_frac, match, dopt_nodes, dopt_time, scipsdp_nodes, scipsdp_time,
    greedy_basic_gap_pct, greedy_ratio_gap_pct, rounded_gap_pct -AutoSize | Out-String -Width 240 | Write-Host
Write-Host "Wrote $OutCsv"
