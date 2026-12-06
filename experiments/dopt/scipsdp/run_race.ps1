# SCIP-SDP: set the environment variable SCIPSDP_HOME to the folder holding SCIP-SDP-main\build,
# scip-prebuilt\scipoptsuite-10.0.2-win-x64, mosek\mosek\11.2 and openblas, or pass the paths as parameters.
param(
    [string]$Instances = "",          # comma-separated instance files; default = a built-in set
    [string]$Ks = "4,6,8",            # cardinalities to test
    [double]$TimeLimit = 500,
    [string]$OutCsv = ""
)

# Race, on cardinality-constrained PURE D-optimal design (max logdet M(z), |z|=k), the two exact
# solvers that can handle the log-det objective:
#   dopt     - our supermodular branch-and-bound        (doptimal_bnb.exe --card k --zero-cost)
#   scipsdp  - SCIP-SDP MISDP branch-and-bound (MOSEK SDP relaxations), on the det-root CBF model
#              produced by dopt2cbf.exe from the IDENTICAL instance.
# Both prove the same optimum; we compare logdet (validation) and node counts / wall time.

# Continue (not Stop): native tools write progress to stderr; we capture what we need explicitly.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path        # dopt/scipsdp
$doptDir = Split-Path -Parent $root                            # dopt
$dopt = Join-Path $doptDir "doptimal_bnb.exe"
$gen  = Join-Path $root "dopt2cbf.exe"
$scipsdp = "$env:SCIPSDP_HOME\SCIP-SDP-main\build\bin\scipsdp.exe"
$tmp = "$env:SCIPSDP_HOME\_race.cbf"
$env:PATH = "$env:SCIPSDP_HOME\scip-prebuilt\scipoptsuite-10.0.2-win-x64\bin;$env:SCIPSDP_HOME\mosek\mosek\11.2\tools\platform\win64x86\bin;$env:SCIPSDP_HOME\openblas\bin;$env:PATH"
# Single-thread SCIP-SDP's LAPACK/eigenvalue work so the wall-clock comparison vs the
# single-threaded supermodular B&B is apples-to-apples (MOSEK already runs 1 thread by default).
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
foreach ($e in @($dopt, $gen, $scipsdp)) { if (-not (Test-Path $e)) { throw "missing $e (build it first)" } }
if ([string]::IsNullOrEmpty($OutCsv)) { $OutCsv = Join-Path $root "dopt_scipsdp_race.csv" }

function GF($lines, $key) {                                    # value after "key="
    $m = $lines | Select-String "(^|\s)$key=([^\s]+)"
    if ($m) { return $m.Matches[0].Groups[2].Value } else { return "" }
}
function GLine($lines, $pat) {                                    # first capture group of a regex line
    $m = $lines | Select-String $pat
    if ($m) { return $m.Matches[0].Groups[1].Value } else { return "" }
}

if ([string]::IsNullOrEmpty($Instances)) {
    $base = Join-Path $doptDir "instances"
    $Instances = (@("small\iid_p18_d8_s1.txt", "small\iid_p20_d10_s1.txt",
                    "small\spatial_p20_d10_s1.txt", "medium\iid_p30_d12_s1.txt") |
                  ForEach-Object { Join-Path $base $_ }) -join ","
}
$instList = $Instances.Split(",") | ForEach-Object { $_.Trim() }
$kList = $Ks.Split(",") | ForEach-Object { [int]$_.Trim() }

# SCIP-SDP's internal solve clock has only ~1s resolution on this Windows/MinGW build, so we time
# the process externally with a high-resolution Stopwatch and subtract its fixed launch+read
# overhead (calibrated below) to approximate solve-only wall time -- comparable to dopt's own
# solve-only timer.
$overhead = 0.0
$calInst = $instList | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($calInst) {
    & $gen $calInst 1 $tmp 2>&1 | Out-Null
    $ov = @()
    for ($i = 0; $i -lt 3; $i++) {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        & $scipsdp -c "read $tmp" -c "quit" 2>&1 | Out-Null
        $sw.Stop(); $ov += $sw.Elapsed.TotalSeconds
    }
    $overhead = ($ov | Measure-Object -Minimum).Minimum
    Write-Host ("SCIP-SDP launch+read overhead (subtracted from solve time): {0:N3}s" -f $overhead)
}

$rows = @()
foreach ($inst in $instList) {
    if (-not (Test-Path $inst)) { Write-Host "skip (missing) $inst"; continue }
    foreach ($k in $kList) {
        Write-Host "racing $(Split-Path -Leaf $inst) k=$k ..."
        # eager supermodular B&B (exact marginal at every node)
        $o1 = & $dopt $inst --card $k --zero-cost --incremental --time-limit $TimeLimit 2>&1
        $d = [int](GF $o1 "d")
        $logdetD = -[double](GF $o1 "objective")
        $ndD = GF $o1 "nodes"; $tD = GF $o1 "solve_time_seconds"; $stD = GF $o1 "status"

        # lazy supermodular B&B (threaded marginal lower bounds, selective exact refresh)
        $o1b = & $dopt $inst --card $k --zero-cost --lazy-incremental --time-limit $TimeLimit 2>&1
        $logdetL = -[double](GF $o1b "objective")
        $ndL = GF $o1b "nodes"; $tL = GF $o1b "solve_time_seconds"; $stL = GF $o1b "status"

        # heuristic baselines (no B&B): greedy (1-1/e) and convex relaxation + top-k rounding
        $og = & $dopt $inst --card $k --zero-cost --greedy-only 2>&1
        $logdetG = [double](GF $og "greedy_logdet"); $tG = GF $og "solve_time_seconds"
        $orr = & $dopt $inst --card $k --zero-cost --relax-round 2>&1
        $logdetR = [double](GF $orr "rounded_logdet"); $boundR = [double](GF $orr "relax_bound_logdet")
        $tR = GF $orr "solve_time_seconds"
        # optimality gap vs the exact optimum (eager dopt), in percent
        $gapG = if ($logdetD) { [Math]::Round(($logdetD - $logdetG) / $logdetD * 100, 3) } else { 0 }
        $gapR = if ($logdetD) { [Math]::Round(($logdetD - $logdetR) / $logdetD * 100, 3) } else { 0 }

        & $gen $inst $k $tmp 2>&1 | Out-Null
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $o2 = & $scipsdp -c "set timing clocktype 2" -c "read $tmp" -c "set limits time $TimeLimit" -c "optimize" -c "quit" 2>&1
        $sw.Stop()
        $tS = [Math]::Round([Math]::Max(0.0, $sw.Elapsed.TotalSeconds - $overhead), 3)
        $pb = [double](GLine $o2 "Primal Bound\s*:\s*([-0-9.eE+]+)")
        $logdetS = if ($pb -lt 0) { $d * [Math]::Log(-$pb) } else { [double]::NaN }
        $ndS = GLine $o2 "Solving Nodes\s*:\s*([0-9]+)"
        $solved = ($o2 | Select-String "problem is solved") -ne $null

        $rows += [pscustomobject]@{
            instance = Split-Path -Leaf $inst; d = $d; k = $k
            logdet_opt = [Math]::Round($logdetD, 4); logdet_scipsdp = [Math]::Round($logdetS, 4)
            # exact solvers must agree on the optimum (lazy & scipsdp vs eager dopt)
            match = (([Math]::Abs($logdetD - $logdetS) -lt 1e-3) -and ([Math]::Abs($logdetD - $logdetL) -lt 1e-3))
            eager_nodes = $ndD; eager_time = $tD; eager_status = $stD
            lazy_nodes = $ndL; lazy_time = $tL; lazy_status = $stL
            scipsdp_nodes = $ndS; scipsdp_time = $tS; scipsdp_solved = $solved
            # heuristics: optimality gap (%) vs the exact optimum, and wall time
            greedy_gap_pct = $gapG; greedy_time = $tG
            round_gap_pct = $gapR; round_time = $tR; relax_bound = [Math]::Round($boundR, 4)
        }
    }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
$rows | Format-Table instance, d, k, match, eager_time, scipsdp_time,
    greedy_gap_pct, greedy_time, round_gap_pct, round_time -AutoSize | Out-String -Width 220 | Write-Host
Write-Host "Wrote $OutCsv"
