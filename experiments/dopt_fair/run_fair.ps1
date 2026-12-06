# SCIP-SDP: set the environment variable SCIPSDP_HOME to the folder holding SCIP-SDP-main\build,
# scip-prebuilt\scipoptsuite-10.0.2-win-x64, mosek\mosek\11.2 and openblas, or pass the paths as parameters.
param(
    [string]$Instances = "",          # comma-separated instance files; default = a built-in set
    [string]$Gs = "4",                # group counts (G)
    [string]$Ks = "6,8",              # cardinalities
    [string]$Grouping = "modes",      # modes | regions
    [double]$TimeLimit = 500,
    [string]$OutCsv = "",
    [string]$Scipsdp   = "$env:SCIPSDP_HOME\SCIP-SDP-main\build\bin\scipsdp.exe",
    [string]$ScipBin   = "$env:SCIPSDP_HOME\scip-prebuilt\scipoptsuite-10.0.2-win-x64\bin",
    [string]$MosekBin  = "$env:SCIPSDP_HOME\mosek\mosek\11.2\tools\platform\win64x86\bin",
    [string]$OpenblasBin = "$env:SCIPSDP_HOME\openblas\bin",
    [string]$Tmp       = "$env:SCIPSDP_HOME\_fair.cbf"
)

# Race standardized-maximin (fair / robust) D-optimal design -- max_S min_g det(M_g(S))^{1/d_g} --
# between the two exact solvers:
#   fair_dopt --normalized : our supermodular max-min B&B (min-aggregated additive bound)
#   scipsdp                : SCIP-SDP MISDP on the det-root CBF (G det-root blocks + tau epigraph)
# Both should agree on the optimum (efficiency) and the design; we compare nodes / wall time.
# greedy (non-submodular, no guarantee) is reported for its optimality gap.

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path        # dopt_fair
$fair = Join-Path $root "fair_dopt.exe"
$gen  = Join-Path $root "fair2cbf.exe"
$env:PATH = "$ScipBin;$MosekBin;$OpenblasBin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
foreach ($e in @($fair, $gen, $Scipsdp)) { if (-not (Test-Path $e)) { throw "missing $e (build it first)" } }
if ([string]::IsNullOrEmpty($OutCsv)) { $OutCsv = Join-Path $root "fair_race.csv" }

function GF($lines, $key) {
    $m = $lines | Select-String "(^|\s)$key=([^\s]+)"
    if ($m) { return $m.Matches[0].Groups[2].Value } else { return "" }
}
function GLine($lines, $pat) {
    $m = $lines | Select-String $pat
    if ($m) { return $m.Matches[0].Groups[1].Value } else { return "" }
}

if ([string]::IsNullOrEmpty($Instances)) {
    $base = Join-Path (Split-Path -Parent $root) "dopt\instances"
    $Instances = (@("small\iid_p18_d8_s1.txt", "small\iid_p20_d10_s1.txt",
                    "small\spatial_p20_d10_s1.txt", "medium\iid_p30_d12_s1.txt") |
                  ForEach-Object { Join-Path $base $_ }) -join ","
}
$instList = $Instances.Split(",") | ForEach-Object { $_.Trim() }
$gList = $Gs.Split(",") | ForEach-Object { [int]$_.Trim() }
$kList = $Ks.Split(",") | ForEach-Object { [int]$_.Trim() }

# calibrate SCIP-SDP launch+read overhead (internal clock is ~1s resolution on the MinGW build)
& $gen ($instList | Where-Object { Test-Path $_ } | Select-Object -First 1) 2 2 $Tmp 2>&1 | Out-Null
$ov = @(); for ($i = 0; $i -lt 3; $i++) { $sw = [System.Diagnostics.Stopwatch]::StartNew(); & $Scipsdp -c "read $Tmp" -c "quit" 2>&1 | Out-Null; $sw.Stop(); $ov += $sw.Elapsed.TotalSeconds }
$overhead = ($ov | Measure-Object -Minimum).Minimum
Write-Host ("SCIP-SDP overhead (subtracted): {0:N3}s" -f $overhead)

$rows = @()
foreach ($inst in $instList) {
    if (-not (Test-Path $inst)) { Write-Host "skip (missing) $inst"; continue }
    foreach ($G in $gList) { foreach ($k in $kList) {
        Write-Host "fair race $(Split-Path -Leaf $inst) G=$G k=$k ..."
        # our max-min B&B (standardized maximin) + greedy
        $o1 = & $fair $inst --card $k --groups $G --grouping $Grouping --normalized --greedy --time-limit $TimeLimit 2>&1
        $effD = [double](GF $o1 "maxmin_efficiency"); $ndD = GF $o1 "nodes"
        $tD = GF $o1 "solve_time_seconds"; $stD = GF $o1 "status"; $optGap = GF $o1 "opt_gap_percent"
        $gapG = GF $o1 "greedy_gap_percent"; $tG = GF $o1 "greedy_time"

        & $gen $inst $k $G $Grouping $Tmp 2>&1 | Out-Null
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $o2 = & $Scipsdp -c "set timing clocktype 2" -c "read $Tmp" -c "set limits time $TimeLimit" -c "optimize" -c "quit" 2>&1
        $sw.Stop()
        $tS = [Math]::Round([Math]::Max(0.0, $sw.Elapsed.TotalSeconds - $overhead), 3)
        $pb = [double](GLine $o2 "Primal Bound\s*:\s*([-0-9.eE+]+)")
        $effS = if ($pb -lt 0) { -$pb } else { [double]::NaN }       # tau = -objective
        $ndS = GLine $o2 "Solving Nodes\s*:\s*([0-9]+)"
        $solved = ($o2 | Select-String "problem is solved") -ne $null

        $rows += [pscustomobject]@{
            instance = Split-Path -Leaf $inst; G = $G; k = $k
            eff_dopt = [Math]::Round($effD, 4); eff_scipsdp = [Math]::Round($effS, 4)
            match = ([Math]::Abs($effD - $effS) / [Math]::Max([Math]::Abs($effD), 1e-9) -lt 1e-3)
            dopt_nodes = $ndD; dopt_time = $tD; dopt_status = $stD; dopt_opt_gap_pct = $optGap
            scipsdp_nodes = $ndS; scipsdp_time = $tS; scipsdp_solved = $solved
            greedy_gap_pct = $gapG; greedy_time = $tG
        }
    } }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
$rows | Format-Table instance, G, k, match, dopt_nodes, dopt_time,
    scipsdp_nodes, scipsdp_time, greedy_gap_pct -AutoSize | Out-String -Width 220 | Write-Host
Write-Host "Wrote $OutCsv"
